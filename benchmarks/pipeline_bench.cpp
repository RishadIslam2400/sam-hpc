// End-to-end benchmark of solving a sequence of linear systems, A_k x_k = b_k.
//
// The target system A_0 is solved with its own preconditioner P_0. Each source system A_k
// is then solved once with each selected mode:
//   sam        P_0 N_k, with a map N_k onto A_0, for every selected pattern
//   reuse      P_0 unchanged (N_k = I)
//   recompute  a fresh preconditioner P_k
//   periodic   like sam, but every `period` steps the current source and a fresh
//              preconditioner for it replace A_0 and P_0 as the reference
// P is ILUT or ParILUT (--precond) in every mode. Both are applied by the same serial solve.

#include "sam_hpc/sam/sam.hpp"
#include "sam_hpc/core/read_mat.hpp"
#include "sam_hpc/krylov/gmres.hpp"
#include "sam_hpc/precond/ilut.hpp"
#ifdef SAM_HAVE_GINKGO
#include "sam_hpc/precond/parilut.hpp"
#endif
#include "sam_hpc/util/config.hpp"
#include "sam_hpc/util/measure.hpp"
#include "sam_hpc/util/timer.hpp"

#include "bench_patterns.hpp"

#include <algorithm>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {
constexpr int kMinReps = 3;                // Fewest timed repetitions of the map.
constexpr double kBudgetMs = 60000.0;      // Target total time of the timed map repetitions.
constexpr int kDefaultTarget = 40;         // Default target matrix index.
constexpr int kDefaultSource = 50;         // Default first source matrix index.
constexpr double kConvergedRelres = 1e-6;  // Largest true relative residual counted as converged.

using Matrix = csr::CSRMatrix<double>;

/// One solve: a (step, mode, pattern) combination.
struct step_record {
	int step = 0;                // Index of the system solved.
	int target_idx = 0;          // Index of the reference system the map or preconditioner belongs to.
	std::string mode;            // target, recompute, reuse, sam or periodic.
	std::string pattern = "-";   // Pattern label, or "-" when no map is used.
	size_t map_nnz = 0;          // nnz(N_k), or 0 when no map is used.
	double precond_ms = 0;       // Time to build a preconditioner at this step, or 0 if one is reused.
	bench::sample map_time;      // Time to build the pattern and the map, including any transposes.
	double transpose_ms = 0;     // Transpose time of the last map repetition (right map only).
	bench::sample solve_time;    // GMRES solve times.
	size_t iterations = 0;       // GMRES iterations of the last solve.
	double relres = 0;           // True ||b - A x|| / ||b|| of the last solve.
	std::optional<double> map_residual;  // ||N A_k - A_0||_F / ||A_0||_F (or the right form).
	size_t precond_nnz = 0;      // nnz(L + U) of the preconditioner this solve used.
	bool converged = false;
	/// Precond build, fastest map and fastest solve.
	double total_ms() const { return precond_ms + map_time.min_ms + solve_time.min_ms; }
};

/// Settings shared by the whole benchmark run.
struct benchmark_settings {
	const config_t& cfg;
	patternMatrix pm;                       // Matrix the pattern is built from (A_k or the union H_k).
	mapSide side;                           // Row-wise (left) or column-wise (right) map.
	GMRES<double>::params gmres_params;
	bench::pattern_set patterns;            // Selected patterns.
	std::string precond_label;              // Preconditioner name and parameters, for output.
};

/// One loaded system A x = b.
struct system_data {
	Matrix A;
	std::vector<double> b;
};

/// Reads matrix_<idx> and rhs_<idx>, and exits if their sizes do not match.
system_data load_system(const config_t& cfg, int idx) {
	system_data system;
	system.A = read_mat<double>((cfg.matrix_dir + "matrix_" + std::to_string(idx) + ".txt").c_str());
	system.b = read_vec<double>((cfg.rhs_dir + "rhs_" + std::to_string(idx) + ".txt").c_str());
	if (system.b.size() != system.A.m_rows) {
		std::cerr << "error: rhs_" << idx << " has " << system.b.size() << " entries but matrix_" << idx
							<< " has " << system.A.m_rows << " rows\n";
		std::exit(1);
	}
	return system;
}

/// Returns the n x n identity matrix.
Matrix identity(size_t n) {
	Matrix identity_matrix;
	identity_matrix.m_rows = identity_matrix.m_cols = identity_matrix.m_nnz = n;
	identity_matrix.m_row_pointers.resize(n + 1);
	identity_matrix.m_col_indices.resize(n);
	identity_matrix.m_vals.resize(n);
	for (size_t row = 0; row < n; ++row) {
		identity_matrix.m_row_pointers[row] = row;
		identity_matrix.m_col_indices[row] = static_cast<csr::index_t>(row);
		identity_matrix.m_vals[row] = 1.0;
	}
	identity_matrix.m_row_pointers[n] = n;
	return identity_matrix;
}

/// The selected preconditioner behind one interface, which is all that GMRES needs.
struct Precond {
	std::function<void(const std::vector<double>&, std::vector<double>&)> apply;  // x = P^-1 rhs
	size_t nnz = 0;
};

/// Builds a preconditioner of type P for A and wraps it in a Precond.
template <typename P>
std::shared_ptr<const Precond> make_precond(const Matrix& A, const typename P::params& params) {
	auto impl = std::make_shared<const P>(A, params);
	auto wrapper = std::make_shared<Precond>();
	wrapper->nnz = impl->nnz();
	wrapper->apply = [impl](const std::vector<double>& rhs, std::vector<double>& x) { impl->apply(rhs, x); };
	return wrapper;
}

/// Name and parameters of the selected preconditioner.
std::string precond_label(const config_t& cfg) {
	if (cfg.precond == "ilut")
		return "ILUT(" + bench::fmt(cfg.ilut_fill) + ":" + bench::fmt(cfg.ilut_droptol) + ")";
	if (cfg.precond != "parilut")
		throw std::invalid_argument("unknown --precond '" + cfg.precond + "'. Valid: ilut | parilut");
#ifdef SAM_HAVE_GINKGO
	return "ParILUT(" + bench::fmt(cfg.parilut_sweeps) + ":" + bench::fmt(cfg.parilut_fill) + ")";
#else
	throw std::invalid_argument("--precond parilut needs a build with Ginkgo (scripts/install_ginkgo.sh)");
#endif
}

/// Builds the selected preconditioner for A. Returns it and its build time in ms.
std::pair<std::shared_ptr<const Precond>, double> build_preconditioner(const Matrix& A,
                                                                       const config_t& cfg)
{
	std::shared_ptr<const Precond> precond;
	Timer timer;
	timer.start();
#ifdef SAM_HAVE_GINKGO
	if (cfg.precond == "parilut") {
		parilut<double>::params params;
		params.iterations = cfg.parilut_sweeps;
		params.fill_in_limit = cfg.parilut_fill;
		precond = make_precond<parilut<double>>(A, params);
		return {std::move(precond), timer.elapsed() / 1000.0};
	}
#endif
	ilut<double>::params params;
	params.fill_factor = cfg.ilut_fill;
	params.droptol = cfg.ilut_droptol;
	precond = make_precond<ilut<double>>(A, params);
	return {std::move(precond), timer.elapsed() / 1000.0};
}

/// Column names of the CSV lines written by print_csv_row().
const char* kCsvHeader =
		"# CSV,step,target,mode,pattern,variant,map_side,threads,level,precond,map_nnz,nnz_per_row,"
		"precond_ms,map_min_ms,map_med_ms,transpose_ms,solve_min_ms,solve_med_ms,total_min_ms,iters,"
		"converged,solve_relres,map_residual,map_reps,solve_reps,"
		"precond_nnz\n";

/// Writes one record as a CSV line. `num_rows` is the system size, for nnz per row.
/// The map_residual field is left empty when no residual was computed.
void print_csv_row(const benchmark_settings& settings, const step_record& record, size_t num_rows) {
	std::cout << "CSV," << record.step << "," << record.target_idx << "," << record.mode << "," << record.pattern << ","
						<< to_string(settings.pm) << "," << to_string(settings.side) << "," << settings.cfg.threads << ","
						<< settings.patterns.level << "," << settings.precond_label << "," << record.map_nnz
						<< std::fixed << std::setprecision(4) << "," << (double)record.map_nnz / num_rows
						<< "," << record.precond_ms << "," << record.map_time.min_ms << "," << record.map_time.median_ms
						<< "," << record.transpose_ms << "," << record.solve_time.min_ms << "," << record.solve_time.median_ms
						<< "," << record.total_ms() << "," << record.iterations << "," << (record.converged ? 1 : 0)
						<< std::scientific << std::setprecision(6) << "," << record.relres << ",";
	if (record.map_residual)
		std::cout << *record.map_residual;
	std::cout << std::fixed << "," << record.map_time.reps << "," << record.solve_time.reps << "," << record.precond_nnz << "\n";
}

/// Sets record.converged, prints a summary line and a CSV line, and appends a copy of the
/// record to `all_records`.
void finalize_step(const benchmark_settings& settings, step_record& record, std::vector<step_record>& all_records,
                   size_t num_rows) {
	record.converged = record.iterations < settings.gmres_params.maxIter && record.relres <= kConvergedRelres;
	std::cout << "  [" << record.mode << " | " << record.pattern << "] " << std::fixed << std::setprecision(1);
	if (record.precond_ms > 0)
		std::cout << "precond " << record.precond_ms << " ms, ";
	if (record.map_time.reps > 0) {
		std::cout << "map " << record.map_time.min_ms << " ms";
		if (record.transpose_ms > 0)
			std::cout << " (transposes " << record.transpose_ms << " ms)";
		std::cout << ", ";
	}
	std::cout << "solve " << record.solve_time.min_ms << " ms, " << record.iterations << " iters";
	if (!record.converged)
		std::cout << " [DID NOT CONVERGE]";
	std::cout << std::scientific << std::setprecision(3) << ", relres " << record.relres;
	if (record.map_residual)
		std::cout << ", map residual " << *record.map_residual;
	std::cout << std::fixed << "\n";
	print_csv_row(settings, record, num_rows);
	std::cout << std::flush;
	all_records.push_back(record);
}

/// Solves A x = b with GMRES and preconditioner P, cfg.solve_reps times (at least once),
/// and stores the solve times, plus the iterations and relres of the last solve, in `record`.
void time_gmres_solve(const benchmark_settings& settings, step_record& record,
											const Matrix& A, const Precond& P, const Matrix* N,
											const std::vector<double>& b)
{
	record.precond_nnz = P.nnz;
	GMRES<double> solver(A.m_cols, settings.gmres_params);
	std::vector<double> times_ms;
	for (int rep = 0; rep < std::max(1, settings.cfg.solve_reps); ++rep) {
		std::vector<double> x(A.m_cols, 0.0);  // Every solve starts from x = 0.
		const auto solve_start = bench::clock_type::now();
		auto [iterations, relres] = !N ? solver.solve(A, P, b, x) : settings.side == mapSide::left
																															? solver.solve(A, P, *N, b, x)
		                                              			      : solver.solveRightMap(A, P, *N, b, x);
		times_ms.push_back(bench::ms_since(solve_start));
		record.iterations = iterations;
		record.relres = relres;
	}

	record.solve_time = bench::summarize(std::move(times_ms));
}

/// Builds the pattern and the map onto (A_ref, P_ref), then solves the source system with them.
template <typename PatternType>
void solve_system_with_sam(const benchmark_settings& settings, step_record& record,
													 const Matrix& A_ref, const Precond& P_ref,
													 const system_data& source, const PatternType& params)
{
	using Map = SparseApproximateMap<double, PatternType>;
	// S(A_0) and the stencils are used as given, never extended.
	const int level = pattern_is_extended_v<PatternType> ? settings.patterns.level : 1;

	Matrix map;
	record.map_time = bench::measure(settings.cfg.iters, [&] {
		SparsityPattern<double, PatternType> pattern(source.A, A_ref, params, level, settings.pm);
		pattern.computePattern();
		Matrix computed_map;
		sam_transpose_times transpose_times;
		Map::computeMapSided(settings.side, A_ref, source.A, *pattern.getPattern(), computed_map, &transpose_times);
		map = std::move(computed_map);
		record.transpose_ms = transpose_times.total_ms();
	}, kBudgetMs, kMinReps);
	record.map_nnz = map.m_nnz;
	record.map_residual = settings.side == mapSide::left ? sam_residual_exact(map, source.A, A_ref).relative()
	                                                     : sam_residual_exact_right(map, source.A, A_ref).relative();
	time_gmres_solve(settings, record, source.A, P_ref, &map, source.b);
}

/// Runs solve_system_with_sam for every selected pattern at one step, mapping onto (A_ref, P_ref),
/// and records each result under `mode`.
void record_sam_patterns(const benchmark_settings& settings, const char* mode, int step, int ref_idx,
                         const Matrix& A_ref, const Precond& P_ref, const system_data& source,
                         std::vector<step_record>& all_records)
{
	// S(A_ref) for the `target` family: the matrix being mapped onto, which under periodic
	// recomputation is not the original target.
	const csr::CSRMatrix<int> ref_structure = bench::structure_of(A_ref);
	bench::for_each_pattern(settings.patterns, &ref_structure, [&](const std::string& name, const auto& params) {
		step_record record;
		record.step = step;
		record.target_idx = ref_idx;
		record.mode = mode;
		record.pattern = name;
		solve_system_with_sam(settings, record, A_ref, P_ref, source, params);
		finalize_step(settings, record, all_records, A_ref.m_rows);
	});
}

/// Prints every record once more, as one table.
void print_summary(const benchmark_settings& settings, const std::vector<step_record>& all_records, size_t num_rows) {
	const bool right = settings.side == mapSide::right;
	std::cout << "\n\nBenchmark Summary   (map: min over repetitions; solve: min of "
						<< settings.cfg.solve_reps << "; precond: one build; ms)\n"
						<< "# n " << num_rows << ", threads " << settings.cfg.threads << ", variant " << to_string(settings.pm)
						<< ", map " << to_string(settings.side) << ", precond " << settings.precond_label << "\n"
						<< "# map residual is " << (right ? "||A_k N - A_0||_F" : "||N A_k - A_0||_F")
						<< " / ||A_0||_F, against the matrix in column 'tgt'\n"
						<< "# relres is the true ||b - A_k x|| / ||b||; '!' marks a run that did not converge\n\n"
						<< std::right << std::setw(5) << "step" << std::setw(5) << "tgt" << "  " << std::left
						<< std::setw(10) << "mode" << std::setw(24) << "pattern" << std::right
						<< std::setw(9) << "nnz/row" << std::setw(11) << "precond" << std::setw(10) << "map"
						<< std::setw(11) << "solve" << std::setw(11) << "total" << std::setw(7) << "iters"
						<< std::setw(12) << "relres" << std::setw(12) << "map res" << "\n";
	for (const step_record& record : all_records) {
		const std::string iterations_text = std::to_string(record.iterations) + (record.converged ? "" : "!");
		std::cout << std::right << std::setw(5) << record.step << std::setw(5) << record.target_idx << "  " << std::left
							<< std::setw(10) << record.mode << std::setw(24) << record.pattern.substr(0, 23) << std::right
							<< std::fixed << std::setprecision(2) << std::setw(9) << (double)record.map_nnz / num_rows
							<< std::setprecision(1) << std::setw(11) << record.precond_ms << std::setw(10) << record.map_time.min_ms
							<< std::setw(11) << record.solve_time.min_ms << std::setw(11) << record.total_ms() << std::setw(7) << iterations_text
							<< std::scientific << std::setprecision(3) << std::setw(12) << record.relres;
		if (record.map_residual)
			std::cout << std::setw(12) << *record.map_residual;
		else
			std::cout << std::setw(12) << "-";
		std::cout << std::fixed << "\n";
	}
}

/// Solves the target, then every source k in -b..-c with each selected mode.
void run(const benchmark_settings& settings) {
	const config_t& cfg = settings.cfg;
	const int target_idx = cfg.target_idx > 0 ? cfg.target_idx : kDefaultTarget;
	const int first_source_idx = cfg.source_idx > 0 ? cfg.source_idx : kDefaultSource;
	const int last_source_idx = cfg.last_idx > 0 ? cfg.last_idx : first_source_idx;
	if (last_source_idx < first_source_idx) {
		std::cerr << "error: last source " << last_source_idx << " is before the first " << first_source_idx << "\n";
		std::exit(1);
	}

	const bool do_sam = list_selects(cfg.modes, "sam");
	const bool do_reuse = list_selects(cfg.modes, "reuse");
	const bool do_recompute = list_selects(cfg.modes, "recompute");
	const bool do_periodic = list_selects(cfg.modes, "periodic");
	if (!do_sam && !do_reuse && !do_recompute && !do_periodic) {
		std::cerr << "error: -r '" << cfg.modes << "' selects no mode. Valid: sam, reuse, recompute, "
																							 "periodic, all\n";
		std::exit(1);
	}
	if (do_periodic && cfg.period <= 0) {
		std::cerr << "error: the periodic mode needs a recompute period, -R <steps> > 0\n";
		std::exit(1);
	}

	const system_data target = load_system(cfg, target_idx);
	const size_t num_rows = target.A.m_rows;
	std::cout << "target matrix_" << target_idx << ", sources matrix_" << first_source_idx << " .. matrix_"
						<< last_source_idx << ", n = " << num_rows << ", nnz " << target.A.m_nnz << "\n";

	std::cout << kCsvHeader;
	std::vector<step_record> all_records;

	// The target with its own preconditioner.
	auto [P_target, P_target_ms] = build_preconditioner(target.A, cfg);
	{
		std::cout << "\n=== target " << target_idx << " ===\n";
		step_record record;
		record.step = target_idx;
		record.target_idx = target_idx;
		record.mode = "target";
		record.precond_ms = P_target_ms;
		time_gmres_solve(settings, record, target.A, *P_target, nullptr, target.b);
		finalize_step(settings, record, all_records, num_rows);
	}

	// Periodic state: the system the map currently targets, and its preconditioner. A_ref
	// starts as a non-owning pointer to the target and later shares ownership of a source.
	int ref_idx = target_idx;
	std::shared_ptr<const Matrix> A_ref(&target.A, [](const Matrix*) {});
	std::shared_ptr<const Precond> P_ref = P_target;

	for (int step = first_source_idx; step <= last_source_idx; ++step) {
		std::cout << "\n=== step " << step << " ===\n";
		const auto source = std::make_shared<const system_data>(load_system(cfg, step));
		// The period counts system indices from the current reference.
		const bool periodic_recompute = do_periodic && step - ref_idx >= cfg.period;

		// One fresh preconditioner serves both recompute and a periodic recompute step, so a
		// step that needs both builds it only once.
		std::shared_ptr<const Precond> P_step;
		double P_step_ms = 0;
		std::optional<step_record> recompute_record;
		if (do_recompute || periodic_recompute) {
			step_record record;
			record.step = step;
			record.target_idx = step;
			record.mode = "recompute";
			try {
				std::tie(P_step, P_step_ms) = build_preconditioner(source->A, cfg);
				record.precond_ms = P_step_ms;
				time_gmres_solve(settings, record, source->A, *P_step, nullptr, source->b);
			} catch (const std::exception& error) {
				// A failed factorization (ParILUT can hit a zero pivot) is recorded as a run that did
				// not converge, so the rest of the sequence still runs. Periodic needs it, so it stops.
				if (periodic_recompute)
					throw;
				std::cout << "  preconditioner of matrix_" << step << " FAILED: " << error.what() << "\n";
				record.relres = std::numeric_limits<double>::infinity();
			}
			recompute_record = record;
			if (do_recompute)
				finalize_step(settings, record, all_records, num_rows);
		}

		if (do_reuse) {
			step_record record;
			record.step = step;
			record.target_idx = target_idx;
			record.mode = "reuse";
			// No map is N = I, so its "map residual" is the drift ||A_k - A_0||_F / ||A_0||_F.
			record.map_residual = sam_residual_exact(identity(source->A.m_rows), source->A, target.A).relative();
			time_gmres_solve(settings, record, source->A, *P_target, nullptr, source->b);
			finalize_step(settings, record, all_records, num_rows);
		}

		// Remember where this step's sam records are, so periodic can reuse them.
		const size_t sam_records_begin = all_records.size();
		if (do_sam)
			record_sam_patterns(settings, "sam", step, target_idx, target.A, *P_target, *source, all_records);
		const size_t sam_records_end = all_records.size();

		if (do_periodic) {
			if (periodic_recompute) {
				// This step is solved with its own preconditioner, which becomes the new reference.
				step_record record = *recompute_record;
				record.mode = "periodic";
				finalize_step(settings, record, all_records, num_rows);
				ref_idx = step;
				A_ref = std::shared_ptr<const Matrix>(source, &source->A);  // Keeps `source` alive.
				P_ref = P_step;
			} else if (ref_idx == target_idx && do_sam) {
				// Same map onto the same target as the sam records just measured: relabel copies of them.
				for (size_t record_idx = sam_records_begin; record_idx < sam_records_end; ++record_idx) {
					step_record record = all_records[record_idx];
					record.mode = "periodic";
					finalize_step(settings, record, all_records, num_rows);
				}
			} else {
				record_sam_patterns(settings, "periodic", step, ref_idx, *A_ref, *P_ref, *source, all_records);
			}
		}
	}

	print_summary(settings, all_records, num_rows);
}

} // namespace

/// Parses the options, fixes the thread count and runs the benchmark.
int main(int argc, char** argv) {
	config_t cfg;
	parseargs(argc, argv, cfg);
	cfg.print();

	// Before any parallel work, so every thread TBB ever brings in gets its own core.
	ThreadPinner pinner;

	num_threads = cfg.threads;
	// Without this TBB uses every core and -t has no effect.
	tbb::global_control thread_limit(tbb::global_control::max_allowed_parallelism, num_threads);
	bench::report_pinning(cfg.threads);
	pinner.report(cfg.threads);

	mapSide side = mapSide::left;
	if (cfg.map_side == "right") {
		side = mapSide::right;
	} else if (cfg.map_side != "left") {
		std::cerr << "error: unknown map side '" << cfg.map_side << "'. Valid: left | right\n";
		return 2;
	}

	// GMRES settings shared by every solve.
	GMRES<double>::params gmres_params;
	if (cfg.precond_side == "right") {
		gmres_params.pside = precondSide::right;
	} else if (cfg.precond_side == "left") {
		gmres_params.pside = precondSide::left;
	} else {
		std::cerr << "error: unknown --precond-side '" << cfg.precond_side << "'. Valid: left | right\n";
		return 2;
	}
	gmres_params.M = static_cast<unsigned>(cfg.gmres_restart);
	gmres_params.maxIter = static_cast<unsigned>(cfg.gmres_maxit);
	gmres_params.tol = cfg.gmres_tol;

	try {
		// precond_label() runs here, before any solve, so a bad --precond fails at once.
		benchmark_settings settings{cfg, bench::parse_pattern_matrix(cfg.variant), side, gmres_params,
		                            bench::pattern_set(cfg), precond_label(cfg)};
		run(settings);
	} catch (const std::exception& error) {
		std::cerr << "error: " << error.what() << "\n";
		return 1;
	}

	std::cout << "# threads pinned: " << pinner.pinned() << " of " << cfg.threads << "\n";
	return 0;
}