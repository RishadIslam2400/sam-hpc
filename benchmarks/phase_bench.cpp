// Time breakdown of the map pipeline.
//
// For each pattern and thread count this prints
//   - the time of each pattern phase (merge, filter, extend), the map, and the whole
//     pipeline measured end to end,
//   - where the map's thread time goes (symbolic, rhs, submatrix, solve), the sizes of the
//     local least-squares problems, and the achieved GFLOP/s,
//   - and the relative error of the map, computed exactly and from the QR residuals.

#include "sam_hpc/sam/sam.hpp"
#include "sam_hpc/util/config.hpp"
#include "sam_hpc/core/read_mat.hpp"
#include "sam_hpc/util/measure.hpp"
#include "bench_patterns.hpp"

#include <algorithm>
#include <chrono>
#include <functional>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>

namespace {

using bench::measure;
using bench::sample;

/// Prints one row of the phase table: min and median time, the min as a share of
/// `total_ms`, the repetition count, and the min-to-max spread.
void print_phase_row(const std::string& phase, const sample& timing, double total_ms) {
	std::cout << "  " << std::left << std::setw(18) << phase << std::right
						<< std::setw(11) << std::fixed << std::setprecision(2) << timing.min_ms << " ms"
						<< std::setw(11) << timing.median_ms << " ms"
						<< std::setw(9) << std::setprecision(1) << (total_ms > 0 ? 100.0 * timing.min_ms / total_ms : 0.0) << " %"
						<< std::setw(8) << timing.reps << " reps"
						<< std::setw(9) << std::setprecision(1) << timing.spread_pct() << " % spr"
						<< "\n";
}

/// Measures and prints the full breakdown for one pattern at one thread count.
template <typename PatternType>
void run_pattern(const std::string& label, const config_t& cfg, int threads,
                 const csr::CSRMatrix<double>& target, const csr::CSRMatrix<double>& source,
                 const PatternType& params)
{
	using Map = SparseApproximateMap<double, PatternType>;
	const patternMatrix pm = bench::parse_pattern_matrix(cfg.variant);
	const int level = pattern_is_extended_v<PatternType> ? cfg.level : 1;

	// Time the pattern construction.
	pattern_phase_times last_pattern_phases{};
	const sample pattern_time = measure(cfg.iters, [&] {
		SparsityPattern<double, PatternType> sparsity_pattern(source, target, params, level, pm);
		sparsity_pattern.computePattern();
		last_pattern_phases = sparsity_pattern.getPhaseTimes();
	});

	// Build the pattern once more, to keep for the map runs below.
	SparsityPattern<double, PatternType> sparsity_pattern(source, target, params, level, pm);
	sparsity_pattern.computePattern();
	const size_t pattern_nnz = sparsity_pattern.getNNZ();
	const csr::CSRMatrix<int>* final_pattern = sparsity_pattern.getPattern();

	// Time the map alone, keeping one result for the exact accuracy check.
	csr::CSRMatrix<double> map;
	Map::computeMap(target, source, *final_pattern, map);
	const sample map_time = measure(cfg.iters, [&] {
		csr::CSRMatrix<double> scratch_map;
		Map::computeMap(target, source, *final_pattern, scratch_map);
	});

	// Time the whole pipeline end to end, to check that the phase times add up.
	const sample total_time = measure(cfg.iters, [&] {
		SparsityPattern<double, PatternType> fresh_pattern(source, target, params, level, pm);
		fresh_pattern.computePattern();
		csr::CSRMatrix<double> scratch_map;
		Map::computeMap(target, source, *fresh_pattern.getPattern(), scratch_map);
	});

	// Accuracy, both from the per-row QR residuals and computed exactly from the finished map.
	sam_residual qr_residual;
	{
		csr::CSRMatrix<double> scratch_map;
		Map::computeMapResidual(target, source, *final_pattern, scratch_map, qr_residual);
	}
	const sam_accuracy exact_accuracy = sam_residual_exact(map, source, target);

	// Per-phase counters from one profiled map run.
	sam_phase_times map_profile;
	{
		csr::CSRMatrix<double> scratch_map;
		Map::computeMapProfiled(target, source, *final_pattern, scratch_map, map_profile);
	}

	// Split the fastest pattern time into phases, using the proportions of the last run.
	// The extend share is the remainder, so the three always add up to the pattern time.
	const double pattern_phases_ns = static_cast<double>(last_pattern_phases.total_ns());
	const auto scale_to_pattern_time = [&](uint64_t phase_ns) {
		return pattern_phases_ns > 0 ? pattern_time.min_ms * phase_ns / pattern_phases_ns : 0.0;
	};
	const double merge_ms = scale_to_pattern_time(last_pattern_phases.merge_ns);
	const double filter_ms = scale_to_pattern_time(last_pattern_phases.filter_ns);
	const double extend_ms = pattern_time.min_ms - merge_ms - filter_ms;

	const double total_ms = total_time.min_ms;
	std::cout << "\n[" << label << " | " << to_string(pm) << "]  threads " << threads
						<< "   pattern nnz " << pattern_nnz
						<< " (" << std::fixed << std::setprecision(1) << (double)pattern_nnz / target.m_rows << "/row)"
						<< "   final nnz " << final_pattern->m_nnz
						<< " (" << (double)final_pattern->m_nnz / target.m_rows << "/row)\n"
						<< "  " << std::left << std::setw(18) << "phase" << std::right
						<< std::setw(14) << "min" << std::setw(14) << "median" << std::setw(11) << "of total"
						<< std::setw(13) << "reps" << "\n";

	// The pattern phases have one estimated time each, so min, median and max are the same.
	print_phase_row("pattern merge", {merge_ms, merge_ms, merge_ms, pattern_time.reps}, total_ms);
	print_phase_row("pattern filter", {filter_ms, filter_ms, filter_ms, pattern_time.reps}, total_ms);
	print_phase_row("pattern extend", {extend_ms, extend_ms, extend_ms, pattern_time.reps}, total_ms);
	print_phase_row("map", map_time, total_ms);
	print_phase_row("TOTAL (measured)", total_time, total_ms);

	// The phases were timed separately, so their sum need not equal the end-to-end time.
	const double phase_sum_ms = merge_ms + filter_ms + extend_ms + map_time.min_ms;
	std::cout << "  " << std::left << std::setw(18) << "(sum of phases)" << std::right
						<< std::setw(11) << std::fixed << std::setprecision(2) << phase_sum_ms << " ms"
						<< "   delta vs measured total: " << std::setprecision(1)
						<< (total_ms > 0 ? 100.0 * (phase_sum_ms - total_ms) / total_ms : 0.0) << " %\n";

	const double map_thread_ns = static_cast<double>(map_profile.total_ns());
	if (map_thread_ns > 0) {
			// Flops come from the profiled run, time from the fastest unprofiled run.
			const double gflops = map_profile.lsq_flops / (map_time.min_ms * 1e-3) / 1e9;
			std::cout << "  map internals (share of map thread-time):"
								<< "  symbolic " << std::setprecision(1) << 100.0 * map_profile.symbolic_ns / map_thread_ns << "%"
								<< " | rhs " << 100.0 * map_profile.rhs_ns / map_thread_ns << "%"
								<< " | submatrix " << 100.0 * map_profile.submatrix_ns / map_thread_ns << "%"
								<< " | solve " << 100.0 * map_profile.solve_ns / map_thread_ns << "%\n"
								<< "  local problems: rows " << map_profile.rows
								<< ", mean |I| " << std::setprecision(1) << (double)map_profile.sum_I / map_profile.rows
								<< " (max " << map_profile.max_I << ")"
								<< ", mean |J| " << (double)map_profile.sum_J / map_profile.rows
								<< " (max " << map_profile.max_J << ")"
								<< ", re-solved with pivoting " << map_profile.pivoted_rows
								<< "\n  least squares work: " << std::setprecision(1) << map_profile.lsq_flops / 1e9
								<< " GFLOP over " << map_time.min_ms << " ms = "
								<< std::setprecision(2) << gflops << " GFLOP/s\n";
	}

	// In exact arithmetic the two errors agree; the difference shows rounding in the QR residuals.
	const double qr_relative_error = qr_residual.frobenius() / exact_accuracy.target_frobenius;
	std::cout << "  accuracy: ||N A_k - A_0||_F / ||A_0||_F  exact " << std::scientific << std::setprecision(4)
						<< exact_accuracy.relative() << "   from QR residual " << qr_relative_error;
	if (exact_accuracy.relative() > 0) {
		std::cout << "   (QR value understates by " << std::fixed << std::setprecision(1)
							<< 100.0 * (exact_accuracy.relative() - qr_relative_error) / exact_accuracy.relative() << "%)";
	}
	std::cout << std::fixed << "\n";

	const char* csv_phase_names[] = {"pattern_merge", "pattern_filter", "pattern_extend", "map", "total"};
	const double csv_phase_ms[] = {merge_ms, filter_ms, extend_ms, map_time.min_ms, total_ms};
	for (int phase = 0; phase < 5; ++phase) {
		std::cout << "CSV," << label << "," << to_string(pm) << "," << threads << "," << csv_phase_names[phase] << ","
							<< std::setprecision(4) << csv_phase_ms[phase] << "\n";
	}
	std::cout << "CSVACC," << label << "," << to_string(pm) << "," << threads << ","
						<< final_pattern->m_nnz << "," << std::scientific << std::setprecision(6)
						<< exact_accuracy.relative() << "," << qr_relative_error
						<< std::fixed << "\n";
}

/// Runs every selected pattern with TBB limited to `threads` threads.
void run_all(const config_t& cfg, const bench::pattern_set& patterns, int threads,
             const csr::CSRMatrix<double>& target, const csr::CSRMatrix<double>& source)
{
	tbb::global_control thread_limit(tbb::global_control::max_allowed_parallelism, threads);
	num_threads = threads;

	const csr::CSRMatrix<int> target_structure = bench::structure_of(target);
	bench::for_each_pattern(patterns, &target_structure, [&](const std::string& label, const auto& params) {
		run_pattern(label, cfg, threads, target, source, params);
	});
}

} // namespace

int main(int argc, char** argv) {
	config_t cfg;
	parseargs(argc, argv, cfg);
	cfg.print();

	// Created before any parallel work, so every thread TBB ever brings in gets its own core.
	ThreadPinner pinner;

	// config_t leaves the indices unset so each benchmark picks its own default:
	// matrix_1 as the target and matrix_6 as the source.
	const int target_idx = cfg.target_idx > 0 ? cfg.target_idx : 1;
	const int source_idx = cfg.source_idx > 0 ? cfg.source_idx : 6;
	const std::string target_path = cfg.matrix_dir + "matrix_" + std::to_string(target_idx) + ".txt";
	const std::string source_path = cfg.matrix_dir + "matrix_" + std::to_string(source_idx) + ".txt";
	csr::CSRMatrix<double> target = read_mat<double>(target_path.c_str());
	csr::CSRMatrix<double> source = read_mat<double>(source_path.c_str());
	std::cout << "target " << target_path << "  " << target.m_rows << " rows, " << target.m_nnz << " nnz\n"
						<< "source " << source_path << "  " << source.m_rows << " rows, " << source.m_nnz << " nnz\n";

	std::vector<int> sweep;
	if (cfg.threads > 0) {
		sweep.push_back(cfg.threads);
	} else {
		// -t 0 (or negative). The pinner finds no cores off Linux; fall back to logical CPUs.
		sweep = bench::thread_sweep(pinner.cores() > 0 ? pinner.cores()
																: static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));
	}

	const bench::pattern_set patterns(cfg);
	for (int threads : sweep) {
		std::cout << "\n================ threads: " << threads << " ================\n";
		bench::report_pinning(threads);
		pinner.report(threads);
		run_all(cfg, patterns, threads, target, source);
		// Cumulative: one pinner serves the whole sweep, and a thread keeps its first core.
		std::cout << "# threads pinned so far: " << pinner.pinned() << "\n";
	}
	return 0;
}