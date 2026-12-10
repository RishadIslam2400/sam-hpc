// Load balance of the map computation under different row schedules.
//
// For each pattern this prints
//   - the spread of the per-row cost model 2|J_i||I_i|^2 - (2/3)|I_i|^3 (offline, no timing),
//   - the imbalance a static split into equal contiguous blocks would have under that model,
//   - and, at each thread count, the measured map time and per-thread busy time with the
//     dynamic (TBB auto), static (equal contiguous blocks) and fine (one row per task)
//     schedules, all in one process so that the comparison is not across runs.
//
// CSV lines:
//   CSVCOST,label,variant,rows,mean_cost,cv,max_over_mean,top1pct_share
//   CSVMODEL,label,variant,threads,static_model,bound
//   CSVBAL,label,variant,threads,schedule,map_min_ms,map_med_ms,reps,busy_max_ms,busy_mean_ms,workers

#include "sam_hpc/sam/sam.hpp"
#include "sam_hpc/util/config.hpp"
#include "sam_hpc/core/read_mat.hpp"
#include "sam_hpc/util/measure.hpp"
#include "bench_patterns.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <thread>
#include <vector>

namespace {

using bench::measure;
using bench::sample;

/// Cost model of each row's least-squares problem, with |J_i| computed exactly as the map does:
/// the union of the source rows named by the pattern row and the target row's support.
std::vector<double> row_costs(const csr::CSRMatrix<int>& pattern, const csr::CSRMatrix<double>& source,
                              const csr::CSRMatrix<double>& target)
{
	const size_t n = pattern.m_rows;
	std::vector<double> cost(n);
	tbb::enumerable_thread_specific<std::vector<size_t>> markers([&] {
		return std::vector<size_t>(std::max(source.m_cols, target.m_cols), SIZE_MAX);
	});
	tbb::parallel_for(tbb::blocked_range<size_t>(0, n), [&](const tbb::blocked_range<size_t>& r) {
		auto& mark = markers.local();
		for (size_t i = r.begin(); i < r.end(); ++i) {
			size_t J = 0;
			const auto touch = [&](size_t c) { if (mark[c] != i) { mark[c] = i; ++J; } };
			for (size_t p = pattern.m_row_pointers[i]; p < pattern.m_row_pointers[i + 1]; ++p) {
				const size_t k = pattern.m_col_indices[p];
				for (size_t q = source.m_row_pointers[k]; q < source.m_row_pointers[k + 1]; ++q)
					touch(source.m_col_indices[q]);
			}
			for (size_t q = target.m_row_pointers[i]; q < target.m_row_pointers[i + 1]; ++q)
				touch(target.m_col_indices[q]);
			const double I = static_cast<double>(pattern.m_row_pointers[i + 1] - pattern.m_row_pointers[i]);
			cost[i] = std::max(1.0, 2.0 * J * I * I - (2.0 / 3.0) * I * I * I);
		}
	});
	return cost;
}

/// Largest block cost over the mean when [0, n) is cut into p equal contiguous blocks.
double static_model(const std::vector<double>& cost, int p) {
	const size_t n = cost.size();
	const double total = std::accumulate(cost.begin(), cost.end(), 0.0);
	double worst = 0;
	for (int b = 0; b < p; ++b) {
		const size_t lo = n * b / p, hi = n * (b + 1) / p;
		worst = std::max(worst, std::accumulate(cost.begin() + lo, cost.begin() + hi, 0.0));
	}
	return worst / (total / p);
}

/// Best any schedule can do: no thread finishes before the single most expensive row.
double bound_model(const std::vector<double>& cost, int p) {
	const double total = std::accumulate(cost.begin(), cost.end(), 0.0);
	const double mx = *std::max_element(cost.begin(), cost.end());
	return std::max(1.0, mx / (total / p));
}

template <typename PatternType>
void run_pattern(const std::string& label, const config_t& cfg, const std::vector<int>& sweep,
                 const csr::CSRMatrix<double>& target, const csr::CSRMatrix<double>& source,
                 const PatternType& params)
{
	using Map = SparseApproximateMap<double, PatternType>;
	const pattern_variant pv = parse_pattern_variant(cfg.variant);
	const patternMatrix pm = pv.union_candidate ? patternMatrix::union_max : patternMatrix::source;
	const int level = pattern_is_extended_v<PatternType> ? cfg.level : 1;

	SparsityPattern<double, PatternType> sp(source, target, params, level, pm);
	sp.computePattern();
	const csr::CSRMatrix<int> pattern = *sp.getPattern();

	const std::vector<double> cost = row_costs(pattern, source, target);
	const double n = static_cast<double>(cost.size());
	const double mean = std::accumulate(cost.begin(), cost.end(), 0.0) / n;
	double var = 0;
	for (double c : cost) var += (c - mean) * (c - mean);
	const double cv = std::sqrt(var / n) / mean;
	const double mx = *std::max_element(cost.begin(), cost.end());
	std::vector<double> sorted = cost;
	std::sort(sorted.begin(), sorted.end(), std::greater<>());
	const size_t top = std::max<size_t>(1, sorted.size() / 100);
	const double top_share = std::accumulate(sorted.begin(), sorted.begin() + top, 0.0) / (mean * n);

	std::cout << "\n[" << label << " | " << pv.name << "]  " << std::fixed << std::setprecision(2)
						<< (double)pattern.m_nnz / pattern.m_rows << " nnz/row   row cost: cv " << cv
						<< ", max/mean " << std::setprecision(1) << mx / mean
						<< ", top 1% of rows hold " << 100 * top_share << "% of the work\n";
	std::cout << "CSVCOST," << label << "," << pv.name << "," << cost.size() << "," << std::setprecision(6)
						<< mean << "," << cv << "," << mx / mean << "," << top_share << "\n";

	// The model needs no hardware, so it covers the full 1..96 sweep wherever it runs.
	for (int t : {1, 12, 24, 48, 72, 96}) {
		const double sm = static_model(cost, t), bd = bound_model(cost, t);
		std::cout << "  model at " << std::setw(3) << t << " threads: static " << std::setprecision(3) << sm
							<< ", best possible " << bd << "\n";
		std::cout << "CSVMODEL," << label << "," << pv.name << "," << t << "," << sm << "," << bd << "\n";
	}
	if (cfg.iters <= 0)
		return;  // -k 0: model only

	for (int t : sweep) {
		tbb::global_control gc(tbb::global_control::max_allowed_parallelism, t);
		num_threads = t;
		std::cout << "  threads " << t << "\n";

		for (row_schedule s : {row_schedule::dynamic, row_schedule::static_blocks, row_schedule::fine}) {
			map_schedule = s;
			const sample ms = measure(cfg.iters, [&] {
				csr::CSRMatrix<double> m;
				Map::computeMap(target, source, pattern, m);
			});
			// Busy times from the fastest of a few runs, so a stray slow run does not set the imbalance.
			std::vector<double> best_busy;
			double best_max = INFINITY;
			for (int rep = 0; rep < 3; ++rep) {
				std::vector<double> busy;
				csr::CSRMatrix<double> m;
				Map::computeMapBusy(target, source, pattern, m, busy);
				const double bmax = busy.empty() ? 0 : *std::max_element(busy.begin(), busy.end());
				if (bmax < best_max) { best_max = bmax; best_busy = busy; }
			}
			const double bmean = best_busy.empty() ? 0
				: std::accumulate(best_busy.begin(), best_busy.end(), 0.0) / t;  // idle workers count as 0
			std::cout << "    " << std::left << std::setw(8) << to_string(s) << std::right
								<< std::setprecision(2) << std::setw(10) << ms.min_ms << " ms (med " << ms.median_ms
								<< ")   busy max " << best_max << " / mean " << bmean << " ms = "
								<< std::setprecision(3) << (bmean > 0 ? best_max / bmean : 0.0)
								<< "   workers " << best_busy.size() << "\n";
			std::cout << "CSVBAL," << label << "," << pv.name << "," << t << "," << to_string(s) << ","
								<< std::setprecision(4) << ms.min_ms << "," << ms.median_ms << "," << ms.reps << ","
								<< best_max << "," << bmean << "," << best_busy.size() << "\n";
		}
	}
	map_schedule = row_schedule::dynamic;
}

} // namespace

int main(int argc, char** argv) {
	config_t cfg;
	parseargs(argc, argv, cfg);
	cfg.print();

	ThreadPinner pinner;
	spgemm_acc = parse_accumulator(cfg.accumulator);

	const int target_idx = cfg.target_idx > 0 ? cfg.target_idx : 1;
	const int source_idx = cfg.source_idx > 0 ? cfg.source_idx : 6;
	const std::string target_path = cfg.matrix_dir + "matrix_" + std::to_string(target_idx) + ".txt";
	const std::string source_path = cfg.matrix_dir + "matrix_" + std::to_string(source_idx) + ".txt";
	const csr::CSRMatrix<double> target = read_mat<double>(target_path.c_str());
	const csr::CSRMatrix<double> source = read_mat<double>(source_path.c_str());
	std::cout << "target " << target_path << "  " << target.m_rows << " rows\n"
						<< "source " << source_path << "  " << source.m_rows << " rows\n";

	std::vector<int> sweep;
	if (cfg.threads > 0)
		sweep.push_back(cfg.threads);
	else
		sweep = bench::thread_sweep(pinner.cores() > 0 ? pinner.cores()
																: static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));
	bench::report_pinning(sweep.back());
	{
		// Bring the whole pool up once so every worker is pinned before timing.
		tbb::global_control gc(tbb::global_control::max_allowed_parallelism, sweep.back());
		tbb::parallel_for(0, 1000, [](int) {});
	}
	pinner.report(sweep.back());

	const bench::pattern_set ps(cfg);
	const csr::CSRMatrix<int> target_structure = bench::structure_of(target);
	bench::for_each_pattern(ps, &target_structure, [&](const std::string& label, const auto& params) {
		run_pattern(label, cfg, sweep, target, source, params);
	});
	std::cout << "# threads pinned: " << pinner.pinned() << "\n";
	return 0;
}
