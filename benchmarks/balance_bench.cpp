// Load balance of the map computation.
//
// For each pattern this prints
//   - the spread of the per-row cost model 2|J_i||I_i|^2 - (2/3)|I_i|^3 (offline, no timing),
//   - the imbalance that a split into equal contiguous blocks would have under that model,
//     next to the best imbalance any schedule could reach,
//   - and, at each thread count, the measured map time and per-thread busy time under TBB's
//     default partitioner with work stealing, which the map uses.
//
// An imbalance is the busiest thread's work divided by the mean work per thread:
// 1 is perfect balance, 2 means the busiest thread does twice its fair share.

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

/// Estimated QR cost of each row's least-squares problem.
/// |J_i| is computed exactly as the map does: the union of the columns of the source rows
/// named by pattern row i and the columns of target row i.
std::vector<double> row_costs(const csr::CSRMatrix<int>& pattern,
															const csr::CSRMatrix<double>& source,
                              const csr::CSRMatrix<double>& target)
{
	const size_t num_rows = pattern.m_rows;
	std::vector<double> costs(num_rows);
	tbb::enumerable_thread_specific<std::vector<size_t>> thread_last_row_seen([&] {
		return std::vector<size_t>(std::max(source.m_cols, target.m_cols), SIZE_MAX);
	});

	tbb::parallel_for(tbb::blocked_range<size_t>(0, num_rows), [&](const tbb::blocked_range<size_t>& range) {
		auto& last_row_seen = thread_last_row_seen.local();
		for (size_t row = range.begin(); row < range.end(); ++row) {
			size_t num_active_columns = 0;  // |J_i|
			const auto add_column = [&](size_t col) {
				if (last_row_seen[col] != row) { 
					last_row_seen[col] = row; 
					++num_active_columns; 
				}
			};
			for (size_t pattern_entry = pattern.m_row_pointers[row]; pattern_entry < pattern.m_row_pointers[row + 1]; ++pattern_entry) {
				const size_t source_row = pattern.m_col_indices[pattern_entry];
				for (size_t entry = source.m_row_pointers[source_row]; entry < source.m_row_pointers[source_row + 1]; ++entry)
					add_column(source.m_col_indices[entry]);
			}
			for (size_t entry = target.m_row_pointers[row]; entry < target.m_row_pointers[row + 1]; ++entry)
				add_column(target.m_col_indices[entry]);

			const double m = static_cast<double>(num_active_columns);  // |J_i|
			const double n = static_cast<double>(pattern.m_row_pointers[row + 1] - pattern.m_row_pointers[row]);  // |I_i|
			costs[row] = std::max(1.0, 2.0 * m * n * n - (2.0 / 3.0) * n * n * n);
		}
	});
	return costs;
}

/// Imbalance when [0, n) is cut into `num_blocks` equal contiguous blocks of rows.
double static_model(const std::vector<double>& costs, int num_blocks) {
	const size_t num_rows = costs.size();
	const double total_cost = std::accumulate(costs.begin(), costs.end(), 0.0);
	double max_block_cost = 0;
	for (int block = 0; block < num_blocks; ++block) {
		const size_t block_begin = num_rows * block / num_blocks;
		const size_t block_end = num_rows * (block + 1) / num_blocks;
		max_block_cost = std::max(max_block_cost, std::accumulate(costs.begin() + block_begin, costs.begin() + block_end, 0.0));
	}
	return max_block_cost / (total_cost / num_blocks);
}

/// Lowest imbalance any schedule can reach with `num_workers` threads, since a row is never
/// split: the thread that runs the most expensive row does at least that much work.
double bound_model(const std::vector<double>& costs, int num_workers) {
	const double total_cost = std::accumulate(costs.begin(), costs.end(), 0.0);
	const double max_row_cost = *std::max_element(costs.begin(), costs.end());
	return std::max(1.0, max_row_cost / (total_cost / num_workers));
}

/// Builds one pattern, prints its cost statistics and model imbalances, and then, unless
/// cfg.iters is 0, measures the map time and busy-time imbalance at each thread count in `sweep`.
template <typename PatternType>
void run_pattern(const std::string& label, const config_t& cfg, const std::vector<int>& sweep,
                 const csr::CSRMatrix<double>& target, const csr::CSRMatrix<double>& source,
                 const PatternType& params)
{
	using Map = SparseApproximateMap<double, PatternType>;
	const patternMatrix pm = bench::parse_pattern_matrix(cfg.variant);
	const int level = pattern_is_extended_v<PatternType> ? cfg.level : 1;

	SparsityPattern<double, PatternType> sparsity_pattern(source, target, params, level, pm);
	sparsity_pattern.computePattern();
	const csr::CSRMatrix<int> pattern = *sparsity_pattern.getPattern();

	// Spread of the row costs.
	const std::vector<double> costs = row_costs(pattern, source, target);
	const double num_rows = static_cast<double>(costs.size());
	const double mean_cost = std::accumulate(costs.begin(), costs.end(), 0.0) / num_rows;
	double sum_sq_deviation = 0;
	for (double cost : costs)
		sum_sq_deviation += (cost - mean_cost) * (cost - mean_cost);
	const double cost_cv = std::sqrt(sum_sq_deviation / num_rows) / mean_cost;
	const double max_cost = *std::max_element(costs.begin(), costs.end());

	// Share of the total work held by the most expensive 1% of rows.
	std::vector<double> sorted_costs = costs;
	std::sort(sorted_costs.begin(), sorted_costs.end(), std::greater<>());
	const size_t num_top_rows = std::max<size_t>(1, sorted_costs.size() / 100);
	const double top_share = std::accumulate(sorted_costs.begin(), sorted_costs.begin() + num_top_rows, 0.0) / (mean_cost * num_rows);

	std::cout << "\n[" << label << " | " << to_string(pm) << "]  " << std::fixed << std::setprecision(2)
						<< (double)pattern.m_nnz / pattern.m_rows << " nnz/row   row cost: cv " << cost_cv
						<< ", max/mean " << std::setprecision(1) << max_cost / mean_cost
						<< ", top 1% of rows hold " << 100 * top_share << "% of the work\n";
	std::cout << "CSVCOST," << label << "," << to_string(pm) << "," << costs.size() << "," << std::setprecision(6)
						<< mean_cost << "," << cost_cv << "," << max_cost / mean_cost << "," << top_share << "\n";

	// The model needs no hardware, so it covers the full 1..96 sweep wherever it runs.
	for (int threads : {1, 12, 24, 48, 72, 96}) {
		const double equal_blocks_imbalance = static_model(costs, threads);
		const double best_imbalance = bound_model(costs, threads);
		std::cout << "  model at " << std::setw(3) << threads << " threads: equal blocks " << std::setprecision(3)
							<< equal_blocks_imbalance << ", best possible " << best_imbalance << "\n";
		std::cout << "CSVMODEL," << label << "," << to_string(pm) << "," << threads << ","
							<< equal_blocks_imbalance << "," << best_imbalance << "\n";
	}
	if (cfg.iters <= 0)
		return;  // -k 0: model only

	for (int threads : sweep) {
		tbb::global_control thread_limit(tbb::global_control::max_allowed_parallelism, threads);
		num_threads = threads;
		const sample map_time = measure(cfg.iters, [&] {
			csr::CSRMatrix<double> map;
			Map::computeMap(target, source, pattern, map);
		});

		// Busy times from the run whose busiest thread was fastest, so one slow run does not
		// set the imbalance.
		std::vector<double> best_busy_ms;
		double best_busy_max = INFINITY;
		for (int rep = 0; rep < 3; ++rep) {
			std::vector<double> busy_ms;
			csr::CSRMatrix<double> map;
			Map::computeMapBusy(target, source, pattern, map, busy_ms);
			const double busy_max = busy_ms.empty() ? 0 : *std::max_element(busy_ms.begin(), busy_ms.end());
			if (busy_max < best_busy_max) { best_busy_max = busy_max; best_busy_ms = busy_ms; }
		}
		// Divide by the thread count, not the number of entries: threads that did no work count as 0.
		const double busy_mean = best_busy_ms.empty() ? 0
			: std::accumulate(best_busy_ms.begin(), best_busy_ms.end(), 0.0) / threads;
		std::cout << "  threads " << std::setw(3) << threads << ": " << std::setprecision(2) << map_time.min_ms
							<< " ms (med " << map_time.median_ms << ")   busy max " << best_busy_max << " / mean " << busy_mean
							<< " ms = " << std::setprecision(3) << (busy_mean > 0 ? best_busy_max / busy_mean : 0.0)
							<< "   workers " << best_busy_ms.size() << "\n";
		std::cout << "CSVBAL," << label << "," << to_string(pm) << "," << threads << ","
							<< std::setprecision(4) << map_time.min_ms << "," << map_time.median_ms << "," << map_time.reps << ","
							<< best_busy_max << "," << busy_mean << "," << best_busy_ms.size() << "\n";
	}
}

} // namespace

int main(int argc, char** argv) {
	config_t cfg;
	parseargs(argc, argv, cfg);
	cfg.print();

	// Created before any parallel work, so every TBB thread is pinned when it first joins.
	ThreadPinner pinner;

	// Defaults: matrix_1 as the target and matrix_6 as the source.
	const int target_idx = cfg.target_idx > 0 ? cfg.target_idx : 1;
	const int source_idx = cfg.source_idx > 0 ? cfg.source_idx : 6;
	const std::string target_path = cfg.matrix_dir + "matrix_" + std::to_string(target_idx) + ".txt";
	const std::string source_path = cfg.matrix_dir + "matrix_" + std::to_string(source_idx) + ".txt";
	const csr::CSRMatrix<double> target = read_mat<double>(target_path.c_str());
	const csr::CSRMatrix<double> source = read_mat<double>(source_path.c_str());
	std::cout << "target " << target_path << "  " << target.m_rows << " rows\n"
						<< "source " << source_path << "  " << source.m_rows << " rows\n";

	// One fixed thread count if given, otherwise a sweep up to the number of physical cores.
	std::vector<int> sweep;
	if (cfg.threads > 0)
		sweep.push_back(cfg.threads);
	else
		sweep = bench::thread_sweep(pinner.cores() > 0 ? pinner.cores()
																: static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));
	bench::report_pinning(sweep.back());
	{
		// Start the worker threads once at the largest count, so that most are pinned before timing.
		tbb::global_control thread_limit(tbb::global_control::max_allowed_parallelism, sweep.back());
		tbb::parallel_for(0, 1000, [](int) {});
	}
	pinner.report(sweep.back());

	const bench::pattern_set patterns(cfg);
	const csr::CSRMatrix<int> target_structure = bench::structure_of(target);
	bench::for_each_pattern(patterns, &target_structure, [&](const std::string& label, const auto& params) {
		run_pattern(label, cfg, sweep, target, source, params);
	});
	std::cout << "# threads pinned: " << pinner.pinned() << "\n";
	return 0;
}