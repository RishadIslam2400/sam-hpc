#include "sam_hpc/sam/sam.hpp"
#include "testlib.hpp"

namespace {

// The map must not depend on how rows are distributed over threads, and the busy-time
// variant must compute the same map and report one non-negative time per worker.
template <typename PatternType>
void check_schedules(const std::string& label, const csr::CSRMatrix<double>& target,
                     const csr::CSRMatrix<double>& source, const PatternType& params)
{
	std::cout << label << "..." << std::flush;
	using Map = SparseApproximateMap<double, PatternType>;
	SparsityPattern<double, PatternType> sp(source, target, params, 2, patternMatrix::union_max);
	sp.computePattern();
	const csr::CSRMatrix<int> pattern = *sp.getPattern();

	const row_schedule saved = map_schedule;
	map_schedule = row_schedule::dynamic;
	csr::CSRMatrix<double> reference;
	{
		tbb::global_control gc(tbb::global_control::max_allowed_parallelism, 1);
		Map::computeMap(target, source, pattern, reference);
	}
	for (row_schedule s : {row_schedule::dynamic, row_schedule::static_blocks, row_schedule::fine}) {
		for (int threads : {1, 8}) {
			tbb::global_control gc(tbb::global_control::max_allowed_parallelism, threads);
			map_schedule = s;
			csr::CSRMatrix<double> m;
			Map::computeMap(target, source, pattern, m);
			assertTrueMsg(m == reference, label + ": map differs under " + to_string(s) + " schedule, " +
										std::to_string(threads) + " threads");
			std::vector<double> busy;
			csr::CSRMatrix<double> mb;
			Map::computeMapBusy(target, source, pattern, mb, busy);
			assertTrueMsg(mb == reference, label + ": busy-time map differs under " + to_string(s));
			assertTrueMsg(!busy.empty() && busy.size() <= static_cast<size_t>(threads),
										label + ": expected 1.." + std::to_string(threads) + " busy times, got " +
										std::to_string(busy.size()));
			for (double b : busy)
				assertTrueMsg(b >= 0.0, label + ": negative busy time");
		}
	}
	map_schedule = saved;
	std::cout << "OK" << std::endl;
}

}

void testMapScheduleCD2D() {
	check_schedules("schedules, cd2d, column 0.9", read_fixture("cd2d/target.txt"), read_fixture("cd2d/source.txt"),
									ColumnThresholdPattern{0.9});
	check_schedules("schedules, cd2d, fixed nnz 3", read_fixture("cd2d/target.txt"), read_fixture("cd2d/source.txt"),
									FixedNNZPattern{3});
}
