#include "sam_hpc/sam/sam.hpp"
#include "testlib.hpp"

namespace {

// The map must not depend on the thread count, and the busy-time variant must compute the
// same map and report one non-negative time per worker.
template <typename PatternType>
void check_busy(const std::string& label, const csr::CSRMatrix<double>& target,
                const csr::CSRMatrix<double>& source, const PatternType& params)
{
	std::cout << label << "..." << std::flush;
	using Map = SparseApproximateMap<double, PatternType>;
	SparsityPattern<double, PatternType> sp(source, target, params, 2, patternMatrix::union_max);
	sp.computePattern();
	const csr::CSRMatrix<int> pattern = *sp.getPattern();

	csr::CSRMatrix<double> reference;
	{
		tbb::global_control gc(tbb::global_control::max_allowed_parallelism, 1);
		Map::computeMap(target, source, pattern, reference);
	}
	for (int threads : {1, 8}) {
		tbb::global_control gc(tbb::global_control::max_allowed_parallelism, threads);
		csr::CSRMatrix<double> m;
		Map::computeMap(target, source, pattern, m);
		assertTrueMsg(m == reference, label + ": map differs at " + std::to_string(threads) + " threads");
		std::vector<double> busy;
		csr::CSRMatrix<double> mb;
		Map::computeMapBusy(target, source, pattern, mb, busy);
		assertTrueMsg(mb == reference, label + ": busy-time map differs at " + std::to_string(threads) + " threads");
		assertTrueMsg(!busy.empty() && busy.size() <= static_cast<size_t>(threads),
									label + ": expected 1.." + std::to_string(threads) + " busy times, got " +
									std::to_string(busy.size()));
		for (double b : busy)
			assertTrueMsg(b >= 0.0, label + ": negative busy time");
	}
	std::cout << "OK" << std::endl;
}

}

void testMapBusyCD2D() {
	check_busy("busy-time map, cd2d, column 0.9", read_fixture("cd2d/target.txt"), read_fixture("cd2d/source.txt"),
						 ColumnThresholdPattern{0.9});
	check_busy("busy-time map, cd2d, fixed nnz 3", read_fixture("cd2d/target.txt"), read_fixture("cd2d/source.txt"),
						 FixedNNZPattern{3});
}
