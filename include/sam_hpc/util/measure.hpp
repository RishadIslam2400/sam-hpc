#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace bench {

/// Monotonic clock used for benchmark samples.
using clock_type = std::chrono::steady_clock;

/// Milliseconds, with a fractional part, from `start` to now.
inline double ms_since(clock_type::time_point start) {
  return std::chrono::duration<double, std::milli>(clock_type::now() - start).count();
}

/// Summary of the timed repetitions of one measurement.
struct sample {
  double min_ms = 0;
  double median_ms = 0;
  double max_ms = 0;
  int reps = 0;          // Number of timed repetitions, excluding the warm-up.

  /// (max - min) / min, in percent.
  double spread_pct() const { return min_ms > 0 ? 100.0 * (max_ms - min_ms) / min_ms : 0.0; }
};

/// Summarizes a list of times in milliseconds.
inline sample summarize(std::vector<double> times_ms) {
  if (times_ms.empty())
    return {};
  std::sort(times_ms.begin(), times_ms.end());
  return {times_ms.front(), times_ms[times_ms.size() / 2], times_ms.back(), static_cast<int>(times_ms.size())};
}

/// Times `run` after one untimed warm-up call. The number of timed repetitions is chosen
/// from the warm-up time so that they take about `budget_ms` in total, limited to
/// `max_reps`. If the warm-up time measures as 0, `max_reps` repetitions are run.
///
/// @param max_reps   Most timed repetitions.
/// @param run        The code to time. Called reps + 1 times.
/// @param budget_ms  Target total time of the timed repetitions.
/// @param min_reps   Fewest timed repetitions, even if they exceed the budget.
inline sample measure(int max_reps, const std::function<void()>& run,
                      double budget_ms = 5000.0, int min_reps = 1)
{
  // The warm-up fills caches and triggers lazy initialization, and estimates the cost of one call.
  const auto warmup_start = clock_type::now();
  run();
  const double warmup_ms = ms_since(warmup_start);

  int reps = max_reps;
  if (warmup_ms > 0) {
    // As many repetitions as fit in the budget, within the limits.
    reps = std::clamp(static_cast<int>(budget_ms / warmup_ms), min_reps, std::max(min_reps, max_reps));
  }

  std::vector<double> times_ms;
  times_ms.reserve(reps);
  for (int rep = 0; rep < reps; ++rep) {
    const auto rep_start = clock_type::now();
    run();
    times_ms.push_back(ms_since(rep_start));
  }
  return summarize(std::move(times_ms));
}

/// Thread counts to benchmark: 1, each fixed step of 12, 24, 48, 72 and 96 that is below
/// `cores`, and `cores` itself. `cores` is meant to be the number of physical cores.
inline std::vector<int> thread_sweep(int cores) {
  std::vector<int> thread_counts{1};
  for (int count : {12, 24, 48, 72, 96}) {
    if (count < cores)
      thread_counts.push_back(count);
  }
  if (cores > 1)
    thread_counts.push_back(cores);
  return thread_counts;
}

/// Prints the thread count and, on Linux, the NUMA memory policy.
///
/// The policy is read from `SAM_PINNED`, which the benchmark script sets when it runs the
/// program with memory interleaving. If it is unset or empty, a warning is printed instead.
inline void report_pinning(int threads) {
  std::printf("# threads %d", threads);
#ifdef __linux__
  if (const char* memory_policy = std::getenv("SAM_PINNED"); memory_policy && *memory_policy) {
    std::printf(", memory policy: %s", memory_policy);
  } else {
    std::printf(", NO memory policy - run under `numactl --interleave=all` "
                "(scripts/run_experiments.sh) for a scaling curve that means anything");
  }
#endif
  std::printf("\n");
}

} // namespace bench
