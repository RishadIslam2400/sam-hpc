#pragma once

#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>
#include <tbb/blocked_range.h>
#include <tbb/task_arena.h>
#include <tbb/task_scheduler_observer.h>
#include <tbb/enumerable_thread_specific.h>
#include <tbb/global_control.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

/// Thread count used by algorithm-specific scheduling (default 16).
inline int num_threads = 16;

/// Minimum TBB chunk sizes for vector loops, row-wise matrix loops, and reductions.
inline size_t vector_grain = 4096;
inline size_t row_grain = 256;
inline size_t reduce_grain = 1024;

/// Returns one logical CPU per physical core in the calling thread's affinity mask,
/// ordered by socket and then by core.
inline std::vector<int> physical_cores() {
  std::vector<int> cores;
#ifdef __linux__
  cpu_set_t affinity_mask;
  CPU_ZERO(&affinity_mask);
  if (sched_getaffinity(0, sizeof(affinity_mask), &affinity_mask) != 0)
    return cores;

  struct logical_cpu { int package, core, id; };
  std::vector<logical_cpu> allowed_cpus;
  for (int cpu_id = 0; cpu_id < CPU_SETSIZE; ++cpu_id) {
    if (!CPU_ISSET(cpu_id, &affinity_mask))
      continue;
    const std::string topology_dir = "/sys/devices/system/cpu/cpu" + std::to_string(cpu_id) + "/topology/";
    int package = -1, core = -1;
    std::ifstream(topology_dir + "physical_package_id") >> package;
    std::ifstream(topology_dir + "core_id") >> core;
    if (package < 0 || core < 0) {
      // Topology unknown: give the CPU a core of its own.
      package = 0; core = cpu_id;
    }
    allowed_cpus.push_back({package, core, cpu_id});
  }

  // Sort so that CPUs of the same core are adjacent, lowest id first.
  std::sort(allowed_cpus.begin(), allowed_cpus.end(), [](const logical_cpu& lhs, const logical_cpu& rhs) {
    if (lhs.package != rhs.package)
      return lhs.package < rhs.package;
    if (lhs.core != rhs.core)
      return lhs.core < rhs.core;
    return lhs.id < rhs.id;
  });

  // Keep the first CPU of each (package, core) pair.
  for (size_t index = 0; index < allowed_cpus.size(); ++index) {
    if (index == 0 || allowed_cpus[index].package != allowed_cpus[index - 1].package ||
        allowed_cpus[index].core != allowed_cpus[index - 1].core) {
      cores.push_back(allowed_cpus[index].id);
    }
  }
#endif
  return cores;
}

/// Binds each thread of the current TBB arena to its own physical core.
///
/// Construct one before parallel work and keep it alive for the whole run. Cores are
/// handed out in the order returned by physical_cores(), so socket 0 fills first. The
/// constructing thread takes the first core; each worker takes the next free core the
/// first time it joins the arena. Threads beyond the number of cores are not bound.
///
/// Only one pinner should be alive at a time, because active_cores() is shared.
/// Destroying the pinner does not unbind threads that were already bound.
class ThreadPinner : public tbb::task_scheduler_observer {
public:
  ThreadPinner() : m_cores(physical_cores()), m_pinner_id(++s_num_pinners_created) {
    // Make sure the calling thread's arena exists, so the observer attaches to it.
    (void)tbb::this_task_arena::max_concurrency();
    s_active_cores = m_cores;
    observe(true);
    claim_core(); // The constructing thread takes the first core.
  }
  ~ThreadPinner() override {
    observe(false);
    s_active_cores.clear();
  }

  ThreadPinner(const ThreadPinner&) = delete;
  ThreadPinner& operator=(const ThreadPinner&) = delete;

  /// Called by TBB each time a thread joins the arena.
  void on_scheduler_entry(bool /*is_worker*/) override { claim_core(); }

  /// Number of physical cores available for binding.
  int cores() const { return static_cast<int>(m_cores.size()); }

  /// Number of threads bound to a core so far.
  int pinned() const { return std::min(m_next_slot.load(), cores()); }

  /// Cores of the live pinner, or empty if there is none.
  static const std::vector<int>& active_cores() { return s_active_cores; }

  /// Binds the calling thread to one logical CPU.
  static void bind(int cpu) {
#ifdef __linux__
    cpu_set_t cpu_set;
    CPU_ZERO(&cpu_set);
    CPU_SET(cpu, &cpu_set);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set), &cpu_set);
#else
    (void)cpu;
#endif
  }

  /// Prints the pinning setup.
  void report(int threads) const {
    std::printf("# thread pinning: one thread per physical core, %d cores available", cores());
    if (threads > cores()) {
      std::printf(" - WARNING: %d threads requested, %d will share cores or float",
                  threads, threads - cores());
    }
    std::printf("\n");
  }

private:
  /// Gives the calling thread the next free core, once per pinner.
  void claim_core() {
    // A thread re-enters the arena many times, but takes a core only the first time.
    if (claimed_by() == m_pinner_id)
      return;

    claimed_by() = m_pinner_id;
    const int slot = m_next_slot.fetch_add(1);

    // Threads beyond the number of cores keep their current affinity.
    if (slot < cores())
      bind(m_cores[slot]);
  }

  /// Id of the pinner that has given the calling thread a core, or 0 if none has.
  /// A new pinner has a new id, so every thread claims again under it.
  static unsigned& claimed_by() {
    thread_local unsigned pinner_id = 0;
    return pinner_id;
  }

  static inline std::atomic<unsigned> s_num_pinners_created{0};
  static inline std::vector<int> s_active_cores;

  std::vector<int> m_cores;           // Cores to hand out, in order.
  std::atomic<int> m_next_slot{0};    // Index in m_cores of the next core to hand out.
  unsigned m_pinner_id;               // Unique id of this pinner.
};