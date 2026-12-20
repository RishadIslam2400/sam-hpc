#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>
#include <vector>

#include "sam_hpc/core/CSRMatrix.hpp"
#include "sam_hpc/util/parallel.hpp"
#include "sam_hpc/dense/qr.hpp"
#include "sam_hpc/sam/sparsityPattern.hpp"

/// Per-phase counters collected by computeMapProfiled().
struct sam_phase_times {
  uint64_t symbolic_ns = 0;   // Building J and the global-to-local column mapping.
  uint64_t rhs_ns = 0;        // Gathering the right-hand sides.
  uint64_t submatrix_ns = 0;  // Assembling the dense submatrices.
  uint64_t solve_ns = 0;      // QR solves.

  size_t rows = 0;                // Rows with a nonempty pattern.
  size_t sum_I = 0, max_I = 0;    // Total and largest |I|.
  size_t sum_J = 0, max_J = 0;    // Total and largest |J|.
  double lsq_flops = 0;           // Estimated Householder QR flops.
  size_t pivoted_rows = 0;        // Rows that needed the pivoted QR.

  uint64_t total_ns() const {
    return symbolic_ns + rhs_ns + submatrix_ns + solve_ns;
  }

  /// Merges another worker's counters into this one.
  void merge(const sam_phase_times& other) {
    symbolic_ns += other.symbolic_ns;
    rhs_ns += other.rhs_ns;
    submatrix_ns += other.submatrix_ns;
    solve_ns += other.solve_ns;
    rows += other.rows;
    sum_I += other.sum_I;
    sum_J += other.sum_J;
    max_I = std::max(max_I, other.max_I);
    max_J = std::max(max_J, other.max_J);
    lsq_flops += other.lsq_flops;
    pivoted_rows += other.pivoted_rows;
  }
};

/// Squared Frobenius residual accumulated during map computation, as the sum of the
/// squared least-squares residuals of the individual rows.
struct sam_residual {
  double sum_sq = 0.0;

  /// Absolute error ||N A_k - A_0||_F.
  double frobenius() const { return std::sqrt(sum_sq); }
};

/// Frobenius norms used to report map accuracy.
struct sam_accuracy {
  double residual_frobenius = 0.0;  // ||N A_k - A_0||_F, or ||A_k N - A_0||_F for the right map.
  double target_frobenius = 0.0;    // ||A_0||_F

  double relative() const {
    return target_frobenius > 0.0 ? residual_frobenius / target_frobenius : 0.0;
  }
};

/// Computes ||N A_k - A_0||_F and ||A_0||_F from the finished map, independently of the
/// residuals reported by the QR solves.
template <typename T>
inline sam_accuracy sam_residual_exact(const csr::CSRMatrix<T>& map,
                                       const csr::CSRMatrix<T>& sourceMatrix,
                                       const csr::CSRMatrix<T>& targetMatrix)
{
  /// Dense accumulator for one row, reused across the rows of a thread.
  struct row_accumulator {
    std::vector<double> values;           // value of each column
    std::vector<char> marked;             // whether the current row has touched each column
    std::vector<size_t> touched_columns;  // columns touched by the current row
    row_accumulator(size_t num_cols) : values(num_cols, 0.0), marked(num_cols, 0) {}
  };
  tbb::enumerable_thread_specific<row_accumulator> thread_accumulators(sourceMatrix.m_cols);

  // Each pair holds {squared residual norm, squared target norm}.
  auto squared_norms = tbb::parallel_reduce(tbb::blocked_range<size_t>(0, targetMatrix.m_rows),
    std::pair<double, double>(0.0, 0.0),
    [&](const tbb::blocked_range<size_t>& range, std::pair<double, double> partial_sums) {
      row_accumulator& accumulator = thread_accumulators.local();
      for (size_t row = range.begin(); row < range.end(); ++row) {
        accumulator.touched_columns.clear();

        // Accumulate this row of N A_k.
        for (size_t map_entry = map.m_row_pointers[row]; map_entry < map.m_row_pointers[row + 1]; ++map_entry) {
          const size_t source_row = map.m_col_indices[map_entry];
          const double coeff = map.m_vals[map_entry];
          for (size_t entry = sourceMatrix.m_row_pointers[source_row]; entry < sourceMatrix.m_row_pointers[source_row + 1]; ++entry) {
            const size_t col = sourceMatrix.m_col_indices[entry];
            if (!accumulator.marked[col]) {
              accumulator.marked[col] = 1;
              accumulator.values[col] = 0.0;
              accumulator.touched_columns.push_back(col);
            }
            accumulator.values[col] += coeff * sourceMatrix.m_vals[entry];
          }
        }

        // Subtract this row of A_0.
        for (size_t entry = targetMatrix.m_row_pointers[row]; entry < targetMatrix.m_row_pointers[row + 1]; ++entry) {
          const size_t col = targetMatrix.m_col_indices[entry];
          const double target_value = targetMatrix.m_vals[entry];
          if (!accumulator.marked[col]) {
            accumulator.marked[col] = 1;
            accumulator.values[col] = 0.0;
            accumulator.touched_columns.push_back(col);
          }
          accumulator.values[col] -= target_value;
          partial_sums.second += target_value * target_value;
        }

        // Add up the squared residual and unmark only the columns this row touched.
        for (const size_t col : accumulator.touched_columns) {
          partial_sums.first += accumulator.values[col] * accumulator.values[col];
          accumulator.marked[col] = 0;
        }
      }
      return partial_sums;
    },
    [](std::pair<double, double> left, std::pair<double, double> right) {
      return std::pair<double, double>(left.first + right.first, left.second + right.second);
    }
  );

  return {std::sqrt(squared_norms.first), std::sqrt(squared_norms.second)};
}

/// Per-thread local storage reused across map rows.
template <typename T>
struct sam_internal_storage {
  // The set J of the current row.
  csr::vec<csr::index_t> active_columns;
  std::vector<T> rhs;        // Right-hand side b, one entry per active column.
  std::vector<T> submatrix;  // Dense matrix M, column-major.
  // Maps a global column to its local index in `active_columns`.
  std::vector<int> global_to_local;
  QR<T> qr;

  sam_internal_storage(const size_t num_global_columns) : global_to_local(num_global_columns, -1) {}
};

/// Selects the left or right SAM formulation.
///
/// left:  minimizes ||N A_k - A_0||_F row by row, directly on the CSR rows.
/// right: minimizes ||A_k N - A_0||_F column by column.
enum class mapSide {
  left,
  right,
};

inline const char* to_string(mapSide side) {
  return side == mapSide::left ? "left" : "right";
}

/// Time spent transposing inputs and output for the right map.
struct sam_transpose_times {
  uint64_t source_ns = 0;
  uint64_t target_ns = 0;
  uint64_t pattern_ns = 0;
  uint64_t result_ns = 0;
  uint64_t total_ns() const { return source_ns + target_ns + pattern_ns + result_ns; }
  double total_ms() const { return total_ns() / 1e6; }
  void merge(const sam_transpose_times& other) {
    source_ns += other.source_ns; target_ns += other.target_ns;
    pattern_ns += other.pattern_ns; result_ns += other.result_ns;
  }
};

/// Computes ||A_k N - A_0||_F and ||A_0||_F for a right map.
///
/// Transposing does not change the Frobenius norm, so this evaluates
/// ||N^T A_k^T - A_0^T||_F. It transposes all three inputs but never stores A_k N.
template <typename T>
inline sam_accuracy sam_residual_exact_right(const csr::CSRMatrix<T>& map,
                                             const csr::CSRMatrix<T>& sourceMatrix,
                                             const csr::CSRMatrix<T>& targetMatrix)
{
  return sam_residual_exact(transpose(map), transpose(sourceMatrix), transpose(targetMatrix));
}

/// Computes sparse approximate maps using independent row-wise least-squares problems.
///
/// In every function, `mappingMatrix` is overwritten and must not alias an input.
template <typename T, typename SparsityPatternType>
class SparseApproximateMap {
 public:
  /// Computes the left map N = argmin_{N in S} ||N A_k - A_0||_F for a given pattern S.
  static void computeMap(const csr::CSRMatrix<T>& targetMatrix, const csr::CSRMatrix<T>& sourceMatrix,
                         const csr::CSRMatrix<int>& pattern, csr::CSRMatrix<T>& mappingMatrix)
  {
    computeMapImpl<false, false>(targetMatrix, sourceMatrix, pattern, mappingMatrix, nullptr, nullptr);
  }

  /// Computes the left map from a previously computed SparsityPattern.
  static void computeMap(const csr::CSRMatrix<T>& targetMatrix, const csr::CSRMatrix<T>& sourceMatrix,
                         const SparsityPattern<T, SparsityPatternType>& sparsityPattern,
                         csr::CSRMatrix<T>& mappingMatrix)
  {
    computeMap(targetMatrix, sourceMatrix, *sparsityPattern.getPattern(), mappingMatrix);
  }

  /// Computes the right map N = argmin_{N in S} ||A_k N - A_0||_F by transposing the
  /// inputs, running the row-wise kernel, and transposing the result back.
  ///
  /// @param pattern          Pattern of N itself, not of its transpose.
  /// @param transpose_times  If not null, the transpose times are added to it.
  static void computeMapRight(const csr::CSRMatrix<T>& targetMatrix, const csr::CSRMatrix<T>& sourceMatrix,
                              const csr::CSRMatrix<int>& pattern, csr::CSRMatrix<T>& mappingMatrix,
                              sam_transpose_times* transpose_times = nullptr)
  {
    using clock = std::chrono::steady_clock;
    const auto elapsed_ns = [](clock::time_point start, clock::time_point end) {
      return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
    };

    const auto inputs_start = clock::now();
    auto source_transposed = transpose(sourceMatrix);
    const auto source_done = clock::now();
    auto target_transposed = transpose(targetMatrix);
    const auto target_done = clock::now();
    auto pattern_transposed = transpose(pattern);
    const auto pattern_done = clock::now();

    csr::CSRMatrix<T> map_transposed;
    computeMapImpl<false, false>(target_transposed, source_transposed, pattern_transposed, map_transposed,
                                 nullptr, nullptr);

    const auto result_start = clock::now();
    mappingMatrix = transpose(map_transposed);
    const auto result_done = clock::now();

    if (transpose_times) {
      transpose_times->source_ns += elapsed_ns(inputs_start, source_done);
      transpose_times->target_ns += elapsed_ns(source_done, target_done);
      transpose_times->pattern_ns += elapsed_ns(target_done, pattern_done);
      transpose_times->result_ns += elapsed_ns(result_start, result_done);
    }
  }

  /// Dispatches to the selected map formulation.
  static void computeMapSided(mapSide side,
                              const csr::CSRMatrix<T>& targetMatrix, const csr::CSRMatrix<T>& sourceMatrix,
                              const csr::CSRMatrix<int>& pattern, csr::CSRMatrix<T>& mappingMatrix,
                              sam_transpose_times* transpose_times = nullptr)
  {
    if (side == mapSide::left) {
      computeMap(targetMatrix, sourceMatrix, pattern, mappingMatrix);
    } else {
      computeMapRight(targetMatrix, sourceMatrix, pattern, mappingMatrix, transpose_times);
    }
  }

  /// computeMap that also reports the busy time of each participating worker thread, in ms.
  static void computeMapBusy(const csr::CSRMatrix<T>& targetMatrix, const csr::CSRMatrix<T>& sourceMatrix,
                             const csr::CSRMatrix<int>& pattern, csr::CSRMatrix<T>& mappingMatrix,
                             std::vector<double>& busy_ms)
  {
    computeMapImpl<false, false>(targetMatrix, sourceMatrix, pattern, mappingMatrix, nullptr, nullptr, &busy_ms);
  }

  /// computeMap that also adds per-phase timing counters to `profile`.
  static void computeMapProfiled(const csr::CSRMatrix<T>& targetMatrix, const csr::CSRMatrix<T>& sourceMatrix,
                                 const csr::CSRMatrix<int>& pattern, csr::CSRMatrix<T>& mappingMatrix,
                                 sam_phase_times& profile)
  {
    computeMapImpl<true, false>(targetMatrix, sourceMatrix, pattern, mappingMatrix, &profile, nullptr);
  }

  /// computeMap that also adds the squared least-squares residual to `residual`.
  static void computeMapResidual(const csr::CSRMatrix<T>& targetMatrix, const csr::CSRMatrix<T>& sourceMatrix,
                                 const csr::CSRMatrix<int>& pattern, csr::CSRMatrix<T>& mappingMatrix,
                                 sam_residual& residual)
  {
    computeMapImpl<false, true>(targetMatrix, sourceMatrix, pattern, mappingMatrix, nullptr, &residual);
  }

 private:
  /// Computes one row of N by solving min_x ||M x - b||_2, where M = A_k(I, J)^T and b = A_0(row, J)^T.
  ///
  /// @param source_rows      The set I: column indices of this pattern row, which select rows of A_k.
  /// @param num_source_rows  |I|, the number of unknowns.
  /// @param phase_times      Updated only if Profile is true.
  /// @param residual_sum_sq  Updated only if Residual is true.
  /// @param map_row_values   Receives the |I| coefficients of this map row.
  template <bool Profile, bool Residual>
  static void solve_row(size_t row, const csr::index_t* source_rows, size_t num_source_rows,
                        const csr::CSRMatrix<T>& targetMatrix, const csr::CSRMatrix<T>& sourceMatrix,
                        sam_internal_storage<T>& storage, [[maybe_unused]] sam_phase_times& phase_times,
                        [[maybe_unused]] double& residual_sum_sq, T* map_row_values)
  {
    using clock = std::chrono::steady_clock;
    [[maybe_unused]] const auto elapsed_ns = [](clock::time_point start, clock::time_point end) {
      return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
    };
    [[maybe_unused]] clock::time_point phase_start, phase_end;
    if constexpr (Profile)
      phase_start = clock::now();

    if (num_source_rows == 0) {
      // An empty pattern row gives an empty map row, so its residual is the whole target row.
      if constexpr (Residual) {
        for (size_t entry = targetMatrix.m_row_pointers[row]; entry < targetMatrix.m_row_pointers[row + 1]; ++entry) {
          residual_sum_sq += static_cast<double>(targetMatrix.m_vals[entry]) * targetMatrix.m_vals[entry];
        }
      }
      return;
    }

    storage.active_columns.clear();
    const auto add_column = [&storage](const csr::index_t col) {
      if (storage.global_to_local[col] == -1) {
        storage.global_to_local[col] = 1; // Placeholder, replaced by the local index after sorting.
        storage.active_columns.push_back(col);
      }
    };

    // Collect J: every column stored in the selected source rows or in the target row.
    for (size_t local_row = 0; local_row < num_source_rows; ++local_row) {
      const size_t source_row = source_rows[local_row];
      for (size_t entry = sourceMatrix.m_row_pointers[source_row]; entry < sourceMatrix.m_row_pointers[source_row + 1]; ++entry) {
        add_column(sourceMatrix.m_col_indices[entry]);
      }
    }

    for (size_t entry = targetMatrix.m_row_pointers[row]; entry < targetMatrix.m_row_pointers[row + 1]; ++entry) {
      add_column(targetMatrix.m_col_indices[entry]);
    }
    std::sort(storage.active_columns.begin(), storage.active_columns.end());
    const size_t num_active_columns = storage.active_columns.size();

    // Map each global column index to its position in J.
    for (size_t local_col = 0; local_col < num_active_columns; ++local_col) {
      storage.global_to_local[storage.active_columns[local_col]] = local_col;
    }

    if constexpr (Profile) {
      phase_end = clock::now();
      phase_times.symbolic_ns += elapsed_ns(phase_start, phase_end);
      phase_start = phase_end;
      ++phase_times.rows;
      phase_times.sum_I += num_source_rows;
      phase_times.max_I = std::max(phase_times.max_I, num_source_rows);
      phase_times.sum_J += num_active_columns;
      phase_times.max_J = std::max(phase_times.max_J, num_active_columns);

      // Householder QR of an m x n matrix costs about 2 m n^2 - (2/3) n^3 flops for m >= n.
      const double n = static_cast<double>(num_source_rows), m = static_cast<double>(num_active_columns);
      phase_times.lsq_flops += 2.0 * m * n * n - (2.0 / 3.0) * n * n * n;
    }

    // Gather b = A_0(row, J)^T. Columns of J missing from the target row stay zero.
    storage.rhs.resize(num_active_columns);
    std::fill(storage.rhs.begin(), storage.rhs.end(), T(0));
    for (size_t entry = targetMatrix.m_row_pointers[row]; entry < targetMatrix.m_row_pointers[row + 1]; ++entry) {
      const size_t col = targetMatrix.m_col_indices[entry];
      const int local_col = storage.global_to_local[col];
      if (local_col != -1) {
        storage.rhs[local_col] = targetMatrix.m_vals[entry];
      }
    }

    if constexpr (Profile) {
      phase_end = clock::now();
      phase_times.rhs_ns += elapsed_ns(phase_start, phase_end);
      phase_start = phase_end;
    }

    // Assemble M = A_k(I, J)^T in column-major storage, so each source row fills one column of M.
    const auto build_submatrix = [&]() {
      storage.submatrix.resize(num_active_columns * num_source_rows);
      std::fill(storage.submatrix.begin(), storage.submatrix.end(), T(0));
      for (size_t local_row = 0; local_row < num_source_rows; ++local_row) {
        const size_t source_row = source_rows[local_row];

        for (size_t entry = sourceMatrix.m_row_pointers[source_row]; entry < sourceMatrix.m_row_pointers[source_row + 1]; ++entry) {
          const size_t col = sourceMatrix.m_col_indices[entry];
          const int local_col = storage.global_to_local[col];
          if (local_col != -1) {
            storage.submatrix[local_col + num_active_columns * local_row] = sourceMatrix.m_vals[entry];
          }
        }
      }
    };
    build_submatrix();

    if constexpr (Profile) {
      phase_end = clock::now();
      phase_times.submatrix_ns += elapsed_ns(phase_start, phase_end);
      phase_start = phase_end;
    }

    // Try the cheaper unpivoted QR first. If it fails, rebuild M and use the pivoted QR.
    if (!storage.qr.try_solve_unpivoted(num_active_columns, num_source_rows,
                                        storage.submatrix.data(), storage.rhs.data(),
                                        map_row_values, storage_order::col_major))
    {
      build_submatrix();
      storage.qr.solve(num_active_columns, num_source_rows,
                       storage.submatrix.data(), storage.rhs.data(),
                       map_row_values, storage_order::col_major);
      if constexpr (Profile)
        ++phase_times.pivoted_rows;
    }

    // Reset only the mapping entries used by this row.
    for (size_t col : storage.active_columns) {
      storage.global_to_local[col] = -1;
    }

    if constexpr (Residual)
      residual_sum_sq += static_cast<double>(storage.qr.residual_sq());

    if constexpr (Profile) {
      phase_end = clock::now();
      phase_times.solve_ns += elapsed_ns(phase_start, phase_end);
    }
  }

  /// Shared implementation for the plain, profiled, and residual map paths.
  ///
  /// @param profile   Required if Profile is true. Counters are added to it.
  /// @param residual  Required if Residual is true. The squared residual is added to it.
  /// @param busy_ms   If not null, overwritten with one busy time per participating thread.
  template <bool Profile, bool Residual>
  static void computeMapImpl(const csr::CSRMatrix<T>& targetMatrix, const csr::CSRMatrix<T>& sourceMatrix,
                             const csr::CSRMatrix<int>& pattern, csr::CSRMatrix<T>& mappingMatrix,
                             sam_phase_times* profile, sam_residual* residual,
                             std::vector<double>* busy_ms = nullptr)
  {
    // The map has exactly the structure of the pattern; only its values are computed.
    mappingMatrix.m_rows = targetMatrix.m_rows;
    mappingMatrix.m_cols = targetMatrix.m_cols;
    mappingMatrix.m_nnz = pattern.m_nnz;
    mappingMatrix.m_row_pointers = pattern.m_row_pointers;
    mappingMatrix.m_col_indices = pattern.m_col_indices;
    mappingMatrix.m_vals.resize(mappingMatrix.m_nnz);

    // Size the per-thread column mapping for the widest column space.
    tbb::enumerable_thread_specific<sam_internal_storage<T>> thread_storages(
        std::max({mappingMatrix.m_cols, sourceMatrix.m_cols, static_cast<size_t>(pattern.m_cols)}));
    tbb::enumerable_thread_specific<sam_phase_times> thread_phase_times;
    tbb::enumerable_thread_specific<double> thread_residuals(0.0);
    // Busy time per worker thread, for measuring load balance (one clock pair per chunk).
    tbb::enumerable_thread_specific<double> thread_busy_ms(0.0);
    tbb::parallel_for(tbb::blocked_range<size_t>(0, mappingMatrix.m_rows),
      [&](const tbb::blocked_range<size_t>& range) {
        using clock = std::chrono::steady_clock;
        const clock::time_point chunk_start = busy_ms ? clock::now() : clock::time_point{};
        sam_internal_storage<T>& storage = thread_storages.local();
        [[maybe_unused]] sam_phase_times& phase_times = thread_phase_times.local();
        [[maybe_unused]] double& residual_sum_sq = thread_residuals.local();
        for (size_t row = range.begin(); row < range.end(); ++row) {
          const size_t row_start = pattern.m_row_pointers[row];
          const size_t num_source_rows = pattern.m_row_pointers[row + 1] - row_start;
          solve_row<Profile, Residual>(row, pattern.m_col_indices.data() + row_start, num_source_rows,
                                       targetMatrix, sourceMatrix, storage, phase_times, residual_sum_sq,
                                       mappingMatrix.m_vals.data() + row_start);
        }
        if (busy_ms)
          thread_busy_ms.local() += std::chrono::duration<double, std::milli>(clock::now() - chunk_start).count();
      }
    );
    if (busy_ms) {
      busy_ms->clear();
      for (const double thread_ms : thread_busy_ms)
        busy_ms->push_back(thread_ms);
    }

    // Merge thread-local counters after the parallel loop.
    if constexpr (Profile) {
      for (const sam_phase_times& phase_times : thread_phase_times)
        profile->merge(phase_times);
    }
    if constexpr (Residual) {
      for (const double residual_sum_sq : thread_residuals)
        residual->sum_sq += residual_sum_sq;
    }
  }
};
