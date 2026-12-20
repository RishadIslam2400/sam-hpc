#pragma once

#include "sam_hpc/core/CSRMatrix.hpp"
#include "sam_hpc/sam/extendPattern.hpp"
#include "sam_hpc/util/parallel.hpp"

#include <algorithm>
#include <chrono>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

/// Wall-clock phases of computePattern(), in nanoseconds.
struct pattern_phase_times {
  uint64_t merge_ns = 0;   // Building the union candidate.
  uint64_t filter_ns = 0;  // Preparing the candidate and filtering it.
  uint64_t extend_ns = 0;  // Extending S to S^level.

  uint64_t total_ns() const { return merge_ns + filter_ns + extend_ns; }
};

/// Uses the candidate structure as it is.
struct SimplePattern {};

/// Keeps off-diagonal entries whose scaled magnitude is greater than a global threshold.
struct GlobalThresholdPattern { double globalThreshold; };

/// Keeps off-diagonal entries whose scaled magnitude is greater than (1 - tau) times the
/// largest off-diagonal magnitude in the same candidate row.
struct ColumnThresholdPattern { double columnThreshold; };

/// Keeps the diagonal and up to `fixedNNZ - 1` largest-magnitude off-diagonal entries of
/// each candidate row.
struct FixedNNZPattern { size_t fixedNNZ; };

/// Fixed-offset (stencil) pattern. The offsets are mesh-specific.
struct StencilPattern {
  std::vector<long> offsets;
  bool restrict_to_structure = false;  // Also require the column to be stored in row r of A_k.
};

/// Returns the stencil of the transposed pattern.
inline StencilPattern transposed(const StencilPattern &stencil) {
  StencilPattern result = stencil;
  for (long &offset : result.offsets)
    offset = -offset;
  return result;
}

/// A caller-supplied pattern, copied and used exactly as given.
struct ExplicitPattern {
  const csr::CSRMatrix<int> *pattern;
};

/// Whether a pattern type is extended to S^level.
template <typename PatternType>
inline constexpr bool pattern_is_extended_v =
  !std::is_same_v<PatternType, SimplePattern> && !std::is_same_v<PatternType, StencilPattern> &&
  !std::is_same_v<PatternType, ExplicitPattern>;


/// Selects the matrix used as the filtering candidate.
/// source:     the diagonally scaled source A_k.
/// union_max:  the union of the scaled A_k and A_0. Where both store an entry, the one with
///             the larger magnitude is used.
enum class patternMatrix {
  source,
  union_max
};

inline const char* to_string(patternMatrix pm) {
  return pm == patternMatrix::source ? "source" : "union";
}

/// Builds, owns and caches one sparsity pattern for the map from a source to a target.
/// The source and target are held by reference and must outlive this object.
template <typename T, typename PatternType>
class SparsityPattern {
public:
  SparsityPattern() = delete;

  /// @param sourceMatrix  The source A_k.
  /// @param targetMatrix  The target A_0.
  /// @param type          The filtering rule and its parameters.
  /// @param level         Extension power.
  /// @param pm            Which candidate is filtered.
  SparsityPattern(const csr::CSRMatrix<T> &sourceMatrix,
                  const csr::CSRMatrix<T> &targetMatrix, const PatternType &type,
                  int level = 2, patternMatrix pm = patternMatrix::source)
    : m_sourceMatrix(sourceMatrix), m_targetMatrix(targetMatrix), m_type(type),
      m_level(level), m_pattern_matrix(pm), m_pattern(nullptr) {}

  SparsityPattern(const SparsityPattern &other) = delete;
  SparsityPattern &operator=(const SparsityPattern &other) = delete;
  SparsityPattern(SparsityPattern&&) = default;
  SparsityPattern& operator=(SparsityPattern&&) = default;

  template <typename X, typename Type>
  friend std::ostream &operator<<(std::ostream &os, const SparsityPattern<X, Type> &sparsity_pattern);

  /// Builds the pattern and records the phase times.
  void computePattern() {
    if (m_pattern)
      return;

    m_phase_times = pattern_phase_times{};
    const auto compute_start = std::chrono::steady_clock::now();

    if constexpr (std::is_same_v<PatternType, SimplePattern>)
      computeSimplePattern();
    else if constexpr (std::is_same_v<PatternType, GlobalThresholdPattern>)
      computeGlobalThresholdPattern(m_type.globalThreshold);
    else if constexpr (std::is_same_v<PatternType, ColumnThresholdPattern>)
      computeColumnThresholdPattern(m_type.columnThreshold);
    else if constexpr (std::is_same_v<PatternType, FixedNNZPattern>)
      computeFixedNNZPattern(m_type.fixedNNZ);
    else if constexpr (std::is_same_v<PatternType, StencilPattern>)
      computeStencilPattern(m_type.offsets, m_type.restrict_to_structure);
    else if constexpr (std::is_same_v<PatternType, ExplicitPattern>)
      computeExplicitPattern(m_type.pattern);
    else
      static_assert(!std::is_same_v<T,T>, "Unsupported pattern type");

    const auto total_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - compute_start).count());
    m_phase_times.filter_ns = total_ns - m_phase_times.extend_ns - m_phase_times.merge_ns;
  }

  /// The finished pattern S, with sorted rows and all values set to 1.
  /// computePattern() must have been called.
  const csr::CSRMatrix<int> *getPattern() const {
    assert(m_pattern != nullptr && "Compute the sparsity pattern first.");
    return m_pattern.get();
  }

  /// Number of entries in S, or 0 if the pattern has not been built.
  size_t getNNZ() const {
    return m_pattern ? m_pattern->m_nnz : 0;
  }

  const pattern_phase_times& getPhaseTimes() const {
    return m_phase_times;
  }

  patternMatrix getPatternMatrix() const {
    return m_pattern_matrix;
  }

private:
  const csr::CSRMatrix<T> &m_sourceMatrix;
  const csr::CSRMatrix<T> &m_targetMatrix;
  PatternType m_type;
  int m_level;
  patternMatrix m_pattern_matrix;
  std::unique_ptr<csr::CSRMatrix<int>> m_pattern;
  pattern_phase_times m_phase_times;

  csr::vec<T> m_scaled_source_values;
  csr::CSRMatrix<T> m_union_matrix;

  /// Non-owning view of the candidate's CSR arrays.
  struct candidateView {
    const csr::offset_t *row_pointers = nullptr;
    const csr::index_t *col_indices = nullptr;
    const T *vals = nullptr;
    size_t rows = 0;
    size_t cols = 0;
  };

  /// Builds the selected candidate and returns a view of it.
  candidateView prepareCandidate() {
    assert(m_sourceMatrix.m_rows == m_sourceMatrix.m_cols && "Sparsity patterns are defined for square matrices only.");
    if (m_pattern_matrix == patternMatrix::union_max) {
      const auto merge_start = std::chrono::steady_clock::now();
      buildUnionMatrix();
      m_phase_times.merge_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - merge_start).count();
      return {m_union_matrix.m_row_pointers.data(), m_union_matrix.m_col_indices.data(),
              m_union_matrix.m_vals.data(), m_union_matrix.m_rows, m_union_matrix.m_cols};
    }

    // Scale a copy of A_k's values; the structure is shared with A_k.
    const std::vector<T> scale_factors = csr::diagonal<csr::diagonalType::forScaling>(m_sourceMatrix);
    m_scaled_source_values.assign(m_sourceMatrix.m_vals.begin(), m_sourceMatrix.m_vals.end());
    diagonalScaling(m_sourceMatrix.m_row_pointers, m_sourceMatrix.m_col_indices, m_scaled_source_values, scale_factors);
    return {m_sourceMatrix.m_row_pointers.data(), m_sourceMatrix.m_col_indices.data(),
            m_scaled_source_values.data(), m_sourceMatrix.m_rows, m_sourceMatrix.m_cols};
  }

  /// Builds `m_union_matrix` from the diagonally scaled rows of A_k and A_0. Each matrix is
  /// scaled by its own diagonal. Where both store an entry, the larger magnitude is kept.
  void buildUnionMatrix() {
    const csr::CSRMatrix<T> &source = m_sourceMatrix;
    const csr::CSRMatrix<T> &target = m_targetMatrix;
    assert(source.m_rows == target.m_rows && source.m_cols == target.m_cols && "Source and target must have matching dimensions to merge.");

    const std::vector<T> source_scale = csr::diagonal<csr::diagonalType::forScaling>(source);
    const std::vector<T> target_scale = csr::diagonal<csr::diagonalType::forScaling>(target);

    m_union_matrix.m_rows = source.m_rows;
    m_union_matrix.m_cols = source.m_cols;
    m_union_matrix.m_row_pointers.assign(m_union_matrix.m_rows + 1, 0);

    const csr::offset_t *source_row_pointers = source.m_row_pointers.data();
    const csr::index_t *source_cols = source.m_col_indices.data();
    const csr::offset_t *target_row_pointers = target.m_row_pointers.data();
    const csr::index_t *target_cols = target.m_col_indices.data();

    // First pass: the size of each union row.
    tbb::parallel_for(tbb::blocked_range<size_t>(0, m_union_matrix.m_rows), [&](const tbb::blocked_range<size_t> &range) {
      for (size_t row = range.begin(); row < range.end(); ++row) {
        m_union_matrix.m_row_pointers[row + 1] = sam::mergeRowsCount(
            source_cols + source_row_pointers[row], source_cols + source_row_pointers[row + 1],
            target_cols + target_row_pointers[row], target_cols + target_row_pointers[row + 1]);
      }
    });

    m_union_matrix.m_nnz = m_union_matrix.scanRowSize();
    m_union_matrix.m_col_indices.resize(m_union_matrix.m_nnz);
    m_union_matrix.m_vals.resize(m_union_matrix.m_nnz);

    // Second pass: merge the two sorted rows, scaling each value as it is copied.
    tbb::parallel_for(tbb::blocked_range<size_t>(0, m_union_matrix.m_rows), [&](const tbb::blocked_range<size_t> &range) {
      for (size_t row = range.begin(); row < range.end(); ++row) {
        size_t output_entry = m_union_matrix.m_row_pointers[row];
        size_t source_entry = source_row_pointers[row], source_end = source_row_pointers[row + 1];
        size_t target_entry = target_row_pointers[row], target_end = target_row_pointers[row + 1];

        while (source_entry < source_end && target_entry < target_end) {
          const size_t source_col = source_cols[source_entry];
          const size_t target_col = target_cols[target_entry];
          if (source_col < target_col) {
            m_union_matrix.m_col_indices[output_entry] = source_col;
            m_union_matrix.m_vals[output_entry++] = source.m_vals[source_entry] * source_scale[row] * source_scale[source_col];
            ++source_entry;
          } else if (target_col < source_col) {
            m_union_matrix.m_col_indices[output_entry] = target_col;
            m_union_matrix.m_vals[output_entry++] = target.m_vals[target_entry] * target_scale[row] * target_scale[target_col];
            ++target_entry;
          } else {
            // Both store this column: keep the value with the larger magnitude.
            const T source_value = source.m_vals[source_entry] * source_scale[row] * source_scale[source_col];
            const T target_value = target.m_vals[target_entry] * target_scale[row] * target_scale[target_col];
            m_union_matrix.m_col_indices[output_entry] = source_col;
            m_union_matrix.m_vals[output_entry++] = (std::abs(source_value) >= std::abs(target_value)) ? source_value : target_value;
            ++source_entry;
            ++target_entry;
          }
        }

        // At most one row has entries left.
        for (; source_entry < source_end; ++source_entry) {
          m_union_matrix.m_col_indices[output_entry] = source_cols[source_entry];
          m_union_matrix.m_vals[output_entry++] = source.m_vals[source_entry] * source_scale[row] * source_scale[source_cols[source_entry]];
        }
        for (; target_entry < target_end; ++target_entry) {
          m_union_matrix.m_col_indices[output_entry] = target_cols[target_entry];
          m_union_matrix.m_vals[output_entry++] = target.m_vals[target_entry] * target_scale[row] * target_scale[target_cols[target_entry]];
        }
      }
    });
  }

  /// Copies the candidate structure without filtering or extension.
  void computeSimplePattern() {
    const candidateView candidate = prepareCandidate();

    m_pattern = std::make_unique<csr::CSRMatrix<int>>();
    m_pattern->m_rows = candidate.rows;
    m_pattern->m_cols = candidate.cols;
    m_pattern->m_nnz = candidate.row_pointers[candidate.rows];
    m_pattern->m_row_pointers.assign(candidate.row_pointers, candidate.row_pointers + candidate.rows + 1);
    m_pattern->m_col_indices.assign(candidate.col_indices, candidate.col_indices + m_pattern->m_nnz);
    m_pattern->m_vals.assign(m_pattern->m_nnz, 1);
  }

  /// Row r keeps the columns specified in the offsets.
  void computeStencilPattern(std::vector<long> offsets, bool restrict_to_structure) {
    assert(m_sourceMatrix.m_rows == m_sourceMatrix.m_cols && "Sparsity patterns are defined for square matrices only.");
    std::sort(offsets.begin(), offsets.end());
    offsets.erase(std::unique(offsets.begin(), offsets.end()), offsets.end());

    const long n = static_cast<long>(m_sourceMatrix.m_rows);
    const csr::CSRMatrix<T> &source = m_sourceMatrix;
    const auto in_pattern = [&](long row, long offset) {
      const long col = row + offset;
      if (col < 0 || col >= n)
        return false;
      if (!restrict_to_structure)
        return true;
      const auto row_columns_begin = source.m_col_indices.begin() + source.m_row_pointers[row];
      const auto row_columns_end = source.m_col_indices.begin() + source.m_row_pointers[row + 1];
      return std::binary_search(row_columns_begin, row_columns_end, static_cast<csr::index_t>(col));
    };
    m_pattern = std::make_unique<csr::CSRMatrix<int>>();
    m_pattern->m_rows = m_sourceMatrix.m_rows;
    m_pattern->m_cols = m_sourceMatrix.m_cols;
    m_pattern->m_row_pointers.resize(m_pattern->m_rows + 1, 0);

    // First pass: count the columns of each row.
    tbb::parallel_for(tbb::blocked_range<long>(0, n), [&](const tbb::blocked_range<long> &range) {
      for (long row = range.begin(); row < range.end(); ++row) {
        size_t num_kept = 0;
        for (const long offset : offsets)
          num_kept += in_pattern(row, offset);
        m_pattern->m_row_pointers[row + 1] = num_kept;
      }
    });

    m_pattern->m_nnz = m_pattern->scanRowSize();
    m_pattern->m_col_indices.resize(m_pattern->m_nnz);
    m_pattern->m_vals.resize(m_pattern->m_nnz, 1);

    // Second pass: write the columns.
    tbb::parallel_for(tbb::blocked_range<long>(0, n), [&](const tbb::blocked_range<long> &range) {
      for (long row = range.begin(); row < range.end(); ++row) {
        size_t output_entry = m_pattern->m_row_pointers[row];
        for (const long offset : offsets) {
          if (in_pattern(row, offset))
            m_pattern->m_col_indices[output_entry++] = static_cast<csr::index_t>(row + offset);
        }
      }
    });
  }

  /// Checks a caller-supplied pattern and copies it, setting all values to 1.
  ///
  /// @throws std::invalid_argument if the pattern is null, does not match A_k's size,
  ///         has inconsistent CSR arrays, or has a row that is not strictly ascending and in range.
  void computeExplicitPattern(const csr::CSRMatrix<int> *supplied_pattern) {
    if (supplied_pattern == nullptr)
      throw std::invalid_argument("ExplicitPattern: null pattern");
    const size_t n = m_sourceMatrix.m_rows;
    if (supplied_pattern->m_rows != n || supplied_pattern->m_cols != m_sourceMatrix.m_cols)
      throw std::invalid_argument("ExplicitPattern: pattern is " + std::to_string(supplied_pattern->m_rows) + " x " +
                                  std::to_string(supplied_pattern->m_cols) + ", source is " + std::to_string(n) +
                                  " x " + std::to_string(m_sourceMatrix.m_cols));
    if (supplied_pattern->m_row_pointers.size() != n + 1 || supplied_pattern->m_row_pointers[0] != 0 ||
        supplied_pattern->m_row_pointers[n] != supplied_pattern->m_nnz ||
        supplied_pattern->m_col_indices.size() != supplied_pattern->m_nnz)
      throw std::invalid_argument("ExplicitPattern: inconsistent CSR arrays");
    for (size_t row = 0; row < n; ++row) {
      const size_t row_begin = supplied_pattern->m_row_pointers[row], row_end = supplied_pattern->m_row_pointers[row + 1];
      if (row_end < row_begin)
        throw std::invalid_argument("ExplicitPattern: row pointers decrease at row " + std::to_string(row));
      for (size_t entry = row_begin; entry < row_end; ++entry) {
        if (supplied_pattern->m_col_indices[entry] >= supplied_pattern->m_cols ||
            (entry > row_begin && supplied_pattern->m_col_indices[entry] <= supplied_pattern->m_col_indices[entry - 1]))
          throw std::invalid_argument("ExplicitPattern: row " + std::to_string(row) +
                                      " is not strictly ascending and in range");
      }
    }

    m_pattern = std::make_unique<csr::CSRMatrix<int>>(*supplied_pattern);
    m_pattern->m_vals.assign(m_pattern->m_nnz, 1);
  }

  /// Builds the pattern from a row filter, sorts each row, and extends it to S^level.
  template<typename Func>
  void buildPattern(const candidateView &candidate, Func select_columns) {
    m_pattern = std::make_unique<csr::CSRMatrix<int>>();
    m_pattern->m_rows = candidate.rows;
    m_pattern->m_cols = candidate.cols;
    m_pattern->m_row_pointers.resize(m_pattern->m_rows + 1, 0);

    // First pass: count the columns kept in each row.
    tbb::parallel_for(tbb::blocked_range<size_t>(0, m_pattern->m_rows), [&](const tbb::blocked_range<size_t> &range) {
      for (size_t row = range.begin(); row < range.end(); ++row) {
        m_pattern->m_row_pointers[row + 1] = select_columns(row, nullptr);
      }
    });

    m_pattern->m_nnz = m_pattern->scanRowSize();
    m_pattern->m_col_indices.resize(m_pattern->m_nnz);
    m_pattern->m_vals.resize(m_pattern->m_nnz, 1);

    // Second pass: write the columns and sort each row, as extend_pattern() requires.
    tbb::parallel_for(tbb::blocked_range<size_t>(0, m_pattern->m_rows), [&](const tbb::blocked_range<size_t> &range) {
      for (size_t row = range.begin(); row < range.end(); ++row) {
        csr::index_t *row_columns = m_pattern->m_col_indices.data() + m_pattern->m_row_pointers[row];
        select_columns(row, row_columns);
        std::sort(row_columns, m_pattern->m_col_indices.data() + m_pattern->m_row_pointers[row + 1]);
      }
    });

    const auto extend_start = std::chrono::steady_clock::now();
    sam::extend_pattern(*m_pattern, m_level);
    m_phase_times.extend_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - extend_start).count();
  }

  /// Keeps the diagonal and the off-diagonals with scaled magnitude > `globalThreshold`.
  void computeGlobalThresholdPattern(const double globalThreshold) {
    const candidateView candidate = prepareCandidate();

    auto select_columns = [&](size_t row, csr::index_t* dest) {
      size_t num_kept = 0;
      bool diagonal_found = false;
      for (size_t entry = candidate.row_pointers[row]; entry < candidate.row_pointers[row + 1]; ++entry) {
        const size_t col = candidate.col_indices[entry];
        bool keep = false;
        if (col == row) {
          keep = true;
          diagonal_found = true;
        } else if (std::abs(candidate.vals[entry]) > globalThreshold) {
          keep = true;
        }
        if (keep) {
          if (dest)
            dest[num_kept] = col;
          num_kept++;
        }
      }
      if (!diagonal_found) {
        if (dest)
          dest[num_kept] = row;
        num_kept++;
      }
      return num_kept;
    };

    buildPattern(candidate, select_columns);
  }

  /// Keeps the diagonal and the off-diagonals with scaled magnitude > (1 - tau) times the
  /// largest off-diagonal magnitude of the row.
  void computeColumnThresholdPattern(const double tau) {
    const candidateView candidate = prepareCandidate();

    auto select_columns = [&](size_t row, csr::index_t* dest) {
      const size_t row_start = candidate.row_pointers[row];
      const size_t row_end = candidate.row_pointers[row + 1];

      // The threshold is relative to the largest off-diagonal magnitude in this row.
      T max_off_diagonal = 0;
      for (size_t entry = row_start; entry < row_end; ++entry) {
        if (candidate.col_indices[entry] != row)
          max_off_diagonal = std::max(max_off_diagonal, std::abs(candidate.vals[entry]));
      }
      const T threshold = (1 - tau) * max_off_diagonal;

      size_t num_kept = 0;
      bool diagonal_found = false;
      for (size_t entry = row_start; entry < row_end; ++entry) {
        const size_t col = candidate.col_indices[entry];
        bool keep = false;
        if (col == row) {
          keep = true;
          diagonal_found = true;
        } else if (std::abs(candidate.vals[entry]) > threshold) {
          keep = true;
        }
        if (keep) {
          if (dest)
            dest[num_kept] = col;
          num_kept++;
        }
      }
      if (!diagonal_found) {
        if (dest)
          dest[num_kept] = row;
        num_kept++;
      }
      return num_kept;
    };

    buildPattern(candidate, select_columns);
  }

  /// Keeps the diagonal and the `max_row_nnz - 1` largest-magnitude off-diagonals of each row.
  void computeFixedNNZPattern(const size_t max_row_nnz) {
    const candidateView candidate = prepareCandidate();
    const size_t max_off_diagonal = max_row_nnz > 0 ? max_row_nnz - 1 : 0;

    // Thread-local storage.
    tbb::enumerable_thread_specific<std::vector<std::pair<T, size_t>>> thread_off_diagonals;
    auto select_columns = [&](size_t row, csr::index_t *dest) {
      const size_t row_start = candidate.row_pointers[row];
      const size_t row_end = candidate.row_pointers[row + 1];

      size_t num_off_diagonal = 0;
      for (size_t entry = row_start; entry < row_end; ++entry)
        num_off_diagonal += (candidate.col_indices[entry] != row);
      const size_t num_kept_off_diagonal = std::min(max_off_diagonal, num_off_diagonal);

      // The counting pass needs only the size, so the selection runs only when writing.
      if (dest) {
        dest[0] = row;
        if (num_kept_off_diagonal > 0) {
          // {magnitude, column} of each off-diagonal entry.
          auto &off_diagonals = thread_off_diagonals.local();
          off_diagonals.clear();
          off_diagonals.reserve(num_off_diagonal);

          for (size_t entry = row_start; entry < row_end; ++entry) {
            if (candidate.col_indices[entry] != row)
              off_diagonals.emplace_back(std::abs(candidate.vals[entry]), candidate.col_indices[entry]);
          }

          // Move the largest magnitudes to the front, in no particular order.
          std::nth_element(off_diagonals.begin(), off_diagonals.begin() + num_kept_off_diagonal - 1,
                           off_diagonals.end(), std::greater<>{});

          for (size_t kept = 0; kept < num_kept_off_diagonal; ++kept) {
            dest[kept + 1] = off_diagonals[kept].second;
          }
        }
      }

      return num_kept_off_diagonal + 1;
    };

    buildPattern(candidate, select_columns);
  }

  /// Multiplies each value a_ij in place by scale_factors[i] * scale_factors[j], which is
  /// D^-1/2 A D^-1/2 when the scale factors are |a_ii|^-1/2.
  void diagonalScaling(const csr::vec<csr::offset_t> &rowPointers,
                       const csr::vec<csr::index_t> &colIndices, csr::vec<T> &values,
                       const std::vector<T> &scale_factors)
  {
    tbb::parallel_for(tbb::blocked_range<size_t>(0, rowPointers.size() - 1),
      [&](const tbb::blocked_range<size_t> &range) {
        for (size_t row = range.begin(); row < range.end(); ++row) {
          const size_t row_start = rowPointers[row];
          const size_t row_end = rowPointers[row + 1];
          for (size_t entry = row_start; entry < row_end; ++entry) {
            values[entry] *= scale_factors[row] * scale_factors[colIndices[entry]];
          }
        }
      }
    );
  }
};

/// Prints the computed pattern. computePattern() must have been called. The output is
/// intended for small matrices.
template <typename X, typename Type>
std::ostream &operator<<(std::ostream &os, const SparsityPattern<X, Type> &sparsity_pattern) {
  os << "Sparsity Pattern: " << std::endl;
  os << *(sparsity_pattern.m_pattern);
  return os;
}