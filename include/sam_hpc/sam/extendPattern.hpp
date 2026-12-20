#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>

#include "sam_hpc/core/CSRMatrix.hpp"
#include "sam_hpc/util/parallel.hpp"

namespace sam {

namespace detail {

/// Set of column indices in [0, ncols). Column `c` is in the set exactly when `marker[c] == cur`.
struct dense_index_set {
  std::vector<uint32_t> marker;       // Value of `cur` when each column was last inserted.
  uint32_t cur = 0;                   // Marker value of the current set.
  std::vector<csr::index_t> members;

  explicit dense_index_set(size_t ncols = 0) : marker(ncols, 0) {}

  /// Clears the set by advancing the counter instead of clearing `marker`.
  void reset() {
    members.clear();

    // When the 32-bit counter wraps around, old markers could match again, so clear them.
    if (__glibc_unlikely(++cur == 0)) {
      std::fill(marker.begin(), marker.end(), 0u);
      cur = 1;
    }
  }

  /// Inserts a column index. Returns false if it was already present.
  bool insert(csr::index_t c) {
    if (marker[c] == cur)
      return false;

    marker[c] = cur;
    members.push_back(c);
    return true;
  }
};

} // namespace detail

/// Union of two sorted, duplicate-free index rows.
/// With needOut = true the union is written to `result`.
/// With needOut = false nothing is written and only the width is computed.
///
/// @return `result` advanced by the size of the union.
template <bool needOut>
csr::index_t* mergeRows(const csr::index_t* row1, const csr::index_t* row1_end,
                        const csr::index_t* row2, const csr::index_t* row2_end,
                        csr::index_t* result)
{
  while (row1 != row1_end && row2 != row2_end) {
    const csr::index_t r1 = *row1;
    const csr::index_t r2 = *row2;

    if (r1 < r2) {
      if constexpr (needOut)
        *result = r1;
      ++row1;
    } else if (r1 == r2) {
      if constexpr (needOut)
        *result = r1;
      ++row1;
      ++row2;
    } else {
      if constexpr (needOut)
        *result = r2;
      ++row2;
    }
    ++result;
  }

  // At most one row has entries left.
  if constexpr (needOut) {
    if (row1 < row1_end) {
      return std::copy(row1, row1_end, result);
    } else if (row2 < row2_end) {
      return std::copy(row2, row2_end, result);
    } else {
      return result;
    }
  } else {
    return result + (row1_end - row1) + (row2_end - row2);
  }
}

/// Returns the size of the union of two sorted, duplicate-free rows.
inline size_t mergeRowsCount(const csr::index_t* row1, const csr::index_t* row1_end,
                             const csr::index_t* row2, const csr::index_t* row2_end)
{
  size_t count = 0;

  while (row1 != row1_end && row2 != row2_end) {
    const csr::index_t r1 = *row1;
    const csr::index_t r2 = *row2;

    if (r1 < r2) {
      ++row1;
    } else if (r1 == r2) {
      ++row1;
      ++row2;
    } else {
      ++row2;
    }
    ++count;
  }

  return count + (row1_end - row1) + (row2_end - row2);
}

/// Whether every row of the square pattern S stores its diagonal entry.
inline bool has_full_diagonal(const csr::CSRMatrix<int>& S) {
  return tbb::parallel_reduce(tbb::blocked_range<size_t>(0, S.m_rows), true,
    [&](const tbb::blocked_range<size_t>& range, bool all_present) {
      for (size_t row = range.begin(); all_present && row < range.end(); ++row) {
        const auto* row_columns_begin = S.m_col_indices.data() + S.m_row_pointers[row];
        const auto* row_columns_end = S.m_col_indices.data() + S.m_row_pointers[row + 1];
        all_present = std::find(row_columns_begin, row_columns_end,
                                static_cast<csr::index_t>(row)) != row_columns_end;
      }
      return all_present;
    },
    [](bool left, bool right) { return left && right; });
}

/// Builds the support of row `row` in the pattern power `S^level`.
///
/// @param level             
/// @param has_full_diagonal True if every row of S contains its diagonal.
/// @param reachable         Scratch set and output row.
/// @param exact_hop_nodes   Scratch storage for exact-hop expansion without a full diagonal.
inline void single_row_power(const csr::CSRMatrix<int>& S, size_t row, int level,
                             bool has_full_diagonal,
                             detail::dense_index_set& reachable,
                             std::vector<csr::index_t>& exact_hop_nodes)
{
  const auto& row_pointers = S.m_row_pointers;
  const auto& col_indices = S.m_col_indices;
  const csr::index_t* row_columns_begin = col_indices.data() + row_pointers[row];
  const csr::index_t* row_columns_end = col_indices.data() + row_pointers[row + 1];

  // With a full diagonal, a breadth-first search that expands each node once.
  if (has_full_diagonal || level <= 1) {
    reachable.reset();
    for (const csr::index_t* column = row_columns_begin; column != row_columns_end; ++column)
      reachable.insert(*column);

    // The frontier is the part of `members` added by the previous hop.
    size_t frontier_begin = 0;
    for (int hop = 2; hop <= level; ++hop) {
      const size_t frontier_end = reachable.members.size();
      if (frontier_begin == frontier_end)
        break; // The previous hop added nothing, so later hops cannot either.

      for (size_t member = frontier_begin; member < frontier_end; ++member) {
        const csr::index_t node = reachable.members[member];
        if (node == row)
          continue; // This row's columns were already added when seeding the set.

        for (size_t entry = row_pointers[node]; entry < row_pointers[node + 1]; ++entry)
          reachable.insert(col_indices[entry]);
      }
      frontier_begin = frontier_end;
    }
    return;
  }

  // Without a full diagonal, a node reached in one hop may not be reachable in
  // the next, so each exact-hop set is built separately from the previous one.
  exact_hop_nodes.assign(row_columns_begin, row_columns_end);
  for (int hop = 2; hop <= level; ++hop) {
    reachable.reset();
    for (const csr::index_t node : exact_hop_nodes) {
      for (size_t entry = row_pointers[node]; entry < row_pointers[node + 1]; ++entry)
        reachable.insert(col_indices[entry]);
    }
    if (hop < level)
      exact_hop_nodes.assign(reachable.members.begin(), reachable.members.end());
  }
}

/// Rows computed by one thread.
struct thread_row_buffer {
  /// A contiguous range of rows [row_begin, row_end) stored in `col_indices`.
  struct row_block {
    size_t row_begin;
    size_t row_end;
    size_t buffer_offset;  // Start of this block in `col_indices`.
  };

  std::vector<csr::index_t> col_indices;  // Column indices of all blocks, back to back.
  std::vector<row_block> row_blocks;      // One entry per range processed by this thread.
};

/// Copies the rows held in the per-thread buffers into `out` and sets all values to 1.
///
/// @param workspaces      Range of per-thread objects.
/// @param get_row_buffer  Returns the `thread_row_buffer` of one per-thread object.
template <class Workspaces, class GetRowBuffer>
void assemble_rows(Workspaces& workspaces, GetRowBuffer&& get_row_buffer, csr::CSRMatrix<int>& out) {
  out.m_col_indices.resize(out.m_nnz);
  out.m_vals.resize(out.m_nnz);

  // Collect the blocks of all threads.
  std::vector<std::pair<const thread_row_buffer*, thread_row_buffer::row_block>> blocks_to_copy;
  for (auto& workspace : workspaces) {
    const thread_row_buffer& buffer = get_row_buffer(workspace);
    for (const auto& block : buffer.row_blocks)
      blocks_to_copy.push_back({&buffer, block});
  }

  // Blocks cover disjoint row ranges, so the copies never overlap.
  tbb::parallel_for(tbb::blocked_range<size_t>(0, blocks_to_copy.size()),
    [&](const tbb::blocked_range<size_t>& range) {
      for (size_t i = range.begin(); i < range.end(); ++i) {
        const auto& [buffer, block] = blocks_to_copy[i];
        const size_t output_offset = out.m_row_pointers[block.row_begin];
        const size_t num_entries = out.m_row_pointers[block.row_end] - output_offset;
        std::copy_n(buffer->col_indices.begin() + block.buffer_offset, num_entries,
                    out.m_col_indices.begin() + output_offset);
        std::fill_n(out.m_vals.begin() + output_offset, num_entries, 1);
      }
    });
}

/// Computes the pattern of S^level in `out`. Each row is computed once into a
/// per-thread buffer, then copied into `out` after the row sizes have been scanned into
/// row pointers.
///
/// @param S      Square pattern.
/// @param level  >= 1.
/// @param out    Overwritten with the result. Must not be the same object as `S`.
inline void powers_of_pattern(const csr::CSRMatrix<int>& S, const int level, csr::CSRMatrix<int>& out) {
  assert(S.m_rows == S.m_cols && "Pattern extension needs a square pattern.");
  const size_t num_rows = S.m_rows;
  const bool has_diagonal = has_full_diagonal(S);

  out.m_rows = num_rows;
  out.m_cols = S.m_cols;
  out.m_row_pointers.assign(num_rows + 1, 0);

  /// Scratch storage and computed rows of one thread.
  struct thread_workspace {
    detail::dense_index_set reachable;
    std::vector<csr::index_t> exact_hop_nodes;
    thread_row_buffer computed_rows;
  };
  tbb::enumerable_thread_specific<thread_workspace> workspaces([&] {
    return thread_workspace{detail::dense_index_set(S.m_cols), {}, {}};
  });

  tbb::parallel_for(tbb::blocked_range<size_t>(0, num_rows),
    [&](const tbb::blocked_range<size_t>& range) {
      thread_workspace& workspace = workspaces.local();
      thread_row_buffer& computed_rows = workspace.computed_rows;

      // This range's rows are appended to the buffer starting at its current end.
      computed_rows.row_blocks.push_back({range.begin(), range.end(), computed_rows.col_indices.size()});

      for (size_t row = range.begin(); row < range.end(); ++row) {
        single_row_power(S, row, level, has_diagonal, workspace.reachable, workspace.exact_hop_nodes);

        auto& row_columns = workspace.reachable.members;
        std::sort(row_columns.begin(), row_columns.end());
        computed_rows.col_indices.insert(computed_rows.col_indices.end(),
                                         row_columns.begin(), row_columns.end());

        // Store the row size for now; scanRowSize() turns sizes into row pointers.
        out.m_row_pointers[row + 1] = row_columns.size();
      }
    });

  out.m_nnz = out.scanRowSize();
  assemble_rows(workspaces,
                [](const thread_workspace& workspace) -> const thread_row_buffer& {
                  return workspace.computed_rows;
                },
                out);
}

/// Replaces `S` with its level-th pattern power.
///
/// @param S      Square pattern, rows sorted. Replaced in place; its old storage is freed.
/// @param level  >= 1. Level 1 leaves S unchanged.
inline void extend_pattern(csr::CSRMatrix<int>& S, const int level) {
  assert(level >= 1 && "Pattern extension level must be at least 1.");
  if (level <= 1)
    return;

  csr::CSRMatrix<int> out;
  powers_of_pattern(S, level, out);
  swap(S, out);
}

}  // namespace sam