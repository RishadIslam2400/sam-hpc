#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>
#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/factorization/par_ilut.hpp>
#include <ginkgo/core/matrix/csr.hpp>

#include "sam_hpc/core/CSRMatrix.hpp"
#include "sam_hpc/precond/ilu_solve.hpp"
#include "sam_hpc/util/parallel.hpp"

namespace parilut_detail {

/// Sets the OpenMP thread count for one scope and restores the previous count afterwards.
///
/// If a ThreadPinner is alive, OpenMP thread i is bound to the pinner's core i (wrapping
/// around if there are more threads than cores). Otherwise they would all inherit the main
/// thread's one-core mask. The binding outlives the scope, because OpenMP reuses its threads.
class omp_scope {
public:
  explicit omp_scope(int threads) : m_previous_threads(omp_get_max_threads()) {
    omp_set_num_threads(threads);
    const std::vector<int>& cores = ThreadPinner::active_cores();
    if (cores.empty())
      return;
    #pragma omp parallel
    {
      // Thread 0 is the calling thread, which the pinner has already bound.
      const int omp_thread = omp_get_thread_num();
      if (omp_thread > 0)
        ThreadPinner::bind(cores[omp_thread % cores.size()]);
    }
  }
  ~omp_scope() { 
    omp_set_num_threads(m_previous_threads); 
  }

  omp_scope(const omp_scope&) = delete;
  omp_scope& operator=(const omp_scope&) = delete;

private:
  int m_previous_threads;
};

} // namespace parilut_detail

/// ParILUT preconditioner (Anzt, Chow and Dongarra, 2018). Ginkgo computes the factors in
/// parallel with OpenMP. They are copied into CSR and applied by ilu_solve_direct, the same
/// serial solve that ilut uses, so the two preconditioners differ only in their factors.
///
/// Differences from ilut to keep in mind when comparing them:
/// - fill_in_limit is relative to the nonzeros of ILU(0), not a count per row.
/// - A is factored in its given ordering. ilut applies a fill-reducing permutation first.
/// - The factorization is asynchronous, so with more than one thread the factors, and
///   therefore iteration counts, can differ slightly between runs.
///
/// Construct it from the main thread, outside any TBB parallel region.
template <typename T>
struct parilut {
  struct params {
    /// Number of ParILUT sweeps. Each adds candidates, updates the factors and drops entries.
    int iterations;

    /// Limit on the nonzeros of L and of U, as a multiple of their ILU(0) counts.
    double fill_in_limit;

    /// Select the drop threshold approximately. Faster, but can exceed fill_in_limit.
    bool approximate_select;

    params() : iterations(5), fill_in_limit(2.0), approximate_select(true) {}
  } prm;

  /// Factors A with `num_threads` OpenMP threads (at least one).
  ///
  /// @param A           Square matrix with sorted CSR rows.
  /// @param parameters  Factorization settings.
  /// @throws std::invalid_argument on bad input or if the factors could exceed 32-bit indices,
  ///         std::runtime_error on a zero or non-finite pivot, and gko::OverflowError if an
  ///         intermediate product inside Ginkgo exceeds 32-bit indices.
  parilut(const csr::CSRMatrix<T>& A, const params& parameters) : prm(parameters), m_num_rows(A.m_rows) {
    if (A.m_rows != A.m_cols)
      throw std::invalid_argument("parilut: the matrix must be square");
    if (prm.iterations < 0 || !(prm.fill_in_limit > 0.0))
      throw std::invalid_argument("parilut: need iterations >= 0 and fill_in_limit > 0");
    // Ginkgo uses 32-bit indices, so both A and the factors must fit.
    if (static_cast<double>(A.m_nnz) * std::max(1.0, prm.fill_in_limit) >
        static_cast<double>(std::numeric_limits<gko_index>::max()))
      throw std::invalid_argument("parilut: fill_in_limit " + std::to_string(prm.fill_in_limit) +
                                  " exceeds the 32-bit index range for this matrix");

    const parilut_detail::omp_scope omp_threads(std::max(1, num_threads));
    factorize(A);
  }

  /// Applies the incomplete-factor solve: x = (L U)^{-1} rhs.
  void apply(const std::vector<T>& rhs, std::vector<T>& x) const {
    if (&x != &rhs) {
      // ilu_solve_direct works in place, so start from a copy of rhs in x.
      tbb::parallel_for(tbb::blocked_range<size_t>(0, m_num_rows, vector_grain),
        [&](const tbb::blocked_range<size_t>& range) {
          std::copy(rhs.begin() + range.begin(), rhs.begin() + range.end(), x.begin() + range.begin());
        }
      );
    }
    m_solver->solve(x);
  }

  /// Nonzeros of L + U, counting the diagonal once.
  size_t nnz() const { return m_nnz; }

private:
  using gko_index = std::int32_t;
  using gko_csr = gko::matrix::Csr<T, gko_index>;

  size_t m_num_rows;
  size_t m_nnz = 0;
  std::shared_ptr<ilu_solve_direct<T>> m_solver;

  /// Computes the factors with Ginkgo and converts them into the form ilu_solve_direct uses:
  /// strictly lower L, strictly upper U, and the inverted diagonal of U.
  void factorize(const csr::CSRMatrix<T>& A) {
    const size_t num_rows = m_num_rows;
    auto executor = gko::OmpExecutor::create();

    // Ginkgo needs signed 32-bit indices, so the index arrays are converted. The values
    // already have the right type and are only viewed, not copied.
    gko::array<gko_index> gko_row_ptrs(executor, num_rows + 1);
    gko::array<gko_index> gko_col_idxs(executor, A.m_nnz);
    gko_index* const row_ptrs = gko_row_ptrs.get_data();
    gko_index* const col_idxs = gko_col_idxs.get_data();
    tbb::parallel_for(tbb::blocked_range<size_t>(0, num_rows + 1, vector_grain),
      [&](const tbb::blocked_range<size_t>& range) {
        for (size_t row = range.begin(); row < range.end(); ++row)
          row_ptrs[row] = static_cast<gko_index>(A.m_row_pointers[row]);
      }
    );
    tbb::parallel_for(tbb::blocked_range<size_t>(0, A.m_nnz, vector_grain),
      [&](const tbb::blocked_range<size_t>& range) {
        for (size_t entry = range.begin(); entry < range.end(); ++entry)
          col_idxs[entry] = static_cast<gko_index>(A.m_col_indices[entry]);
      }
    );

    std::shared_ptr<const gko_csr> gko_matrix = gko_csr::create_const(
      executor, gko::dim<2>(num_rows, num_rows),
      gko::make_const_array_view(executor, A.m_nnz, A.m_vals.data()),
      gko_col_idxs.as_const_view(),
      gko_row_ptrs.as_const_view()
    );

    // Rows are already sorted, so Ginkgo can skip sorting them.
    auto factors = gko::factorization::ParIlut<T, gko_index>::build()
                     .with_iterations(static_cast<gko::size_type>(prm.iterations))
                     .with_fill_in_limit(prm.fill_in_limit)
                     .with_approximate_select(prm.approximate_select)
                     .with_skip_sorting(true)
                     .on(executor)
                     ->generate(gko_matrix);

    // L has a unit diagonal, so only U's diagonal is kept. inverse_diagonal holds the
    // pivots until the loop below inverts them.
    auto inverse_diagonal = std::make_shared<std::vector<T>>(num_rows, T(0));
    auto L = off_diagonal(*factors->get_l_factor(), nullptr);
    auto U = off_diagonal(*factors->get_u_factor(), inverse_diagonal->data());

    for (size_t row = 0; row < num_rows; ++row) {
      const T pivot = (*inverse_diagonal)[row];
      // A pivot missing from U stays 0 and is caught here too.
      if (pivot == T(0) || !std::isfinite(pivot))
        throw std::runtime_error("parilut: zero or non-finite pivot in row " + std::to_string(row));
      (*inverse_diagonal)[row] = T(1) / pivot;
    }
    m_nnz = L->m_nnz + U->m_nnz + num_rows;
    m_solver = std::make_shared<ilu_solve_direct<T>>(L, U, inverse_diagonal);
  }

  /// Copies a Ginkgo factor into CSR without its diagonal. The diagonal values are written
  /// to `diagonal_out` unless it is null.
  static std::shared_ptr<csr::CSRMatrix<T>> off_diagonal(const gko_csr& factor, T* diagonal_out) {
    const size_t num_rows = factor.get_size()[0];
    const gko_index* const row_ptrs = factor.get_const_row_ptrs();
    const gko_index* const col_idxs = factor.get_const_col_idxs();
    const T* const values = factor.get_const_values();

    auto result = std::make_shared<csr::CSRMatrix<T>>();
    result->m_rows = result->m_cols = num_rows;
    result->m_row_pointers.resize(num_rows + 1, 0);

    // First pass: count the off-diagonal entries of each row.
    tbb::parallel_for(tbb::blocked_range<size_t>(0, num_rows, row_grain),
      [&](const tbb::blocked_range<size_t>& range) {
        for (size_t row = range.begin(); row < range.end(); ++row) {
          size_t num_off_diagonal = 0;
          for (gko_index entry = row_ptrs[row]; entry < row_ptrs[row + 1]; ++entry)
            num_off_diagonal += static_cast<size_t>(col_idxs[entry]) != row;
          result->m_row_pointers[row + 1] = num_off_diagonal;
        }
      }
    );
    result->m_nnz = result->scanRowSize();
    result->m_col_indices.resize(result->m_nnz);
    result->m_vals.resize(result->m_nnz);

    // Second pass: copy the off-diagonal entries and pick out the diagonal.
    tbb::parallel_for(tbb::blocked_range<size_t>(0, num_rows, row_grain),
      [&](const tbb::blocked_range<size_t>& range) {
        for (size_t row = range.begin(); row < range.end(); ++row) {
          size_t output_entry = result->m_row_pointers[row];
          for (gko_index entry = row_ptrs[row]; entry < row_ptrs[row + 1]; ++entry) {
            if (static_cast<size_t>(col_idxs[entry]) != row) {
              result->m_col_indices[output_entry] = static_cast<csr::index_t>(col_idxs[entry]);
              result->m_vals[output_entry++] = values[entry];
            } else if (diagonal_out) {
              diagonal_out[row] = values[entry];
            }
          }
        }
      }
    );
    return result;
  }
};
