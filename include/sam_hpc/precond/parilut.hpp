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

/// Sets the OpenMP thread count for one scope. If a ThreadPinner is alive, OpenMP thread i is
/// bound to the pinner's core i; otherwise all of them would inherit the main thread's core.
class omp_scope {
public:
  explicit omp_scope(int threads) : m_previous(omp_get_max_threads()) {
    omp_set_num_threads(threads);
    const std::vector<int>& cores = ThreadPinner::active_cores();
    if (cores.empty())
      return;
    #pragma omp parallel
    {
      // Thread 0 is the calling thread, which the pinner has already bound.
      const int id = omp_get_thread_num();
      if (id > 0)
        ThreadPinner::bind(cores[id % cores.size()]);
    }
  }
  ~omp_scope() { omp_set_num_threads(m_previous); }

  omp_scope(const omp_scope&) = delete;
  omp_scope& operator=(const omp_scope&) = delete;

private:
  int m_previous;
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

  /// Factors A with `num_threads` OpenMP threads.
  /// @param A Square matrix with sorted CSR rows. It is only read during construction.
  /// Throws std::invalid_argument on bad input, std::runtime_error on a zero or non-finite
  /// pivot, and gko::OverflowError if an intermediate product exceeds 32-bit indices.
  parilut(const csr::CSRMatrix<T>& A, const params& prm) : prm(prm), m_matrix_size(A.m_rows) {
    if (A.m_rows != A.m_cols)
      throw std::invalid_argument("parilut: the matrix must be square");
    if (prm.iterations < 0 || !(prm.fill_in_limit > 0.0))
      throw std::invalid_argument("parilut: need iterations >= 0 and fill_in_limit > 0");
    if (static_cast<double>(A.m_nnz) * std::max(1.0, prm.fill_in_limit) >
        static_cast<double>(std::numeric_limits<gko_index>::max()))
      throw std::invalid_argument("parilut: fill_in_limit " + std::to_string(prm.fill_in_limit) +
                                  " exceeds the 32-bit index range for this matrix");

    const parilut_detail::omp_scope threads(std::max(1, num_threads));
    factorize(A);
  }

  /// Applies the incomplete-factor solve: `x = (L U)^{-1} * rhs`. x may alias rhs.
  void apply(const std::vector<T>& rhs, std::vector<T>& x) const {
    if (&x != &rhs) {
      tbb::parallel_for(tbb::blocked_range<size_t>(0, m_matrix_size, vector_grain),
        [&](const tbb::blocked_range<size_t>& r) {
          std::copy(rhs.begin() + r.begin(), rhs.begin() + r.end(), x.begin() + r.begin());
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

  size_t m_matrix_size;
  size_t m_nnz = 0;
  std::shared_ptr<ilu_solve_direct<T>> m_solver;

  void factorize(const csr::CSRMatrix<T>& A) {
    const size_t n = m_matrix_size;
    auto exec = gko::OmpExecutor::create();

    // Ginkgo needs signed 32-bit indices. The values are only viewed.
    gko::array<gko_index> row_ptrs(exec, n + 1);
    gko::array<gko_index> col_idxs(exec, A.m_nnz);
    gko_index* const rp = row_ptrs.get_data();
    gko_index* const ci = col_idxs.get_data();
    tbb::parallel_for(tbb::blocked_range<size_t>(0, n + 1, vector_grain),
      [&](const tbb::blocked_range<size_t>& r) {
        for (size_t i = r.begin(); i < r.end(); ++i)
          rp[i] = static_cast<gko_index>(A.m_row_pointers[i]);
      }
    );
    tbb::parallel_for(tbb::blocked_range<size_t>(0, A.m_nnz, vector_grain),
      [&](const tbb::blocked_range<size_t>& r) {
        for (size_t k = r.begin(); k < r.end(); ++k)
          ci[k] = static_cast<gko_index>(A.m_col_indices[k]);
      }
    );

    std::shared_ptr<const gko_csr> gko_A = gko_csr::create_const(
      exec, gko::dim<2>(n, n), gko::make_const_array_view(exec, A.m_nnz, A.m_vals.data()),
      col_idxs.as_const_view(),
      row_ptrs.as_const_view());

    auto factors = gko::factorization::ParIlut<T, gko_index>::build()
                     .with_iterations(static_cast<gko::size_type>(prm.iterations))
                     .with_fill_in_limit(prm.fill_in_limit)
                     .with_approximate_select(prm.approximate_select)
                     .with_skip_sorting(true)
                     .on(exec)
                     ->generate(gko_A);

    auto D = std::make_shared<std::vector<T>>(n, T(0));
    auto L = off_diagonal(*factors->get_l_factor(), nullptr);
    auto U = off_diagonal(*factors->get_u_factor(), D->data());

    for (size_t i = 0; i < n; ++i) {
      const T pivot = (*D)[i];
      if (pivot == T(0) || !std::isfinite(pivot))
        throw std::runtime_error("parilut: zero or non-finite pivot in row " + std::to_string(i));
      (*D)[i] = T(1) / pivot;
    }
    m_nnz = L->m_nnz + U->m_nnz + n;
    m_solver = std::make_shared<ilu_solve_direct<T>>(L, U, D);
  }

  /// Copies a factor without its diagonal, which goes to `diag` unless that is null.
  static std::shared_ptr<csr::CSRMatrix<T>> off_diagonal(const gko_csr& factor, T* diag) {
    const size_t n = factor.get_size()[0];
    const gko_index* const rp = factor.get_const_row_ptrs();
    const gko_index* const ci = factor.get_const_col_idxs();
    const T* const v = factor.get_const_values();

    auto out = std::make_shared<csr::CSRMatrix<T>>();
    out->m_rows = out->m_cols = n;
    out->m_row_pointers.resize(n + 1, 0);
    tbb::parallel_for(tbb::blocked_range<size_t>(0, n, row_grain),
      [&](const tbb::blocked_range<size_t>& r) {
        for (size_t i = r.begin(); i < r.end(); ++i) {
          size_t count = 0;
          for (gko_index k = rp[i]; k < rp[i + 1]; ++k)
            count += static_cast<size_t>(ci[k]) != i;
          out->m_row_pointers[i + 1] = count;
        }
      }
    );
    out->m_nnz = out->scanRowSize();
    out->m_col_indices.resize(out->m_nnz);
    out->m_vals.resize(out->m_nnz);
    tbb::parallel_for(tbb::blocked_range<size_t>(0, n, row_grain),
      [&](const tbb::blocked_range<size_t>& r) {
        for (size_t i = r.begin(); i < r.end(); ++i) {
          size_t dst = out->m_row_pointers[i];
          for (gko_index k = rp[i]; k < rp[i + 1]; ++k) {
            if (static_cast<size_t>(ci[k]) != i) {
              out->m_col_indices[dst] = static_cast<csr::index_t>(ci[k]);
              out->m_vals[dst++] = v[k];
            } else if (diag) {
              diag[i] = v[k];
            }
          }
        }
      }
    );
    return out;
  }
};
