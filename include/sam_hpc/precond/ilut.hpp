#pragma once

#include <cassert>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <eigen3/Eigen/Sparse>
#include <tbb/enumerable_thread_specific.h>
#include "sam_hpc/core/CSRMatrix.hpp"
#include "sam_hpc/precond/ilu_solve.hpp"
#include "sam_hpc/util/parallel.hpp"

namespace ilut_detail {

/// Expose protected members of Eigen::IncompleteLUT.
template <typename T>
struct IncompleteLUTAccess : Eigen::IncompleteLUT<T> {
  const typename Eigen::IncompleteLUT<T>::FactorType& factor() const { return this->m_lu; }
  const auto& perm() const { return this->m_P.indices(); }
  const auto& perm_inv() const { return this->m_Pinv.indices(); }
};

} // namespace ilut_detail

/// ILUT(fill_factor, droptol) preconditioner. Eigen computes the factor, which is copied into
/// CSR and applied by ilu_solve_direct. Eigen's own copy is freed after construction.
template<typename T>
struct ilut {
  struct params {
    /// Drop tolerance. U uses a row-scaled threshold; L uses an absolute threshold.
    T droptol;

    /// Maximum fill factor used by Eigen to limit entries retained per row.
    int fill_factor;

    params() : droptol(1e-3), fill_factor(3) {}
  } prm;

private:
  size_t m_matrix_size;
  size_t m_nnz = 0;

  // Eigen factors a fill-reducing permutation of A: gather with m_perm, scatter with m_perm_inv.
  std::vector<size_t> m_perm;
  std::vector<size_t> m_perm_inv;
  std::shared_ptr<ilu_solve_direct<T>> m_solver;
  mutable tbb::enumerable_thread_specific<std::vector<T>> m_work;

  /// Splits Eigen's factor into strictly lower L, strictly upper U and the inverse diagonal of U.
  void extract_factor(const ilut_detail::IncompleteLUTAccess<T>& ilu) {
    const auto& lu = ilu.factor();
    const size_t n = m_matrix_size;
    std::vector<size_t> lp{0}, lc, up{0}, uc;
    std::vector<T> lv, uv;
    auto D = std::make_shared<std::vector<T>>(n, T(1));
    lc.reserve(lu.nonZeros() / 2);
    lv.reserve(lu.nonZeros() / 2);
    uc.reserve(lu.nonZeros() / 2);
    uv.reserve(lu.nonZeros() / 2);

    for (size_t i = 0; i < n; ++i) {
      bool has_diag = false;
      for (typename Eigen::IncompleteLUT<T>::FactorType::InnerIterator it(lu, i); it; ++it) {
        const size_t c = static_cast<size_t>(it.index());
        if (c < i) {
          lc.push_back(c);
          lv.push_back(it.value());
        } else if (c > i) {
          uc.push_back(c);
          uv.push_back(it.value());
        } else {
          (*D)[i] = T(1) / it.value();
          has_diag = true;
        }
      }
      assert(has_diag && "Eigen ILUT factor row without a diagonal entry.");
      (void)has_diag; // prevent unused variable warning when asserts are disabled
      lp.push_back(lc.size());
      up.push_back(uc.size());
    }

    auto L = std::make_shared<csr::CSRMatrix<T>>(n, n, std::move(lv), std::move(lp), std::move(lc));
    auto U = std::make_shared<csr::CSRMatrix<T>>(n, n, std::move(uv), std::move(up), std::move(uc));
    L->sortRows();
    U->sortRows();

    m_nnz = L->m_nnz + U->m_nnz + n;

    const auto& p = ilu.perm();
    const auto& pinv = ilu.perm_inv();
    m_perm.assign(p.data(), p.data() + n);
    m_perm_inv.assign(pinv.data(), pinv.data() + n);

    m_solver = std::make_shared<ilu_solve_direct<T>>(L, U, D);
  }

public:
  /// Factors A. Throws std::runtime_error if Eigen reports failure.
  /// @param A Square matrix with sorted CSR rows. Dimensions and nonzero count must fit
  ///        in Eigen's `int` index type. A is viewed only during construction.
  ilut(const csr::CSRMatrix<T> &A, const params &prm) : prm(prm), m_matrix_size(A.m_rows) {
    // Eigen reserves about n * (fill + 1) entries with int indices; check for overflows.
    if (A.m_rows > 0) {
      const long long n = static_cast<long long>(A.m_rows);
      long long fill_in = static_cast<long long>(A.m_nnz) * prm.fill_factor / n + 1;
      if (fill_in > n)
        fill_in = n;
      const long long reserve = n * (fill_in / 2 + fill_in / 2 + 1);
      if (reserve > std::numeric_limits<int>::max()) {
        const long long max_fill = (std::numeric_limits<int>::max() / n - 1) * n /
                                   static_cast<long long>(A.m_nnz);
        throw std::invalid_argument(
          "ilut: fill factor " + std::to_string(prm.fill_factor) + " makes Eigen reserve " +
          std::to_string(reserve) + " entries, past its int index limit; use a fill factor <= " +
          std::to_string(max_fill) + " for this matrix");
      }
    }

    std::vector<int> row_ptr(A.m_row_pointers.begin(), A.m_row_pointers.end());
    std::vector<int> col_ind(A.m_col_indices.begin(), A.m_col_indices.end());
    Eigen::Map<const Eigen::SparseMatrix<T, Eigen::RowMajor>> eigen_A(
      static_cast<int>(A.m_rows), static_cast<int>(A.m_cols), static_cast<int>(A.m_nnz),
      row_ptr.data(), col_ind.data(), const_cast<T*>(A.m_vals.data()));

    ilut_detail::IncompleteLUTAccess<T> ilu;
    ilu.setDroptol(prm.droptol);
    ilu.setFillfactor(prm.fill_factor);
    ilu.analyzePattern(eigen_A);
    ilu.factorize(eigen_A);

    if (ilu.info() != Eigen::Success)
      throw std::runtime_error("Eigen ILUT factorization failed.");

    extract_factor(ilu);
  }

  /// Nonzeros of L + U, counting the diagonal once.
  size_t nnz() const { return m_nnz; }

  /// Applies the incomplete-factor solve: `x = M^{-1} * rhs`.
  void apply(const std::vector<T> &rhs, std::vector<T> &x) const {
    const size_t n = m_matrix_size;
    std::vector<T>& y = m_work.local();
    y.resize(n);
    tbb::parallel_for(tbb::blocked_range<size_t>(0, n, vector_grain),
      [&](const tbb::blocked_range<size_t>& r) {
        for (size_t j = r.begin(); j < r.end(); ++j)
          y[j] = rhs[m_perm[j]];
      }
    );
    m_solver->solve(y);
    tbb::parallel_for(tbb::blocked_range<size_t>(0, n, vector_grain),
      [&](const tbb::blocked_range<size_t>& r) {
        for (size_t j = r.begin(); j < r.end(); ++j)
          x[j] = y[m_perm_inv[j]];
      }
    );
  }
};
