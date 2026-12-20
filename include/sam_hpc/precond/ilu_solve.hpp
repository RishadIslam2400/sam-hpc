#pragma once

#include <memory>
#include <vector>

#include "sam_hpc/core/CSRMatrix.hpp"

/// Exact ILU triangular solve by serial forward and backward substitution, in place.
template <typename T>
class ilu_solve_direct {
public:
  /// @param L Strictly lower factor (unit diagonal implied).
  /// @param U Strictly upper factor.
  /// @param D Inverse of U's diagonal.
  ilu_solve_direct(std::shared_ptr<csr::CSRMatrix<T>> L,
                   std::shared_ptr<csr::CSRMatrix<T>> U,
                   std::shared_ptr<std::vector<T>> D)
    : L(std::move(L)), U(std::move(U)), D(std::move(D)) {}

  /// Overwrites x with `(L U)^{-1} x`.
  void solve(std::vector<T>& x) const {
    const csr::CSRMatrix<T>& l = *L;
    const csr::CSRMatrix<T>& u = *U;
    const std::vector<T>& d = *D;
    const size_t n = l.m_rows;

    for (size_t i = 0; i < n; ++i)
      for (size_t j = l.m_row_pointers[i], e = l.m_row_pointers[i + 1]; j < e; ++j)
        x[i] -= l.m_vals[j] * x[l.m_col_indices[j]];

    for (size_t i = n; i-- > 0;) {
      for (size_t j = u.m_row_pointers[i], e = u.m_row_pointers[i + 1]; j < e; ++j)
        x[i] -= u.m_vals[j] * x[u.m_col_indices[j]];
      x[i] = d[i] * x[i];
    }
  }

private:
  std::shared_ptr<csr::CSRMatrix<T>> L;
  std::shared_ptr<csr::CSRMatrix<T>> U;
  std::shared_ptr<std::vector<T>> D;
};