#include <cmath>
#include <vector>

#include "sam_hpc/core/CSRMatrix.hpp"
#include "sam_hpc/core/linearAlgebra.hpp"
#include "sam_hpc/precond/ilut.hpp"
#include "testlib.hpp"

namespace {

// Build an upwinded convection-diffusion matrix on a k x k grid.
csr::CSRMatrix<double> convection_diffusion(size_t k, double c) {
	std::vector<size_t> ptr{0}, col;
	std::vector<double> val;
	for (size_t i = 0; i < k; ++i) {
		for (size_t j = 0; j < k; ++j) {
			const size_t r = i * k + j;
			if (i > 0) {
				col.push_back(r - k);
				val.push_back(-1.0);
			}
			if (j > 0) {
				col.push_back(r - 1);
				val.push_back(-1.0 - c);
			}
			col.push_back(r);
			val.push_back(4.0 + c);
			if (j + 1 < k) { 
				col.push_back(r + 1);
				val.push_back(-1.0);
			}
			if (i + 1 < k) { 
				col.push_back(r + k); 
				val.push_back(-1.0); 
			}
			ptr.push_back(col.size());
		}
	}
	const size_t n = k * k;
	return csr::CSRMatrix<double>(n, n, std::move(val), std::move(ptr), std::move(col));
}

double max_rel_diff(const std::vector<double>& a, const std::vector<double>& b) {
	double num = 0, den = 0;
	for (size_t i = 0; i < a.size(); ++i) {
		num = std::max(num, std::abs(a[i] - b[i]));
		den = std::max(den, std::abs(b[i]));
	}
	return num / den;
}

}

// Eigen's own ILUT solve of b, as an independent reference for our CSR apply.
std::vector<double> eigen_ilut_solve(const csr::CSRMatrix<double>& A, const ilut<double>::params& prm,
                                     const std::vector<double>& b) {
	std::vector<int> ptr(A.m_row_pointers.begin(), A.m_row_pointers.end());
	std::vector<int> col(A.m_col_indices.begin(), A.m_col_indices.end());
	Eigen::Map<const Eigen::SparseMatrix<double, Eigen::RowMajor>> EA(
		static_cast<int>(A.m_rows), static_cast<int>(A.m_cols), static_cast<int>(A.m_nnz),
		ptr.data(), col.data(), A.m_vals.data());
	Eigen::IncompleteLUT<double> ilu;
	ilu.setDroptol(prm.droptol);
	ilu.setFillfactor(prm.fill_factor);
	ilu.compute(EA);
	std::vector<double> x(b.size());
	Eigen::Map<Eigen::VectorXd>(x.data(), x.size()) =
		ilu.solve(Eigen::Map<const Eigen::VectorXd>(b.data(), b.size()));
	return x;
}

std::vector<double> test_rhs(size_t n) {
	std::vector<double> b(n);
	for (size_t i = 0; i < n; ++i)
		b[i] = std::sin(0.7 * static_cast<double>(i)) + 0.1;
	return b;
}

// Our CSR apply must match Eigen's solve, including the aliased form x = P x.
void test_ilut_matches_eigen() {
	std::cout << "ILUT apply vs Eigen's solve..." << std::flush;
	const auto A = convection_diffusion(40, 2.0);
	const size_t n = A.m_rows;

	ilut<double>::params prm;
	prm.droptol = 1e-3;
	prm.fill_factor = 5;
	ilut<double> P(A, prm);

	const std::vector<double> b = test_rhs(n);
	const std::vector<double> x_eigen = eigen_ilut_solve(A, prm, b);

	std::vector<double> x(n);
	P.apply(b, x);
	assertTrueMsg(max_rel_diff(x, x_eigen) < 1e-12,
								"ILUT apply differs from Eigen's solve: " + std::to_string(max_rel_diff(x, x_eigen)));

	// GMRES applies the preconditioner in place.
	std::vector<double> y = b;
	P.apply(y, y);
	assertTrueMsg(max_rel_diff(y, x_eigen) < 1e-12, "Aliased ILUT apply differs from Eigen's solve");
	std::cout << "OK" << std::endl;
}

// With droptol 0 and fill to spare nothing is dropped, so ILUT is an exact LU and apply solves A x = b.
void test_ilut_exact_is_direct_solve() {
	std::cout << "ILUT without dropping solves A x = b..." << std::flush;
	const auto A = convection_diffusion(10, 2.0);
	const size_t n = A.m_rows;

	ilut<double>::params prm;
	prm.droptol = 0.0;
	prm.fill_factor = static_cast<int>(n);
	ilut<double> P(A, prm);

	const std::vector<double> b = test_rhs(n);
	std::vector<double> x(n), Ax(n);
	P.apply(b, x);
	spmv(1.0, A, x, 0.0, Ax);
	assertTrueMsg(max_rel_diff(Ax, b) < 1e-12,
								"Exact ILUT does not solve A x = b: " + std::to_string(max_rel_diff(Ax, b)));
	std::cout << "OK" << std::endl;
}
