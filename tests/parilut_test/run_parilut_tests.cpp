#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <string>
#include <vector>

#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/solver/triangular.hpp>

#include "sam_hpc/core/CSRMatrix.hpp"
#include "sam_hpc/core/linearAlgebra.hpp"
#include "sam_hpc/krylov/gmres.hpp"
#include "sam_hpc/precond/parilut.hpp"
#include "testlib.hpp"

namespace {

// Upwinded convection-diffusion on a k x k grid: nonsymmetric, sorted rows.
csr::CSRMatrix<double> convection_diffusion(size_t k, double c) {
	std::vector<size_t> ptr{0}, col;
	std::vector<double> val;
	const auto add = [&](size_t j, double v) { col.push_back(j); val.push_back(v); };
	for (size_t i = 0; i < k; ++i) {
		for (size_t j = 0; j < k; ++j) {
			const size_t r = i * k + j;
			if (i > 0) add(r - k, -1.0);
			if (j > 0) add(r - 1, -1.0 - c);
			add(r, 4.0 + c);
			if (j + 1 < k) add(r + 1, -1.0);
			if (i + 1 < k) add(r + k, -1.0);
			ptr.push_back(col.size());
		}
	}
	return csr::CSRMatrix<double>(k * k, k * k, val, ptr, col);
}

std::vector<double> test_rhs(size_t n) {
	std::vector<double> b(n);
	for (size_t i = 0; i < n; ++i)
		b[i] = std::sin(0.7 * static_cast<double>(i)) + 0.1;
	return b;
}

double max_rel_diff(const std::vector<double>& a, const std::vector<double>& b) {
	double num = 0, den = 0;
	for (size_t i = 0; i < a.size(); ++i) {
		num = std::max(num, std::abs(a[i] - b[i]));
		den = std::max(den, std::abs(b[i]));
	}
	return num / den;
}

size_t gmres_iterations(const csr::CSRMatrix<double>& A, const parilut<double>& P) {
	const std::vector<double> b = test_rhs(A.m_rows);
	std::vector<double> x(A.m_rows, 0.0), Ax(A.m_rows);
	GMRES<double> solver(A.m_rows);
	const auto [iters, error] = solver.solve(A, P, b, x);
	spmv(1.0, A, x, 0.0, Ax);
	assertTrueMsg(max_rel_diff(Ax, b) < 1e-6, "GMRES with ParILUT did not solve A x = b");
	return iters;
}

// ParILUT of a tridiagonal matrix is its exact LU, so apply must solve A x = b. This checks
// the factor copy, the pivots and the solve order against a known answer.
void test_exact_on_tridiagonal() {
	std::cout << "ParILUT on a tridiagonal matrix solves A x = b..." << std::flush;
	const size_t n = 200;
	std::vector<size_t> ptr{0}, col;
	std::vector<double> val;
	for (size_t i = 0; i < n; ++i) {
		if (i > 0) { col.push_back(i - 1); val.push_back(-1.5); }
		col.push_back(i); val.push_back(4.0);
		if (i + 1 < n) { col.push_back(i + 1); val.push_back(-0.5); }
		ptr.push_back(col.size());
	}
	const csr::CSRMatrix<double> A(n, n, val, ptr, col);

	parilut<double>::params prm;
	prm.iterations = 50;
	const parilut<double> P(A, prm);
	const std::vector<double> b = test_rhs(n);
	std::vector<double> x(n), Ax(n);
	P.apply(b, x);
	spmv(1.0, A, x, 0.0, Ax);
	assertTrueMsg(max_rel_diff(Ax, b) < 1e-10, "Residual " + std::to_string(max_rel_diff(Ax, b)));

	// GMRES applies the preconditioner in place.
	std::vector<double> y = b;
	P.apply(y, y);
	assertTrueMsg(y == x, "Aliased apply differs");
	std::cout << "OK" << std::endl;
}

// Our apply against Ginkgo's own triangular solves. One thread, so that two factorizations agree.
void test_matches_ginkgo() {
	std::cout << "ParILUT apply vs Ginkgo's triangular solves..." << std::flush;
	const auto A = convection_diffusion(40, 2.0);
	const size_t n = A.m_rows;
	const int saved = num_threads;
	num_threads = 1;
	const parilut<double> P(A, {});
	const std::vector<double> b = test_rhs(n);
	std::vector<double> x(n);
	P.apply(b, x);

	using mtx = gko::matrix::Csr<double, int>;
	using vec = gko::matrix::Dense<double>;
	const parilut_detail::omp_scope threads(1);
	auto exec = gko::OmpExecutor::create();
	gko::matrix_data<double, int> data(gko::dim<2>(n, n));
	for (size_t i = 0; i < n; ++i)
		for (size_t k = A.m_row_pointers[i]; k < A.m_row_pointers[i + 1]; ++k)
			data.nonzeros.emplace_back(int(i), int(A.m_col_indices[k]), A.m_vals[k]);
	auto gA = gko::share(mtx::create(exec));
	gA->read(data);
	auto f = gko::factorization::ParIlut<double, int>::build().on(exec)->generate(gA);
	auto gb = vec::create(exec, gko::dim<2>(n, 1));
	auto y = vec::create(exec, gko::dim<2>(n, 1));
	auto gx = vec::create(exec, gko::dim<2>(n, 1));
	for (size_t i = 0; i < n; ++i)
		gb->at(i, 0) = b[i];
	y->fill(0.0);
	gx->fill(0.0);
	gko::solver::LowerTrs<double, int>::build().on(exec)->generate(f->get_l_factor())->apply(gb, y);
	gko::solver::UpperTrs<double, int>::build().on(exec)->generate(f->get_u_factor())->apply(y, gx);
	num_threads = saved;

	std::vector<double> ref(n);
	for (size_t i = 0; i < n; ++i)
		ref[i] = gx->at(i, 0);
	assertTrueMsg(max_rel_diff(x, ref) < 1e-12, "Difference " + std::to_string(max_rel_diff(x, ref)));
	assertTrueMsg(P.nnz() == f->get_l_factor()->get_num_stored_elements() +
	                         f->get_u_factor()->get_num_stored_elements() - n, "Wrong nnz()");
	std::cout << "OK" << std::endl;
}

// More fill must give larger factors and fewer iterations, at one and at several threads.
void test_gmres_and_fill() {
	std::cout << "GMRES with ParILUT..." << std::flush;
	const auto A = convection_diffusion(60, 2.0);
	const int saved = num_threads;
	for (const int threads : {1, 8}) {
		num_threads = threads;
		parilut<double>::params prm;
		prm.fill_in_limit = 1.0;
		const parilut<double> low(A, prm);
		prm.fill_in_limit = 4.0;
		const parilut<double> high(A, prm);
		const size_t it_low = gmres_iterations(A, low), it_high = gmres_iterations(A, high);
		std::cout << " " << threads << " thr: " << it_low << " -> " << it_high << " iters," << std::flush;
		assertTrueMsg(high.nnz() > low.nnz(), "fill_in_limit has no effect on the factors");
		assertTrueMsg(it_high < it_low, "More fill did not reduce the iteration count");
	}
	num_threads = saved;
	std::cout << " OK" << std::endl;
}

// Under a ThreadPinner the OpenMP workers must land on distinct cores, and the caller's
// OpenMP thread count must be restored.
void test_openmp_threads_are_pinned() {
	std::cout << "ParILUT OpenMP threads under ThreadPinner..." << std::flush;
	std::vector<int> cpu;
	int cores = 0;
	std::thread([&] {  // A separate thread, so that this process's main thread stays unbound.
		const ThreadPinner pin;
		cores = pin.cores();
		const int threads = std::min(cores, 8), before = omp_get_max_threads();
		cpu.assign(threads, -1);
		{
			const parilut_detail::omp_scope scope(threads);
			#pragma omp parallel
			cpu[omp_get_thread_num()] = sched_getcpu();
		}
		assertTrueMsg(omp_get_max_threads() == before, "OpenMP thread count not restored");
	}).join();
	std::sort(cpu.begin(), cpu.end());
	assertTrueMsg(cpu.front() >= 0 && std::adjacent_find(cpu.begin(), cpu.end()) == cpu.end(),
	              "Two OpenMP threads share a core");
	std::cout << " " << cpu.size() << " threads on distinct cores, OK" << std::endl;
}

void test_bad_input_throws() {
	std::cout << "ParILUT rejects bad input..." << std::flush;
	const auto throws = [](const csr::CSRMatrix<double>& A, const parilut<double>::params& prm) {
		try { parilut<double> P(A, prm); } catch (const std::exception&) { return true; }
		return false;
	};
	const csr::CSRMatrix<double> rect(1, 2, std::vector<double>{1.0}, {0, 1}, {0});
	assertTrueMsg(throws(rect, {}), "Accepted a rectangular matrix");
	parilut<double>::params prm;
	prm.fill_in_limit = 0.0;
	assertTrueMsg(throws(convection_diffusion(4, 1.0), prm), "Accepted fill_in_limit = 0");
	const csr::CSRMatrix<double> singular(2, 2, std::vector<double>{1, 1, 1, 1}, {0, 2, 4}, {0, 1, 0, 1});
	assertTrueMsg(throws(singular, {}), "Accepted a zero pivot");
	std::cout << "OK" << std::endl;
}

} // namespace

int main() {
	test_exact_on_tridiagonal();
	test_matches_ginkgo();
	test_gmres_and_fill();
	test_openmp_threads_are_pinned();
	test_bad_input_throws();
}
