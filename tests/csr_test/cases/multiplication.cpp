#include "sam_hpc/core/CSRMatrix.hpp"
#include "sam_hpc/core/linearAlgebra.hpp"
#include "testlib.hpp"
#include "helpers.hpp"

/// Compare 5000 random sparse matrix-vector products with a dense reference.
void testVectorMultiplication() {
  for (int N = 0; N < 5e3; ++N) {
    std::cout << "\rvector multiplication...#" << N + 1 << std::flush;

    size_t rows = rand() % 16 + 1;
    size_t cols = rand() % 16 + 1;

    std::vector<int> vec = generateRandomVector<int>(cols);
    std::vector<std::vector<int>> classicMatrix = generateRandomMatrix<int>(rows, cols);
    std::vector<int> result(rows);
    csr::CSRMatrix<int> sparseMatrix(classicMatrix);

    std::vector<int> manualResult = multiplyMatrixByVector(classicMatrix, vec);

    spmv(1, sparseMatrix, vec, 0, result);

    assertEquals(manualResult, result, "Incorrect matrix-vector multiplication result");
  }

  std::cout << " OK" << std::endl;
}
