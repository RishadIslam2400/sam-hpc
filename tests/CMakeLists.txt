# Unit tests use checked-in fixtures under tests/data and are registered with ctest.
# Both data paths include a trailing slash for direct filename concatenation:
# SAM_TEST_DATA_DIR points to the checked-in fixtures; SAM_DATA_DIR points to the
# full matrix-data cache. Shared test helpers are in tests/utils.
function(sam_add_test name source)
	sam_add_executable(${name} ${source})
	target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/utils)
	target_compile_definitions(${name} PRIVATE
		SAM_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data/"
		SAM_DATA_DIR="${SAM_DATA_DIR}/")
	add_test(NAME ${name} COMMAND ${name})
endfunction()

sam_add_test(csr_test    csr_test/run_csr_tests.cpp)
sam_add_test(qr_test     qr_test/run_qr_tests.cpp)
sam_add_test(sam_test    sam_test/run_sam_tests.cpp)
sam_add_test(solver_test solver_test/run_solver_tests.cpp)

if(TARGET sam_hpc_ginkgo)
	sam_add_test(parilut_test parilut_test/run_parilut_tests.cpp)
	target_link_libraries(parilut_test PRIVATE sam_hpc_ginkgo)
endif()
