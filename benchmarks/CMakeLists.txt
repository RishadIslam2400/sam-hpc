
# End to end: pattern + map + GMRES solve on the top_opt sequence.
sam_add_executable(pipeline_bench pipeline_bench.cpp)
if(TARGET sam_hpc_ginkgo)
	# Enables --precond parilut.
	target_link_libraries(pipeline_bench PRIVATE sam_hpc_ginkgo)
	target_compile_definitions(pipeline_bench PRIVATE SAM_HAVE_GINKGO)
endif()

# Phase-resolved timing of the SAM pipeline across a thread sweep.
sam_add_executable(phase_bench phase_bench.cpp)

# Row-cost model and measured per-thread busy time of the map.
sam_add_executable(balance_bench balance_bench.cpp)
