#include "cases/test_gmres.cpp"
#include "cases/test_gmres_sam.cpp"
#include "cases/test_ilut.cpp"

int main() {
	std::cout << "Running GMRES solver test..." << std::endl;
	test_gmres_no_precond();
	test_gmres_ilut_right();
	test_gmres_ilut_left();
	test_gmres_restart();
	test_gmres_left_tolerance_scale();
	test_gmres_happy_breakdown();

	std::cout << "\nRunning GMRES + SAM map solver test..." << std::endl;
	test_gmres_sam_right();
	test_gmres_sam_left();
	test_gmres_sam_rightmap_right();
	test_gmres_sam_rightmap_left();
	test_gmres_sam_both_sides_agree();
	test_gmres_sam_restart();
	test_gmres_sam_zero_rhs();
	test_gmres_sam_ns_search_zero_rhs();

	std::cout << "\nRunning ILUT test..." << std::endl;
	test_ilut_matches_eigen();
	test_ilut_exact_is_direct_solve();
}