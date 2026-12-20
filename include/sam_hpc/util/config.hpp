#pragma once

#include <cstdlib>
#include <getopt.h>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "sam_hpc/util/parallel.hpp"

/// Command-line configuration shared by the benchmarks.
struct config_t {
  std::string name;        // Experiment label (-n).
  std::string matrix_dir;  // Matrix directory (-x).
  std::string rhs_dir;     // Right-hand-side directory (-y).
  int iters;               // Maximum repetitions per measurement (-k).
  int threads;             // Thread count (-t).
  int target_idx;          // Target matrix index (-a).
  int source_idx;          // Source matrix index (-b).
  std::string patterns;    // Comma-separated pattern names, or "all" (-p).
  std::string variant;     // Pattern variant: source or union (-u).
  std::string map_side;    // Map formulation: left or right (-m).
  int last_idx;            // Last source index of a sequence (-c).
  std::string modes;       // Comma-separated update modes, or "all" (-r).
  int period;              // Recompute period of the periodic mode, in steps (-R).
  std::string offsets;     // Stencils (-o).

  // Pattern parameters.
  std::string global_list;
  std::string column_list;
  std::string fixed_list;    
  int level;

  // Solver and preconditioner.
  std::string precond;       // ilut | parilut
  int ilut_fill;             // fill factor of the ILUT preconditioner
  double ilut_droptol;       // drop tolerance of the ILUT preconditioner
  int parilut_sweeps;        // fixed-point sweeps of the ParILUT preconditioner
  double parilut_fill;       // ParILUT fill limit, as a multiple of the ILU(0) nonzeros
  int gmres_restart;         // Krylov dimension M before a restart
  int gmres_maxit;           // total iteration cap
  double gmres_tol;          // relative tolerance
  std::string precond_side;  // left | right
  int solve_reps;

  config_t () {
    name = "default name";
    matrix_dir = "default path";
    rhs_dir = "default path";
    iters = 5;
    threads = 1;
    target_idx = -1;
    source_idx = -1;
    patterns = "all";
    variant = "source";
    map_side = "left";
    last_idx = -1;
    modes = "sam";
    period = 0;
    global_list = "0.3";
    column_list = "0.7,0.8,0.9";
    fixed_list = "3,5,7";
    level = 2;
    precond = "ilut";
    ilut_fill = 250;
    ilut_droptol = 1e-3;
    parilut_sweeps = 5;
    parilut_fill = 2.0;
    gmres_restart = 2000;
    gmres_maxit = 2000;
    gmres_tol = 1e-8;
    precond_side = "right";
    solve_reps = 3;
  }

  /// Prints the active configuration as comment-prefixed benchmark metadata.
  void print() {
    std::cout << "# name, matrix_dir, rhs_dir, iters, threads:\n";
    std::cout << name << ", " << matrix_dir << ", " << rhs_dir << ", " << iters << ", " << threads << std::endl;
    std::cout << "# pattern variant: " << variant << ", map side: " << map_side
              << std::endl;
    std::cout << "# patterns: " << patterns << ", modes: " << modes << ", period: " << period
              << ", last source: " << last_idx << "\n";
    if (!offsets.empty())
      std::cout << "# stencil offsets: " << offsets << "\n";
    std::cout << "# pattern values: global " << global_list << " | column " << column_list
              << " | fixed " << fixed_list << " | level "
              << level << "\n";
    if (precond == "parilut")
      std::cout << "# precond: ParILUT(sweeps " << parilut_sweeps << ", fill limit " << parilut_fill << ")";
    else
      std::cout << "# precond: ILUT(fill " << ilut_fill << ", droptol " << ilut_droptol << ")";
    std::cout << "\n# gmres: M " << gmres_restart << ", maxit " << gmres_maxit << ", tol "
              << gmres_tol << ", precond side " << precond_side << ", solve reps " << solve_reps
              << std::endl;
  }
};

/// Prints the supported command-line options.
inline void usage() {
  std::cout << "Command line options:\n"
            << "-n <string> : name of the experiment\n"
            << "-x <string> : path to the matrix directory\n"
            << "-y <string> : path to the rhs directory\n" 
            << "-k <int> : number of test iterations\n"
            << "-t : number of threads for the execution (0 = sweep, where supported)\n"
            << "-a <int> : index of the target matrix file (benchmark specific default)\n"
            << "-b <int> : index of the source matrix file (benchmark specific default)\n"
            << "-p <list> : comma separated patterns to run, or all (default all)\n"
            << "-u <name> : matrix to sparsify - source | union (default source)\n"
            << "-m <name> : map side - left (||N A_k - A_0||) | right (||A_k N - A_0||),\n"
            << "            default left; right needs transposes, see sam.hpp mapSide\n"
            << "-c <int> : last source index; sources -b..-c form the sequence (default: -b only)\n"
            << "-r <list> : update modes - sam, reuse, recompute, periodic, or all (default sam)\n"
            << "-R <int> : periodic mode recomputes the preconditioner every R steps\n"
            << "-o <list> : stencils, [name=]d,d,... separated by ';' - one StencilPattern run each\n"
            << "--global <list>     global thresholds (default 0.3)\n"
            << "--column <list>     row-relative thresholds tau (default 0.7,0.8,0.9)\n"
            << "--fixed <list>      fixed nonzeros per row lfil (default 3,5,7)\n"
            << "--level <int>       extension power S^level (default 2)\n"
            << "--precond <name>    ilut | parilut (default ilut); parilut needs a build with Ginkgo\n"
            << "--parilut-sweeps <int>, --parilut-fill <real>   ParILUT preconditioner (5, 2)\n"
            << "--ilut-fill <int>, --ilut-droptol <real>   ILUT preconditioner (250, 1e-3)\n"
            << "--gmres-restart <int>, --gmres-maxit <int>, --gmres-tol <real> (2000, 2000, 1e-8)\n"
            << "--precond-side <name>   left | right (default right)\n"
            << "--solve-reps <int>  timed GMRES solves per record (default 3)\n"
            << "-h : display help message"
            << std::endl;
}

/// Parses command-line options with getopt_long().
inline void parseargs(int argc, char** argv, config_t& cfg) {
  enum : int {
    o_global = 1000, o_column, o_fixed, o_level, o_ilut_fill, o_ilut_droptol,
    o_gmres_restart, o_gmres_maxit, o_gmres_tol, o_precond_side, o_solve_reps,
    o_precond, o_parilut_sweeps, o_parilut_fill
  };
  static const option long_opts[] = {
    {"global", required_argument, nullptr, o_global},
    {"column", required_argument, nullptr, o_column},
    {"fixed", required_argument, nullptr, o_fixed},
    {"level", required_argument, nullptr, o_level},
    {"precond", required_argument, nullptr, o_precond},
    {"parilut-sweeps", required_argument, nullptr, o_parilut_sweeps},
    {"parilut-fill", required_argument, nullptr, o_parilut_fill},
    {"ilut-fill", required_argument, nullptr, o_ilut_fill},
    {"ilut-droptol", required_argument, nullptr, o_ilut_droptol},
    {"gmres-restart", required_argument, nullptr, o_gmres_restart},
    {"gmres-maxit", required_argument, nullptr, o_gmres_maxit},
    {"gmres-tol", required_argument, nullptr, o_gmres_tol},
    {"precond-side", required_argument, nullptr, o_precond_side},
    {"solve-reps", required_argument, nullptr, o_solve_reps},
    {"help", no_argument, nullptr, 'h'},
    {nullptr, 0, nullptr, 0}};

  int opt;
  while ((opt = getopt_long(argc, argv, "n:x:y:k:t:a:b:p:u:m:c:r:R:o:h", long_opts, 
          nullptr)) != -1)
  {
    switch (opt) {
    case o_global: cfg.global_list = optarg; break;
    case o_column: cfg.column_list = optarg; break;
    case o_fixed: cfg.fixed_list = optarg; break;
    case o_level: cfg.level = atoi(optarg); break;
    case o_precond: cfg.precond = optarg; break;
    case o_parilut_sweeps: cfg.parilut_sweeps = atoi(optarg); break;
    case o_parilut_fill: cfg.parilut_fill = atof(optarg); break;
    case o_ilut_fill: cfg.ilut_fill = atoi(optarg); break;
    case o_ilut_droptol: cfg.ilut_droptol = atof(optarg); break;
    case o_gmres_restart: cfg.gmres_restart = atoi(optarg); break;
    case o_gmres_maxit: cfg.gmres_maxit = atoi(optarg); break;
    case o_gmres_tol: cfg.gmres_tol = atof(optarg); break;
    case o_precond_side: cfg.precond_side = optarg; break;
    case o_solve_reps: cfg.solve_reps = atoi(optarg); break;
    case '?':
      std::cerr << "error: unknown or incomplete option; see -h" << std::endl;
      std::exit(2);
    case 'n':
      cfg.name = std::string(optarg);
      break;
    case 'x':
      cfg.matrix_dir = std::string(optarg);
      break;
    case 'y':
      cfg.rhs_dir = std::string(optarg);
      break;
    case 'k':
      cfg.iters = atoi(optarg);
      break;
    case 't':
      cfg.threads = atoi(optarg);
      break;
    case 'a':
      cfg.target_idx = atoi(optarg);
      break;
    case 'b':
      cfg.source_idx = atoi(optarg);
      break;
    case 'p':
      cfg.patterns = std::string(optarg);
      break;
    case 'u':
      cfg.variant = std::string(optarg);
      break;
    case 'm':
      cfg.map_side = std::string(optarg);
      break;
    case 'c':
      cfg.last_idx = atoi(optarg);
      break;
    case 'r':
      cfg.modes = std::string(optarg);
      break;
    case 'R':
      cfg.period = atoi(optarg);
      break;
    case 'o':
      cfg.offsets = std::string(optarg);
      break;
    case 'h':
      usage();
      break;
    }
  }
}


/// Whether a comma-separated list selects `key`: "all", or `key` as one of its items.
inline bool list_selects(const std::string &list, const std::string &key) {
  if (list == "all")
    return true;
  std::stringstream ss(list);
  for (std::string item; std::getline(ss, item, ',');) {
    if (item == key)
      return true;
  }
  return false;
}

inline std::vector<long> parse_offsets(const std::string &s) {
  std::vector<long> out;
  std::stringstream ss(s);
  for (std::string item; std::getline(ss, item, ',');) {
    char *end = nullptr;
    const long d = std::strtol(item.c_str(), &end, 10);
    if (item.empty() || *end != '\0') {
      std::cerr << "error: stencil offset '" << item << "' is not an integer" << std::endl;
      std::exit(1);
    }
    out.push_back(d);
  }
  return out;
}
