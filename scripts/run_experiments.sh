#!/usr/bin/env bash
# Usage:
#   scripts/run_experiments.sh [-p PROBLEMS] [-e EXPERIMENTS] [-o OUTDIR] [-n] [-s]
#
#   -p  problems, comma separated      cd2d,topopt,topopt_big,elast3d (default: all four)
#   -e  experiments, comma separated   see the list below     (default: the first seven)
#   -o  output directory               (default: results/paper_<date>_<host>)
#   -n  dry run: print every command and the total count, run nothing
#   -s  skip the build and the unit tests (re-using an existing build-release/)
#
# The build step first installs Ginkgo (for ParILUT) with scripts/install_ginkgo.sh if it is not
# in GINKGO_PREFIX (default: ~/opt/ginkgo) yet. GINKGO=0 skips that and builds without ParILUT.
#
# Every setting below in "${NAME:-default}" form can be overridden from the environment,
# e.g. THREADS="1 24" or TOPOPT_COLUMN=0.3.
#
# Experiments:
#
#   params    Parameter study per sparsification family. One source/target pair, every
#             value in *_SWEEP, source and union variants. Gives nnz/row, map time,
#             map residual, iterations and GMRES residual per value, which is what picks
#             the operating point used everywhere else.
#   sequence  The main result. Every step of the sequence, at THREADS_MAIN, for:
#             baselines  S(A_0), S(A_k), mesh patterns Patt-0/Patt-1 (where STENCIL is set),
#                        `reuse` (P_0, no map) and `recompute` (a new preconditioner for every A_k)
#             proposed   global / column / fixed at the chosen values, source AND union variants.
#   scaling   phase_bench on the pair at every count in THREADS, one process per count.
#             Phase split (merge / filter / extend / map), |I|, |J|, GFLOP/s, residual.
#   e2e       End-to-end time vs threads for one step.
#   side      Left (row-wise, ||N A_k - A_0||) vs right (column-wise) map.
#   periodic  Recompute P every R steps on the long sequence: never recompute (sam) vs periodic for each R in PERIODS.
#   balance   Load balance of the map on the pair: row-cost spread of each pattern and the
#             imbalance of equal contiguous blocks (cost model, no timing), and the measured
#             per-thread busy time under TBB's default partitioner. Patterns: S(A_0) and the
#             three criteria, union.
#
# ILUT against ParILUT. These run only when named in -e, and need Ginkgo:
#
#   parilut_params    ParILUT parameter study on the pair: every (sweeps, fill limit) in
#                     the problem's grid (<PROBLEM>_PARILUT_SWEEPS, _FILLS), with ILUT as the reference. Gives setup time,
#                     factor nonzeros and iterations for recompute, reuse and SAM (relative, union).
#                     Pick <PROBLEM>_PARILUT from this.
#   precond_sequence  The sequence under each preconditioner in PRECONDS: recompute, reuse, and SAM
#                     with S(A_0) and the three criteria (union).
#   precond_e2e       The pair under each preconditioner at every count in THREADS: recompute, and
#                     SAM with the three criteria (union).
#   precond_scaling   The sequence under each preconditioner at every count in THREADS_PSCALE: recompute,
#                     reuse, and SAM with the relative threshold (union). Time to solve the whole sequence
#                     against thread count.
#
# Output: OUTDIR/<problem>/<experiment>/ holds one .log per benchmark invocation and the CSV
# files collected from them (see collect), plus OUTDIR/manifest.txt, OUTDIR/build.log and
# OUTDIR/FAILURES if any invocation failed. OUTDIR.tar.gz is written at the end.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# ---------------------------------------------------------------------------------------
# Machine-level settings
# ---------------------------------------------------------------------------------------
THREADS="${THREADS:-1 12 24 48 72 96}"   # scaling and e2e sweeps
THREADS_MAIN="${THREADS_MAIN:-24}"       # params, sequence, periodic
THREADS_SIDE="${THREADS_SIDE:-1 24 96}"  # left vs right map
THREADS_BAL="${THREADS_BAL:-12 24 48 72 96}"  # balance: 1 thread has nothing to balance
THREADS_PSCALE="${THREADS_PSCALE:-1 24 48 72 96}"  # precond_scaling: whole sequences, so fewer counts
BAL_REPS="${BAL_REPS:-3}"                # balance: map repetitions
MAP_REPS="${MAP_REPS:-5}"                # max map repetitions (min 3, 60 s budget)
SOLVE_REPS="${SOLVE_REPS:-3}"            # timed solves per record for params/e2e/side
SEQ_SOLVE_REPS="${SEQ_SOLVE_REPS:-1}"    # timed solves per record for sequence/periodic
PHASE_REPS="${PHASE_REPS:-5}"            # phase_bench repetitions
PARAMS_FAMILIES="${PARAMS_FAMILIES:-global,column,fixed}"  # families swept by params
PRECONDS="${PRECONDS:-ilut parilut}"     # precond_sequence, precond_e2e and precond_scaling
NUMA="${NUMA:-1}"                        # 0 = no numactl memory policy
BUILD="${BUILD:-$ROOT/build-release}"
GINKGO="${GINKGO:-1}"                    # 0 = do not install Ginkgo
export GINKGO_PREFIX="${GINKGO_PREFIX:-$HOME/opt/ginkgo}"

# ---------------------------------------------------------------------------------------
# Problem definitions. problem_<name> sets the variables the experiments read:
#   MATRIX_DIR, RHS_DIR   where matrix_<k>.txt and rhs_<k>.txt are
#   TARGET, PAIR          A_0, and the one source used by params/scaling/e2e/side/balance
#   SEQ_FIRST..SEQ_LAST   the sources of sequence and precond_sequence
#   LONG_*                target and sources of periodic
#   PERIODS               recompute periods R for periodic
#   SOLVER, PARILUT*      pipeline_bench solver options and the ParILUT grid
#   *_SWEEP, GLOBAL/COLUMN/FIXED, STENCIL   the params sweep, the chosen values, the mesh stencils
# and optionally SUPPORTED (experiments to run) and PRECOND_MODES (baselines next to SAM in
# the ILUT/ParILUT experiments), which the main loop resets before each problem.
# ---------------------------------------------------------------------------------------
problem_cd2d() {
	MATRIX_DIR="$ROOT/data/cd2d_seq/"
	RHS_DIR="$ROOT/data/cd2d_seq_rhs/"
	TARGET=1             # A_0: the first Newton system
	PAIR=11              # representative source for params/scaling/e2e/side
	SEQ_FIRST=2; SEQ_LAST=21
	LONG_TARGET=1; LONG_FIRST=2; LONG_LAST=21
	PERIODS="${CD2D_PERIODS:-4 8}"

	SOLVER="${CD2D_SOLVER:---ilut-fill 50 --ilut-droptol 1e-3 --gmres-restart 1000 --gmres-maxit 1000 --gmres-tol 1e-8 --precond-side right}"
	# Operating point and parilut_params grid. The fill limit is a multiple of nnz(A).
	PARILUT="${CD2D_PARILUT:---parilut-sweeps 5 --parilut-fill 4}"
	PARILUT_SWEEPS="${CD2D_PARILUT_SWEEPS:-3 5 7}"
	PARILUT_FILLS="${CD2D_PARILUT_FILLS:-4 8}"

	GLOBAL_SWEEP="${CD2D_GLOBAL_SWEEP:-0.1,0.2,0.3,0.4,0.5}"
	COLUMN_SWEEP="${CD2D_COLUMN_SWEEP:-0.05,0.1,0.2,0.3,0.5}"
	FIXED_SWEEP="${CD2D_FIXED_SWEEP:-1,2,3,4,5}"

	# Operating points, chosen from the params sweep
	GLOBAL="${CD2D_GLOBAL:-0.2}"
	COLUMN="${CD2D_COLUMN:-0.3}"
	FIXED="${CD2D_FIXED:-2}"
	STENCIL=""           # the 5-point stencil IS S(A_0) here
}

problem_topopt() {
	MATRIX_DIR="$ROOT/data/top_opt_matrices_small_csr/"
	RHS_DIR="$ROOT/data/top_opt_rhs_small/"
	TARGET=40
	PAIR=50
	SEQ_FIRST=41; SEQ_LAST=50
	# Not 10: matrix_10 (8.80M nnz) puts ILUT(250) past Eigen's int index limit (max fill 244).
	LONG_TARGET=11; LONG_FIRST=12; LONG_LAST=50
	PERIODS="${TOPOPT_PERIODS:-5 10 20}"

	SOLVER="${TOPOPT_SOLVER:---ilut-fill 250 --ilut-droptol 1e-3 --gmres-restart 2000 --gmres-maxit 2000 --gmres-tol 1e-8 --precond-side right}"
	# Operating point and parilut_params grid. The fill limit is a multiple of nnz(A).
	PARILUT="${TOPOPT_PARILUT:---parilut-sweeps 3 --parilut-fill 1.5}"
	PARILUT_SWEEPS="${TOPOPT_PARILUT_SWEEPS:-3 5}"
	PARILUT_FILLS="${TOPOPT_PARILUT_FILLS:-1 1.5 2 3}"

	GLOBAL_SWEEP="${TOPOPT_GLOBAL_SWEEP:-0.01,0.05,0.1,0.2,0.3,0.5}"
	COLUMN_SWEEP="${TOPOPT_COLUMN_SWEEP:-0.05,0.1,0.2,0.3,0.4,0.5}"
	FIXED_SWEEP="${TOPOPT_FIXED_SWEEP:-2,3,4,5,6,7}"

	GLOBAL="${TOPOPT_GLOBAL:-0.2}"
	COLUMN="${TOPOPT_COLUMN:-0.4}"
	FIXED="${TOPOPT_FIXED:-4}"
	# Patt-0: 7-point stencil {0,+-3,+-300,+-6300}.
	# Patt-1: custom stencil {0,+-1,+-300,+-6000}.
	STENCIL="${TOPOPT_STENCIL:-Patt-0=0,-3,3,-300,300,-6300,6300;Patt-1=0,-1,1,-300,300,-6000,6000}"
}

problem_topopt_big() {
	MATRIX_DIR="$ROOT/data/top_opt_matrices_paper_big_csr/"
	RHS_DIR="$ROOT/data/top_opt_paper_rhs_big/"
	TARGET=20
	PAIR=31
	SEQ_FIRST=21; SEQ_LAST=31
	LONG_TARGET=20; LONG_FIRST=21; LONG_LAST=31
	PERIODS="${TOPOPT_BIG_PERIODS:-5}"
	SUPPORTED="${TOPOPT_BIG_EXPERIMENTS:-sequence,scaling,e2e,balance}"
	SOLVER="${TOPOPT_BIG_SOLVER:---ilut-fill 80 --ilut-droptol 1e-3 --gmres-restart 2000 --gmres-maxit 2000 --gmres-tol 1e-8 --precond-side right}"
	# Operating point and parilut_params grid. The fill limit is a multiple of nnz(A).
	PARILUT="${TOPOPT_BIG_PARILUT:---parilut-sweeps 3 --parilut-fill 1.5}"
	PARILUT_SWEEPS="${TOPOPT_BIG_PARILUT_SWEEPS:-3 5}"
	PARILUT_FILLS="${TOPOPT_BIG_PARILUT_FILLS:-1 1.5 2 3}"

	# P_0 alone does not converge within 2000 iterations here (about 16 minutes per solve).
	PRECOND_MODES="${TOPOPT_BIG_PRECOND_MODES:-recompute}"

	GLOBAL_SWEEP="${TOPOPT_BIG_GLOBAL_SWEEP:-0.1,0.3,0.5}"
	COLUMN_SWEEP="${TOPOPT_BIG_COLUMN_SWEEP:-0.1,0.4,0.5}"
	FIXED_SWEEP="${TOPOPT_BIG_FIXED_SWEEP:-3,5,7}"

	# Operating points: topopt's unless overridden for topopt_big.
	GLOBAL="${TOPOPT_BIG_GLOBAL:-${TOPOPT_GLOBAL:-0.2}}"
	COLUMN="${TOPOPT_BIG_COLUMN:-${TOPOPT_COLUMN:-0.4}}"
	FIXED="${TOPOPT_BIG_FIXED:-${TOPOPT_FIXED:-4}}"
	STENCIL="${TOPOPT_BIG_STENCIL:-Patt-0=0,-3,3,-450,450,-13950,13950;Patt-1=0,-1,1,-450,450,-13500,13500}"
}

problem_elast3d() {
	MATRIX_DIR="$ROOT/data/elast3d_seq/"
	RHS_DIR="$ROOT/data/elast3d_seq_rhs/"
	TARGET=1
	PAIR=35
	SEQ_FIRST=2; SEQ_LAST=35
	LONG_TARGET=1; LONG_FIRST=2; LONG_LAST=35
	PERIODS="${ELAST3D_PERIODS:-5 10}"

	SOLVER="${ELAST3D_SOLVER:---ilut-fill 80 --ilut-droptol 1e-3 --gmres-restart 2000 --gmres-maxit 2000 --gmres-tol 1e-8 --precond-side right}"
	# Operating point and parilut_params grid. The fill limit is a multiple of nnz(A).
	PARILUT="${ELAST3D_PARILUT:---parilut-sweeps 3 --parilut-fill 1}"
	PARILUT_SWEEPS="${ELAST3D_PARILUT_SWEEPS:-3 5}"
	PARILUT_FILLS="${ELAST3D_PARILUT_FILLS:-1 1.5 2 3}"
	SUPPORTED="${ELAST3D_EXPERIMENTS:-params,sequence,scaling,e2e,periodic,balance}"

	GLOBAL_SWEEP="${ELAST3D_GLOBAL_SWEEP:-0.01,0.05,0.1,0.2,0.3,0.5}"
	COLUMN_SWEEP="${ELAST3D_COLUMN_SWEEP:-0.05,0.1,0.2,0.3,0.4,0.5}"
	FIXED_SWEEP="${ELAST3D_FIXED_SWEEP:-2,3,4,5,6,7,8,10,12}"

	GLOBAL="${ELAST3D_GLOBAL:-0.2}"
	COLUMN="${ELAST3D_COLUMN:-0.4}"
	FIXED="${ELAST3D_FIXED:-8}"
	STENCIL="${ELAST3D_STENCIL:-Patt-0=0,-3,3,-288,288,-7200,7200;Patt-1=0,-1,1,-288,288,-6912,6912}"
}

# ---------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------
PROBLEMS="cd2d,topopt,topopt_big,elast3d"
EXPERIMENTS="params,sequence,scaling,e2e,side,periodic,balance"
OUTDIR=""
DRY_RUN=0
SKIP_BUILD=0
while getopts "p:e:o:nsh" opt; do
	case "$opt" in
		p) PROBLEMS="$OPTARG" ;;
		e) EXPERIMENTS="$OPTARG" ;;
		o) OUTDIR="$OPTARG" ;;
		n) DRY_RUN=1 ;;
		s) SKIP_BUILD=1 ;;
		h) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 0 ;;  # print this header
		*) exit 2 ;;
	esac
done
OUTDIR="${OUTDIR:-$ROOT/results/paper_$(date +%Y-%m-%d_%H-%M)_$(hostname -s)}"
PIPE_BENCH="$BUILD/benchmarks/pipeline_bench"
PHASE_BENCH="$BUILD/benchmarks/phase_bench"
BALANCE_BENCH="$BUILD/benchmarks/balance_bench"

# list_has <comma-separated list> <item>: whether the item is in the list.
list_has() { [[ ",$1," == *",$2,"* ]]; }

# ---------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------
PHYS_CORES=$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)  # distinct (core, socket) pairs
for threads in $THREADS $THREADS_MAIN $THREADS_SIDE $THREADS_BAL $THREADS_PSCALE; do
	if [ "$threads" -gt "$PHYS_CORES" ]; then
		echo "error: $threads threads requested but this machine has $PHYS_CORES physical cores" >&2
		exit 1
	fi
done
if [ "$NUMA" != "0" ] && ! command -v numactl >/dev/null 2>&1; then
	echo "error: numactl not found; install it or set NUMA=0" >&2
	exit 1
fi

if [ "$GINKGO" = 0 ] && [[ "$EXPERIMENTS" == *parilut* || "$EXPERIMENTS" == *precond* ]]; then
	echo "error: the ILUT against ParILUT experiments need Ginkgo, but GINKGO=0" >&2
	exit 1
fi

# ---------------------------------------------------------------------------------------
# Running one benchmark invocation
# ---------------------------------------------------------------------------------------
NRUNS=0
# run <logfile> <binary> <args...>: appends the command and its full output to <logfile>.
# With NUMA, runs under numactl --interleave=all and sets SAM_PINNED so the benchmark can
# report it. A failure is recorded in OUTDIR/FAILURES and does not stop the script.
run() {
	local log="$1"; shift
	NRUNS=$((NRUNS + 1))
	if [ "$DRY_RUN" = 1 ]; then
		echo "[$NRUNS] $*"
		return
	fi
	mkdir -p "$(dirname "$log")"
	{
		echo "#### $(date '+%F %T')  $*"
	} >> "$log"
	echo "[$NRUNS $(date '+%T')] $(basename "$log" .log): ${*:2}" | cut -c1-200  # progress line
	local exit_code=0
	if [ "$NUMA" != "0" ]; then
		SAM_PINNED="numactl --interleave=all" numactl --interleave=all "$@" >> "$log" 2>&1 || exit_code=$?
	else
		"$@" >> "$log" 2>&1 || exit_code=$?
	fi
	if [ "$exit_code" != 0 ]; then
		echo "    FAILED (exit $exit_code), see $log" | tee -a "$OUTDIR/FAILURES"
	fi
}

# Arguments every pipeline_bench call shares for the current problem.
# Unquoted on purpose: callers write $(pipe_common) so it splits into separate arguments.
pipe_common() {
	echo -x "$MATRIX_DIR" -y "$RHS_DIR" -k "$MAP_REPS" $SOLVER
}
# Pattern values for the chosen operating point, plus the stencils if this problem has any.
chosen() {
	local args="--global $GLOBAL --column $COLUMN --fixed $FIXED"
	[ -n "$STENCIL" ] && args="$args -o $STENCIL"
	echo "$args"
}
# Baseline families present for this problem.
baselines() {
	local families="target,simple"
	[ -n "$STENCIL" ] && families="$families,stencil"
	echo "$families"
}

# ---------------------------------------------------------------------------------------
# Experiments. exp_<name> <problem> runs one experiment for the current problem, writing
# its logs to OUTDIR/<problem>/<name>/.
# ---------------------------------------------------------------------------------------
exp_params() {
	local exp_dir="$OUTDIR/$1/params"
	# Baselines once, then each family's sweep per variant.
	run "$exp_dir/baselines.log" "$PIPE_BENCH" $(pipe_common) -t "$THREADS_MAIN" --solve-reps "$SOLVE_REPS" \
		-a "$TARGET" -b "$PAIR" -r sam,reuse,recompute -u source -p "$(baselines)" $(chosen)
	for variant in source union; do
		run "$exp_dir/sweep_$variant.log" "$PIPE_BENCH" $(pipe_common) -t "$THREADS_MAIN" --solve-reps "$SOLVE_REPS" \
			-a "$TARGET" -b "$PAIR" -r sam -u "$variant" -p "$PARAMS_FAMILIES" \
			--global "$GLOBAL_SWEEP" --column "$COLUMN_SWEEP" --fixed "$FIXED_SWEEP"
	done
}

exp_sequence() {
	local exp_dir="$OUTDIR/$1/sequence"
	run "$exp_dir/baselines.log" "$PIPE_BENCH" $(pipe_common) -t "$THREADS_MAIN" --solve-reps "$SEQ_SOLVE_REPS" \
		-a "$TARGET" -b "$SEQ_FIRST" -c "$SEQ_LAST" -r sam,reuse,recompute -u source \
		-p "$(baselines)" $(chosen)
	for variant in source union; do
		run "$exp_dir/proposed_$variant.log" "$PIPE_BENCH" $(pipe_common) -t "$THREADS_MAIN" --solve-reps "$SEQ_SOLVE_REPS" \
				-a "$TARGET" -b "$SEQ_FIRST" -c "$SEQ_LAST" -r sam -u "$variant" -p global,column,fixed $(chosen)
	done
}

exp_scaling() {
	local exp_dir="$OUTDIR/$1/scaling"
	for variant in source union; do
		# S(A_0) does not depend on the variant, so it is timed with source only.
		local families="global,column,fixed"
		[ "$variant" = source ] && families="target,$families"
		for threads in $THREADS; do
			run "$exp_dir/phase_${variant}_t$threads.log" "$PHASE_BENCH" -x "$MATRIX_DIR" -k "$PHASE_REPS" -t "$threads" \
				-a "$TARGET" -b "$PAIR" -u "$variant" -p "$families" $(chosen)
		done
	done
}

exp_e2e() {
	local exp_dir="$OUTDIR/$1/e2e"
	for threads in $THREADS; do
		run "$exp_dir/e2e_t$threads.log" "$PIPE_BENCH" $(pipe_common) -t "$threads" --solve-reps "$SOLVE_REPS" \
			-a "$TARGET" -b "$PAIR" -r sam,reuse,recompute -u union \
			-p "$(baselines),global,column,fixed" $(chosen)
	done
}

exp_side() {
	local exp_dir="$OUTDIR/$1/side"
	for threads in $THREADS_SIDE; do
		for side in left right; do
			run "$exp_dir/side_${side}_t$threads.log" "$PIPE_BENCH" $(pipe_common) -t "$threads" --solve-reps "$SOLVE_REPS" \
				-a "$TARGET" -b "$PAIR" -r sam -u union -m "$side" -p "target,column" $(chosen)
		done
	done
}

exp_periodic() {
	local exp_dir="$OUTDIR/$1/periodic"
	# R = infinity is plain SAM onto the long target. plot_paper.py reads R from the log name.
	run "$exp_dir/periodic_Rinf.log" "$PIPE_BENCH" $(pipe_common) -t "$THREADS_MAIN" --solve-reps "$SEQ_SOLVE_REPS" \
		-a "$LONG_TARGET" -b "$LONG_FIRST" -c "$LONG_LAST" -r sam -u union -p column --column "$COLUMN"
	for period in $PERIODS; do
		run "$exp_dir/periodic_R$period.log" "$PIPE_BENCH" $(pipe_common) -t "$THREADS_MAIN" --solve-reps "$SEQ_SOLVE_REPS" \
			-a "$LONG_TARGET" -b "$LONG_FIRST" -c "$LONG_LAST" -r periodic -R "$period" -u union \
			-p column --column "$COLUMN"
	done
}

# Arguments that select preconditioner $1 (ilut or parilut) for the current problem.
precond_args() {
	if [ "$1" = parilut ]; then echo "--precond parilut $PARILUT"; else echo "--precond $1"; fi
}

exp_parilut_params() {
	local exp_dir="$OUTDIR/$1/parilut_params"
	local common_args=(-t "$THREADS_MAIN" --solve-reps 1 -a "$TARGET" -b "$PAIR" -r "sam,$PRECOND_MODES" -u union
		-p column --column "$COLUMN")
	run "$exp_dir/ilut.log" "$PIPE_BENCH" $(pipe_common) "${common_args[@]}" --precond ilut
	for sweeps in $PARILUT_SWEEPS; do
		for fill in $PARILUT_FILLS; do
			run "$exp_dir/parilut_s${sweeps}_f$fill.log" "$PIPE_BENCH" $(pipe_common) "${common_args[@]}" \
				--precond parilut --parilut-sweeps "$sweeps" --parilut-fill "$fill"
		done
	done
}

exp_precond_sequence() {
	local exp_dir="$OUTDIR/$1/precond_sequence"
	for precond in $PRECONDS; do
		run "$exp_dir/seq_$precond.log" "$PIPE_BENCH" $(pipe_common) $(precond_args "$precond") -t "$THREADS_MAIN" \
			--solve-reps "$SEQ_SOLVE_REPS" -a "$TARGET" -b "$SEQ_FIRST" -c "$SEQ_LAST" \
			-r "sam,$PRECOND_MODES" -u union -p target,global,column,fixed $(chosen)
	done
}

exp_precond_e2e() {
	local exp_dir="$OUTDIR/$1/precond_e2e"
	for threads in $THREADS; do
		for precond in $PRECONDS; do
			run "$exp_dir/e2e_${precond}_t$threads.log" "$PIPE_BENCH" $(pipe_common) $(precond_args "$precond") -t "$threads" \
				--solve-reps "$SOLVE_REPS" -a "$TARGET" -b "$PAIR" -r sam,recompute -u union \
				-p global,column,fixed $(chosen)
		done
	done
}

# Relative threshold only (the best criterion on every problem in precond_sequence), so the
# sequence can be repeated at each thread count.
exp_precond_scaling() {
	local exp_dir="$OUTDIR/$1/precond_scaling"
	for threads in $THREADS_PSCALE; do
		for precond in $PRECONDS; do
			run "$exp_dir/seq_${precond}_t$threads.log" "$PIPE_BENCH" $(pipe_common) $(precond_args "$precond") \
				-t "$threads" --solve-reps "$SEQ_SOLVE_REPS" -a "$TARGET" -b "$SEQ_FIRST" -c "$SEQ_LAST" \
				-r "sam,$PRECOND_MODES" -u union -p column --column "$COLUMN"
		done
	done
}

exp_balance() {
	local exp_dir="$OUTDIR/$1/balance"
	for threads in $THREADS_BAL; do
		run "$exp_dir/balance_t$threads.log" "$BALANCE_BENCH" -x "$MATRIX_DIR" -k "$BAL_REPS" -t "$threads" \
			-a "$TARGET" -b "$PAIR" -u union -p "target,global,column,fixed" $(chosen)
	done
}

# ---------------------------------------------------------------------------------------
# Collecting CSV rows: one file per (problem, experiment), with the run's file name as the
# first column so every row knows which invocation (thread count, variant, ...) it came from.
# ---------------------------------------------------------------------------------------
# run() appends, so a log that was rerun holds several runs, each opened by a "#### " line.
# Collect only the last one, or a rerun into the same OUTDIR duplicates every row.
last_run() { awk '/^#### /{buf=""} {buf=buf $0 ORS} END{printf "%s", buf}' "$1"; }

# collect <experiment dir> <experiment>: writes the experiment's CSV files from its logs.
#   balance  balance.csv (CSVBAL lines), cost.csv (CSVCOST), model.csv (CSVMODEL)
#   scaling  phases.csv (CSV lines), accuracy.csv (CSVACC), map_internals.txt
#   others   <experiment>.csv (CSV lines), with the header from pipeline_bench's "# CSV," line
collect() {
	local dir="$1" experiment="$2"
	[ -d "$dir" ] || return 0
	local first_log
	first_log=$(ls "$dir"/*.log 2>/dev/null | head -1) || true
	[ -n "$first_log" ] || return 0
	if [ "$experiment" = balance ]; then
		{ echo "run,pattern,variant,threads,map_min_ms,map_med_ms,reps,busy_max_ms,busy_mean_ms,workers"
			for log_file in "$dir"/*.log; do last_run "$log_file" | grep '^CSVBAL,' | sed "s|^CSVBAL,|$(basename "$log_file" .log),|" || true; done
		} > "$dir/balance.csv"
		# The cost model does not depend on the run; one log has it for every thread count.
		{ echo "pattern,variant,rows,mean_cost,cv,max_over_mean,top1pct_share"
			last_run "$first_log" | grep '^CSVCOST,' | sed 's/^CSVCOST,//' || true
		} > "$dir/cost.csv"
		{ echo "pattern,variant,threads,static_model,bound"
			last_run "$first_log" | grep '^CSVMODEL,' | sed 's/^CSVMODEL,//' || true
		} > "$dir/model.csv"
	elif [ "$experiment" = scaling ]; then
		{ echo "run,pattern,variant,threads,phase,ms"
			for log_file in "$dir"/*.log; do last_run "$log_file" | grep '^CSV,' | sed "s|^CSV,|$(basename "$log_file" .log),|" || true; done
		} > "$dir/phases.csv"
		{ echo "run,pattern,variant,threads,map_nnz,residual_exact,residual_qr"
			for log_file in "$dir"/*.log; do last_run "$log_file" | grep '^CSVACC,' | sed "s|^CSVACC,|$(basename "$log_file" .log),|" || true; done
		} > "$dir/accuracy.csv"
		# The per-pattern |I|, |J|, GFLOP/s lines are not CSV; keep them greppable in one place.
		grep -h -B1 -A3 "map internals" "$dir"/*.log > "$dir/map_internals.txt" 2>/dev/null || true
	else
		{ grep -h -m1 '^# CSV,' "$first_log" | sed 's/^# CSV,/run,/' || true
			for log_file in "$dir"/*.log; do last_run "$log_file" | grep '^CSV,' | sed "s|^CSV,|$(basename "$log_file" .log),|" || true; done
		} > "$dir/$experiment.csv"
	fi
}

# ---------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------
# Manifest and build (skipped in a dry run).
if [ "$DRY_RUN" = 0 ]; then
	mkdir -p "$OUTDIR"
	{
		echo "SAM-HPC paper experiments"
		echo "date:        $(date)"
		echo "host:        $(hostname)"
		echo "commit:      $(git rev-parse HEAD 2>/dev/null || echo unknown)"
		echo "dirty files: $(git status --short 2>/dev/null | wc -l)"
		echo "problems:    $PROBLEMS"
		echo "experiments: $EXPERIMENTS"
		echo "THREADS='$THREADS' THREADS_MAIN=$THREADS_MAIN THREADS_SIDE='$THREADS_SIDE' THREADS_PSCALE='$THREADS_PSCALE'"
		echo "MAP_REPS=$MAP_REPS SOLVE_REPS=$SOLVE_REPS SEQ_SOLVE_REPS=$SEQ_SOLVE_REPS PHASE_REPS=$PHASE_REPS NUMA=$NUMA"
		echo "compiler:    $(${CXX:-g++} --version | head -1)"
		echo "physical cores: $PHYS_CORES, logical: $(nproc --all)"
		echo; lscpu
		echo; command -v numactl >/dev/null && numactl --hardware
	} > "$OUTDIR/manifest.txt"
	git diff > "$OUTDIR/uncommitted.diff" 2>/dev/null || true
	for problem in ${PROBLEMS//,/ }; do
		"problem_$problem"
		{
			echo "[$problem] matrices $MATRIX_DIR rhs $RHS_DIR target $TARGET pair $PAIR sequence $SEQ_FIRST..$SEQ_LAST"
			echo "[$problem] solver: $SOLVER"
			echo "[$problem] chosen: global $GLOBAL column $COLUMN fixed $FIXED stencil '$STENCIL'"
			echo "[$problem] parilut: $PARILUT"
			echo "[$problem] sweeps: global $GLOBAL_SWEEP | column $COLUMN_SWEEP | fixed $FIXED_SWEEP"
		} >> "$OUTDIR/manifest.txt"
	done

	if [ "$SKIP_BUILD" = 0 ]; then
		if [ "$GINKGO" != 0 ]; then
			echo "Checking Ginkgo (the first installation takes a while, see $OUTDIR/ginkgo.log)..."
			"$ROOT/scripts/install_ginkgo.sh" > "$OUTDIR/ginkgo.log" 2>&1 || {
				echo "error: installing Ginkgo failed - see $OUTDIR/ginkgo.log; GINKGO=0 builds without it" >&2
				exit 1
			}
			echo "ginkgo:      $(cat "$GINKGO_PREFIX/.sam-hpc-build")" >> "$OUTDIR/manifest.txt"
		fi
		echo "Building (Release) and running the unit tests..."
		cmake --preset release -DCMAKE_PREFIX_PATH="$GINKGO_PREFIX" > "$OUTDIR/build.log" 2>&1
		cmake --build --preset release -j >> "$OUTDIR/build.log" 2>&1
		ctest --preset release >> "$OUTDIR/build.log" 2>&1 || {
			echo "error: unit tests failed - see $OUTDIR/build.log; not benchmarking a broken build" >&2
			exit 1
		}
	fi
fi

# Every selected experiment of every selected problem, in a fixed order, each collected as it finishes.
for problem in ${PROBLEMS//,/ }; do
	# Defaults that a problem_<name> function may override.
	SUPPORTED="params,sequence,scaling,e2e,side,periodic,balance"
	PRECOND_MODES="reuse,recompute"
	"problem_$problem"
	# The ILUT/ParILUT experiments are available to every problem; they still run only when named in -e.
	SUPPORTED="$SUPPORTED,parilut_params,precond_sequence,precond_e2e,precond_scaling"
	# Generate the cd2d and elast3d sequences on first use; the topopt matrices must be supplied.
	if [ ! -d "$MATRIX_DIR" ] && [ "$problem" = cd2d ] && [ "$DRY_RUN" = 0 ]; then
		echo "Generating the cd2d sequence into $MATRIX_DIR ..."
		python3 "$ROOT/scripts/gen_cd2d.py" --grid 450 --out-matrix "$MATRIX_DIR" --out-rhs "$RHS_DIR" \
				> "$OUTDIR/gen_cd2d.log" 2>&1
	fi
	if [ ! -d "$MATRIX_DIR" ] && [ "$problem" = elast3d ] && [ "$DRY_RUN" = 0 ]; then
		echo "Generating the elast3d sequence into $MATRIX_DIR (needs pyamg; ~1 h, 13 GB) ..."
		python3 "$ROOT/scripts/gen_elast3d.py" --out-matrix "$MATRIX_DIR" --out-rhs "$RHS_DIR" \
				> "$OUTDIR/gen_elast3d.log" 2>&1 || { echo "error: gen_elast3d.py failed, see $OUTDIR/gen_elast3d.log" >&2; exit 1; }
	fi
	for data_dir in "$MATRIX_DIR" "$RHS_DIR"; do
		if [ "$DRY_RUN" = 0 ] && [ ! -d "$data_dir" ]; then
			echo "error: no such directory: $data_dir (problem $problem)" >&2
			exit 1
		fi
	done
	for experiment in params sequence scaling e2e side periodic balance parilut_params precond_sequence precond_e2e precond_scaling; do
		list_has "$EXPERIMENTS" "$experiment" || continue
		list_has "$SUPPORTED" "$experiment" || { echo "[$problem] skipping $experiment (not in this problem's experiment list)"; continue; }
		"exp_$experiment" "$problem"
		[ "$DRY_RUN" = 0 ] && collect "$OUTDIR/$problem/$experiment" "$experiment"
	done
done

if [ "$DRY_RUN" = 1 ]; then
	echo "dry run: $NRUNS benchmark invocations"
	exit 0
fi

tar -czf "$OUTDIR.tar.gz" -C "$(dirname "$OUTDIR")" "$(basename "$OUTDIR")"
echo "Done. $NRUNS invocations; results in $OUTDIR"
echo "Copy back with:  scp $(hostname):$OUTDIR.tar.gz ."
[ -f "$OUTDIR/FAILURES" ] && { echo "Some runs FAILED:"; cat "$OUTDIR/FAILURES"; }
exit 0