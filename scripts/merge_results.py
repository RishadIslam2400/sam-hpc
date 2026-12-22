#!/usr/bin/env python3
"""Merge the luigi result directories into one tidy data set for plotting.

    python3 scripts/merge_results.py [--raw results/raw] [--out results/paper]
    python3 scripts/merge_results.py --run results/paper_<date>_<host> [--out results/paper]
    python3 scripts/merge_results.py --precond results/raw/<dir> [<dir> ...]   # ILUT vs ParILUT only

Inputs are the directories written by scripts/run_experiments.sh. By default they are the
recorded luigi runs under results/raw/, selected as described below. With --run, everything
comes from that one directory instead. Every output row carries `origin` (the directory it
came from), so any plotted number can be traced back to its log.

Outputs (in --out):
  runs.csv       every pipeline_bench row: problem, experiment, origin, run, then the bench's columns
  phases.csv     phase_bench phase times: problem, origin, run, pattern, variant, threads, phase, ms
  balance.csv    balance_bench map time and per-thread busy time (if results/raw/paper_balance exists)
  balance_cost.csv, balance_model.csv   row-cost spread and equal-block model per pattern
  internals.csv  phase_bench per-pattern internals parsed from the logs: |I|, |J|, GFLOP, GFLOP/s, residual
  precond.csv    ILUT against ParILUT: every row of parilut_params, precond_sequence, precond_e2e
                 and precond_scaling
  precond_summary.md   the same as tables: parameter study, sequence totals, time against threads
                 for one pair, and time for the whole sequence against threads
  PROVENANCE.md  which raw directory supplied which (problem, experiment), with its commit

The ILUT/ParILUT rows are kept out of runs.csv, whose rows are all ILUT, so plot_paper.py never mixes
the two. They come from results/raw/paper_parilut and results/raw/paper_precond_scaling where those exist,
or from --run or --precond. With several
--precond directories, a later one replaces a (problem, experiment) of an earlier one.

Selection rules, and why:
  * params: column rows of params_luigi are DROPPED. That run predates commit ddacd8a, when the
    column threshold was measured against the row maximum, which made it identical to the global
    threshold. Column comes from params_column_v2. Global, fixed and the baselines come from
    params_luigi; params_column_v2 adds only the fixed values params_luigi lacks (elast3d 8, 10, 12).
  * topopt periodic comes from paper_periodic_topopt. The main run's periodic step failed
    (target matrix_10 put ILUT(250) past Eigen's int index limit).
  * topopt_big and elast3d come from paper_big_elast3d; the main run stopped before them.
  The C++ is identical across all these commits except params_luigi, which differs only in
  the column rule; see PROVENANCE.md.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

# Raw result directories under --raw.
MAIN = "paper_2026-11-09_17-59_luigi"
PERIODIC = "paper_periodic_topopt"
BIG = "paper_big_elast3d"
PARAMS_OLD = "params_luigi"
PARAMS_NEW = "params_column_v2"
PARILUT = "paper_parilut"  # ILUT vs ParILUT run; optional until it exists
PRECOND_SCALING = "paper_precond_scaling"  # precond_scaling run (sequence vs threads); optional until it exists
BALANCE = "paper_balance"  # load-balance run (balance_bench); optional until it exists

EXPERIMENTS = ["params", "sequence", "scaling", "e2e", "side", "periodic"]  # balance is merged separately
PRECOND_EXPERIMENTS = ["parilut_params", "precond_sequence", "precond_e2e", "precond_scaling"]

# (problem, experiment) -> origin directory, for every experiment except params (see params_rows).
SOURCES = {}
for experiment in ["sequence", "scaling", "e2e", "side", "periodic"]:
    SOURCES[("cd2d", experiment)] = MAIN
for experiment in ["sequence", "scaling", "e2e", "side"]:
    SOURCES[("topopt", experiment)] = MAIN
SOURCES[("topopt", "periodic")] = PERIODIC
for experiment in ["sequence", "scaling", "e2e"]:
    SOURCES[("topopt_big", experiment)] = BIG
for experiment in ["sequence", "scaling", "e2e", "periodic"]:
    SOURCES[("elast3d", experiment)] = BIG


def manifest_commit(directory: Path) -> str:
    """Short commit hash from the directory's manifest.txt, or "unknown" if it has none."""
    for line in (directory / "manifest.txt").read_text().splitlines():
        if line.startswith("commit:"):
            return line.split()[1][:7]
    return "unknown"


def read_bench_csv(path: Path) -> pd.DataFrame:
    """Reads a bench CSV, keeping pattern labels as text; exits if it has no rows."""
    df = pd.read_csv(path, dtype={"pattern": str})
    if df.empty:
        raise SystemExit(f"error: {path} has no rows")
    return df


def params_rows(raw: Path) -> pd.DataFrame:
    """The params experiment for every problem, combined from the two params runs by the
    selection rules in the module docstring."""
    frames = []
    for problem in ["cd2d", "topopt", "elast3d"]:
        old_rows = read_bench_csv(raw / PARAMS_OLD / problem / "params" / "params.csv")
        new_rows = read_bench_csv(raw / PARAMS_NEW / problem / "params" / "params.csv")
        old_rows = old_rows[~old_rows["pattern"].str.startswith("column")].assign(origin=PARAMS_OLD)
        new_rows = new_rows.assign(origin=PARAMS_NEW)
        is_column = new_rows["pattern"].str.startswith("column")
        # Fixed rows from the new run only where the old run has no row with that (pattern, variant).
        new_fixed = new_rows[new_rows["pattern"].str.startswith("fixed")]
        old_keys = set(zip(old_rows["pattern"], old_rows["variant"]))
        new_fixed = new_fixed[[(pattern, variant) not in old_keys
                               for pattern, variant in zip(new_fixed["pattern"], new_fixed["variant"])]]
        frames += [old_rows, new_rows[is_column], new_fixed]
        frames[-3:] = [frame.assign(problem=problem, experiment="params") for frame in frames[-3:]]
    return pd.concat(frames, ignore_index=True)


# Lines of a phase_bench log (see phase_breakdown.cpp). HEADER_RE starts a pattern's block;
# the other three are its "map internals" lines.
HEADER_RE = re.compile(r"^\[(?P<pattern>.+?) \| (?P<variant>\w+)\]\s+threads (?P<threads>\d+)\s+pattern nnz (?P<pnnz>\d+)")
LOCAL_RE = re.compile(r"local problems: rows (\d+), mean \|I\| ([\d.]+) \(max (\d+)\), mean \|J\| ([\d.]+) \(max (\d+)\), re-solved with pivoting (\d+)")
WORK_RE = re.compile(r"least squares work: ([\d.]+) GFLOP over ([\d.]+) ms = ([\d.]+) GFLOP/s")
SHARE_RE = re.compile(r"symbolic ([\d.]+)% \| rhs ([\d.]+)% \| submatrix ([\d.]+)% \| solve ([\d.]+)%")


def parse_internals(log: Path) -> list:
    """One dict per pattern block of a phase_bench log, with the internals that the block reports.

    Lines before the first block header are ignored. A block without internals lines (no
    profiled rows) keeps only its header fields.
    """
    rows, current = [], None
    for line in log.read_text().splitlines():
        if match := HEADER_RE.match(line):
            current = dict(pattern=match["pattern"], variant=match["variant"], threads=int(match["threads"]),
                           pattern_nnz=int(match["pnnz"]))
            rows.append(current)
        elif current is None:
            continue
        elif match := LOCAL_RE.search(line):
            current.update(rows_n=int(match[1]), mean_I=float(match[2]), max_I=int(match[3]), mean_J=float(match[4]),
                           max_J=int(match[5]), pivoted_rows=int(match[6]))
        elif match := WORK_RE.search(line):
            current.update(gflop=float(match[1]), ls_ms=float(match[2]), gflops=float(match[3]))
        elif match := SHARE_RE.search(line):
            current.update(share_symbolic=float(match[1]), share_rhs=float(match[2]),
                           share_submatrix=float(match[3]), share_solve=float(match[4]))
    return rows


def md_table(header: list, rows: list) -> list:
    """A Markdown table as a list of lines, followed by a blank line."""
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
        ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows] + [""]


def merge_precond(dirs: list, out: Path) -> bool:
    """Writes precond.csv and precond_summary.md from the PRECOND_EXPERIMENTS in dirs.

    Returns False, writing nothing, if no directory has any of them.
    """
    # (problem, experiment) -> (directory, csv path); a later directory replaces an earlier one.
    precond_files = {}
    for directory in dirs:
        for problem_dir in sorted(x for x in directory.iterdir() if x.is_dir()):
            for experiment in PRECOND_EXPERIMENTS:
                path = problem_dir / experiment / f"{experiment}.csv"
                if path.exists():
                    precond_files[(problem_dir.name, experiment)] = (directory, path)
    if not precond_files:
        return False
    df = pd.concat([read_bench_csv(path).assign(problem=problem, experiment=experiment, origin=directory.name)
                    for (problem, experiment), (directory, path) in precond_files.items()], ignore_index=True)
    lead = ["problem", "experiment", "origin"]
    df = df[lead + [c for c in df.columns if c not in lead]]
    df.to_csv(out / "precond.csv", index=False)

    # Matrix size per problem, recovered as map_nnz / nnz_per_row (only rows with a map give a value).
    matrix_rows = (df["map_nnz"] / df["nnz_per_row"]).groupby(df["problem"]).median()
    # One label per solve method: the mode, or "SAM <pattern>" for SAM rows.
    df["method"] = [mode if mode != "sam" else f"SAM {pattern}" for mode, pattern in zip(df["mode"], df["pattern"])]
    seconds = lambda ms: f"{ms / 1e3:.2f}"
    iterations_text = lambda row: f"{int(row.iters)}" + ("" if row.converged else " (not converged)")
    summary_lines = ["# ILUT against ParILUT", "",
                     "Generated by `scripts/merge_results.py` from " + ", ".join(
                         f"`{d.name}` ({manifest_commit(d)})"
                         for d in dict.fromkeys(d for d, _ in precond_files.values())) + ".",
                     "Total = preconditioner setup + map + GMRES, for the systems after the target. "
                     "The one-time setup of P_0 is listed separately and is not in the SAM and reuse totals.", ""]
    for (problem, experiment) in precond_files:
        experiment_rows = df[(df.problem == problem) & (df.experiment == experiment)]
        summary_lines += [f"## {problem}: {experiment}", ""]
        if experiment == "parilut_params":
            # One row per preconditioner setting: its target solve, then the first row of each mode.
            rows = []
            for precond_label, group in experiment_rows.groupby("precond", sort=False):
                target_row, cells = group[group["mode"] == "target"].iloc[0], []
                for mode in ["recompute", "reuse", "sam"]:
                    mode_rows = group[group["mode"] == mode]
                    cells += (["--", "--"] if mode_rows.empty
                              else [iterations_text(mode_rows.iloc[0]), seconds(mode_rows.iloc[0].total_min_ms)])
                rows.append([precond_label, f"{target_row.precond_nnz / matrix_rows[problem]:.1f}",
                             seconds(target_row.precond_ms), iterations_text(target_row)] + cells)
            summary_lines += md_table(["preconditioner", "P_0 nnz/row", "P_0 setup (s)", "target iters", "recompute iters",
                                       "recompute total (s)", "reuse iters", "reuse total (s)", "SAM iters", "SAM total (s)"],
                                      rows)
        elif experiment == "precond_sequence":
            # Totals over the sequence, per preconditioner and method.
            rows = []
            for precond_label, group in experiment_rows.groupby("precond", sort=False):
                target_setup_ms = group.loc[group["mode"] == "target", "precond_ms"].iloc[0]
                for method, method_rows in group[group["mode"] != "target"].groupby("method", sort=False):
                    num_not_converged = int((method_rows.converged == 0).sum())
                    rows.append([precond_label, method, len(method_rows), seconds(target_setup_ms),
                                 seconds(method_rows.precond_ms.sum()), seconds(method_rows.map_min_ms.sum()),
                                 seconds(method_rows.solve_min_ms.sum()), seconds(method_rows.total_min_ms.sum()),
                                 int(method_rows.iters.sum()), num_not_converged])
            summary_lines += md_table(["preconditioner", "method", "systems", "P_0 setup (s)", "setup (s)", "map (s)",
                                       "GMRES (s)", "total (s)", "iterations", "not converged"], rows)
        elif experiment == "precond_scaling":
            # Time for the whole sequence against thread count, one row per preconditioner, method and quantity.
            thread_counts = sorted(experiment_rows.threads.unique())
            rows = []
            for (precond_label, method), group in experiment_rows[experiment_rows["mode"] != "target"].groupby(
                    ["precond", "method"], sort=False):
                by_threads = group.groupby("threads")
                totals_ms, systems = by_threads.total_min_ms.sum(), by_threads.size()
                for quantity, times_ms in [("sequence total", totals_ms), ("mean per system", totals_ms / systems)]:
                    rows.append([precond_label, method, quantity]
                                + [seconds(times_ms[t]) if t in times_ms.index else "--" for t in thread_counts]
                                + [int(systems.max()), int((group.converged == 0).sum())])
            summary_lines += md_table(["preconditioner", "method", "time (s)"] + [f"{t} threads" for t in thread_counts]
                                      + ["systems", "not converged (all counts)"], rows)
        else:
            # precond_e2e: time against thread count, one row per preconditioner, method and quantity.
            thread_counts = sorted(experiment_rows.threads.unique())
            rows = []
            for (precond_label, method), group in experiment_rows[experiment_rows["mode"] != "target"].groupby(
                    ["precond", "method"], sort=False):
                for quantity, column in [("setup", "precond_ms"), ("total", "total_min_ms")]:
                    if quantity == "setup" and method != "recompute":
                        continue  # only recompute builds a preconditioner per system
                    times_ms = group.set_index("threads")[column]
                    rows.append([precond_label, method, quantity]
                                + [seconds(times_ms[t]) if t in times_ms.index else "--" for t in thread_counts]
                                + [f"{int(group.iters.min())}-{int(group.iters.max())}",
                                   int((group.converged == 0).sum())])
            summary_lines += md_table(["preconditioner", "method", "time (s)"] + [f"{t} threads" for t in thread_counts]
                                      + ["iterations", "not converged"], rows)
    (out / "precond_summary.md").write_text("\n".join(summary_lines) + "\n")
    print(f"precond.csv {len(df)} rows, precond_summary.md -> {out}")
    not_converged = df[df["converged"] == 0]
    if not not_converged.empty:
        print(f"  note: {len(not_converged)} ILUT/ParILUT rows did not converge, see the summary")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    repo_root = Path(__file__).resolve().parent.parent
    parser.add_argument("--raw", type=Path, default=repo_root / "results" / "raw")
    parser.add_argument("--out", type=Path, default=repo_root / "results" / "paper")
    parser.add_argument("--run", type=Path, help="one run_experiments.sh output directory to use for everything")
    parser.add_argument("--precond", type=Path, nargs="+", metavar="DIR",
                        help="merge only the ILUT/ParILUT experiments, from these output directories")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # --precond: only the ILUT/ParILUT outputs.
    if args.precond:
        dirs = [directory.resolve() for directory in args.precond]
        for directory in dirs:
            if not directory.is_dir():
                raise SystemExit(f"error: no such directory: {directory}")
        if not merge_precond(dirs, args.out):
            raise SystemExit(f"error: none of {', '.join(PRECOND_EXPERIMENTS)} found in {', '.join(map(str, dirs))}")
        return 0
    precond_dirs = [args.run] if args.run else [args.raw / PARILUT, args.raw / PRECOND_SCALING]
    precond_dirs = [directory.resolve() for directory in precond_dirs if directory.is_dir()]
    if precond_dirs:
        merge_precond(precond_dirs, args.out)

    # Choose where each (problem, experiment) comes from.
    if args.run:
        # Everything from one directory; from here on, origins are names inside its parent.
        args.raw, origin = args.run.parent, args.run.name
        sources = {(problem_dir.name, experiment_dir.name): origin
                   for problem_dir in sorted(args.run.iterdir()) if problem_dir.is_dir()
                   for experiment_dir in sorted(problem_dir.iterdir()) if experiment_dir.name in EXPERIMENTS}
        runs, origins, balance_dir = [], [origin], args.run
        if not sources:
            print(f"no {', '.join(EXPERIMENTS)} in {args.run}: runs.csv left as it is")
            return 0
    else:
        sources = SOURCES
        runs, origins, balance_dir = ([params_rows(args.raw)], [PARAMS_OLD, PARAMS_NEW, MAIN, PERIODIC, BIG],
                                      args.raw / BALANCE)

    # scaling runs phase_bench (phases.csv and logs); every other experiment runs pipeline_bench.
    phases, internals = [], []
    for (problem, experiment), origin in sources.items():
        experiment_dir = args.raw / origin / problem / experiment
        if experiment == "scaling":
            phase_rows = pd.read_csv(experiment_dir / "phases.csv", dtype={"pattern": str})
            phases.append(phase_rows.assign(problem=problem, origin=origin))
            for log in sorted(experiment_dir.glob("phase_*.log")):
                for row in parse_internals(log):
                    internals.append(dict(problem=problem, origin=origin, run=log.stem, **row))
        else:
            runs.append(read_bench_csv(experiment_dir / f"{experiment}.csv")
                        .assign(problem=problem, experiment=experiment, origin=origin))

    lead = ["problem", "experiment", "origin"]
    runs_df = pd.concat(runs, ignore_index=True)
    runs_df = runs_df[lead + [c for c in runs_df.columns if c not in lead]]
    phases_df = pd.concat(phases, ignore_index=True)
    phases_df = phases_df[["problem", "origin"] + [c for c in phases_df.columns if c not in ("problem", "origin")]]
    internals_df = pd.DataFrame(internals)

    # Sanity: every run converged except reuse on topopt_big, which is a result.
    not_converged = runs_df[(runs_df["converged"] == 0)
                            & ~((runs_df["problem"] == "topopt_big") & (runs_df["mode"] == "reuse"))]
    if not not_converged.empty:
        print("warning: unexpected non-converged rows:\n", not_converged[lead + ["run", "step", "mode", "pattern"]],
              file=sys.stderr)

    runs_df.to_csv(args.out / "runs.csv", index=False)
    phases_df.to_csv(args.out / "phases.csv", index=False)
    internals_df.to_csv(args.out / "internals.csv", index=False)

    with open(args.out / "PROVENANCE.md", "w") as file:
        file.write(f"# Provenance of results/paper\n\nGenerated by `scripts/merge_results.py` from `{args.run or args.raw}`.\n\n")
        file.write("| raw directory | commit | supplies |\n|---|---|---|\n")
        for origin in origins:
            # Every problem/experiment this directory supplied, to runs.csv or phases.csv.
            supplied = sorted({f"{p}/{e}" for p, e in runs_df.loc[runs_df["origin"] == origin, ["problem", "experiment"]]
                               .itertuples(index=False)}
                              | {f"{p}/scaling" for p in phases_df.loc[phases_df["origin"] == origin, "problem"].unique()})
            file.write(f"| `{origin}` | {manifest_commit(args.raw / origin)} | {', '.join(supplied)} |\n")
        if not args.run:
            file.write("\nparams: column rows of `params_luigi` are excluded (old row-maximum rule, identical to the global "
                       "threshold); `params_column_v2` supplies column and the extra elast3d fixed values 8, 10, 12.\n\n"
                       "Commits bf4da9a → ddacd8a changed the column rule only; ddacd8a → 8962196 → 3f2ce82 changed "
                       "`scripts/run_experiments.sh` only, so all other numbers come from identical C++.\n")

    # Load balance: merged only when present.
    if balance_dir.is_dir():
        balance_parts = {"balance": [], "cost": [], "model": []}
        for problem_dir in sorted(p for p in balance_dir.iterdir() if (p / "balance").is_dir()):
            for key, name in [("balance", "balance.csv"), ("cost", "cost.csv"), ("model", "model.csv")]:
                path = problem_dir / "balance" / name
                if path.exists():
                    balance_parts[key].append(pd.read_csv(path, dtype={"pattern": str})
                                              .assign(problem=problem_dir.name, origin=balance_dir.name))
        for key, out_name in [("balance", "balance.csv"), ("cost", "balance_cost.csv"), ("model", "balance_model.csv")]:
            if balance_parts[key]:
                merged = pd.concat(balance_parts[key], ignore_index=True)
                merged[["problem", "origin"] + [c for c in merged.columns if c not in ("problem", "origin")]] \
                    .to_csv(args.out / out_name, index=False)
        with open(args.out / "PROVENANCE.md", "a") as file:
            if not args.run:
                file.write(f"\n| `{BALANCE}` | {manifest_commit(balance_dir)} | balance (all problems present) |\n")
        print(f"balance: {sum(len(x) for x in balance_parts['balance'])} rows from {balance_dir}")

    print(f"runs.csv {len(runs_df)} rows, phases.csv {len(phases_df)} rows, internals.csv {len(internals_df)} rows -> {args.out}")
    print(runs_df.groupby(["problem", "experiment"]).size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())