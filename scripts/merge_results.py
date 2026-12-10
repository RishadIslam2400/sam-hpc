#!/usr/bin/env python3
"""Merge the luigi result directories into one tidy data set for plotting.

    python3 scripts/merge_results.py [--raw results/raw] [--out results/paper]

Inputs are the directories written by scripts/run_experiments.sh, kept unmodified under
results/raw/. Every output row carries `origin` (the raw directory it came from), so any
plotted number can be traced back to its log.

Outputs (in --out):
  runs.csv       every pipeline_bench row: problem, experiment, origin, run, then the bench's columns
  phases.csv     phase_bench phase times: problem, origin, run, pattern, variant, threads, phase, ms
  balance.csv    balance_bench map time and per-thread busy time per schedule (if results/raw/paper_balance exists)
  balance_cost.csv, balance_model.csv   row-cost spread and static-split model per pattern
  internals.csv  phase_bench per-pattern internals parsed from the logs: |I|, |J|, GFLOP, GFLOP/s, residual
  PROVENANCE.md  which raw directory supplied which (problem, experiment), with its commit

Selection rules, and why:
  * params: column rows of params_luigi are DROPPED. That run predates commit ddacd8a, when the
    column threshold was measured against the row maximum, which made it identical to the global
    threshold. Column comes from params_column_v2. Global, fixed and the baselines come from
    params_luigi; params_column_v2 adds only the fixed values params_luigi lacks (elast3d 8, 10, 12).
  * topopt periodic comes from paper_periodic_topopt. The main run's periodic step failed
    (target matrix_10 put ILUT(250) past Eigen's int index limit).
  * topopt_big and elast3d come from paper_big_elast3d; the main run stopped before them.
  The C++ is identical across all these commits except params_luigi (bf4da9a), which differs only in
  the column rule; see PROVENANCE.md.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

MAIN = "paper_2026-11-09_17-59_luigi"
PERIODIC = "paper_periodic_topopt"
BIG = "paper_big_elast3d"
PARAMS_OLD = "params_luigi"
PARAMS_NEW = "params_column_v2"
BALANCE = "paper_balance"  # load-balance run (balance_bench); optional until it exists

# (problem, experiment) -> origin directory
SOURCES = {}
for e in ["sequence", "scaling", "e2e", "level", "side", "amg", "periodic"]:
    SOURCES[("cd2d", e)] = MAIN
for e in ["sequence", "scaling", "e2e", "level", "side"]:
    SOURCES[("topopt", e)] = MAIN
SOURCES[("topopt", "periodic")] = PERIODIC
for e in ["sequence", "scaling", "e2e"]:
    SOURCES[("topopt_big", e)] = BIG
for e in ["sequence", "scaling", "e2e", "level", "periodic"]:
    SOURCES[("elast3d", e)] = BIG


def manifest_commit(d: Path) -> str:
    for line in (d / "manifest.txt").read_text().splitlines():
        if line.startswith("commit:"):
            return line.split()[1][:7]
    return "unknown"


def read_bench_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"pattern": str})
    if df.empty:
        raise SystemExit(f"error: {path} has no rows")
    return df


def params_rows(raw: Path) -> pd.DataFrame:
    frames = []
    for prob in ["cd2d", "topopt", "elast3d"]:
        old = read_bench_csv(raw / PARAMS_OLD / prob / "params" / "params.csv")
        new = read_bench_csv(raw / PARAMS_NEW / prob / "params" / "params.csv")
        old = old[~old["pattern"].str.startswith("column")].assign(origin=PARAMS_OLD)
        new = new.assign(origin=PARAMS_NEW)
        is_new_col = new["pattern"].str.startswith("column")
        fixed_new = new[new["pattern"].str.startswith("fixed")]
        have = set(zip(old["pattern"], old["variant"]))
        fixed_new = fixed_new[[(p, v) not in have for p, v in zip(fixed_new["pattern"], fixed_new["variant"])]]
        frames += [old, new[is_new_col], fixed_new]
        frames[-3:] = [f.assign(problem=prob, experiment="params") for f in frames[-3:]]
    return pd.concat(frames, ignore_index=True)


HDR = re.compile(r"^\[(?P<pattern>.+?) \| (?P<variant>\w+)\]\s+threads (?P<threads>\d+)\s+pattern nnz (?P<pnnz>\d+)")
LOCAL = re.compile(r"local problems: rows (\d+), mean \|I\| ([\d.]+) \(max (\d+)\), mean \|J\| ([\d.]+) \(max (\d+)\), re-solved with pivoting (\d+)")
WORK = re.compile(r"least squares work: ([\d.]+) GFLOP over ([\d.]+) ms = ([\d.]+) GFLOP/s")
SHARE = re.compile(r"symbolic ([\d.]+)% \| rhs ([\d.]+)% \| submatrix ([\d.]+)% \| solve ([\d.]+)%")


def parse_internals(log: Path) -> list:
    rows, cur = [], None
    for line in log.read_text().splitlines():
        if m := HDR.match(line):
            cur = dict(pattern=m["pattern"], variant=m["variant"], threads=int(m["threads"]),
                       pattern_nnz=int(m["pnnz"]))
            rows.append(cur)
        elif cur is None:
            continue
        elif m := LOCAL.search(line):
            cur.update(rows_n=int(m[1]), mean_I=float(m[2]), max_I=int(m[3]), mean_J=float(m[4]),
                       max_J=int(m[5]), pivoted_rows=int(m[6]))
        elif m := WORK.search(line):
            cur.update(gflop=float(m[1]), ls_ms=float(m[2]), gflops=float(m[3]))
        elif m := SHARE.search(line):
            cur.update(share_symbolic=float(m[1]), share_rhs=float(m[2]), share_submatrix=float(m[3]),
                       share_solve=float(m[4]))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--raw", type=Path, default=root / "results" / "raw")
    ap.add_argument("--out", type=Path, default=root / "results" / "paper")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    runs, phases, internals = [params_rows(a.raw)], [], []
    for (prob, exp), origin in SOURCES.items():
        d = a.raw / origin / prob / exp
        if exp == "scaling":
            ph = pd.read_csv(d / "phases.csv", dtype={"pattern": str})
            phases.append(ph.assign(problem=prob, origin=origin))
            for log in sorted(d.glob("phase_*.log")):
                for r in parse_internals(log):
                    internals.append(dict(problem=prob, origin=origin, run=log.stem, **r))
        else:
            runs.append(read_bench_csv(d / f"{exp}.csv").assign(problem=prob, experiment=exp, origin=origin))

    lead = ["problem", "experiment", "origin"]
    df = pd.concat(runs, ignore_index=True)
    df = df[lead + [c for c in df.columns if c not in lead]]
    ph = pd.concat(phases, ignore_index=True)
    ph = ph[["problem", "origin"] + [c for c in ph.columns if c not in ("problem", "origin")]]
    it = pd.DataFrame(internals)

    # Sanity: every non-target run converged except reuse on topopt_big, which is a result.
    bad = df[(df["converged"] == 0) & ~((df["problem"] == "topopt_big") & (df["mode"] == "reuse"))]
    if not bad.empty:
        print("warning: unexpected non-converged rows:\n", bad[lead + ["run", "step", "mode", "pattern"]], file=sys.stderr)

    df.to_csv(a.out / "runs.csv", index=False)
    ph.to_csv(a.out / "phases.csv", index=False)
    it.to_csv(a.out / "internals.csv", index=False)

    with open(a.out / "PROVENANCE.md", "w") as f:
        f.write("# Provenance of results/paper\n\nGenerated by `scripts/merge_results.py` from `results/raw/`.\n\n")
        f.write("| raw directory | commit | supplies |\n|---|---|---|\n")
        for origin in [PARAMS_OLD, PARAMS_NEW, MAIN, PERIODIC, BIG]:
            used = sorted({f"{p}/{e}" for p, e in df.loc[df["origin"] == origin, ["problem", "experiment"]].itertuples(index=False)}
                          | {f"{p}/scaling" for p in ph.loc[ph["origin"] == origin, "problem"].unique()})
            f.write(f"| `{origin}` | {manifest_commit(a.raw / origin)} | {', '.join(used)} |\n")
        f.write("\nparams: column rows of `params_luigi` are excluded (old row-maximum rule, identical to the global "
                "threshold); `params_column_v2` supplies column and the extra elast3d fixed values 8, 10, 12.\n\n"
                "Commits bf4da9a → ddacd8a changed the column rule only; ddacd8a → 8962196 → 3f2ce82 changed "
                "`scripts/run_experiments.sh` only, so all other numbers come from identical C++.\n")

    # Load balance: separate bench, separate raw directory, merged only when present.
    bal_dir = a.raw / BALANCE
    if bal_dir.is_dir():
        parts = {"balance": [], "cost": [], "model": []}
        for prob_dir in sorted(p for p in bal_dir.iterdir() if (p / "balance").is_dir()):
            for key, name in [("balance", "balance.csv"), ("cost", "cost.csv"), ("model", "model.csv")]:
                f = prob_dir / "balance" / name
                if f.exists():
                    parts[key].append(pd.read_csv(f, dtype={"pattern": str}).assign(problem=prob_dir.name, origin=BALANCE))
        for key, out in [("balance", "balance.csv"), ("cost", "balance_cost.csv"), ("model", "balance_model.csv")]:
            if parts[key]:
                t = pd.concat(parts[key], ignore_index=True)
                t[["problem", "origin"] + [c for c in t.columns if c not in ("problem", "origin")]].to_csv(a.out / out, index=False)
        with open(a.out / "PROVENANCE.md", "a") as f:
            f.write(f"\n| `{BALANCE}` | {manifest_commit(bal_dir)} | balance (all problems present) |\n")
        print(f"balance: {sum(len(x) for x in parts['balance'])} rows from {bal_dir}")

    print(f"runs.csv {len(df)} rows, phases.csv {len(ph)} rows, internals.csv {len(it)} rows -> {a.out}")
    print(df.groupby(["problem", "experiment"]).size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
