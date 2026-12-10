#!/usr/bin/env python3
"""Figures and tables for Section 5 of the manuscript, from results/paper/ (scripts/merge_results.py).

    python3 scripts/plot_paper.py [--data results/paper] [--out results/paper]

Writes to <out>/figures/*.pdf, <out>/tables/*.tex and <out>/summary.md. Each figure is one PDF
named after its \\label in paper/main.tex (fig_params.pdf -> fig:params, ...), vector, fonts embedded
(Type 42), sized for the single-column CAS text width. Tables use booktabs only.

Colour: the reference categorical palette, light steps, validated with the dataviz skill's
validate_palette.js (all checks pass; three slots are below 3:1 on white, so every value is also in a
table). Each method keeps one colour AND one marker in every figure, so identity never rests on colour
alone. Recompute and reuse are neutral ink.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------------------------
# Fixed vocabulary: problems, methods, colours. Colour follows the method, never its rank.
# ---------------------------------------------------------------------------------------------
PROBLEMS = ["cd2d", "topopt", "topopt_big", "elast3d"]
PNAME = {"cd2d": "Convection–diffusion", "topopt": "Topology opt., small",
         "topopt_big": "Topology opt., large", "elast3d": "Elasticity with damage"}
PARAMS_PROBLEMS = ["cd2d", "topopt", "elast3d"]
# Chosen operating points (scripts/run_experiments.sh); topopt_big uses topopt's.
CHOSEN = {"cd2d": {"global": 0.2, "column": 0.3, "fixed": 2},
          "topopt": {"global": 0.2, "column": 0.4, "fixed": 4},
          "topopt_big": {"global": 0.2, "column": 0.4, "fixed": 4},
          "elast3d": {"global": 0.2, "column": 0.4, "fixed": 8}}

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# method key -> (label, colour, marker)
M = {
    "column":    ("Relative $\\tau$",            "#2a78d6", "o"),
    "fixed":     ("Fixed fill",                  "#eb6834", "s"),
    "global":    ("Global $\\theta$",            "#1baf7a", "^"),
    "S(A_0)":    ("$\\mathcal{S}(A_j)$",         "#eda100", "D"),
    "Patt-1":    ("Patt-1",                      "#e87ba4", "v"),
    "S(A_k)":    ("$\\mathcal{S}(A_k)$",         "#008300", "P"),
    "Patt-0":    ("Patt-0",                      "#6250d6", "<"),
    "recompute": ("Recompute",                   INK,       "x"),
    "reuse":     ("Reuse",                       "#8a8984", "+"),
}
CRIT = ["global", "column", "fixed"]
# Sparsification and extension are folded into one line: together a few ms, and four phase hues next
# to the four speedup hues in the same figure cannot clear the all-pairs CVD and normal-vision floors.
# Violet / magenta / green pass all-pairs (validate_palette.js --pairs all). phases.csv keeps the split.
PHASE = [("pattern_merge", "Union"), ("sparsify_extend", "Sparsify + extend"), ("map", "Least squares")]
PHASE_COL = {"pattern_merge": "#6250d6", "sparsify_extend": "#e87ba4", "map": "#008300"}
PHASE_MK = {"pattern_merge": "o", "sparsify_extend": "s", "map": "D"}
THREAD_TICKS = [1, 24, 48, 72, 96]  # 12 is plotted but unlabelled: it collides with 1 and 24


def thread_axis(ax):
    """Linear thread axis with the sweep's points as ticks (log spacing crowds 48/72/96)."""
    ax.set_xlim(-3, 100)
    ax.set_xticks(THREAD_TICKS)
    ax.set_xticklabels([str(t) for t in THREAD_TICKS])
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # ordinal blue, light -> dark (>= step 250)

TEXTWIDTH = 6.5  # inches; CAS single column


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-", "axes.axisbelow": True,
        "lines.linewidth": 1.3, "lines.markersize": 4, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "figure.dpi": 150,
    })


def plain_log(ax, axis="y"):
    """Log axis labelled with plain numbers (1, 2, 5, 10, 20, ...) instead of 6x10^2."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    a.set_minor_locator(NullLocator())


def family(pattern: str) -> str:
    return pattern.split()[0] if pattern.split()[0] in CRIT else pattern


def value(pattern: str) -> float:
    return float(pattern.split()[1])


def mkey(row) -> str:
    return row["mode"] if row["mode"] in ("recompute", "reuse") else family(row["pattern"])


def legend_handles(keys, variants=False):
    h = [Line2D([], [], color=M[k][1], marker=M[k][2], label=M[k][0], markersize=4.5,
                markerfacecolor=M[k][1] if k not in ("recompute", "reuse") else "none") for k in keys]
    if variants:
        h += [Line2D([], [], color=INK2, marker="o", label="union", markersize=4.5),
              Line2D([], [], color=INK2, marker="o", ls="--", markerfacecolor="white", label="source", markersize=4.5)]
    return h


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)  # preview only; the manuscript uses the PDF
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# fig:params — iterations and total time against nnz/row of N, per problem
# ---------------------------------------------------------------------------------------------
def fig_params(d: pd.DataFrame, out: Path):
    p = d[d.experiment == "params"]
    fig, axes = plt.subplots(len(PARAMS_PROBLEMS), 3, figsize=(TEXTWIDTH, 6.6), sharex="row")
    for i, prob in enumerate(PARAMS_PROBLEMS):
        q = p[p.problem == prob]
        sam = q[q["mode"] == "sam"]
        for j, (col, lab, scale) in enumerate([("map_residual", "Map accuracy", 1),
                                               ("iters", "GMRES iterations", 1),
                                               ("total_min_ms", "Total time (s)", 1e-3)]):
            ax = axes[i, j]
            for c in CRIT:
                for var, ls, face in [("union", "-", None), ("source", "--", "white")]:
                    s = sam[(sam.pattern.str.startswith(c + " ")) & (sam.variant == var)].sort_values("nnz_per_row")
                    if s.empty:
                        continue
                    ax.plot(s.nnz_per_row, s[col] * scale, ls=ls, color=M[c][1], marker=M[c][2],
                            markerfacecolor=face or M[c][1], markeredgewidth=0.9)
            ax.set_xscale("log")
            if col == "total_min_ms":
                ax.set_yscale("log")
                plain_log(ax)
            elif col == "map_residual":
                ax.set_yscale("log")
                plain_log(ax)
            plain_log(ax, "x")
            from matplotlib.ticker import LogLocator
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))  # 1, 10, 100: three columns are narrow
            ax.set_ylabel(lab)
            if j == 0:
                ax.set_title(PNAME[prob], loc="left", fontweight="bold", x=0, ha="left")
            if i == len(PARAMS_PROBLEMS) - 1:
                ax.set_xlabel("Nonzeros per row of $N_k$")
    fig.legend(handles=legend_handles(["global", "column", "fixed"], variants=True),
               loc="upper center", ncol=8, bbox_to_anchor=(0.5, 1.025), handlelength=2.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out, "fig_params")


# ---------------------------------------------------------------------------------------------
# fig:sequence — per-source iterations and total time
# ---------------------------------------------------------------------------------------------
SEQ_KEYS = ["recompute", "reuse", "S(A_0)", "Patt-1", "global", "column", "fixed"]


def seq_rows(d, prob):
    s = d[(d.experiment == "sequence") & (d.problem == prob) & (d["mode"] != "target")].copy()
    s["key"] = s.apply(mkey, axis=1)
    keep = s["mode"].isin(["recompute", "reuse"]) | ((s.key.isin(CRIT)) & (s.variant == "union")) | \
        (s.key.isin(["S(A_0)", "S(A_k)", "Patt-0", "Patt-1"]) & (s.variant == "source"))
    return s[keep]


SEQ_PATTERN_KEYS = ["S(A_0)", "Patt-1", "global", "column", "fixed"]


def fig_sequence(d, out: Path):
    """SAM patterns only: recompute and reuse are compared in tab:sequence and fig:e2e."""
    rowspec = [("map_residual", "Map accuracy", 1), ("iters", "GMRES iterations", 1),
               ("total_min_ms", "Total time (s)", 1e-3)]
    fig, axes = plt.subplots(len(rowspec), 4, figsize=(TEXTWIDTH, 5.4), sharex="col")
    for j, prob in enumerate(PROBLEMS):
        s = seq_rows(d, prob)
        for i, (col, lab, scale) in enumerate(rowspec):
            ax = axes[i, j]
            for k in SEQ_PATTERN_KEYS:
                r = s[s.key == k].sort_values("step")
                if r.empty:
                    continue
                ok = r.converged == 1
                ax.plot(r.step, r[col] * scale, color=M[k][1], marker=M[k][2], markersize=2.8, lw=1.1,
                        markerfacecolor=M[k][1] if k not in ("recompute", "reuse") else "none")
                if (~ok).any():  # capped at maxit: ring the point
                    ax.plot(r.step[~ok], r[col][~ok] * scale, ls="none", marker="o", markersize=7,
                            markerfacecolor="none", markeredgecolor=INK, markeredgewidth=0.7)
            ax.set_yscale("log")
            plain_log(ax)
            if j == 0:
                ax.set_ylabel(lab)
            if i == 0:
                ax.set_title(PNAME[prob], fontsize=8)
            if i == len(rowspec) - 1:
                ax.set_xlabel("System $k$")
    fig.legend(handles=legend_handles(SEQ_PATTERN_KEYS),
               loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.035), columnspacing=1.2, handlelength=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out, "fig_sequence")


# ---------------------------------------------------------------------------------------------
# tab:accuracy — one representative source per problem, every pattern, 24 threads (e2e runs)
# ---------------------------------------------------------------------------------------------
def tab_accuracy(d, out: Path, summary: list):
    rows = [("reuse", "Reuse ($N_k = I$)"), ("S(A_0)", "$\\mathcal{S}(A_j)$"), ("Patt-0", "Patt-0"),
            ("Patt-1", "Patt-1"), ("S(A_k)", "$\\mathcal{S}(A_k)$"), ("global", "Global"),
            ("column", "Relative"), ("fixed", "Fixed fill")]
    sci = lambda v: f"{v:.1e}".replace("e-0", "e-")
    lines = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
             "Pattern & nnz/row & Map accuracy & Map (s) & Iterations & GMRES residual & Total (s) \\\\"]
    summary.append("## Accuracy per pattern (e2e, 24 threads, union)\n")
    for n, prob in enumerate(PROBLEMS):
        e = d[(d.experiment == "e2e") & (d.problem == prob) & (d.threads == 24)].copy()
        e["key"] = e.apply(mkey, axis=1)
        src = int(e[e["mode"] == "sam"].step.iloc[0])
        tgt = int(e[e["mode"] == "sam"].target.iloc[0])
        lines += ["\\midrule", f"\\multicolumn{{7}}{{l}}{{\\emph{{{PNAME[prob]}, $A_{{{tgt}}} \\leftarrow A_{{{src}}}$}}}} \\\\"]
        for k, lab in rows:
            r = e[e.key == k]
            if r.empty:
                continue
            r = r.iloc[0]
            nnz = "--" if k == "reuse" else f"{r.nnz_per_row:.1f}"
            mp = "--" if k == "reuse" else f"{r.map_min_ms / 1e3:.2f}"
            it = f"{int(r.iters)}" + ("$^\\dagger$" if r.converged == 0 else "")
            lines.append(f"{lab} & {nnz} & {sci(r.map_residual)} & {mp} & {it} & "
                         f"{sci(r.solve_relres)} & {r.total_min_ms / 1e3:.2f} \\\\")
            summary.append(f"- {prob} {tgt}<-{src} {k}: nnz/row {r.nnz_per_row:.1f}, map res {r.map_residual:.3e}, "
                           f"map {r.map_min_ms:.0f} ms, iters {int(r.iters)}, relres {r.solve_relres:.2e}, "
                           f"total {r.total_min_ms / 1e3:.2f} s")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_accuracy.tex").write_text("\n".join(lines) + "\n")
    summary.append("")


# ---------------------------------------------------------------------------------------------
# tab:sequence — totals over each sequence
# ---------------------------------------------------------------------------------------------
def tab_sequence(d, out: Path, summary: list):
    rows = [("recompute", None, "Recompute"), ("reuse", None, "Reuse"),
            ("S(A_0)", "source", "$\\mathcal{S}(A_j)$"), ("Patt-0", "source", "Patt-0"),
            ("Patt-1", "source", "Patt-1"), ("S(A_k)", "source", "$\\mathcal{S}(A_k)$")]
    for c, lab in [("global", "Global"), ("column", "Relative"), ("fixed", "Fixed fill")]:
        rows += [(c, "source", f"{lab}, source"), (c, "union", f"{lab}, union")]
    tot = {}
    for prob in PROBLEMS:
        s = d[(d.experiment == "sequence") & (d.problem == prob) & (d["mode"] != "target")].copy()
        s["key"] = s.apply(mkey, axis=1)
        for k, var, _ in rows:
            r = s[(s.key == k) & ((s.variant == var) if var else True)]
            if r.empty:
                continue
            tot[(k, var, prob)] = (r.total_min_ms.sum() / 1e3, int(r.iters.sum()), int((r.converged == 0).sum()), len(r))
    best = {p: min(v[0] for (k, var, pp), v in tot.items() if pp == p and v[2] == 0) for p in PROBLEMS}
    lines = ["\\begin{tabular}{l" + "r" * len(PROBLEMS) + "}", "\\toprule",
             "Method & " + " & ".join({"cd2d": "Conv.--diff.", "topopt": "Top. opt., small", "topopt_big": "Top. opt., large",
                                       "elast3d": "Elasticity"}[p] for p in PROBLEMS) + " \\\\",
             " & " + " & ".join(f"{int(tot[('recompute', None, p)][3])} systems" for p in PROBLEMS) + " \\\\", "\\midrule"]
    for k, var, lab in rows:
        cells = []
        for p in PROBLEMS:
            if (k, var, p) not in tot:
                cells.append("--")
                continue
            t, it, nc, n = tot[(k, var, p)]
            c = f"{t:,.1f}".replace(",", "{,}")
            if nc:
                c = f"$\\geq${c}$^\\dagger$"
            elif t <= 1.01 * best[p]:  # within 1% of the best: a tie at this noise level
                c = f"\\textbf{{{c}}}"
            cells.append(c)
        if k == "global" and var == "source":
            lines.append("\\midrule")
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    nc_big = tot[("reuse", None, "topopt_big")][2]
    lines.append(f"\\\\[2pt]{{\\footnotesize $^\\dagger$GMRES reached 2000 iterations without converging on "
                 f"{nc_big} of {tot[('reuse', None, 'topopt_big')][3]} systems; the total is a lower bound.}}")
    (out / "tab_sequence.tex").write_text("\n".join(lines) + "\n")

    summary.append("## Sequence totals (24 threads, seconds; iterations in parentheses)\n")
    summary.append("| method | " + " | ".join(PROBLEMS) + " |\n|---|" + "---|" * len(PROBLEMS))
    for k, var, lab in rows:
        cells = []
        for p in PROBLEMS:
            v = tot.get((k, var, p))
            cells.append("--" if v is None else f"{v[0]:.1f} ({v[1]}){' NC' + str(v[2]) if v[2] else ''}")
        summary.append(f"| {k} {var or ''} | " + " | ".join(cells) + " |")
    summary.append("")
    for p in PROBLEMS:
        b = min(((v[0], k, var) for (k, var, pp), v in tot.items() if pp == p and v[2] == 0))
        rc, ru = tot[("recompute", None, p)][0], tot[("reuse", None, p)][0]
        sj = tot[("S(A_0)", "source", p)][0]
        summary.append(f"- {p}: best {b[1]} {b[2]} {b[0]:.1f} s; vs recompute {rc / b[0]:.2f}x, vs reuse "
                       f"{ru / b[0]:.2f}x{' (lower bound)' if tot[('reuse', None, p)][2] else ''}, vs S(A_j) {sj / b[0]:.2f}x")
    summary.append("")


# ---------------------------------------------------------------------------------------------
# tab:params — sweep ranges and chosen values, plus a check that the choice is the minimum
# ---------------------------------------------------------------------------------------------
def tab_params(d, out: Path, summary: list):
    p = d[(d.experiment == "params") & (d["mode"] == "sam")]
    pair = {"cd2d": "$1 \\leftarrow 11$", "topopt": "$40 \\leftarrow 50$", "elast3d": "$1 \\leftarrow 35$"}
    fmt = lambda v: f"{v:g}"
    short = {"cd2d": "Conv.--diff.", "topopt": "Topology opt.", "elast3d": "Elasticity"}
    col = ">{\\raggedright\\arraybackslash}p{0.24\\textwidth}"
    lines = ["\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{ll" + col * 3 + "}", "\\toprule",
             "Sequence & Pair & Global $\\theta$ & Relative $\\tau$ & Fixed fill \\texttt{lfil} \\\\", "\\midrule"]
    summary.append("## Parameter choice check (24 threads, union; minimum total time per criterion)\n")
    for prob in PARAMS_PROBLEMS:
        cells = []
        for c in CRIT:
            v = sorted({value(x) for x in p[(p.problem == prob) & p.pattern.str.startswith(c + " ")].pattern})
            ch = CHOSEN[prob][c]
            cells.append(", ".join(f"\\textbf{{{fmt(x)}}}" if x == ch else fmt(x) for x in v))
            for var in ["union", "source"]:
                q = p[(p.problem == prob) & p.pattern.str.startswith(c + " ") & (p.variant == var)]
                b = q.loc[q.total_min_ms.idxmin()]
                chq = q[q.pattern.map(value) == ch]
                cht = chq.total_min_ms.iloc[0] / 1e3 if not chq.empty else float("nan")
                summary.append(f"- {prob} {c} {var}: argmin {b.pattern} {b.total_min_ms / 1e3:.2f} s; chosen "
                               f"{ch:g} {cht:.2f} s ({100 * (cht * 1e3 / b.total_min_ms - 1):+.1f}%)")
        lines.append(f"{short[prob]} & {pair[prob]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_params.tex").write_text("\n".join(lines) + "\n")
    summary.append("")


# ---------------------------------------------------------------------------------------------
# fig:phases — phase times (relative criterion, union) and speedup of pattern + map
# ---------------------------------------------------------------------------------------------
def fig_phases(ph: pd.DataFrame, it: pd.DataFrame, out: Path, summary: list):
    fig, axes = plt.subplots(2, 4, figsize=(TEXTWIDTH, 3.9))
    summary.append("## Phase scaling (union, ms at 1 / 24 / 96 threads; speedup of measured total)\n")
    for j, prob in enumerate(PROBLEMS):
        q = ph[ph.problem == prob]
        col = f"column {CHOSEN[prob]['column']:g}"
        u = q[(q.pattern == col) & (q.variant == "union")].pivot_table(index="threads", columns="phase", values="ms")
        u["sparsify_extend"] = u["pattern_filter"] + u["pattern_extend"] + u.get("post_filtration", 0)
        ax = axes[0, j]
        # stacked shares: absolute bars would make 96 threads ~1/60 the height of 1 thread
        pos = range(len(u.index))
        bottom = pd.Series(0.0, index=u.index)
        for key, lab in PHASE:
            share = 100 * u[key] / u["total"]
            ax.bar(pos, share, bottom=bottom, width=0.72, color=PHASE_COL[key], label=lab,
                   edgecolor="white", linewidth=0.5)
            bottom += share
        other = (100 - bottom).clip(lower=0)
        ax.bar(pos, other, bottom=bottom, width=0.72, color="#c3c2b7", edgecolor="white", linewidth=0.5)
        for x, t in zip(pos, u.index):
            ax.text(x, 102, f"{u.loc[t, 'total']:,.0f}", ha="center", va="bottom", rotation=90,
                    fontsize=5.5, color=INK2)
        ax.set_xticks(list(pos))
        ax.set_xticklabels([str(t) for t in u.index])
        ax.set_ylim(0, 128)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.spines["top"].set_visible(False)
        ax.set_title(PNAME[prob], fontsize=8)
        if j == 0:
            ax.set_ylabel("Share of time (%)")
        ax = axes[1, j]
        thr = sorted(q.threads.unique())
        ax.plot([1, 96], [1, 96], color="#c3c2b7", lw=1.0, zorder=1)
        ax.annotate("ideal", (72, 72), xytext=(4, -2), textcoords="offset points", ha="left", va="top",
                    fontsize=6.5, color=INK2)
        for c in CRIT:
            pat = f"{c} {CHOSEN[prob][c]:g}"
            t = q[(q.pattern == pat) & (q.variant == "union") & (q.phase == "total")].set_index("threads").ms
            ax.plot(t.index, t.loc[1] / t, color=M[c][1], marker=M[c][2])
            m = q[(q.pattern == pat) & (q.variant == "union")].pivot_table(index="threads", columns="phase", values="ms")
            summary.append(f"- {prob} {pat}: total {t.loc[1]:.1f}/{t.loc[24]:.1f}/{t.loc[96]:.1f} ms, speedup "
                           f"{t.loc[1] / t.loc[24]:.1f}x @24, {t.loc[1] / t.loc[96]:.1f}x @96; map speedup "
                           f"{m.loc[1, 'map'] / m.loc[96, 'map']:.1f}x @96; pattern share @96 "
                           f"{100 * (m.loc[96, ['pattern_merge', 'pattern_filter', 'pattern_extend']].sum()) / t.loc[96]:.0f}%")
        t = q[(q.pattern == "S(A_0)") & (q.phase == "total")].set_index("threads").ms
        ax.plot(t.index, t.loc[1] / t, color=M["S(A_0)"][1], marker=M["S(A_0)"][2])
        summary.append(f"- {prob} S(A_j): total {t.loc[1]:.0f}/{t.loc[24]:.0f}/{t.loc[96]:.0f} ms, speedup "
                       f"{t.loc[1] / t.loc[96]:.1f}x @96")
        g = it[(it.problem == prob) & (it.variant == "union") & (it.threads.isin([1, 24, 96]))]
        for pat, gg in g.groupby("pattern"):
            gg = gg.set_index("threads")
            summary.append(f"  - {pat} |I| {gg.mean_I.iloc[0]:.1f} |J| {gg.mean_J.iloc[0]:.1f}: GFLOP/s "
                           + " / ".join(f"{gg.gflops.get(tt, float('nan')):.1f}" for tt in [1, 24, 96]))
        thread_axis(ax)
        ax.set_ylim(0, 100)
        ax.set_yticks([1, 24, 48, 72, 96])
        ax.set_xlabel("Threads")
        if j == 0:
            ax.set_ylabel("Speedup")
    from matplotlib.patches import Patch
    h1 = [Patch(facecolor=PHASE_COL[k], label=l) for k, l in PHASE] + [Patch(facecolor="#c3c2b7", label="Other")]
    fig.legend(handles=h1, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04), columnspacing=1.2,
               handlelength=1.8, title="Phases, relative criterion, union (total time in ms above each bar)", title_fontsize=7)
    axes[1, 0].legend(handles=legend_handles(["global", "column", "fixed", "S(A_0)"]), loc="upper left",
                      handlelength=1.6, fontsize=6.5, borderaxespad=0.2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, "fig_phases")
    summary.append("")


# ---------------------------------------------------------------------------------------------
# fig:e2e — total time for one system against threads
# ---------------------------------------------------------------------------------------------
def fig_e2e(d, out: Path, summary: list):
    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH, 2.1))
    summary.append("## One system against threads (total s at 1 / 24 / 96)\n")
    for j, prob in enumerate(PROBLEMS):
        s = d[(d.experiment == "e2e") & (d.problem == prob) & (d["mode"] != "target")].copy()
        s["key"] = s.apply(mkey, axis=1)
        ax = axes[j]
        for k in SEQ_KEYS:
            r = s[s.key == k].sort_values("threads")
            if r.empty:
                continue
            ax.plot(r.threads, r.total_min_ms / 1e3, color=M[k][1], marker=M[k][2], markersize=3.2,
                    markerfacecolor=M[k][1] if k not in ("recompute", "reuse") else "none")
            nc = r.converged == 0
            if nc.any():
                ax.plot(r.threads[nc], r.total_min_ms[nc] / 1e3, ls="none", marker="o", markersize=7,
                        markerfacecolor="none", markeredgecolor=INK, markeredgewidth=0.7)
            r = r.set_index("threads")
            summary.append(f"- {prob} {k}: " + " / ".join(f"{r.total_min_ms.get(t, float('nan')) / 1e3:.1f}" for t in [1, 24, 96])
                           + (f" (iters {int(r.iters.iloc[0])}{', NOT CONVERGED' if nc.any() else ''})"))
        thread_axis(ax)
        ax.set_yscale("log")
        plain_log(ax)
        ax.set_title(PNAME[prob], fontsize=8)
        ax.set_xlabel("Threads")
        if j == 0:
            ax.set_ylabel("Total time (s)")
    fig.legend(handles=legend_handles(SEQ_KEYS) +
               [Line2D([], [], ls="none", marker="o", markersize=7, markerfacecolor="none",
                       markeredgecolor=INK, markeredgewidth=0.7, label="hit 2000 iterations")],
               loc="upper center", ncol=8, bbox_to_anchor=(0.5, 1.12), columnspacing=0.9, handlelength=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out, "fig_e2e")
    summary.append("")


# ---------------------------------------------------------------------------------------------
# Further studies: level, side, periodic, AMG
# ---------------------------------------------------------------------------------------------
def tab_level(d, out: Path, summary: list):
    q = d[(d.experiment == "level") & (d["mode"] == "sam")]
    lines = ["\\begin{tabular}{llrrrrr}", "\\toprule",
             "Sequence & Criterion & $\\ell$ & nnz/row & $\\|N_k A_k - A_j\\|_F/\\|A_j\\|_F$ & Iterations & Total (s) \\\\",
             "\\midrule"]
    summary.append("## Extension level (24 threads, union)\n")
    probs = [p for p in PARAMS_PROBLEMS if p in q.problem.unique()]
    for pi, prob in enumerate(probs):
        for ci, c in enumerate(CRIT):
            r = q[(q.problem == prob) & q.pattern.str.startswith(c + " ")].sort_values("level")
            for li, x in enumerate(r.itertuples()):
                lab = PNAME[prob] if ci == 0 and li == 0 else ""
                crit = f"{M[c][0]} {value(x.pattern):g}" if li == 0 else ""
                lines.append(f"{lab} & {crit} & {x.level} & {x.nnz_per_row:.1f} & {x.map_residual:.3e} & "
                             f"{x.iters} & {x.total_min_ms / 1e3:.2f} \\\\")
                summary.append(f"- {prob} {x.pattern} l={x.level}: {x.nnz_per_row:.1f} nnz/row, res {x.map_residual:.3e}, "
                               f"{x.iters} it, map {x.map_min_ms:.0f} ms, total {x.total_min_ms / 1e3:.2f} s")
        if pi < len(probs) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_level.tex").write_text("\n".join(lines).replace("$\\tau$", "$\\tau =$").replace("$\\theta$", "$\\theta =$") + "\n")
    summary.append("")


def tab_side(d, out: Path, summary: list):
    q = d[(d.experiment == "side") & (d["mode"] == "sam")]
    lines = ["\\begin{tabular}{lllrrrrrr}", "\\toprule",
             "Sequence & Pattern & Threads & \\multicolumn{2}{c}{Map (ms)} & Transposes (ms) & Share & "
             "\\multicolumn{2}{c}{Iterations} \\\\",
             "\\cmidrule(lr){4-5}\\cmidrule(lr){8-9}", " & & & row & column & & & row & column \\\\", "\\midrule"]
    summary.append("## Row-wise (left) vs column-wise (right) map\n")
    probs = [p for p in PROBLEMS if p in q.problem.unique()]
    for pi, prob in enumerate(probs):
        for pat in ["S(A_0)", f"column {CHOSEN[prob]['column']:g}"]:
            for ti, t in enumerate([1, 24, 96]):
                L = q[(q.problem == prob) & (q.pattern == pat) & (q.map_side == "left") & (q.threads == t)].iloc[0]
                R = q[(q.problem == prob) & (q.pattern == pat) & (q.map_side == "right") & (q.threads == t)].iloc[0]
                share = R.transpose_ms / R.map_min_ms
                pl = ("$\\mathcal{S}(A_j)$" if pat == "S(A_0)" else f"Relative {value(pat):g}") if ti == 0 else ""
                lines.append(f"{PNAME[prob] if ti == 0 and pat == 'S(A_0)' else ''} & {pl} & {t} & "
                             f"{L.map_min_ms:,.1f} & {R.map_min_ms:,.1f} & {R.transpose_ms:,.1f} & {100 * share:.0f}\\% & "
                             f"{L.iters} & {R.iters} \\\\".replace(",", "{,}"))
                summary.append(f"- {prob} {pat} t={t}: left {L.map_min_ms:.1f} ms right {R.map_min_ms:.1f} ms "
                               f"(transposes {R.transpose_ms:.1f} = {100 * share:.0f}%); iters L {L.iters} R {R.iters}; "
                               f"res L {L.map_residual:.3e} R {R.map_residual:.3e}")
        if pi < len(probs) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_side.tex").write_text("\n".join(lines) + "\n")
    summary.append("")


def periodic_runs(d, prob):
    q = d[(d.experiment == "periodic") & (d.problem == prob) & (d["mode"] != "target")]
    res = {}
    for run, r in q.groupby("run"):
        R = run.split("_R")[1]
        R = np.inf if R == "inf" else int(R)
        r = r.sort_values("step")
        res[R] = r
    return dict(sorted(res.items()))


def fig_periodic(d, out: Path, summary: list):
    probs = [p for p in PROBLEMS if p in d[d.experiment == "periodic"].problem.unique()]
    fig, axes = plt.subplots(1, len(probs), figsize=(TEXTWIDTH, 2.2))
    lines = ["\\begin{tabular}{lrrrr}", "\\toprule",
             "Sequence & $R$ & Recomputations & Iterations & Total (s) \\\\", "\\midrule"]
    summary.append("## Periodic recomputation (24 threads, union relative criterion)\n")
    for j, prob in enumerate(probs):
        runs = periodic_runs(d, prob)
        ax = axes[j]
        finite = [R for R in runs if np.isfinite(R)]
        for R, r in runs.items():
            color = INK if not np.isfinite(R) else RAMP[finite.index(R) + (len(RAMP) - len(finite))]
            lab = "never" if not np.isfinite(R) else f"$R = {R}$"
            ax.plot(r.step, r.total_min_ms.cumsum() / 1e3, color=color, label=lab, lw=1.3)
            nrec = int((r.precond_ms > 0).sum())
            tot = r.total_min_ms.sum() / 1e3
            rlab = "$\\infty$" if not np.isfinite(R) else str(R)
            plab = PNAME[prob] if R == list(runs)[0] else ""
            lines.append(f"{plab} & {rlab} & {nrec} & {int(r.iters.sum()):,} & {tot:,.1f} \\\\".replace(",", "{,}"))
            summary.append(f"- {prob} R={R}: {nrec} recomputations, {int(r.iters.sum())} iters, total {tot:.1f} s "
                           f"(ILUT {r.precond_ms.sum() / 1e3:.1f} s, map {r.map_min_ms.sum() / 1e3:.1f} s, "
                           f"GMRES {r.solve_min_ms.sum() / 1e3:.1f} s)")
        if j < len(probs) - 1:
            lines.append("\\midrule")
        ax.set_title(PNAME[prob], fontsize=8)
        ax.set_xlabel("System $k$")
        if j == 0:
            ax.set_ylabel("Cumulative time (s)")
        ax.legend(loc="upper left", handlelength=1.5)
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_periodic.tex").write_text("\n".join(lines) + "\n")
    fig.tight_layout()
    summary.append("")
    return fig


def tab_amg(d, out: Path, summary: list):
    q = d[(d.experiment == "amg") & (d["mode"] != "target")].copy()
    if q.empty:
        return
    q["key"] = q.apply(mkey, axis=1)
    lines = ["\\begin{tabular}{lrrrr}", "\\toprule",
             "Preconditioner & Recompute & Reuse & $\\mathcal{S}(A_j)$ & Relative \\\\", "\\midrule"]
    summary.append("## cd2d with AMG (sources 11-21, total s / iterations)\n")
    for pc, g in q.groupby("precond"):
        cells, s = [], []
        for k in ["recompute", "reuse", "S(A_0)", "column"]:
            r = g[g.key == k]
            cells.append(f"{r.total_min_ms.sum() / 1e3:.1f} ({int(r.iters.sum())})")
            s.append(f"{k} {r.total_min_ms.sum() / 1e3:.2f} s / {int(r.iters.sum())} it / setup "
                     f"{r.precond_ms.sum() / 1e3:.2f} s")
        lines.append(f"{pc} & " + " & ".join(cells) + " \\\\")
        summary.append(f"- {pc}: " + "; ".join(s))
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_amg.tex").write_text("\n".join(lines) + "\n")
    summary.append("")


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=root / "results" / "paper")
    ap.add_argument("--out", type=Path, default=root / "results" / "paper")
    a = ap.parse_args()
    figs, tabs = a.out / "figures", a.out / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.data / "runs.csv", dtype={"pattern": str})
    ph = pd.read_csv(a.data / "phases.csv", dtype={"pattern": str})
    it = pd.read_csv(a.data / "internals.csv", dtype={"pattern": str})
    style()
    summary = ["# Numbers for Section 5\n", "Generated by `scripts/plot_paper.py` from `runs.csv`, `phases.csv`, "
               "`internals.csv`. Times are minima over repetitions except whole-sequence GMRES solves (one run).\n"]
    fig_params(d, figs)
    tab_params(d, tabs, summary)
    fig_sequence(d, figs)
    tab_sequence(d, tabs, summary)
    tab_accuracy(d, tabs, summary)
    fig_phases(ph, it, figs, summary)
    fig_e2e(d, figs, summary)
    tab_level(d, tabs, summary)
    tab_side(d, tabs, summary)
    save(fig_periodic(d, tabs, summary), figs, "fig_periodic")
    tab_amg(d, tabs, summary)
    (a.out / "summary.md").write_text("\n".join(summary) + "\n")
    print(f"figures -> {figs}\ntables  -> {tabs}\nsummary -> {a.out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
