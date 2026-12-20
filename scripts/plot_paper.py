#!/usr/bin/env python3
"""Figures and tables for Section 5 of the paper.

    python3 scripts/plot_paper.py [--data results/paper] [--out results/paper]

Writes to <out>/figures/*.pdf, <out>/tables/*.tex and <out>/summary.md. Each figure is one PDF
named after its \\label in paper/main.tex (fig_params.pdf -> fig:params, ...), vector, fonts embedded
(Type 42), sized for the single-column CAS text width. A PNG preview is written next to each PDF.
Tables use booktabs only.

Colour: the reference categorical palette, light steps, validated with the dataviz skill's
validate_palette.js (all checks pass; three slots are below 3:1 on white, so every value is also in a
table). Each method keeps one colour AND one marker in every figure, so identity never rests on colour
alone. Recompute and reuse are neutral ink.

Pattern labels follow pattern_bench: "global 0.2", "column 0.4", "fixed 4" (criterion and value),
or a fixed name such as "S(A_0)". S(A_0) is printed as S(A_j), the pattern of the target.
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
PROBLEM_NAMES = {"cd2d": "Convection–diffusion", "topopt": "Topology opt., small",
                 "topopt_big": "Topology opt., large", "elast3d": "Elasticity with damage"}
PARAMS_PROBLEMS = ["cd2d", "topopt", "elast3d"]
PARAMS_MAX_NNZ = 75  # fig:params omits the widest global patterns (130-330 nnz/row)
# Chosen operating points (scripts/run_experiments.sh); topopt_big uses topopt's.
CHOSEN = {"cd2d": {"global": 0.2, "column": 0.3, "fixed": 2},
          "topopt": {"global": 0.2, "column": 0.4, "fixed": 4},
          "topopt_big": {"global": 0.2, "column": 0.4, "fixed": 4},
          "elast3d": {"global": 0.2, "column": 0.4, "fixed": 8}}

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# method key -> (label, colour, marker)
METHOD_STYLE = {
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
CRITERIA = ["global", "column", "fixed"]  # the sparsification criteria, whose labels carry a value
# Sparsification and extension are folded into one line: together a few ms, and four phase hues next
# to the four speedup hues in the same figure cannot clear the all-pairs CVD and normal-vision floors.
# Violet / magenta / green pass all-pairs (validate_palette.js --pairs all). phases.csv keeps the split.
PHASES = [("pattern_merge", "Union"), ("sparsify_extend", "Sparsify + extend"), ("map", "Least squares")]
PHASE_COLOURS = {"pattern_merge": "#6250d6", "sparsify_extend": "#e87ba4", "map": "#008300"}
PHASE_MARKERS = {"pattern_merge": "o", "sparsify_extend": "s", "map": "D"}  # not used by any figure at present
THREAD_TICKS = [1, 24, 48, 72, 96]  # 12 is plotted but unlabelled: it collides with 1 and 24


def thread_axis(ax):
    """Linear thread axis with the sweep's points as ticks (log spacing crowds 48/72/96)."""
    ax.set_xlim(-3, 100)
    ax.set_xticks(THREAD_TICKS)
    ax.set_xticklabels([str(t) for t in THREAD_TICKS])

TEXTWIDTH = 6.5  # inches; CAS single column


def style():
    """Matplotlib settings shared by every figure."""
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
    target_axis = ax.yaxis if axis == "y" else ax.xaxis
    target_axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    target_axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    target_axis.set_minor_locator(NullLocator())


def family(pattern: str) -> str:
    """The criterion of a pattern label ("column 0.4" -> "column"), or the label itself for named patterns."""
    return pattern.split()[0] if pattern.split()[0] in CRITERIA else pattern


def pattern_value(pattern: str) -> float:
    """The parameter value of a criterion label ("column 0.4" -> 0.4)."""
    return float(pattern.split()[1])


def method_key(row) -> str:
    """The METHOD_STYLE key of a runs.csv row: its mode for recompute and reuse, else its pattern family."""
    return row["mode"] if row["mode"] in ("recompute", "reuse") else family(row["pattern"])


def legend_handles(keys, variants=False):
    """Legend entries for the given METHOD_STYLE keys; with `variants`, also the union / source line styles."""
    handles = [Line2D([], [], color=METHOD_STYLE[k][1], marker=METHOD_STYLE[k][2], label=METHOD_STYLE[k][0],
                      markersize=4.5, markerfacecolor=METHOD_STYLE[k][1] if k not in ("recompute", "reuse") else "none")
               for k in keys]
    if variants:
        handles += [Line2D([], [], color=INK2, marker="o", label="union", markersize=4.5),
                    Line2D([], [], color=INK2, marker="o", ls="--", markerfacecolor="white", label="source",
                           markersize=4.5)]
    return handles


def save(fig, out: Path, name: str):
    """Writes the figure as <name>.pdf and a <name>.png preview, then closes it."""
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)  # preview only; the manuscript uses the PDF
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# fig:params — iterations and total time against nnz/row of N, per problem
# ---------------------------------------------------------------------------------------------
def fig_params(runs: pd.DataFrame, out: Path):
    """Rows are iterations and total time, columns the problems, as in fig:sequence.

    Only patterns up to PARAMS_MAX_NNZ nonzeros per row are drawn: the widest global patterns
    take 80-715 s and would flatten the range the choice is made in. The caption gives them.
    """
    from matplotlib.ticker import LogLocator, MaxNLocator
    params_sam = runs[(runs.experiment == "params") & (runs["mode"] == "sam")]
    rowspec = [("iters", "GMRES iterations", 1), ("total_min_ms", "Total time (s)", 1e-3)]  # (column, label, scale)
    fig, axes = plt.subplots(len(rowspec), len(PARAMS_PROBLEMS), figsize=(TEXTWIDTH, 3.9), sharex="col")
    for j, problem in enumerate(PARAMS_PROBLEMS):
        problem_rows = params_sam[(params_sam.problem == problem) & (params_sam.nnz_per_row <= PARAMS_MAX_NNZ)]
        for i, (column, ylabel, scale) in enumerate(rowspec):
            ax = axes[i, j]
            # One line per criterion and variant: union solid with filled markers, source dashed with open ones.
            for criterion in CRITERIA:
                for variant, linestyle, facecolor in [("union", "-", None), ("source", "--", "white")]:
                    series = problem_rows[(problem_rows.pattern.str.startswith(criterion + " "))
                                          & (problem_rows.variant == variant)].sort_values("nnz_per_row")
                    if series.empty:
                        continue
                    ax.plot(series.nnz_per_row, series[column] * scale, ls=linestyle, color=METHOD_STYLE[criterion][1],
                            marker=METHOD_STYLE[criterion][2],
                            markerfacecolor=facecolor or METHOD_STYLE[criterion][1], markeredgewidth=0.9)
            ax.set_xscale("log")
            plain_log(ax, "x")
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))  # 1, 10, 100
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=(column == "iters")))
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 0:
                ax.set_title(PROBLEM_NAMES[problem], fontsize=8)
            if i == len(rowspec) - 1:
                ax.set_xlabel("Nonzeros per row of $N_k$")
    fig.legend(handles=legend_handles(["global", "column", "fixed"], variants=True), loc="upper center", ncol=8,
               bbox_to_anchor=(0.5, 1.05), handlelength=2.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for ax in axes[:, 0]:  # same distance from the axis in every row
        ax.yaxis.set_label_coords(-0.27, 0.5)
    save(fig, out, "fig_params")


# ---------------------------------------------------------------------------------------------
# fig:sequence — per-source iterations and total time
# ---------------------------------------------------------------------------------------------
SEQ_KEYS = ["recompute", "reuse", "S(A_0)", "Patt-1", "global", "column", "fixed"]


def seq_rows(runs, problem):
    """Non-target sequence rows of one problem, with a `key` column (method_key).

    Keeps recompute and reuse, the criteria on the union, and the named patterns on the source.
    """
    rows = runs[(runs.experiment == "sequence") & (runs.problem == problem) & (runs["mode"] != "target")].copy()
    rows["key"] = rows.apply(method_key, axis=1)
    keep = rows["mode"].isin(["recompute", "reuse"]) | ((rows.key.isin(CRITERIA)) & (rows.variant == "union")) | \
        (rows.key.isin(["S(A_0)", "S(A_k)", "Patt-0", "Patt-1"]) & (rows.variant == "source"))
    return rows[keep]


SEQ_PATTERN_KEYS = ["S(A_0)", "Patt-1", "global", "column", "fixed"]


def fig_sequence(runs, out: Path):
    """SAM patterns only: recompute and reuse are compared in tab:sequence and fig:e2e."""
    rowspec = [("map_residual", "Map accuracy", 1), ("iters", "GMRES iterations", 1),
               ("total_min_ms", "Total time (s)", 1e-3)]  # (column, label, scale)
    fig, axes = plt.subplots(len(rowspec), 4, figsize=(TEXTWIDTH, 5.4), sharex="col")
    for j, problem in enumerate(PROBLEMS):
        rows = seq_rows(runs, problem)
        for i, (column, ylabel, scale) in enumerate(rowspec):
            ax = axes[i, j]
            for key in SEQ_PATTERN_KEYS:
                key_rows = rows[rows.key == key].sort_values("step")
                if key_rows.empty:
                    continue
                converged = key_rows.converged == 1
                ax.plot(key_rows.step, key_rows[column] * scale, color=METHOD_STYLE[key][1], marker=METHOD_STYLE[key][2],
                        markersize=2.8, lw=1.1,
                        markerfacecolor=METHOD_STYLE[key][1] if key not in ("recompute", "reuse") else "none")
                if (~converged).any():  # capped at maxit: ring the point
                    ax.plot(key_rows.step[~converged], key_rows[column][~converged] * scale, ls="none", marker="o",
                            markersize=7, markerfacecolor="none", markeredgecolor=INK, markeredgewidth=0.7)
            ax.set_yscale("log")
            plain_log(ax)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 0:
                ax.set_title(PROBLEM_NAMES[problem], fontsize=8)
            if i == len(rowspec) - 1:
                ax.set_xlabel("System $k$")
    fig.legend(handles=legend_handles(SEQ_PATTERN_KEYS),
               loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.035), columnspacing=1.2, handlelength=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ax in axes[:, 0]:  # same distance from the axis in every row (align_ylabels is undone by bbox tight)
        ax.yaxis.set_label_coords(-0.36, 0.5)
    save(fig, out, "fig_sequence")


# ---------------------------------------------------------------------------------------------
# tab:accuracy — one representative source per problem, every pattern, 24 threads (e2e runs)
# ---------------------------------------------------------------------------------------------
def tab_accuracy(runs, out: Path, summary: list):
    """One block per problem: the first e2e row at 24 threads of each method, in table_rows order.

    The variant is not filtered, so for a criterion this is whichever of union or source comes
    first in runs.csv.
    """
    table_rows = [("reuse", "Reuse ($N_k = I$)"), ("S(A_0)", "$\\mathcal{S}(A_j)$"), ("Patt-0", "Patt-0"),
                  ("Patt-1", "Patt-1"), ("S(A_k)", "$\\mathcal{S}(A_k)$"), ("global", "Global"),
                  ("column", "Relative"), ("fixed", "Fixed fill")]
    sci_format = lambda v: f"{v:.1e}".replace("e-0", "e-")  # 1.2e-05 -> 1.2e-5
    lines = ["\\begin{tabular}{lrrrrr}", "\\toprule",
             "Pattern & nnz/row & Map accuracy & Map (s) & Iterations & Total (s) \\\\"]
    summary.append("## Accuracy per pattern (e2e, 24 threads, union)\n")
    for problem in PROBLEMS:
        e2e_rows = runs[(runs.experiment == "e2e") & (runs.problem == problem) & (runs.threads == 24)].copy()
        e2e_rows["key"] = e2e_rows.apply(method_key, axis=1)
        source_idx = int(e2e_rows[e2e_rows["mode"] == "sam"].step.iloc[0])
        target_idx = int(e2e_rows[e2e_rows["mode"] == "sam"].target.iloc[0])
        lines += ["\\midrule",
                  f"\\multicolumn{{6}}{{l}}{{\\emph{{{PROBLEM_NAMES[problem]}, $A_{{{target_idx}}} \\leftarrow A_{{{source_idx}}}$}}}} \\\\"]
        for key, label in table_rows:
            key_rows = e2e_rows[e2e_rows.key == key]
            if key_rows.empty:
                continue
            row = key_rows.iloc[0]
            nnz_text = "--" if key == "reuse" else f"{row.nnz_per_row:.1f}"
            map_text = "--" if key == "reuse" else f"{row.map_min_ms / 1e3:.2f}"
            iters_text = f"{int(row.iters)}" + ("$^\\dagger$" if row.converged == 0 else "")
            lines.append(f"{label} & {nnz_text} & {sci_format(row.map_residual)} & {map_text} & {iters_text} & "
                         f"{row.total_min_ms / 1e3:.2f} \\\\")
            summary.append(f"- {problem} {target_idx}<-{source_idx} {key}: nnz/row {row.nnz_per_row:.1f}, "
                           f"map res {row.map_residual:.3e}, "
                           f"map {row.map_min_ms:.0f} ms, iters {int(row.iters)}, relres {row.solve_relres:.2e}, "
                           f"total {row.total_min_ms / 1e3:.2f} s")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_accuracy.tex").write_text("\n".join(lines) + "\n")
    summary.append("")


# ---------------------------------------------------------------------------------------------
# tab:sequence — totals over each sequence
# ---------------------------------------------------------------------------------------------
def tab_sequence(runs, out: Path, summary: list):
    """Total time over each sequence per method; the fastest converged method per problem, and any
    within 1% of it, in bold. A total with non-converged systems is marked as a lower bound."""
    table_rows = [("recompute", None, "Recompute"), ("reuse", None, "Reuse"),
                  ("S(A_0)", "source", "$\\mathcal{S}(A_j)$"), ("Patt-0", "source", "Patt-0"),
                  ("Patt-1", "source", "Patt-1"), ("S(A_k)", "source", "$\\mathcal{S}(A_k)$")]
    for criterion, label in [("global", "Global"), ("column", "Relative"), ("fixed", "Fixed fill")]:
        table_rows += [(criterion, "source", f"{label}, source"), (criterion, "union", f"{label}, union")]
    # (key, variant, problem) -> (total s, iterations, systems not converged, systems)
    totals = {}
    for problem in PROBLEMS:
        rows = runs[(runs.experiment == "sequence") & (runs.problem == problem) & (runs["mode"] != "target")].copy()
        rows["key"] = rows.apply(method_key, axis=1)
        for key, variant, _ in table_rows:
            method_rows = rows[(rows.key == key) & ((rows.variant == variant) if variant else True)]
            if method_rows.empty:
                continue
            totals[(key, variant, problem)] = (method_rows.total_min_ms.sum() / 1e3, int(method_rows.iters.sum()),
                                               int((method_rows.converged == 0).sum()), len(method_rows))
    best_total = {p: min(v[0] for (k, var, pp), v in totals.items() if pp == p and v[2] == 0) for p in PROBLEMS}
    lines = ["\\begin{tabular}{l" + "r" * len(PROBLEMS) + "}", "\\toprule",
             "Method & " + " & ".join({"cd2d": "Conv.--diff.", "topopt": "Top. opt., small", "topopt_big": "Top. opt., large",
                                       "elast3d": "Elasticity"}[p] for p in PROBLEMS) + " \\\\",
             " & " + " & ".join(f"{int(totals[('recompute', None, p)][3])} systems" for p in PROBLEMS) + " \\\\", "\\midrule"]
    for key, variant, label in table_rows:
        cells = []
        for problem in PROBLEMS:
            if (key, variant, problem) not in totals:
                cells.append("--")
                continue
            total_s, iters, num_not_converged, num_systems = totals[(key, variant, problem)]
            cell = f"{total_s:,.1f}".replace(",", "{,}")  # LaTeX thousands separator
            if num_not_converged:
                cell = f"$\\geq${cell}$^\\dagger$"
            elif total_s <= 1.01 * best_total[problem]:  # within 1% of the best: a tie at this noise level
                cell = f"\\textbf{{{cell}}}"
            cells.append(cell)
        if key == "global" and variant == "source":  # rule between the baselines and the criteria
            lines.append("\\midrule")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    num_not_converged_big = totals[("reuse", None, "topopt_big")][2]
    lines.append(f"\\\\[2pt]{{\\footnotesize $^\\dagger$GMRES reached 2000 iterations without converging on "
                 f"{num_not_converged_big} of {totals[('reuse', None, 'topopt_big')][3]} systems; the total is a lower bound.}}")
    (out / "tab_sequence.tex").write_text("\n".join(lines) + "\n")

    summary.append("## Sequence totals (24 threads, seconds; iterations in parentheses)\n")
    summary.append("| method | " + " | ".join(PROBLEMS) + " |\n|---|" + "---|" * len(PROBLEMS))
    for key, variant, label in table_rows:
        cells = []
        for problem in PROBLEMS:
            total = totals.get((key, variant, problem))
            cells.append("--" if total is None else f"{total[0]:.1f} ({total[1]}){' NC' + str(total[2]) if total[2] else ''}")
        summary.append(f"| {key} {variant or ''} | " + " | ".join(cells) + " |")
    summary.append("")
    for problem in PROBLEMS:
        best = min(((v[0], k, var) for (k, var, pp), v in totals.items() if pp == problem and v[2] == 0))  # (s, key, variant)
        recompute_s, reuse_s = totals[("recompute", None, problem)][0], totals[("reuse", None, problem)][0]
        target_pattern_s = totals[("S(A_0)", "source", problem)][0]
        summary.append(f"- {problem}: best {best[1]} {best[2]} {best[0]:.1f} s; vs recompute {recompute_s / best[0]:.2f}x, vs reuse "
                       f"{reuse_s / best[0]:.2f}x{' (lower bound)' if totals[('reuse', None, problem)][2] else ''}, "
                       f"vs S(A_j) {target_pattern_s / best[0]:.2f}x")
    summary.append("")


# ---------------------------------------------------------------------------------------------
# tab:params — sweep ranges and chosen values, plus a check that the choice is the minimum
# ---------------------------------------------------------------------------------------------
def tab_params(runs, out: Path, summary: list):
    """The values swept for each criterion, with the chosen one in bold. The summary compares the
    chosen value's total time with the fastest value of the sweep, for each variant."""
    params_sam = runs[(runs.experiment == "params") & (runs["mode"] == "sam")]
    system_pair = {"cd2d": "$1 \\leftarrow 11$", "topopt": "$40 \\leftarrow 50$", "elast3d": "$1 \\leftarrow 35$"}
    fmt_value = lambda v: f"{v:g}"
    short_names = {"cd2d": "Conv.--diff.", "topopt": "Topology opt.", "elast3d": "Elasticity"}
    wrap_column = ">{\\raggedright\\arraybackslash}p{0.24\\textwidth}"  # value lists wrap inside the cell
    lines = ["\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{ll" + wrap_column * 3 + "}", "\\toprule",
             "Sequence & Pair & Global $\\theta$ & Relative $\\tau$ & Fixed fill \\texttt{lfil} \\\\", "\\midrule"]
    summary.append("## Parameter choice check (24 threads, union; minimum total time per criterion)\n")
    for problem in PARAMS_PROBLEMS:
        cells = []
        for criterion in CRITERIA:
            criterion_rows = params_sam[(params_sam.problem == problem) & params_sam.pattern.str.startswith(criterion + " ")]
            values = sorted({pattern_value(x) for x in criterion_rows.pattern})
            chosen = CHOSEN[problem][criterion]
            cells.append(", ".join(f"\\textbf{{{fmt_value(x)}}}" if x == chosen else fmt_value(x) for x in values))
            for variant in ["union", "source"]:
                variant_rows = params_sam[(params_sam.problem == problem) & params_sam.pattern.str.startswith(criterion + " ")
                                          & (params_sam.variant == variant)]
                best_row = variant_rows.loc[variant_rows.total_min_ms.idxmin()]
                chosen_rows = variant_rows[variant_rows.pattern.map(pattern_value) == chosen]
                chosen_s = chosen_rows.total_min_ms.iloc[0] / 1e3 if not chosen_rows.empty else float("nan")
                summary.append(f"- {problem} {criterion} {variant}: argmin {best_row.pattern} {best_row.total_min_ms / 1e3:.2f} s; "
                               f"chosen {chosen:g} {chosen_s:.2f} s ({100 * (chosen_s * 1e3 / best_row.total_min_ms - 1):+.1f}%)")
        lines.append(f"{short_names[problem]} & {system_pair[problem]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_params.tex").write_text("\n".join(lines) + "\n")
    summary.append("")


# ---------------------------------------------------------------------------------------------
# fig:phases — phase times (relative criterion, union) and speedup of pattern + map
# ---------------------------------------------------------------------------------------------
def drop_post_filtration(phases: pd.DataFrame) -> pd.DataFrame:
    """Older phase_bench runs also timed a post-filtration of the map that no method uses.
    Removes that phase and takes its time out of the measured total."""
    key = ["problem", "origin", "run", "pattern", "variant", "threads"]
    post_ms = phases[phases.phase == "post_filtration"].set_index(key).ms
    phases = phases[phases.phase != "post_filtration"].copy()
    if not post_ms.empty:
        is_total = phases.phase == "total"
        # The post-filtration time of each total row's run, or 0 where it had none.
        post_for_total = post_ms.reindex(pd.MultiIndex.from_frame(phases.loc[is_total, key])).fillna(0.0)
        phases.loc[is_total, "ms"] -= post_for_total.to_numpy()
    return phases


def fig_phases(phases: pd.DataFrame, internals: pd.DataFrame, out: Path, summary: list):
    """Top row: share of each phase in the total, per thread count, for the chosen relative pattern
    on the union. Bottom row: speedup of the measured total against threads for each criterion's
    chosen pattern and S(A_j)."""
    fig, axes = plt.subplots(2, 4, figsize=(TEXTWIDTH, 3.9))
    summary.append("## Phase scaling (union, ms at 1 / 24 / 96 threads; speedup of measured total)\n")
    for j, problem in enumerate(PROBLEMS):
        problem_phases = phases[phases.problem == problem]
        column_pattern = f"column {CHOSEN[problem]['column']:g}"
        # Phase times of the chosen relative pattern, indexed by threads, one column per phase.
        phase_ms = problem_phases[(problem_phases.pattern == column_pattern) & (problem_phases.variant == "union")] \
            .pivot_table(index="threads", columns="phase", values="ms")
        phase_ms["sparsify_extend"] = phase_ms["pattern_filter"] + phase_ms["pattern_extend"]
        ax = axes[0, j]
        # stacked shares: absolute bars would make 96 threads ~1/60 the height of 1 thread
        bar_positions = range(len(phase_ms.index))
        bottom = pd.Series(0.0, index=phase_ms.index)
        for phase, label in PHASES:
            share = 100 * phase_ms[phase] / phase_ms["total"]
            ax.bar(bar_positions, share, bottom=bottom, width=0.72, color=PHASE_COLOURS[phase], label=label,
                   edgecolor="white", linewidth=0.5)
            bottom += share
        other = (100 - bottom).clip(lower=0)  # time in the total that no phase accounts for
        ax.bar(bar_positions, other, bottom=bottom, width=0.72, color="#c3c2b7", edgecolor="white", linewidth=0.5)
        for x, threads in zip(bar_positions, phase_ms.index):
            ax.text(x, 102, f"{phase_ms.loc[threads, 'total']:,.0f}", ha="center", va="bottom", rotation=90,
                    fontsize=5.5, color=INK2)
        ax.set_xticks(list(bar_positions))
        ax.set_xticklabels([str(t) for t in phase_ms.index])
        ax.set_ylim(0, 128)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.spines["top"].set_visible(False)
        ax.set_title(PROBLEM_NAMES[problem], fontsize=8)
        if j == 0:
            ax.set_ylabel("Share of time (%)")

        ax = axes[1, j]
        ax.plot([1, 96], [1, 96], color="#c3c2b7", lw=1.0, zorder=1)
        ax.annotate("ideal", (72, 72), xytext=(4, -2), textcoords="offset points", ha="left", va="top",
                    fontsize=6.5, color=INK2)
        for criterion in CRITERIA:
            pattern = f"{criterion} {CHOSEN[problem][criterion]:g}"
            pattern_rows = problem_phases[(problem_phases.pattern == pattern) & (problem_phases.variant == "union")]
            total_ms = pattern_rows[pattern_rows.phase == "total"].set_index("threads").ms
            ax.plot(total_ms.index, total_ms.loc[1] / total_ms, color=METHOD_STYLE[criterion][1],
                    marker=METHOD_STYLE[criterion][2])
            pattern_phase_ms = pattern_rows.pivot_table(index="threads", columns="phase", values="ms")
            summary.append(f"- {problem} {pattern}: total {total_ms.loc[1]:.1f}/{total_ms.loc[24]:.1f}/{total_ms.loc[96]:.1f} ms, "
                           f"speedup {total_ms.loc[1] / total_ms.loc[24]:.1f}x @24, {total_ms.loc[1] / total_ms.loc[96]:.1f}x @96; "
                           f"map speedup {pattern_phase_ms.loc[1, 'map'] / pattern_phase_ms.loc[96, 'map']:.1f}x @96; "
                           f"pattern share @96 "
                           f"{100 * (pattern_phase_ms.loc[96, ['pattern_merge', 'pattern_filter', 'pattern_extend']].sum()) / total_ms.loc[96]:.0f}%")
        # S(A_0) has one variant only, so it is selected by pattern alone.
        total_ms = problem_phases[(problem_phases.pattern == "S(A_0)") & (problem_phases.phase == "total")].set_index("threads").ms
        ax.plot(total_ms.index, total_ms.loc[1] / total_ms, color=METHOD_STYLE["S(A_0)"][1], marker=METHOD_STYLE["S(A_0)"][2])
        summary.append(f"- {problem} S(A_j): total {total_ms.loc[1]:.0f}/{total_ms.loc[24]:.0f}/{total_ms.loc[96]:.0f} ms, "
                       f"speedup {total_ms.loc[1] / total_ms.loc[96]:.1f}x @96")
        problem_internals = internals[(internals.problem == problem) & (internals.variant == "union")
                                      & (internals.threads.isin([1, 24, 96]))]
        for pattern, pattern_internals in problem_internals.groupby("pattern"):
            pattern_internals = pattern_internals.set_index("threads")
            summary.append(f"  - {pattern} |I| {pattern_internals.mean_I.iloc[0]:.1f} |J| {pattern_internals.mean_J.iloc[0]:.1f}: "
                           f"GFLOP/s " + " / ".join(f"{pattern_internals.gflops.get(t, float('nan')):.1f}" for t in [1, 24, 96]))
        thread_axis(ax)
        ax.set_ylim(0, 100)
        ax.set_yticks([1, 24, 48, 72, 96])
        ax.set_xlabel("Threads")
        if j == 0:
            ax.set_ylabel("Speedup")
    from matplotlib.patches import Patch
    phase_handles = [Patch(facecolor=PHASE_COLOURS[phase], label=label) for phase, label in PHASES] + \
        [Patch(facecolor="#c3c2b7", label="Other")]
    fig.legend(handles=phase_handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04), columnspacing=1.2,
               handlelength=1.8, title="Phases, relative criterion, union (total time in ms above each bar)", title_fontsize=7)
    axes[1, 0].legend(handles=legend_handles(["global", "column", "fixed", "S(A_0)"]), loc="upper left",
                      handlelength=1.6, fontsize=6.5, borderaxespad=0.2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, "fig_phases")
    summary.append("")


# ---------------------------------------------------------------------------------------------
# fig:e2e — total time for one system against threads
# ---------------------------------------------------------------------------------------------
def fig_e2e(runs, out: Path, summary: list):
    """Total time of one system against threads, per method; non-converged points are ringed."""
    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH, 2.1))
    summary.append("## One system against threads (total s at 1 / 24 / 96)\n")
    for j, problem in enumerate(PROBLEMS):
        rows = runs[(runs.experiment == "e2e") & (runs.problem == problem) & (runs["mode"] != "target")].copy()
        rows["key"] = rows.apply(method_key, axis=1)
        ax = axes[j]
        for key in SEQ_KEYS:
            key_rows = rows[rows.key == key].sort_values("threads")
            if key_rows.empty:
                continue
            ax.plot(key_rows.threads, key_rows.total_min_ms / 1e3, color=METHOD_STYLE[key][1], marker=METHOD_STYLE[key][2],
                    markersize=3.2, markerfacecolor=METHOD_STYLE[key][1] if key not in ("recompute", "reuse") else "none")
            not_converged = key_rows.converged == 0
            if not_converged.any():
                ax.plot(key_rows.threads[not_converged], key_rows.total_min_ms[not_converged] / 1e3, ls="none", marker="o",
                        markersize=7, markerfacecolor="none", markeredgecolor=INK, markeredgewidth=0.7)
            key_rows = key_rows.set_index("threads")
            # Iterations are reported for the lowest thread count only.
            summary.append(f"- {problem} {key}: "
                           + " / ".join(f"{key_rows.total_min_ms.get(t, float('nan')) / 1e3:.1f}" for t in [1, 24, 96])
                           + (f" (iters {int(key_rows.iters.iloc[0])}{', NOT CONVERGED' if not_converged.any() else ''})"))
        thread_axis(ax)
        ax.set_yscale("log")
        plain_log(ax)
        ax.set_title(PROBLEM_NAMES[problem], fontsize=8)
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
# Further studies: side, balance, periodic
# ---------------------------------------------------------------------------------------------
def tab_side(runs, out: Path, summary: list):
    """Row-wise (left) against column-wise (right) map: map time, transpose time and its share of
    the right map, and iterations, for S(A_j) and the chosen relative pattern at 1, 24 and 96 threads."""
    side_sam = runs[(runs.experiment == "side") & (runs["mode"] == "sam")]
    lines = ["\\begin{tabular}{lllrrrrrr}", "\\toprule",
             "Sequence & Pattern & Threads & \\multicolumn{2}{c}{Map (ms)} & Transposes (ms) & Share & "
             "\\multicolumn{2}{c}{Iterations} \\\\",
             "\\cmidrule(lr){4-5}\\cmidrule(lr){8-9}", " & & & row & column & & & row & column \\\\", "\\midrule"]
    summary.append("## Row-wise (left) vs column-wise (right) map\n")
    problems = [p for p in PROBLEMS if p in side_sam.problem.unique()]
    for problem_idx, problem in enumerate(problems):
        for pattern in ["S(A_0)", f"column {CHOSEN[problem]['column']:g}"]:
            for thread_idx, threads in enumerate([1, 24, 96]):
                selected = side_sam[(side_sam.problem == problem) & (side_sam.pattern == pattern) & (side_sam.threads == threads)]
                left = selected[selected.map_side == "left"].iloc[0]
                right = selected[selected.map_side == "right"].iloc[0]
                share = right.transpose_ms / right.map_min_ms
                # Sequence and pattern names only on the first line of their block.
                pattern_label = ("$\\mathcal{S}(A_j)$" if pattern == "S(A_0)" else f"Relative {pattern_value(pattern):g}") \
                    if thread_idx == 0 else ""
                lines.append(f"{PROBLEM_NAMES[problem] if thread_idx == 0 and pattern == 'S(A_0)' else ''} & {pattern_label} & {threads} & "
                             f"{left.map_min_ms:,.1f} & {right.map_min_ms:,.1f} & {right.transpose_ms:,.1f} & {100 * share:.0f}\\% & "
                             f"{left.iters} & {right.iters} \\\\".replace(",", "{,}"))
                summary.append(f"- {problem} {pattern} t={threads}: left {left.map_min_ms:.1f} ms right {right.map_min_ms:.1f} ms "
                               f"(transposes {right.transpose_ms:.1f} = {100 * share:.0f}%); iters L {left.iters} R {right.iters}; "
                               f"res L {left.map_residual:.3e} R {right.map_residual:.3e}")
        if problem_idx < len(problems) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_side.tex").write_text("\n".join(lines) + "\n")
    summary.append("")


BAL_PATTERNS = ["S(A_0)", "global", "column", "fixed"]


def tab_balance(data: Path, out: Path, summary: list, threads: int = 96):
    """Load balance of the map loop at `threads` threads, union patterns at the chosen values.

    Equal blocks: balance_bench's cost-model ratio of the most loaded of `threads` equal contiguous
    blocks to the mean (static_model). Dynamic: measured busy time of the busiest thread over the mean
    under TBB's default partitioner. Does nothing if balance.csv is missing.
    """
    if not (data / "balance.csv").exists():
        return
    balance = pd.read_csv(data / "balance.csv")
    model = pd.read_csv(data / "balance_model.csv")
    cost = pd.read_csv(data / "balance_cost.csv")
    if "schedule" in balance:  # paper_balance also timed static and fine schedules
        balance = balance[balance.schedule == "dynamic"]
    balance = balance[balance.threads == threads].copy()
    balance["imbalance"] = balance.busy_max_ms / balance.busy_mean_ms
    model = model[model.threads == threads]

    def chosen_pattern(problem, key):
        """The pattern label used for `key`: S(A_0) itself, or the criterion at its chosen value."""
        return "S(A_0)" if key == "S(A_0)" else f"{key} {CHOSEN[problem][key]:g}"

    header_cells = " & ".join(METHOD_STYLE[k][0] if k != "fixed" else "Fixed" for k in BAL_PATTERNS)
    lines = ["\\begin{tabular}{lrrrrrrrr}", "\\toprule",
             " & \\multicolumn{4}{c}{Equal blocks (model)} & \\multicolumn{4}{c}{Dynamic (measured)} \\\\",
             "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
             f"Sequence & {header_cells} & {header_cells} \\\\", "\\midrule"]
    summary.append(f"## Load balance of the map loop, {threads} threads, union\n")
    for problem in [p for p in PROBLEMS if p in balance.problem.unique()]:
        model_imbalance = [model[(model.problem == problem) & (model.pattern == chosen_pattern(problem, k))].static_model.iloc[0]
                           for k in BAL_PATTERNS]
        measured_imbalance = [balance[(balance.problem == problem) & (balance.pattern == chosen_pattern(problem, k))].imbalance.iloc[0]
                              for k in BAL_PATTERNS]
        lines.append(f"{PROBLEM_NAMES[problem]} & " + " & ".join(f"{x:.2f}" for x in model_imbalance + measured_imbalance) + " \\\\")
        for key, model_value, measured_value in zip(BAL_PATTERNS, model_imbalance, measured_imbalance):
            cost_row = cost[(cost.problem == problem) & (cost.pattern == chosen_pattern(problem, key))].iloc[0]
            summary.append(f"- {problem} {chosen_pattern(problem, key)}: row-cost cv {cost_row.cv:.2f}, "
                           f"top 1% of rows {100 * cost_row.top1pct_share:.1f}% "
                           f"of work; equal blocks (model) {model_value:.2f}; dynamic busy max/mean {measured_value:.3f}")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_balance.tex").write_text("\n".join(lines) + "\n")
    summary.append("")


def periodic_runs(runs, problem):
    """The non-target periodic rows of one problem, split by recompute period R, in increasing R.

    R is read from the run name after "_R" ("..._R5" -> 5, "..._Rinf" -> inf).
    """
    rows = runs[(runs.experiment == "periodic") & (runs.problem == problem) & (runs["mode"] != "target")]
    runs_by_period = {}
    for run_name, run_rows in rows.groupby("run"):
        period = run_name.split("_R")[1]
        period = np.inf if period == "inf" else int(period)
        runs_by_period[period] = run_rows.sort_values("step")
    return dict(sorted(runs_by_period.items()))


def tab_periodic(runs, out: Path, summary: list):
    """Recomputations, iterations and total time of each periodic run, per problem and period R."""
    problems = [p for p in PROBLEMS if p in runs[runs.experiment == "periodic"].problem.unique()]
    lines = ["\\begin{tabular}{lrrrr}", "\\toprule",
             "Sequence & $R$ & Recomputations & Iterations & Total (s) \\\\", "\\midrule"]
    summary.append("## Periodic recomputation (24 threads, union relative criterion)\n")
    for problem_idx, problem in enumerate(problems):
        runs_by_period = periodic_runs(runs, problem)
        for period, run_rows in runs_by_period.items():
            num_recomputations = int((run_rows.precond_ms > 0).sum())  # a row builds a preconditioner on recompute
            total_s = run_rows.total_min_ms.sum() / 1e3
            period_label = "$\\infty$" if not np.isfinite(period) else str(period)
            problem_label = PROBLEM_NAMES[problem] if period == list(runs_by_period)[0] else ""
            lines.append(f"{problem_label} & {period_label} & {num_recomputations} & {int(run_rows.iters.sum()):,} & "
                         f"{total_s:,.1f} \\\\".replace(",", "{,}"))
            summary.append(f"- {problem} R={period}: {num_recomputations} recomputations, {int(run_rows.iters.sum())} iters, "
                           f"total {total_s:.1f} s "
                           f"(ILUT {run_rows.precond_ms.sum() / 1e3:.1f} s, map {run_rows.map_min_ms.sum() / 1e3:.1f} s, "
                           f"GMRES {run_rows.solve_min_ms.sum() / 1e3:.1f} s)")
        if problem_idx < len(problems) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_periodic.tex").write_text("\n".join(lines) + "\n")
    summary.append("")


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=repo_root / "results" / "paper")
    parser.add_argument("--out", type=Path, default=repo_root / "results" / "paper")
    args = parser.parse_args()
    figures_dir, tables_dir = args.out / "figures", args.out / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(args.data / "runs.csv", dtype={"pattern": str})
    phases = drop_post_filtration(pd.read_csv(args.data / "phases.csv", dtype={"pattern": str}))
    internals = pd.read_csv(args.data / "internals.csv", dtype={"pattern": str})
    style()
    summary = ["# Numbers for Section 5\n", "Generated by `scripts/plot_paper.py` from `runs.csv`, `phases.csv`, "
               "`internals.csv`. Times are minima over repetitions except whole-sequence GMRES solves (one run).\n"]
    fig_params(runs, figures_dir)
    tab_params(runs, tables_dir, summary)
    fig_sequence(runs, figures_dir)
    tab_sequence(runs, tables_dir, summary)
    tab_accuracy(runs, tables_dir, summary)
    fig_phases(phases, internals, figures_dir, summary)
    fig_e2e(runs, figures_dir, summary)
    tab_side(runs, tables_dir, summary)
    tab_balance(args.data, tables_dir, summary)
    tab_periodic(runs, tables_dir, summary)
    (args.out / "summary.md").write_text("\n".join(summary) + "\n")
    print(f"figures -> {figures_dir}\ntables  -> {tables_dir}\nsummary -> {args.out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())