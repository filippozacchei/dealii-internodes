#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 F. Zacchei, A. Dall'Olio, M. Bucelli, P. C. Africa, P. Gervasio
"""Accuracy, radius-cost and preconditioner figures of the paper (Geometry-A).

    python accuracy.py run  [--np 4] [--max-level 4] [--figures all]
    python accuracy.py plot [--formats pdf]
    python accuracy.py all

On a cluster (SLURM), one job per configuration instead of one long serial
`run`, the same pattern as scalability.py:

    python accuracy.py prepare --account <account> --partition <partition> \\
        [--modules "module load ..."] [--np 48] [--max-level 6] [--figures all]
    bash results/accuracy/<tag>/submit_all.sh    # afterwards
    python accuracy.py plot

`run` executes the coupled_diffusion example for every configuration behind
the figures (results are cached as JSON in results/accuracy, so it can be
interrupted and restarted); `plot` draws the figures into figures/accuracy
under the file names used in the paper.

Geometry-A: two cubes of side 2, (-2,0)x(-1,1)^2 and (0,2)x(-1,1)^2, each a
single coarse cell refined k times, so h = 2/2^k. The paper's levels are
k = 0..6 (conforming tests) and master k = 2..6 with the slave one level
coarser (h_2 = 2 h_1) for the non-conforming ones. The default --max-level
of 4 keeps everything laptop-sized; use --max-level 6 on a workstation or a
cluster (the finest levels have millions of DoFs, and the large-radius RBF
runs of the finest levels are very slow, which is what the paper's Fig. on the
CPU time of the interpolation shows).

Which figure comes from which runs
  P1_convergence, P2_convergence      conforming, INTERNODES vs single-domain solve
  P1P1_slave_convergence_...          P1/P1, non-conforming, Lagrange vs RBF r_f=1
  P2P3_convergence_...                P2 master / P3 slave, Lagrange vs RBF r_f=1,2,5,10
  RBF_radius_vs_time_hslave(_gray)    CPU time of the RBF interpolation, from the P2/P3 RBF runs
  GMRES_iterations_...                P2 master / P3 slave, Lagrange, with and without the Schur preconditioner
  P1P2_slave_convergence,             hexahedral master / unstructured Gmsh tetrahedral slave,
  P1P1_P2P2_slave_convergence         and the reverse, p=1 (r_f=1) and p=2 (r_f=5)

The hybrid figures are plotted from results/accuracy/<--gmsh-tag> (default
local-gmsh), all the others from results/accuracy/<--tag>.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# numpy and matplotlib are only needed by `plot`; `run` uses the standard
# library only, so it works on a bare cluster Python.
try:
    import numpy as np
    import style
except ImportError:
    np = style = None

from gmsh_meshes import mesh_path  # noqa: E402
from lib import ROOT, add_cluster_args, box_case, job_script, run_case, write_submit_all  # noqa: E402

def _results_dir(tag=None):
    """results/accuracy/<tag>; untagged (laptop) runs go to local/, which git
    ignores."""
    return ROOT / "results" / "accuracy" / (tag or "local")


RESULTS = _results_dir()  # set from --tag in main()
#: Results of the hybrid (unstructured Gmsh) figures, which `plot` reads
#: from here, never from RESULTS; set from --gmsh-tag in main().
GMSH_RESULTS = _results_dir("local-gmsh")
FIGURES = ROOT / "figures" / "accuracy"

RADIUS_FACTORS = (1, 2, 5, 10)
FIGURE_KEYS = ("conforming", "p1p1", "p2p3", "gmres", "hybrid")

#: y label of every convergence figure.
ERROR_LABEL = r"Error (broken $H^1$-norm)"

# Label of the x axis of the non-conforming figures. The paper calls it h_2
# (slave mesh size), but the plotted values are the *master* mesh sizes
# h_1 = h_2/2 = 1/2 ... 1/32 (see README.md), so by default the label says h_1;
# --paper-labels restores the paper's.
NC_LABEL = r"$h_1$"
NC_LABEL_PAPER = r"$h_2$"


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
def conforming_levels(max_level):
    return list(range(0, min(6, max_level) + 1))


def nonconforming_levels(max_level):
    """Master refinement k = 2..6; the slave has k-1 (h_2 = 2 h_1)."""
    return list(range(2, min(6, max_level) + 1))


def cases(key, max_level):
    """(name, parameter sections) of every run behind a group of figures."""
    out = []
    if key == "conforming":
        for p in (1, 2):
            for k in conforming_levels(max_level):
                out.append((f"conf_p{p}_k{k}", box_case(k, master_degree=p)))
                out.append((f"mono_p{p}_k{k}", box_case(k, master_degree=p, monolithic=True)))
    elif key == "p1p1":
        for k in nonconforming_levels(max_level):
            out.append((f"nc_p1_lag_k{k}", box_case(k, k - 1)))
            out.append((f"nc_p1_rbf1_k{k}", box_case(k, k - 1, rbf_factor=1)))
    elif key == "p2p3":
        for k in nonconforming_levels(max_level):
            out.append((f"nc_p23_lag_k{k}", box_case(k, k - 1, master_degree=2, slave_degree=3)))
            for rf in RADIUS_FACTORS:
                out.append(
                    (
                        f"nc_p23_rbf{rf}_k{k}",
                        box_case(k, k - 1, master_degree=2, slave_degree=3, rbf_factor=rf),
                    )
                )
    elif key == "gmres":
        # p1=2, p2=3: the paper's "same progressive mesh configuration and
        # polynomial degrees as in the previous test case" means the P2/P3
        # study's own (mixed) degrees, confirmed by "gmres_check" below --
        # an earlier version of this case read it as p1=p2=2, which does
        # not reproduce the paper's reported iteration counts (32->86
        # unpreconditioned, ~7 preconditioned); p1=2/p2=3 does.
        for k in nonconforming_levels(max_level):
            out.append((f"gmres_pc_k{k}", box_case(k, k - 1, master_degree=2, slave_degree=3)))
            out.append(
                (
                    f"gmres_nopc_k{k}",
                    box_case(k, k - 1, master_degree=2, slave_degree=3, preconditioner=False),
                )
            )
    elif key == "gmres_check":
        # The investigation that found the above: "gmres" used to read the
        # paper's "same progressive mesh configuration as in the previous
        # test case [and] polynomial degree p=2" as p=2/p=2 (see README.md
        # history), which did not reproduce the paper's reported counts.
        # This took "the previous test case" literally: p1=2, p2=3, the
        # P2/P3 study's own degrees -- confirmed matching the paper, and
        # folded into "gmres" above; kept as a separate, named case so the
        # cached results of that investigation (and this comment) stay
        # around as a record, rather than silently disappearing into an
        # edit to "gmres" with no trace of why.
        #
        # Lagrange only, not RBF: an RBF stencil sized for the p2=3 slave
        # needs r_f=10 (r_f=1 undersizes it, see the P2/P3 assumptions
        # above), and the unpreconditioned GMRES solve at that radius is
        # prohibitively slow to actually launch -- the Lagrange rows alone
        # already answer the question this check is for.
        for k in nonconforming_levels(max_level):
            out.append((f"gmres_check_p23_lag_pc_k{k}", box_case(k, k - 1, master_degree=2, slave_degree=3)))
            out.append(
                (
                    f"gmres_check_p23_lag_nopc_k{k}",
                    box_case(k, k - 1, master_degree=2, slave_degree=3, preconditioner=False),
                )
            )
    elif key == "hybrid":
        # The tetrahedral side is an unstructured Gmsh mesh of its box
        # (gmsh_meshes.py), meshed independently at target size 2/2^level,
        # so its interface nodes are not nested with the hexahedral side's:
        #   hexmaster: hexahedral master at level k, Gmsh slave h = 2/2^(k-1)
        #   tetmaster: Gmsh master h = 2/2^k, hexahedral slave at level k-1
        # tetmaster stops at k=5 (the finest Gmsh master is h = 1/16).
        for k in nonconforming_levels(max_level):
            for tag, tag_max_level in (("hexmaster", max_level), ("tetmaster", min(5, max_level))):
                if k > tag_max_level:
                    continue
                meshes = (
                    {"slave_mesh": mesh_path("slave", 2.0 / 2 ** (k - 1))}
                    if tag == "hexmaster"
                    else {"master_mesh": mesh_path("master", 2.0 / 2**k)}
                )
                for p, rf in ((1, 1), (2, 5)):
                    out.append((f"hyb_{tag}_p{p}_k{k}", box_case(k, k - 1, master_degree=p, rbf_factor=rf, **meshes)))
    else:
        raise ValueError(key)
    return out


def load(name, results=None):
    """Results of case `name` from the folder `results` (default RESULTS), or
    None if there are none or the run is recorded as failed (<name>.status,
    written by lib.run_case): a run that wrote its JSON and then exited with
    an error is not plotted."""
    folder = results or RESULTS
    path = folder / f"{name}.json"
    if not path.exists() or (folder / f"{name}.status").exists():
        return None
    return json.loads(path.read_text())


def error(name, results=None):
    r = load(name, results)
    return r["broken_H1_error"] if r else None


def collect(name_of, levels, quantity=error, results=None):
    """([h values 2/2^k], [quantity]) over the levels for which results exist
    in the folder `results` (default RESULTS)."""
    xs, ys = [], []
    for k in levels:
        y = quantity(name_of(k), results)
        if y is not None:
            xs.append(2.0 / 2**k)
            ys.append(y)
    return np.array(xs), np.array(ys)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def convergence_axes(ax, xlabel, curves, slopes, legend_loc="lower left", legend_ncol=1):
    """Log-log convergence plot with the paper's frame, grid and slope triangles.

    curves: list of (label, x, y, line style kwargs); slopes: list of
    (rate, anchor) where anchor = 'top' or 'bottom' picks the triangle position.
    """
    for label, x, y, kw in curves:
        ax.loglog(x, y, label=label, **kw)
    style.grid(ax, log_x=True, log_y=True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ERROR_LABEL)
    all_x = np.concatenate([c[1] for c in curves])
    all_y = np.concatenate([c[2] for c in curves])
    ax.set_xlim(all_x.min() / 1.6, all_x.max() * 1.25)
    ax.set_ylim(*style.decade_limits(all_y, pad=0.35))
    for rate, series_index in slopes:
        _, x, y, _ = curves[series_index]
        i = int(np.argmin(x))
        style.slope_triangle(ax, x[i], y[i] * 1.25, rate)
    ax.legend(loc=legend_loc, ncol=legend_ncol)
    if legend_loc.startswith("upper"):
        style.clear_legend(ax)


def fig_conforming(p, formats):
    levels = range(0, 7)
    xi, yi = collect(lambda k: f"conf_p{p}_k{k}", levels)
    xm, ym = collect(lambda k: f"mono_p{p}_k{k}", levels)
    if len(xi) < 2:
        return print(f"  P{p}_convergence: not enough results, skipped")
    fig, ax = style.new_axes()
    convergence_axes(
        ax,
        r"$h$",
        [
            ("INTERNODES", xi, yi, style.style_series(color=style.BLUE, marker="D", linestyle="-")),
            ("Single domain", xm, ym, style.style_series(color=style.ORANGE, marker="s", linestyle="--")),
        ],
        [(p, 0)],
        legend_loc="upper left",
    )
    style.save(fig, f"P{p}_convergence", FIGURES, formats)


def fig_p1p1(formats, xlabel):
    levels = range(2, 7)
    xl, yl = collect(lambda k: f"nc_p1_lag_k{k}", levels)
    xr, yr = collect(lambda k: f"nc_p1_rbf1_k{k}", levels)
    if len(xl) < 2:
        return print("  P1P1_slave_convergence_Lagrange_vs_RBF: not enough results, skipped")
    fig, ax = style.new_axes()
    convergence_axes(
        ax,
        xlabel,
        [
            ("Lagrange", xl, yl, style.style_series(color="black", marker="o", linestyle="-")),
            ("RBF, $r_f=1$", xr, yr, style.style_series(color=style.BLUE, marker="s", linestyle="--")),
        ],
        [(1, 0)],
        legend_loc="lower right",
    )
    style.save(fig, "P1P1_slave_convergence_Lagrange_vs_RBF", FIGURES, formats)


def fig_p2p3(formats, xlabel):
    levels = range(2, 7)
    xl, yl = collect(lambda k: f"nc_p23_lag_k{k}", levels)
    if len(xl) < 2:
        return print("  P2P3_convergence_Lagrange_vs_RBF: not enough results, skipped")
    look = {
        1: (style.YELLOW, "s", "--"),
        2: (style.ORANGE, "D", "-."),
        5: (style.BLUE, "^", ":"),
        10: (style.PURPLE, "v", "-"),
    }
    curves = [("Lagrange", xl, yl, style.style_series(color="black", marker="o", linestyle="-"))]
    for rf in RADIUS_FACTORS:
        x, y = collect(lambda k: f"nc_p23_rbf{rf}_k{k}", levels)
        if len(x):
            color, marker, ls = look[rf]
            curves.append((f"RBF, $r_f={rf}$", x, y, style.style_series(color=color, marker=marker, linestyle=ls)))
    fig, ax = style.new_axes()
    convergence_axes(ax, xlabel, curves, [(2, 0)], legend_loc="lower right")
    style.save(fig, "P2P3_convergence_Lagrange_vs_RBF", FIGURES, formats)


def interpolation_cost(result):
    """The paper's 'CPU time for the RBF interpolation and normal-derivative
    evaluation': the wall time (max over ranks) of the RBF interpolations
    (Phi solve + evaluation) and of the normal-derivative evaluations."""
    t = result["timings"]
    sections = ("interpolate: solve Phi", "interpolate: evaluate at points", "normal derivative")
    return sum(t.get(s, {}).get("wall_max", 0.0) for s in sections)


def interpolation_total(result):
    """Whole cost of the RBF transfer operators: the one-time setup (Phi
    assembly and, depending on the solver, its factorization or AMG setup,
    plus the scaling solve and the destination points) and every
    interpolation / normal-derivative evaluation of the run."""
    t = result["timings"]
    setup = ("setup: RBF operators (Phi, AMG, scaling)", "Setup destination points")
    return interpolation_cost(result) + sum(t.get(s, {}).get("wall_max", 0.0) for s in setup)


#: Phi solve strategies of the CPU-time figure: results/accuracy/<tag>-phi-<key>/
#: (same cases as <tag>, run with INTERNODES_PHI_SOLVER=<key>), with their
#: label and bar colour (colour figure, gray figure).
#: Colours are names of style.py constants, looked up when plotting, so that
#: `prepare` and `run` work without numpy and matplotlib.
PHI_SOLVERS = (
    ("none", "CG", "BLUE", "0.85"),
    ("amg", "CG + AMG", "YELLOW", "0.55"),
    ("scalapack", "factorization", "ORANGE", "0.2"),
)


def fig_radius_cost(formats, xlabel, level=6):
    """CPU time of the RL-RBF transfer vs the radius factor on the finest
    p2/p3 mesh (h_2 = 1/2^(level-1)), with Phi solved by CG, by CG + AMG and
    by a one-time dense factorization (ScaLAPACK): bars, as in the paper."""
    dirs = {key: RESULTS.parent / f"{RESULTS.name}-phi-{key}" for key, *_ in PHI_SOLVERS}
    if not all(d.exists() for d in dirs.values()):
        return print(f"  RBF_radius_vs_time_hslave: needs {', '.join(str(d) for d in dirs.values())}, skipped")
    width = 0.26
    for gray in (False, True):
        fig, ax = style.new_axes()
        for j, (key, label, color, gray_color) in enumerate(PHI_SOLVERS):
            heights = []
            for f in RADIUS_FACTORS:
                path = dirs[key] / f"nc_p23_rbf{f}_k{level}.json"
                heights.append(interpolation_total(json.loads(path.read_text())) if path.exists() else np.nan)
            ax.bar(np.arange(len(RADIUS_FACTORS)) + (j - 1) * width, heights, width,
                   color=gray_color if gray else getattr(style, color), edgecolor="black", linewidth=0.8, label=label, zorder=3)
        ax.set_yscale("log")
        ax.set_xticks(range(len(RADIUS_FACTORS)), [f"$r_f={f}$" for f in RADIUS_FACTORS])
        ax.set_ylabel("Wall-clock time (s)")
        ax.set_ylim(0.1, 1e4)
        style.grid(ax, log_y=True)
        ax.grid(False, axis="x")
        ax.legend(loc="upper left")
        style.save(fig, "RBF_radius_vs_time_hslave_gray" if gray else "RBF_radius_vs_time_hslave", FIGURES, formats)


def mpl_null():
    from matplotlib.ticker import NullLocator

    return NullLocator()


def fig_gmres(formats):
    dofs, with_pc, without_pc = [], [], []
    for k in range(2, 7):
        a, b = load(f"gmres_pc_k{k}"), load(f"gmres_nopc_k{k}")
        if a and b:
            dofs.append(a["subdomains"]["master"]["n_dofs"])
            with_pc.append(a["gmres_iterations"])
            without_pc.append(b["gmres_iterations"])
    if len(dofs) < 2:
        return print("  GMRES_iterations_precond_vs_unprecond: not enough results, skipped")
    fig, ax = style.new_axes()
    ax.semilogx(dofs, with_pc, label="GMRES + preconditioner", **style.style_series(color=style.BLUE, marker="o", linestyle="-"))
    ax.semilogx(dofs, without_pc, label="GMRES (no preconditioner)", **style.style_series(color=style.ORANGE, marker="s", linestyle="--"))
    style.grid(ax, log_x=True)
    ax.set_xlabel("DOFs (master mesh)")
    ax.set_ylabel("GMRES iterations")
    ax.set_ylim(0, max(100, 1.1 * max(without_pc)))
    ax.legend(loc="upper left")
    style.save(fig, "GMRES_iterations_precond_vs_unprecond", FIGURES, formats)


def fig_hybrid(formats, xlabel):
    """Hexahedral / unstructured Gmsh tetrahedral couplings, plotted from
    GMSH_RESULTS only (run locally). x = h_1 = 2/2^k: the hexahedral master's
    mesh size for hexmaster (Gmsh slave target size 2 h_1), the Gmsh master's
    target size for tetmaster."""
    levels = range(2, 7)
    for tag, filename in (("hexmaster", "P1P2_slave_convergence"), ("tetmaster", "P1P1_P2P2_slave_convergence")):
        labels = ("$p=1$", "$p=2$")
        x1, y1 = collect(lambda k: f"hyb_{tag}_p1_k{k}", levels, results=GMSH_RESULTS)
        x2, y2 = collect(lambda k: f"hyb_{tag}_p2_k{k}", levels, results=GMSH_RESULTS)
        if len(x1) < 2 or len(x2) < 2:
            print(f"  {filename}: not enough results, skipped")
            continue
        fig, ax = style.new_axes()
        convergence_axes(
            ax,
            xlabel,
            [
                (labels[0], x1, y1, style.style_series(color="black", marker="o", linestyle="-")),
                (labels[1], x2, y2, style.style_series(color=style.BLUE, marker="s", linestyle="--")),
            ],
            [(1, 0), (2, 1)],
            legend_loc="lower right",
        )
        style.save(fig, filename, FIGURES, formats)


#: plot --only keys -> the figures they draw
PLOTS = ("conforming", "p1p1", "p2p3", "radius_cost", "gmres", "hybrid")


def plot_all(formats, paper_labels=False, only="all"):
    xlabel = NC_LABEL_PAPER if paper_labels else NC_LABEL
    keys = PLOTS if only == "all" else only.split(",")
    unknown = set(keys) - set(PLOTS)
    if unknown:
        sys.exit(f"--only: unknown {', '.join(sorted(unknown))} (choose from {','.join(PLOTS)})")
    if "conforming" in keys:
        fig_conforming(1, formats)
        fig_conforming(2, formats)
    if "p1p1" in keys:
        fig_p1p1(formats, xlabel)
    if "p2p3" in keys:
        fig_p2p3(formats, xlabel)
    if "radius_cost" in keys:
        fig_radius_cost(formats, xlabel)
    if "gmres" in keys:
        fig_gmres(formats)
    if "hybrid" in keys:
        fig_hybrid(formats, xlabel)


# ---------------------------------------------------------------------------
def unique_cases(args):
    """(name, sections) of every case behind args.figures, deduplicated (a
    case can be shared by more than one figure)."""
    keys = FIGURE_KEYS if args.figures == "all" else args.figures.split(",")
    todo = []
    for key in keys:
        todo += cases(key, args.max_level)
    seen, unique = set(), []
    for name, sections in todo:
        if name not in seen:
            seen.add(name)
            unique.append((name, sections))
    return unique


def prepare(args):
    from lib import DEFAULT_EXE, prm_text

    args.exe = args.exe or DEFAULT_EXE
    unique = unique_cases(args)
    RESULTS.mkdir(parents=True, exist_ok=True)
    names = []
    for name, sections in unique:
        sections = {k: dict(v) for k, v in sections.items()}
        sections.setdefault("Run", {})["Results file"] = str(RESULTS / f"{name}.json")
        prm = RESULTS / f"{name}.prm"
        prm.write_text(prm_text(sections))
        script = RESULTS / f"{name}.sh"
        script.write_text(job_script(name, args.np, prm, args, RESULTS))
        names.append(name)
    submit = write_submit_all(RESULTS, names)
    print(f"Wrote {len(names)} jobs to {RESULTS} (np={args.np}, levels up to {args.max_level}); "
          f"submit them with: bash {submit}")


def run_all(args):
    unique = unique_cases(args)
    print(f"{len(unique)} configurations (np={args.np}, levels up to {args.max_level}); results in {RESULTS}")
    for name, sections in unique:
        run_case(
            name,
            sections,
            RESULTS,
            np=args.np,
            exe=args.exe,
            timeout=args.timeout,
            force=args.force,
            retry_failed=args.retry_failed,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prepare", "run", "plot", "all"))
    parser.add_argument("--np", type=int, default=4, help="MPI ranks per run (default 4; paper: 48)")
    parser.add_argument("--max-level", type=int, default=4, help="finest refinement level (paper: 6; default 4)")
    parser.add_argument("--timeout", type=float, default=1800, help="seconds allowed per run (default 1800)")
    parser.add_argument("--figures", default="all", help=f"comma-separated subset of {','.join(FIGURE_KEYS)}")
    parser.add_argument("--exe", help="path of the coupled_diffusion executable")
    parser.add_argument("--force", action="store_true", help="rerun even if results exist")
    parser.add_argument("--retry-failed", action="store_true", help="rerun cases that failed or timed out before")
    parser.add_argument("--formats", default="pdf", help="comma-separated output formats (default pdf, what the paper uses)")
    parser.add_argument("--paper-labels", action="store_true", help="label the x axis of the non-conforming figures h_2, as the paper does")
    parser.add_argument("--tag", default=None, help="keep results in results/accuracy/<tag> instead of results/accuracy/local (e.g. --tag galileo100 for runs to be committed; only local/ is ignored by git)")
    parser.add_argument("--gmsh-tag", default="local-gmsh", help="plot: folder results/accuracy/<gmsh-tag> the hybrid figures are read from (default local-gmsh); every other figure reads results/accuracy/<tag>")
    parser.add_argument("--only", default="all", help="plot: comma-separated subset of the figures to draw, from " + ",".join(PLOTS))
    add_cluster_args(parser)
    args = parser.parse_args()

    global RESULTS, GMSH_RESULTS
    RESULTS = _results_dir(args.tag)
    GMSH_RESULTS = _results_dir(args.gmsh_tag)

    if args.command in ("plot", "all") and style is None:
        sys.exit("plot needs numpy and matplotlib: pip install -r requirements.txt")
    if args.command == "prepare":
        prepare(args)
    if args.command in ("run", "all"):
        run_all(args)
    if args.command in ("plot", "all"):
        plot_all(tuple(args.formats.split(",")), args.paper_labels, args.only)


if __name__ == "__main__":
    main()
