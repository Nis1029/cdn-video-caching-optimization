"""E2 - Solution quality: gap of greedy, SA and the baselines to the proven MILP optimum (small instances), and the
integrality gap of the LP relaxation. On medium instances (where the MILP is not proven optimal within the time
limit) the gap is measured against the LP bound, which over-estimates the true gap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.common import (METHOD_COLOR, METHOD_LABEL, RESULTS, base_row, parser, run_method, save_fig,
                                setup_style, write_csv)
from src.data import generate_instance

SMALL = [(25, 5), (50, 5)]           # MILP proven optimal (HiGHS)
MEDIUM = [(500, 5), (500, 10)]       # LP bound only
CAPS = [0.02, 0.05, 0.10]
HEUR = ["greedy", "sa", "local", "popular", "random"]


def run(quick: bool = False, seeds: int = 10) -> pd.DataFrame:
    seeds = 2 if quick else seeds
    rows = []
    for F, N in (SMALL[:1] if quick else SMALL) + (MEDIUM[:1] if quick else MEDIUM):
        exact = (F, N) in SMALL
        for cap in CAPS:
            for seed in range(seeds):
                inst = generate_instance(n_videos=F, n_servers=N, cap_frac=cap, seed=seed)
                ref = {}
                g = None
                for method in (["milp_highs"] if exact else ["milp_highs_g3"]) + ["lp"] + HEUR:
                    r = run_method(inst, method, seed=seed, warm=g, time_limit=60 if quick else 300)
                    if method == "greedy":
                        g = r["X"]
                    ref[method] = r["latency_ms"]
                    rows.append({**base_row(inst), "exact": exact, **r})
                opt = "optimal" if exact and rows[-len(HEUR) - 2]["status"] == "optimal" else None
                print(f"E2 F={F} N={N} cap={cap} seed={seed}: " +
                      ", ".join(f"{k}={v:.3f}" for k, v in ref.items()) + (" (opt)" if opt else ""), flush=True)
    df = pd.DataFrame(rows).drop(columns=["X", "duals"], errors="ignore")
    df = add_gaps(df)
    write_csv(df.to_dict("records"), "e2_quality.csv")
    summarize(df)
    return df


def add_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """gap_opt: % above the proven MILP optimum; gap_lp: % above the LP bound (upper bound on the true gap)."""
    key = ["n_videos", "n_servers", "cap_frac", "seed"]
    opt = df[(df.method == "milp_highs") & (df.status == "optimal")].set_index(key)["latency_ms"].rename("opt")
    lp = df[df.method == "lp"].set_index(key)["latency_ms"].rename("lp")
    df = df.join(opt, on=key).join(lp, on=key)
    df["gap_opt_pct"] = 100 * (df.latency_ms - df.opt) / df.opt
    df["gap_lp_pct"] = 100 * (df.latency_ms - df.lp) / df.lp
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    s = (df[df.method != "lp"].groupby(["n_videos", "n_servers", "cap_frac", "method"])
         .agg(runs=("seed", "count"), latency_ms=("latency_ms", "mean"), hit_ratio=("hit_ratio", "mean"),
              gap_opt_mean=("gap_opt_pct", "mean"), gap_opt_max=("gap_opt_pct", "max"),
              gap_lp_mean=("gap_lp_pct", "mean"), gap_lp_max=("gap_lp_pct", "max"),
              runtime_s=("runtime_s", "mean"), n_optimal=("status", lambda x: int((x == "optimal").sum())))
         .reset_index())
    # LP integrality gap on the instances with a proven optimum
    ig = df[df.method == "milp_highs"].assign(ig=lambda d: 100 * (d.opt - d.lp) / d.opt)
    ig = ig.groupby(["n_videos", "n_servers", "cap_frac"]).ig.agg(["mean", "max"]).reset_index()
    ig.columns = ["n_videos", "n_servers", "cap_frac", "lp_integrality_gap_mean", "lp_integrality_gap_max"]
    s = s.merge(ig, on=["n_videos", "n_servers", "cap_frac"], how="left")
    write_csv(s.to_dict("records"), "e2_summary.csv")
    return s


def plot(df: pd.DataFrame | None = None):
    setup_style()
    import matplotlib.pyplot as plt
    df = pd.read_csv(RESULTS / "e2_quality.csv") if df is None else df
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for ax, (exact, col, title) in zip(axes, [(True, "gap_opt_pct", "small instances: gap to MILP optimum"),
                                              (False, "gap_lp_pct", "|F| = 500: gap to LP bound (upper bound)")]):
        sub = df[(df.exact == exact) & df.method.isin(["greedy", "sa", "local", "popular"])]
        groups = sorted(sub.groupby(["n_videos", "n_servers"]).groups)
        width = 0.8 / 4
        for i, m in enumerate(["greedy", "sa", "local", "popular"]):
            for j, cap in enumerate(CAPS):
                vals = [sub[(sub.method == m) & (sub.cap_frac == cap) & (sub.n_videos == F) & (sub.n_servers == N)][col]
                        for F, N in groups]
                xs = np.arange(len(groups)) * (len(CAPS) + 0.6) + j
                means = np.array([v.mean() for v in vals])
                err = [means - np.array([v.min() for v in vals]), np.array([v.max() for v in vals]) - means]
                ax.bar(xs + (i - 1.5) * width, means, width, color=METHOD_COLOR[m],
                       label=METHOD_LABEL[m] if j == 0 else None, yerr=err, error_kw=dict(lw=0.5, capsize=1))
        ticks = [np.arange(len(groups))[k] * (len(CAPS) + 0.6) + j for k in range(len(groups)) for j in range(len(CAPS))]
        labels = [f"{int(c*100)}%\n|F|={F},|N|={N}" if j == 1 else f"{int(c*100)}%"
                  for (F, N) in groups for j, c in enumerate(CAPS)]
        ax.set_xticks(ticks, labels)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylabel("latency above reference (%)")
        ax.set_title(title)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.text(0.5, -0.06, "capacity per server (% of catalogue size); bars = mean over seeds, whiskers = min-max",
             ha="center", fontsize=6)
    save_fig(fig, "e2_quality.pdf")


if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    plot(None if a.plot else run(a.quick, a.seeds or 10))
