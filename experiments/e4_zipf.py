"""E4 - Data dependence: how much does caching help when popularity is more or less skewed (Zipf alpha)?

Medium instances (|F| = 500, |N| = 5): greedy and the baselines, with the LP bound as reference (the MILP is not
proven optimal at this size within the time limit, see E1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.common import (METHOD_COLOR, METHOD_LABEL, RESULTS, base_row, mean_minmax, parser, run_method,
                                save_fig, setup_style, write_csv)
from src.data import generate_instance

ALPHAS = [0.4, 0.6, 0.8, 1.0, 1.2]
METHODS = ["lp", "greedy", "local", "popular", "random"]


def run(quick: bool = False, seeds: int = 10) -> pd.DataFrame:
    seeds = 2 if quick else seeds
    F = 100 if quick else 500
    rows = []
    for alpha in ALPHAS:
        for seed in range(seeds):
            inst = generate_instance(n_videos=F, n_servers=5, alpha=alpha, seed=seed)
            for m in METHODS:
                r = run_method(inst, m, seed=seed)
                rows.append({**base_row(inst), **r})
            print(f"E4 alpha={alpha} seed={seed} done", flush=True)
    df = pd.DataFrame(rows).drop(columns=["X", "duals"], errors="ignore")
    df["reduction_pct"] = 100 * (df.no_cache_ms - df.latency_ms) / df.no_cache_ms
    write_csv(df.to_dict("records"), "e4_zipf.csv")
    s = df.groupby(["alpha", "method"]).agg(latency_ms=("latency_ms", "mean"), hit_ratio=("hit_ratio", "mean"),
                                           reduction_pct=("reduction_pct", "mean"),
                                           no_cache_ms=("no_cache_ms", "mean")).reset_index()
    lp = s[s.method == "lp"].set_index("alpha").latency_ms
    s["gap_to_lp_pct"] = 100 * (s.latency_ms - s.alpha.map(lp)) / s.alpha.map(lp)
    write_csv(s.to_dict("records"), "e4_summary.csv")
    return df


def plot(df: pd.DataFrame | None = None):
    setup_style()
    import matplotlib.pyplot as plt
    df = pd.read_csv(RESULTS / "e4_zipf.csv") if df is None else df
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3))
    for m in ["greedy", "local", "popular", "random"]:
        s = df[df.method == m].groupby("alpha")
        mean, err = mean_minmax(s.reduction_pct)
        axes[0].errorbar(mean.index, mean, yerr=err,
                         fmt="-o", ms=3, lw=1, capsize=2, color=METHOD_COLOR[m], label=METHOD_LABEL[m])
        axes[1].plot(s.hit_ratio.mean().index, 100 * s.hit_ratio.mean(), "-o", ms=3, lw=1, color=METHOD_COLOR[m],
                     label=METHOD_LABEL[m])
    lp = df[df.method == "lp"].groupby("alpha").reduction_pct.mean()
    axes[0].plot(lp.index, lp, ":", color=METHOD_COLOR["lp"], label="LP bound")
    axes[0].set_ylabel("latency reduction vs. no cache (%)")
    axes[1].set_ylabel("edge hit ratio (%)")
    for ax in axes:
        ax.set_xlabel(r"Zipf exponent $\alpha$")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.07))
    save_fig(fig, "e4_zipf.pdf")


if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    plot(None if a.plot else run(a.quick, a.seeds or 10))
