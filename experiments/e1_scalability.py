"""E1 - Scalability: runtime of exact MILP (CBC, HiGHS), LP relaxation, greedy and SA vs. catalogue size and number
of servers. The exact MILP is only attempted while its model is small enough to be built and solved in reasonable
time; LP is skipped when the model would exceed MAX_LP_Y continuous variables (PuLP model building is the bottleneck).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.common import (FIGURES, METHOD_COLOR, METHOD_LABEL, RESULTS, base_row, parser, run_method,
                                save_fig, setup_style, write_csv)
from src.data import generate_instance

VIDEOS = [25, 50, 100, 200, 500, 1000, 2000, 5000]
SERVERS = [5, 10, 20]
MAX_MILP_VIDEOS = {"milp_highs": 500, "milp_highs_g3": 2000, "milp_cbc": 200}   # beyond this the 300 s limit is always hit
MAX_LP_Y = 1_000_000


def run(quick: bool = False, seeds: int = 1) -> pd.DataFrame:
    videos = [25, 50, 100] if quick else VIDEOS
    servers = [5, 10] if quick else SERVERS
    rows = []
    for seed in range(seeds):
        for N in servers:
            for F in videos:
                inst = generate_instance(n_videos=F, n_servers=N, seed=seed)
                n_y = int((inst.demand > 0).sum() * N)
                g = None
                for method in ("greedy", "sa", "lp", "milp_highs_g3", "milp_highs", "milp_cbc"):
                    if method in MAX_MILP_VIDEOS and F > MAX_MILP_VIDEOS[method]:
                        continue
                    if method in ("lp", "milp_highs", "milp_highs_g3", "milp_cbc") and n_y > MAX_LP_Y:
                        continue
                    if method == "milp_cbc" and N != 5:
                        continue                         # solver comparison on N = 5 only
                    r = run_method(inst, method, seed=seed, warm=g, time_limit=30 if quick else 300)
                    if method == "greedy":
                        g = r["X"]
                    rows.append({**base_row(inst), "n_y": n_y, **r})
                    print(f"E1 seed={seed} N={N} F={F} {method}: {r['latency_ms']:.4f} ms, "
                          f"{r['runtime_s']:.2f} s {r['status']}", flush=True)
    df = pd.DataFrame(rows).drop(columns=["X", "duals"], errors="ignore")
    write_csv(df.to_dict("records"), "e1_scalability.csv")
    return df


def plot(df: pd.DataFrame | None = None):
    setup_style()
    import matplotlib.pyplot as plt
    df = pd.read_csv(RESULTS / "e1_scalability.csv") if df is None else df
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    for ax, N in zip(axes, SERVERS):
        sub = df[df.n_servers == N]
        for m in ("milp_highs", "milp_highs_g3", "milp_cbc", "lp", "sa", "greedy"):
            s = sub[sub.method == m].groupby("n_videos").agg(t=("runtime_s", "mean"),
                                                             opt=("status", lambda x: (x == "optimal").all()))
            if s.empty:
                continue
            ax.plot(s.index, s.t, "-o", ms=3, color=METHOD_COLOR[m], label=METHOD_LABEL[m])
            if m.startswith("milp") or m == "lp":
                hit = s[~s.opt]
                ax.plot(hit.index, hit.t, "x", ms=7, color="black", zorder=5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(VIDEOS, [str(v) if v in (25, 100, 500, 2000) else "" for v in VIDEOS])
        ax.minorticks_off()
        ax.set_title(f"|N| = {N} servers")
        ax.set_xlabel("videos |F|")
        ax.axhline(300, color="grey", lw=0.6, ls=":")
    axes[0].set_ylabel("runtime (s)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.07))
    axes[0].text(25, 360, "time limit 300 s", fontsize=6, color="grey")
    fig.text(0.99, -0.07, "x = time limit reached (MILP: optimality not proven; LP: not solved)", ha="right", fontsize=6)
    save_fig(fig, "e1_scalability.pdf")


if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    plot(None if a.plot else run(a.quick, a.seeds or 1))
