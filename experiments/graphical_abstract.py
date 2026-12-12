"""Graphical abstract: problem (map) -> model and methods -> main results. All numbers are read from results/*.csv."""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.common import FIGURES, METHOD_COLOR, RESULTS, setup_style
from src.data import SERVER_ORDER, generate_instance, load_cities


def main():
    setup_style()
    import matplotlib.pyplot as plt
    cities = load_cities()
    e6 = pd.read_csv(RESULTS / "e6_summary.csv")
    e2 = pd.read_csv(RESULTS / "e2_summary.csv")
    e3 = pd.read_csv(RESULTS / "e3_summary.csv")

    fig = plt.figure(figsize=(10, 3.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.15], wspace=0.28)

    # 1) problem
    ax = fig.add_subplot(gs[0])
    srv = cities.set_index("city").loc[SERVER_ORDER[:5]]
    ax.scatter(cities.lon, cities.lat, s=cities.population / 4e4, color="#aed6f1", edgecolor="#1b4f72", lw=0.4)
    ax.scatter(srv.lon, srv.lat, marker="s", s=40, color="#d35400", zorder=3)
    for name, row in srv.iterrows():
        ax.annotate(name, (row.lon, row.lat), xytext=(3, 3), textcoords="offset points", fontsize=7)
    d0 = generate_instance(n_videos=10).d0
    ax.annotate(f"origin (Frankfurt)\n{d0.min():.0f}-{d0.max():.0f} ms RTT", xy=(26.2, 41.9), xytext=(26.0, 43.0), fontsize=7,
                arrowprops=dict(arrowstyle="<-", color="grey"))
    ax.set_xlim(25.5, 45)
    ax.set_ylim(35.5, 43.8)
    ax.set_aspect(1.25)
    ax.axis("off")
    ax.set_title("1. Problem: which video on which edge server?\n25 Turkish cities (TÜİK 2025), 5 edge caches,"
                 " Zipf demand", fontsize=8)

    # 2) model and methods
    ax = fig.add_subplot(gs[1])
    ax.axis("off")
    ax.set_title("2. Model and methods", fontsize=8)
    txt = (r"$\min\ \sum_{r,f}\lambda_{rf}\,(\sum_n d_{rn}y_{rfn} + d_{r0}y_{rf0})$" "\n"
           r"$\sum_n y_{rfn}+y_{rf0}=1,\quad y_{rfn}\leq x_{fn}$" "\n"
           r"$\sum_f s_f\,x_{fn}\leq C_n\quad(\mu_n)$" "\n"
           r"$x\in\{0,1\},\ y\geq 0$" "\n\n"
           "MILP, NP-hard (contains 0-1 knapsack)\n"
           "- branch and bound (CBC, HiGHS)\n"
           "- LP relaxation: bound + shadow prices $\\mu_n$\n"
           "- lazy greedy (saving per GB), SA\n"
           "- baselines: popular-everywhere, local, random")
    ax.text(0.02, 0.95, txt, va="top", fontsize=7.5, transform=ax.transAxes, linespacing=1.5)

    # 3) results
    ax = fig.add_subplot(gs[2])
    s = e6[np.isclose(e6.cap_frac, 0.05)].set_index("method")
    order = ["random", "popular", "local", "greedy", "lp"]
    labels = ["Random", "Popular-\neverywhere", "Local-\npopular", "Greedy", "LP bound"]
    vals = [s.loc[m, "latency_ms"] for m in order]
    nc = float(pd.read_csv(RESULTS / "e6_baselines.csv").query("cap_frac == 0.05").no_cache_ms.mean())
    bars = ax.bar(range(len(order)), vals, color=[METHOD_COLOR[m] for m in order])
    ax.axhline(nc, color="black", ls="--", lw=0.7)
    ax.text(len(order) - 0.5, nc + 0.6, f"no cache {nc:.1f} ms", ha="right", fontsize=7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(order)), labels, fontsize=7)
    ax.set_ylabel("mean latency per request (ms)")
    ax.set_ylim(0, nc * 1.15)
    small = e2[(e2.n_videos == 50) & np.isclose(e2.cap_frac, 0.05) & (e2.method == "greedy")].iloc[0]
    big = e2[(e2.n_videos == 500) & (e2.n_servers == 5) & np.isclose(e2.cap_frac, 0.05)
             & (e2.method == "greedy")].iloc[0]
    lp_err = e3[e3.delta_gb == e3.delta_gb.min()].lp_abs_rel_err_pct.iloc[0]
    milp0 = e3[e3.delta_gb == e3.delta_gb.min()].milp_zero_gain_share.iloc[0]
    ax.set_title("3. Results (|F| = 500, disk = 5% of catalogue)", fontsize=8)
    note = (f"greedy: {small.gap_opt_mean:.2f}% above optimum (|F|=50),\n"
            f"<= {big.gap_lp_mean:.2f}% above LP bound (|F|=500), in ms not minutes\n"
            f"shadow price exact for LP (error {lp_err:.1f}%), but for the MILP\n"
            f"+{e3.delta_gb.min():g} GB gave no gain in {100 * milp0:.0f}% of cases")
    ax.text(0.0, -0.42, note, transform=ax.transAxes, fontsize=6.8, va="top")
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"graphical_abstract.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("wrote", FIGURES / "graphical_abstract.pdf")


if __name__ == "__main__":
    main()
