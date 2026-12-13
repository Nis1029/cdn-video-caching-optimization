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

    fig = plt.figure(figsize=(10, 3.6))
    ax_map = fig.add_axes([0.00, 0.22, 0.30, 0.62])
    ax_txt = fig.add_axes([0.34, 0.05, 0.30, 0.79])
    ax_bar = fig.add_axes([0.72, 0.36, 0.27, 0.48])
    for x, t in ((0.0, "1. Problem"), (0.34, "2. Model and methods"),
                 (0.67, "3. Results (500 videos, disk = 5% of catalogue)")):
        fig.text(x, 0.93, t, fontsize=9, weight="bold")

    # 1) problem
    ax = ax_map
    srv = cities.set_index("city").loc[SERVER_ORDER[:5]]
    ax.scatter(cities.lon, cities.lat, s=cities.population / 4e4, color="#aed6f1", edgecolor="#1b4f72", lw=0.4)
    ax.scatter(srv.lon, srv.lat, marker="s", s=40, color="#d35400", zorder=3)
    for name, row in srv.iterrows():
        ax.annotate(name, (row.lon, row.lat), xytext=(4, 4), textcoords="offset points", fontsize=7)
    d0 = generate_instance(n_videos=10).d0
    ax.text(25.6, 43.4, f"without a cache: origin server in Frankfurt,\n{d0.min():.0f}-{d0.max():.0f} ms round trip",
            fontsize=7, color="dimgrey", va="center")
    ax.set_xlim(25.5, 45)
    ax.set_ylim(35.5, 44)
    ax.set_aspect(1.25)
    ax.axis("off")
    ax.text(0.0, -0.05, "Which video on which edge server?\n"
            "25 Turkish cities (real 2025 population, circles),\n"
            "5 edge caches (squares), synthetic Zipf demand",
            transform=ax.transAxes, fontsize=7.5, va="top", linespacing=1.5)

    # 2) model and methods
    ax = ax_txt
    ax.axis("off")
    txt = ("minimize mean latency  $\\sum\\, \\lambda_{rf}\\, d_{rn}\\, y_{rfn}$\n"
           "each request served once:  $\\sum_n y_{rfn} + y_{rf0} = 1$\n"
           "serve only from a copy:  $y_{rfn} \\leq x_{fn}$\n"
           "disk of server $n$:  $\\sum_f s_f\\, x_{fn} \\leq C_n$   (dual $\\mu_n$)\n"
           "$x_{fn} \\in \\{0,1\\}$ (store video $f$ on $n$?),  $y \\geq 0$\n\n"
           "MILP, NP-hard (contains 0-1 knapsack)\n"
           "  - branch and bound (CBC, HiGHS)\n"
           "  - LP relaxation: lower bound and\n"
           "    shadow price $\\mu_n$ = ms saved per extra GB\n"
           "  - lazy greedy (saving per GB), simulated annealing\n"
           "  - simple rules: popular-everywhere, local, random")
    ax.text(0.0, 1.0, txt, va="top", fontsize=7.5, transform=ax.transAxes, linespacing=1.6)

    # 3) results
    ax = ax_bar
    s = e6[np.isclose(e6.cap_frac, 0.05)].set_index("method")
    order = ["random", "popular", "local", "greedy", "lp"]
    labels = ["Random", "Popular-\neverywh.", "Local-\npopular", "Greedy", "LP\nbound"]
    vals = [s.loc[m, "latency_ms"] for m in order]
    nc = float(pd.read_csv(RESULTS / "e6_baselines.csv").query("cap_frac == 0.05").no_cache_ms.mean())
    bars = ax.bar(range(len(order)), vals, color=[METHOD_COLOR[m] for m in order])
    ax.axhline(nc, color="black", ls="--", lw=0.7)
    ax.text(len(order) - 0.5, nc + 0.8, f"no cache {nc:.1f} ms", ha="right", fontsize=7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(order)), labels, fontsize=7)
    ax.set_ylabel("mean latency (ms)")
    ax.set_ylim(0, nc * 1.15)
    small = e2[(e2.n_videos == 50) & np.isclose(e2.cap_frac, 0.05) & (e2.method == "greedy")].iloc[0]
    big = e2[(e2.n_videos == 500) & (e2.n_servers == 5) & np.isclose(e2.cap_frac, 0.05)]
    bg = big[big.method == "greedy"].iloc[0]
    bm = big[big.method == "milp_highs_g3"].iloc[0]
    lp_err = e3[e3.delta_gb <= 0.5].lp_abs_rel_err_pct.max()
    note = (f"- greedy: {small.gap_opt_mean:.1f}% above optimum (50 videos),\n"
            f"  {bg.gap_lp_mean:.2f}% above LP bound (500 videos) in {1000 * bg.runtime_s:.0f} ms;\n"
            f"  MILP with 0.1% gap needs {bm.runtime_s:.0f} s on average\n"
            f"- simple rules: {s.loc['local', 'gap_lp_pct']:.0f}-{s.loc['random', 'gap_lp_pct']:.0f}%"
            " above the LP bound\n"
            f"- shadow price: exact for the LP up to +0.5 GB\n"
            f"  (error < {max(lp_err, 0.1):.1f}%), only an estimate for the MILP")
    ax.text(-0.22, -0.32, note, transform=ax.transAxes, fontsize=7, va="top", linespacing=1.5)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"graphical_abstract.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("wrote", FIGURES / "graphical_abstract.pdf")


if __name__ == "__main__":
    main()
