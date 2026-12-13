"""Example placement on the map (paper figure + demo): popular-everywhere vs. optimized (MILP) placement.

Circles = user regions (area ~ population), colour = mean latency of the region's requests; squares = edge servers;
lines = the server that serves the largest share of the region's requests.
"""

from __future__ import annotations

import numpy as np

from experiments.common import save_fig, setup_style, write_csv
from src.data import generate_instance
from src.heuristics import popular_everywhere
from src.model_milp import solve
from src.plotting import draw


def main(n_videos: int = 500, seed: int = 0):
    setup_style()
    import matplotlib.pyplot as plt
    inst = generate_instance(n_videos=n_videos, n_servers=5, seed=seed)
    X_pop = popular_everywhere(inst).X
    res = solve(inst, solver="highs", time_limit=300, gap_rel=1e-3)   # |F| = 500: 0.1 %-gap MILP (D9)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    vmin, vmax = 5, float(inst.d0.max())
    _, lat_pop, e_pop = draw(axes[0], inst, X_pop, "Popular-everywhere", vmin, vmax)
    sc, lat_opt, e_opt = draw(axes[1], inst, res.X, "MILP (0.1% gap)", vmin, vmax)
    axes[1].set_ylabel("")
    for ax in axes:                                   # room for the large Istanbul circle at the top
        ax.set_ylim(35.6, 42.2)
    cb = fig.colorbar(sc, ax=axes, shrink=0.8, pad=0.01)
    cb.set_label("mean latency of region (ms)")
    save_fig(fig, "example_map.pdf")
    rows = [dict(region=r, latency_popular_ms=a, latency_milp_ms=b) for r, a, b in zip(inst.regions, lat_pop, lat_opt)]
    rows.append(dict(region="ALL", latency_popular_ms=e_pop.latency_ms, latency_milp_ms=e_opt.latency_ms))
    rows.append(dict(region="MILP_STATUS", latency_popular_ms=np.nan, latency_milp_ms=np.nan, status=res.status))
    write_csv(rows, "example_map.csv")


if __name__ == "__main__":
    main()
