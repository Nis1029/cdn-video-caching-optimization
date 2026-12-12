"""Example placement on the map (paper figure + demo): popular-everywhere vs. optimized (MILP) placement.

Circles = user regions (area ~ population), colour = mean latency of the region's requests; squares = edge servers;
lines = the server that serves the largest share of the region's requests.
"""

from __future__ import annotations

import numpy as np

from experiments.common import save_fig, setup_style, write_csv
from src.data import generate_instance, load_cities
from src.evaluate import evaluate, served_latency
from src.heuristics import popular_everywhere
from src.model_milp import solve


def draw(ax, inst, X, title, vmin, vmax, cities=None):
    cities = load_cities() if cities is None else cities
    by = cities.set_index("city")
    lat_rf = served_latency(inst, X)
    region_lat = (inst.demand * lat_rf).sum(axis=1) / inst.demand.sum(axis=1)
    # which server serves most of each region's demand (or the origin)
    edge = np.where(X[None, :, :], inst.d[:, None, :], np.inf)          # (R, F, N)
    best = np.argmin(edge, axis=2)
    served_edge = np.isfinite(edge.min(axis=2)) & (edge.min(axis=2) < inst.d0[:, None])
    for r, name in enumerate(inst.regions):
        share = np.bincount(best[r][served_edge[r]], weights=inst.demand[r][served_edge[r]],
                            minlength=inst.n_servers)
        if share.sum() > 0:
            s = inst.servers[int(np.argmax(share))]
            ax.plot([by.loc[name, "lon"], by.loc[s, "lon"]], [by.loc[name, "lat"], by.loc[s, "lat"]],
                    color="#bbbbbb", lw=0.6, zorder=1)
    sc = ax.scatter([by.loc[c, "lon"] for c in inst.regions], [by.loc[c, "lat"] for c in inst.regions],
                    s=[by.loc[c, "population"] / 4e4 for c in inst.regions], c=region_lat, cmap="RdYlGn_r",
                    vmin=vmin, vmax=vmax, edgecolor="black", linewidth=0.4, zorder=2)
    ax.scatter([by.loc[s, "lon"] for s in inst.servers], [by.loc[s, "lat"] for s in inst.servers], marker="s",
               s=28, facecolor="none", edgecolor="#1b4f72", linewidth=1.2, zorder=3)
    for s in inst.servers:
        ax.annotate(s, (by.loc[s, "lon"], by.loc[s, "lat"]), xytext=(3, 3), textcoords="offset points", fontsize=6)
    e = evaluate(inst, X)
    ax.set_title(f"{title}: {e.latency_ms:.1f} ms/request, hit ratio {100 * e.hit_ratio:.0f}%")
    ax.set_aspect(1.25)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    return sc, region_lat, e


def main(n_videos: int = 500, seed: int = 0):
    setup_style()
    import matplotlib.pyplot as plt
    inst = generate_instance(n_videos=n_videos, n_servers=5, seed=seed)
    X_pop = popular_everywhere(inst).X
    res = solve(inst, solver="highs", time_limit=300)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    vmin, vmax = 5, float(inst.d0.max())
    _, lat_pop, e_pop = draw(axes[0], inst, X_pop, "Popular-everywhere", vmin, vmax)
    sc, lat_opt, e_opt = draw(axes[1], inst, res.X, "MILP", vmin, vmax)
    axes[1].set_ylabel("")
    cb = fig.colorbar(sc, ax=axes, shrink=0.8, pad=0.01)
    cb.set_label("mean latency of region (ms)")
    save_fig(fig, "example_map.pdf")
    rows = [dict(region=r, latency_popular_ms=a, latency_milp_ms=b) for r, a, b in zip(inst.regions, lat_pop, lat_opt)]
    rows.append(dict(region="ALL", latency_popular_ms=e_pop.latency_ms, latency_milp_ms=e_opt.latency_ms))
    rows.append(dict(region="MILP_STATUS", latency_popular_ms=np.nan, latency_milp_ms=np.nan, status=res.status))
    write_csv(rows, "example_map.csv")


if __name__ == "__main__":
    main()
