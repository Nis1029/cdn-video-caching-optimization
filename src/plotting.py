"""Map drawing (used by the paper figure experiments/example_map.py and the demo notebook). Returns artists only."""

from __future__ import annotations

import numpy as np

from src.data import load_cities
from src.evaluate import evaluate, served_latency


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
