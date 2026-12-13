"""Shared helpers for the experiment scripts: running a method on an instance, CSV output, plot style.

Every method is scored with src.evaluate.evaluate, so all methods are compared on one scale (mean latency per
request, ms). MILP runs that hit the time limit are recorded with status "time_limit" and never called optimal.
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.data import Instance  # noqa: E402
from src.evaluate import evaluate, no_cache_latency  # noqa: E402
from src.heuristics import (greedy, local_popular, popular_everywhere, random_placement,  # noqa: E402
                            simulated_annealing)
from src.model_milp import solve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_OUT = Path(os.environ["EXP_OUT"]) if os.environ.get("EXP_OUT") else ROOT   # EXP_OUT=<dir> for smoke tests
RESULTS = _OUT / "results"
FIGURES = _OUT / "figures"
TIME_LIMIT = 300.0
SA_ITERS = 50000

METHOD_LABEL = {"milp_highs": "MILP (HiGHS)", "milp_highs_g3": "MILP (HiGHS, 0.1% gap)", "milp_cbc": "MILP (CBC)", "lp": "LP bound", "greedy": "Greedy",
                "sa": "SA", "local": "Local-popular", "popular": "Popular-everywhere", "random": "Random"}
METHOD_COLOR = {"milp_highs": "#1b4f72", "milp_highs_g3": "#5dade2", "milp_cbc": "#2e86c1", "lp": "#7f8c8d", "greedy": "#d35400",
                "sa": "#8e44ad", "local": "#27ae60", "popular": "#c0392b", "random": "#95a5a6"}


def run_method(inst: Instance, method: str, seed: int = 0, time_limit: float = TIME_LIMIT,
               warm: np.ndarray | None = None) -> dict:
    """Run one method; returns a result row with the evaluated latency."""
    row: dict = dict(method=method, status="", bound_ms=np.nan, retried=False)
    if method in ("milp_cbc", "milp_highs", "milp_highs_g3", "lp"):
        solver = "highs" if method.startswith("milp_highs") else "cbc"
        gap = 1e-3 if method == "milp_highs_g3" else 1e-6     # g3: stop when proven within 0.1 % of optimal
        res = solve(inst, relax=(method == "lp"), time_limit=time_limit, solver=solver, gap_rel=gap)
        # Guard (seen in an earlier project): CBC can stop early with a feasible, non-proven solution far below the
        # time limit; re-solve once and flag it.
        if method != "lp" and res.status != "optimal" and res.solve_s < 0.9 * time_limit:
            res, row["retried"] = solve(inst, time_limit=time_limit, solver=solver, gap_rel=gap), True
        row.update(status=res.status, runtime_s=res.runtime_s, solve_s=res.solve_s, n_binary=res.n_binary,
                   n_continuous=res.n_continuous, n_constraints=res.n_constraints)
        if method == "lp":
            row.update(latency_ms=res.latency_ms, hit_ratio=np.nan, feasible=np.nan)
            row["duals"] = res.duals
            return row
        if "bound_latency_ms" in res.info:
            row["bound_ms"] = res.info["bound_latency_ms"]
        X = res.X
    else:
        if method == "greedy":
            res = greedy(inst)
        elif method == "sa":
            res = simulated_annealing(inst, iters=SA_ITERS, seed=seed, X0=warm)
        elif method == "popular":
            res = popular_everywhere(inst)
        elif method == "local":
            res = local_popular(inst)
        elif method == "random":
            res = random_placement(inst, seed=seed)
        else:
            raise ValueError(method)
        X = res.X
        row.update(runtime_s=res.runtime_s, solve_s=res.runtime_s)
    if X is None:
        row.update(latency_ms=np.nan, hit_ratio=np.nan, feasible=False)
        return row
    e = evaluate(inst, X)
    row.update(latency_ms=e.latency_ms, hit_ratio=e.hit_ratio, feasible=e.feasible)
    row["X"] = X
    return row


def base_row(inst: Instance) -> dict:
    m = inst.meta
    return dict(n_videos=m["n_videos"], n_servers=m["n_servers"], alpha=m["alpha"], cap_frac=m["cap_frac"],
                seed=m["seed"], no_cache_ms=no_cache_latency(inst))


def write_csv(rows: list[dict], name: str) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys and k not in ("X", "duals")]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items() if k in keys})
    print(f"wrote {path}")
    return path


def save_fig(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, bbox_inches="tight")
    if os.environ.get("EXP_PNG"):                     # PNG previews for checking figures
        fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"wrote {path}")
    return path


def mean_minmax(grouped):
    """Mean of a grouped series and asymmetric min-max whiskers for matplotlib's errorbar(yerr=...)."""
    mean, lo, hi = grouped.mean(), grouped.min(), grouped.max()
    return mean, [mean - lo, hi - mean]


def setup_style():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 150,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--quick", action="store_true", help="small smoke-test version")
    p.add_argument("--plot", action="store_true", help="only redraw figures from the CSV")
    p.add_argument("--seeds", type=int, default=None)
    return p


def environment() -> str:
    import pandas
    import pulp
    try:
        import highspy  # noqa: F401
        from importlib.metadata import version
        highs = version("highspy")
    except Exception:  # pragma: no cover
        highs = "n/a"
    cpu = platform.processor() or platform.machine()
    return (f"python {sys.version.split()[0]}, numpy {np.__version__}, pandas {pandas.__version__}, "
            f"pulp {pulp.__version__} (CBC bundled), highspy {highs}, {platform.system()} {platform.release()}, "
            f"CPU: {cpu}, logical cores: {os.cpu_count()}")
