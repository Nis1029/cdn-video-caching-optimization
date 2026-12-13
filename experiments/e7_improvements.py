"""E7 - Improvements found in the code review (docs/decisions.md D15, D16):

1. greedy_plus: best of ratio greedy and unit-cost greedy, each followed by local search (add, 1-1 and 2-1 swaps).
2. Direct HiGHS model (src/model_highs.py): vectorized build, LP duals from HiGHS, and a warm start for the MILP.

Parts (every placement is scored with the common evaluator):
- small: the E2 instances with a proven optimum (|F| in {25, 50}, |N| = 5); the optimum is read from
  results/e2_quality.csv. Methods: greedy, unit-cost greedy, best of both, greedy_plus, SA.
- large: the E2 instances with |F| = 500, |N| in {5, 10}. Methods: greedy, greedy_plus, LP (direct HiGHS) and the
  0.1 %-gap MILP warm-started with greedy_plus (direct HiGHS, 300 s).
- scale: the E1 grid (seed 0). LP with the direct builder (vs. the PuLP/CBC runtimes in e1_scalability.csv) and
  the 0.1 %-gap MILP cold and warm-started with greedy_plus.

Runs are distributed over worker processes (each solver single-threaded); runtimes are indicative only.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from experiments.common import (METHOD_COLOR, RESULTS, TIME_LIMIT, base_row, parser, save_fig, setup_style,
                                write_csv)
from src import model_highs
from src.data import generate_instance
from src.evaluate import evaluate
from src.heuristics import greedy, greedy_plus, simulated_annealing

SCALE_VIDEOS = [25, 50, 100, 200, 500, 1000, 2000, 5000]
SCALE_SERVERS = [5, 10, 20]
MAX_MILP_VIDEOS = 2000
LABEL = {"greedy": "Greedy", "greedy_unit": "Greedy (unit cost)", "greedy_best2": "Best of both greedies",
         "greedy_plus": "Greedy+ (best of both + local search)", "sa": "SA",
         "milp_warm": "MILP 0.1% warm (greedy+)", "milp_cold": "MILP 0.1% cold", "lp_direct": "LP (direct HiGHS)"}


def _task(part: str, F: int, N: int, cap: float, seed: int, methods: tuple[str, ...], time_limit: float):
    inst = generate_instance(n_videos=F, n_servers=N, cap_frac=cap, seed=seed)
    rows, plus = [], None
    for m in methods:
        row = dict(part=part, **base_row(inst), method=m, status="", bound_ms=np.nan)
        if m in ("lp_direct", "milp_warm", "milp_cold"):
            if m == "milp_warm" and plus is None:
                plus = greedy_plus(inst).X
            res = model_highs.solve(inst, relax=(m == "lp_direct"), time_limit=time_limit, gap_rel=1e-3,
                                    warm_start=plus if m == "milp_warm" else None)
            row.update(status=res.status, runtime_s=res.runtime_s, build_s=res.info.get("build_s"),
                       bound_ms=res.info.get("bound_latency_ms", np.nan))
            if m == "lp_direct":
                row["latency_ms"] = res.latency_ms
                if res.duals is not None:
                    row["dual_mean"] = float(np.mean(res.duals))
                rows.append(row)
                continue
            X = res.X
        else:
            if m == "greedy":
                r = greedy(inst)
            elif m == "greedy_unit":
                r = greedy(inst, per_gb=False)
            elif m == "greedy_best2":
                r = greedy_plus(inst, search=False)
            elif m == "greedy_plus":
                r = greedy_plus(inst)
                plus = r.X
            elif m == "sa":
                r = simulated_annealing(inst, iters=50000, seed=seed)
            else:
                raise ValueError(m)
            X = r.X
            row["runtime_s"] = r.runtime_s
        if X is None:
            row.update(latency_ms=np.nan, feasible=False)
        else:
            e = evaluate(inst, X)
            row.update(latency_ms=e.latency_ms, hit_ratio=e.hit_ratio, feasible=e.feasible)
        rows.append(row)
    return rows


def tasks(quick: bool):
    e2 = pd.read_csv(RESULTS / "e2_quality.csv")
    opt = e2[(e2.method == "milp_highs") & (e2.status == "optimal")]
    if quick:
        opt = opt[opt.seed < 2]
    tl = 20.0 if quick else TIME_LIMIT
    for _, o in opt.iterrows():
        yield ("small", int(o.n_videos), 5, float(o.cap_frac), int(o.seed),
               ("greedy", "greedy_unit", "greedy_best2", "greedy_plus", "sa"), tl)
    for N in (5, 10):
        for cap in (0.02, 0.05, 0.10):
            for seed in range(2 if quick else 10):
                yield ("large", 500, N, cap, seed, ("greedy", "greedy_plus", "lp_direct", "milp_warm"), tl)
    for N in ([5, 10] if quick else SCALE_SERVERS):
        for F in ([25, 50, 100] if quick else SCALE_VIDEOS):
            ms = ("greedy", "greedy_plus", "lp_direct") + (("milp_cold", "milp_warm") if F <= MAX_MILP_VIDEOS else ())
            yield ("scale", F, N, 0.05, 0, ms, tl)


def run(quick: bool = False, seeds: int | None = None, workers: int | None = None) -> pd.DataFrame:
    workers = workers or int(os.environ.get("E7_WORKERS", 6))
    e2 = pd.read_csv(RESULTS / "e2_quality.csv")
    jobs = sorted(tasks(quick), key=lambda t: -t[1] * t[2])          # largest instances first
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_task, *t): t for t in jobs}
        for k, fut in enumerate(as_completed(futs), 1):
            t = futs[fut]
            out = fut.result()
            rows += out
            print(f"E7 [{k}/{len(jobs)}] {t[0]} F={t[1]} N={t[2]} cap={t[3]} seed={t[4]}: " +
                  ", ".join(f"{r['method']} {r['latency_ms']:.4f} ({r['runtime_s']:.1f}s {r['status']})"
                            for r in out), flush=True)
    df = pd.DataFrame(rows)
    key = ["n_videos", "n_servers", "cap_frac", "seed"]
    ref = e2[(e2.method == "milp_highs") & (e2.status == "optimal")][key + ["opt"]]
    df = df.merge(ref, on=key, how="left")
    df.loc[df.part != "small", "opt"] = np.nan
    lp = df[df.method == "lp_direct"].set_index(["part"] + key).latency_ms.rename("lp")
    df = df.join(lp, on=["part"] + key)
    df["gap_opt_pct"] = 100 * (df.latency_ms - df.opt) / df.opt
    df["gap_lp_pct"] = 100 * (df.latency_ms - df.lp) / df.lp
    df = df.sort_values(["part"] + key + ["method"]).reset_index(drop=True)
    write_csv(df.to_dict("records"), "e7_improvements.csv")
    summarize(df)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    small = df[df.part == "small"]
    for m, s in small.groupby("method"):
        out.append(dict(part="small", setting="all", method=m, runs=len(s), gap_mean=s.gap_opt_pct.mean(),
                        gap_max=s.gap_opt_pct.max(), hits=int((s.gap_opt_pct.abs() < 1e-3).sum()),   # opt is stored with 6 digits
                        runtime_mean=s.runtime_s.mean(), runtime_max=s.runtime_s.max()))
    large = df[(df.part == "large") & (df.method != "lp_direct")]
    for (N, cap, m), s in large.groupby(["n_servers", "cap_frac", "method"]):
        out.append(dict(part="large", setting=f"N={N},cap={cap}", method=m, runs=len(s),
                        gap_mean=s.gap_lp_pct.mean(), gap_max=s.gap_lp_pct.max(),
                        n_optimal=int((s.status == "optimal").sum()),
                        runtime_mean=s.runtime_s.mean(), runtime_max=s.runtime_s.max()))
    s = pd.DataFrame(out)
    write_csv(s.to_dict("records"), "e7_summary.csv")
    return s


def plot(df: pd.DataFrame | None = None):
    setup_style()
    import matplotlib.pyplot as plt
    df = pd.read_csv(RESULTS / "e7_improvements.csv") if df is None else df
    e1 = pd.read_csv(RESULTS / "e1_scalability.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))

    # (a) small instances: gap to the optimum
    small = df[df.part == "small"]
    order = ["greedy", "greedy_unit", "greedy_best2", "sa", "greedy_plus"]
    names = ["ratio\ngreedy", "unit\ngreedy", "best of\nboth", "SA", "greedy+"]
    g = small.groupby("method").gap_opt_pct
    mean, lo, hi = g.mean()[order], g.min()[order], g.max()[order]
    axes[0].bar(range(len(order)), mean, yerr=[mean - lo, hi - mean], capsize=2, error_kw=dict(lw=0.6),
                color=["#d35400", "#e59866", "#f0b27a", "#8e44ad", "#1e8449"])
    axes[0].set_xticks(range(len(order)), names, fontsize=6)
    axes[0].set_ylabel("latency above optimum (%)")
    axes[0].set_title("|F| in {25, 50}: 56 proven optima")

    # (b) |F| = 500: gap to the LP bound
    large = df[df.part == "large"]
    settings = [(N, c) for N in (5, 10) for c in (0.02, 0.05, 0.10)]
    w = 0.27
    for k, (m, col) in enumerate([("greedy", "#d35400"), ("greedy_plus", "#1e8449"), ("milp_warm", "#5dade2")]):
        s = large[large.method == m].groupby(["n_servers", "cap_frac"]).gap_lp_pct.mean()
        axes[1].bar(np.arange(6) + (k - 1) * w, [s.get(t, np.nan) for t in settings], w, color=col,
                    label={"greedy": "greedy", "greedy_plus": "greedy+", "milp_warm": "MILP 0.1% warm"}[m])
    axes[1].set_xticks(range(6), [f"{int(100 * c)}%\nN={N}" for N, c in settings], fontsize=6)
    axes[1].set_ylabel("latency above LP bound (%)")
    axes[1].set_title("|F| = 500, 10 seeds")
    axes[1].legend(frameon=False, fontsize=6)

    # (c) scale: MILP 0.1% cold vs warm, distance to greedy; LP runtime direct vs PuLP
    sc = df[df.part == "scale"]
    for N, mk in zip(SCALE_SERVERS, ("o", "s", "^")):
        s = sc[sc.n_servers == N]
        gr = s[s.method == "greedy"].set_index("n_videos").latency_ms
        for m, col in (("milp_cold", "#7f8c8d"), ("milp_warm", "#5dade2")):
            v = s[s.method == m].set_index("n_videos").latency_ms
            rel = 100 * (v - gr.reindex(v.index)) / gr.reindex(v.index)
            axes[2].plot(rel.index, rel, marker=mk, ms=3, lw=1, color=col,
                         label=f"{'cold' if m == 'milp_cold' else 'warm'}, N={N}")
    axes[2].axhline(0, color="k", lw=0.5, ls=":")
    axes[2].set_xscale("log")
    axes[2].set_yscale("symlog", linthresh=1)
    axes[2].set_xlabel("videos |F|")
    axes[2].set_ylabel("MILP 0.1% vs. greedy (%)")
    axes[2].set_title("300 s MILP: cold vs. warm start")
    axes[2].set_ylim(-30, 3e4)                    # empty band above the data for the legend
    axes[2].legend(frameon=False, fontsize=5, ncol=3, loc="upper left")
    fig.tight_layout()
    save_fig(fig, "e7_improvements.pdf")

    # LP runtime table printed for the paper text (direct HiGHS vs PuLP/CBC from E1)
    lp_new = sc[sc.method == "lp_direct"].set_index(["n_videos", "n_servers"])[["runtime_s", "build_s", "status"]]
    lp_old = e1[e1.method == "lp"].set_index(["n_videos", "n_servers"])[["runtime_s", "status"]]
    print(lp_new.join(lp_old.add_suffix("_pulp_cbc"), how="outer").to_string())


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--workers", type=int, default=None)
    a = p.parse_args()
    plot(None if a.plot else run(a.quick, workers=a.workers))
