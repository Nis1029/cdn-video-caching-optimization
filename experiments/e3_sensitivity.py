"""E3 - Sensitivity: shadow price of each server's disk capacity (dual of the LP relaxation) vs. the latency reduction
that is really obtained when the capacity is increased and the problem is solved again (LP and MILP).

The dual mu_n predicts  latency(C_n + delta) ~ latency(C_n) - mu_n * delta.  For the LP this is exact for small
delta (until the optimal basis changes); for the MILP it is only an estimate: the integer optimum changes in steps
(a video either fits or not).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.common import RESULTS, parser, run_method, save_fig, setup_style, write_csv
from src.data import generate_instance

DELTAS = [0.25, 0.5, 1, 2, 4, 8, 16]


def run(quick: bool = False, seeds: int = 3) -> pd.DataFrame:
    seeds = 1 if quick else seeds
    deltas = DELTAS[:3] if quick else DELTAS
    rows = []
    for seed in range(seeds):
        inst = generate_instance(n_videos=50, n_servers=5, cap_frac=0.05, seed=seed)
        lp0 = run_method(inst, "lp")
        mi0 = run_method(inst, "milp_highs")
        mu = lp0["duals"]
        for n, name in enumerate(inst.servers):
            rows.append(dict(seed=seed, server=name, capacity_gb=inst.capacity[n], delta_gb=0.0, dual=mu[n],
                             predicted_ms=0.0, lp_actual_ms=0.0, milp_actual_ms=0.0, milp_status=mi0["status"]))
            for dlt in deltas:
                cap = inst.capacity.copy()
                cap[n] += dlt
                inst2 = inst.with_capacity(cap)
                lp1 = run_method(inst2, "lp")
                mi1 = run_method(inst2, "milp_highs")
                rows.append(dict(seed=seed, server=name, capacity_gb=inst.capacity[n], delta_gb=dlt, dual=mu[n],
                                 predicted_ms=mu[n] * dlt,
                                 lp_actual_ms=lp0["latency_ms"] - lp1["latency_ms"],
                                 milp_actual_ms=mi0["latency_ms"] - mi1["latency_ms"],
                                 milp_status=mi1["status"]))
                print(f"E3 seed={seed} {name} +{dlt} GB: predicted {mu[n]*dlt:.4f}, "
                      f"LP {rows[-1]['lp_actual_ms']:.4f}, MILP {rows[-1]['milp_actual_ms']:.4f} ({mi1['status']})",
                      flush=True)
    df = pd.DataFrame(rows)
    write_csv(df.to_dict("records"), "e3_sensitivity.csv")
    summarize(df)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df.delta_gb > 0].copy()
    d["lp_rel_err_pct"] = 100 * (d.predicted_ms - d.lp_actual_ms) / d.lp_actual_ms.where(d.lp_actual_ms > 0)
    d["milp_rel_err_pct"] = 100 * (d.predicted_ms - d.milp_actual_ms) / d.milp_actual_ms.where(d.milp_actual_ms > 0)
    s = d.groupby("delta_gb").agg(
        predicted_ms=("predicted_ms", "mean"), lp_actual_ms=("lp_actual_ms", "mean"),
        milp_actual_ms=("milp_actual_ms", "mean"),
        lp_abs_rel_err_pct=("lp_rel_err_pct", lambda x: x.abs().mean()),
        milp_abs_rel_err_pct=("milp_rel_err_pct", lambda x: x.abs().mean()),
        milp_zero_gain_share=("milp_actual_ms", lambda x: float((x.abs() < 1e-9).mean())),
        lp_exact_share=("lp_rel_err_pct", lambda x: float((x.abs() < 0.1).mean())),
        n=("seed", "count")).reset_index()
    # ranking agreement: does the largest dual pick the server where +delta GB helps the MILP most?
    agree = []
    for (seed, dlt), g in d.groupby(["seed", "delta_gb"]):
        agree.append(dict(seed=seed, delta_gb=dlt, dual_best=g.loc[g.dual.idxmax(), "server"],
                          milp_best=g.loc[g.milp_actual_ms.idxmax(), "server"]))
    a = pd.DataFrame(agree)
    a["same"] = a.dual_best == a.milp_best
    s = s.merge(a.groupby("delta_gb").same.mean().rename("dual_picks_best_server_share"), on="delta_gb")
    write_csv(s.to_dict("records"), "e3_summary.csv")
    duals = df[df.delta_gb == 0][["seed", "server", "capacity_gb", "dual"]]
    write_csv(duals.to_dict("records"), "e3_duals.csv")
    return s


def plot(df: pd.DataFrame | None = None):
    setup_style()
    import matplotlib.pyplot as plt
    df = pd.read_csv(RESULTS / "e3_sensitivity.csv") if df is None else df
    d = df[df.delta_gb > 0].copy()
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.2, 2.4))
    # left: one server, absolute gains
    g = d[(d.seed == 0) & (d.server == "Istanbul")].sort_values("delta_gb")
    ax0.plot(g.delta_gb, g.predicted_ms, "--", color="grey", lw=1, label=r"dual prediction $\mu_n\delta$")
    ax0.plot(g.delta_gb, g.lp_actual_ms, "-o", ms=3, color="#2e86c1", lw=1, label="LP re-solve")
    ax0.plot(g.delta_gb, g.milp_actual_ms, ":s", ms=3, color="#d35400", lw=1, label="MILP re-solve")
    ax0.set_xlabel(r"extra disk $\delta$ (GB)")
    ax0.set_ylabel("latency reduction (ms)")
    ax0.set_title(rf"Istanbul, seed 0 ($\mu$ = {g.dual.iloc[0]:.3f} ms/GB)")
    ax0.legend(frameon=False, loc="upper left")
    # right: actual / predicted for all seeds and servers
    rng = np.random.default_rng(0)
    for col, color, label, off in (("lp_actual_ms", "#2e86c1", "LP", -0.06), ("milp_actual_ms", "#d35400", "MILP", 0.06)):
        r = d[col] / d.predicted_ms
        x = d.delta_gb * np.exp(off + rng.uniform(-0.04, 0.04, len(d)))
        hollow = ((d.milp_status != "optimal") if col == "milp_actual_ms" else pd.Series(False, index=d.index)).to_numpy()
        x, r = x.to_numpy(), r.to_numpy()
        ax1.scatter(x[~hollow], r[~hollow], s=6, color=color, alpha=0.6, lw=0)
        ax1.scatter(x[hollow], r[hollow], s=8, facecolors="none", edgecolors=color, lw=0.6)
        m = pd.Series(r).groupby(d.delta_gb.to_numpy()).mean()
        ax1.plot(m.index * np.exp(off), m.values, "-", color=color, lw=1.2, label=f"{label} gain / prediction (mean)")
    ax1.axhline(1, color="grey", lw=0.6, ls="--")
    ax1.set_xscale("log")
    deltas = sorted(d.delta_gb.unique())
    ax1.set_xticks(deltas, [f"{v:g}" for v in deltas])
    ax1.minorticks_off()
    ax1.set_xlabel(r"extra disk $\delta$ (GB, log scale)")
    ax1.set_ylabel("actual gain / dual prediction")
    ax1.set_title("all 3 seeds x 5 servers")
    ax1.legend(frameon=False, loc="upper right")
    fig.text(0.99, -0.1, "hollow: MILP re-solve stopped at the time limit", ha="right", fontsize=6)
    save_fig(fig, "e3_sensitivity.pdf")


if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    plot(None if a.plot else run(a.quick, a.seeds or 3))
