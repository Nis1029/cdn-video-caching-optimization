"""Tests: data generation, evaluator, MILP vs brute force, LP bound and duals, heuristics feasibility."""

import numpy as np
import pytest

from src.data import Instance, generate_instance, great_circle_km, rtt_ms, sample_demand, zipf_weights
from src.evaluate import brute_force, evaluate, no_cache_latency, served_latency
from src.heuristics import greedy, local_popular, popular_everywhere, random_placement, simulated_annealing
from src.model_milp import solve


def tiny(seed: int, cap_frac: float = 0.3) -> Instance:
    return generate_instance(n_videos=6, n_servers=2, n_regions=6, cap_frac=cap_frac, seed=seed)


# ---------- data ----------

def test_demand_normalized_and_reproducible():
    a, b = generate_instance(n_videos=50, seed=3), generate_instance(n_videos=50, seed=3)
    assert np.isclose(a.demand.sum(), 1.0)
    assert np.array_equal(a.demand, b.demand) and np.array_equal(a.size, b.size)
    assert not np.array_equal(a.demand, generate_instance(n_videos=50, seed=4).demand)


def test_latency_model():
    assert np.isclose(rtt_ms(0.0), 5.0)
    assert np.isclose(rtt_ms(1000.0), 5.0 + 2 * 1.5 * 1000 / 200)
    # Istanbul - Ankara is about 350 km great-circle
    assert 340 < great_circle_km(41.0136, 28.9550, 39.9289, 32.8547) < 360
    inst = generate_instance(n_videos=10, n_servers=5)
    assert np.all(inst.d0[:, None] > inst.d)          # the origin (Frankfurt) is slower than every edge server
    assert np.allclose(inst.d[inst.regions.index("Ankara"), inst.servers.index("Ankara")], 5.0)


def test_zipf():
    p = zipf_weights(100, 0.8)
    assert np.isclose(p.sum(), 1) and np.all(np.diff(p) < 0)
    assert np.isclose(p[0] / p[1], 2 ** 0.8)


def test_sample_demand():
    inst = generate_instance(n_videos=30)
    emp = sample_demand(inst, 10**6, np.random.default_rng(0))
    assert np.isclose(emp.sum(), 1) and np.abs(emp - inst.demand).max() < 2e-3


# ---------- evaluator ----------

def test_evaluator_by_hand():
    inst = Instance(regions=["a", "b"], servers=["s1", "s2"], size=np.array([1.0, 1.0]),
                    capacity=np.array([1.0, 1.0]), demand=np.array([[0.4, 0.1], [0.2, 0.3]]),
                    d=np.array([[5.0, 20.0], [20.0, 5.0]]), d0=np.array([40.0, 40.0]))
    X = np.array([[True, False], [False, True]])      # video 0 on s1, video 1 on s2
    assert np.allclose(served_latency(inst, X), [[5, 20], [20, 5]])
    e = evaluate(inst, X)
    assert np.isclose(e.latency_ms, 0.4 * 5 + 0.1 * 20 + 0.2 * 20 + 0.3 * 5)
    assert np.isclose(e.hit_ratio, 1.0) and e.feasible
    assert np.isclose(no_cache_latency(inst), 40.0)
    assert not evaluate(inst, np.ones((2, 2), dtype=bool)).feasible
    best, _ = brute_force(inst)
    assert np.isclose(best, e.latency_ms)


# ---------- MILP ----------

@pytest.mark.parametrize("seed", range(12))
def test_milp_matches_brute_force(seed):
    inst = tiny(seed, cap_frac=[0.15, 0.3, 0.5][seed % 3])
    bf, _ = brute_force(inst)
    m = solve(inst)
    assert m.status == "optimal"
    assert np.isclose(m.latency_ms, bf, rtol=1e-6, atol=1e-9)
    assert np.isclose(m.info["solver_latency_ms"], m.latency_ms, atol=1e-6)
    assert evaluate(inst, m.X).feasible
    lp = solve(inst, relax=True)
    assert lp.latency_ms <= m.latency_ms + 1e-7       # LP relaxation is a lower bound on latency


def test_lp_duals_match_finite_differences():
    inst = generate_instance(n_videos=40, n_servers=3, n_regions=10, cap_frac=0.1, seed=1)
    lp = solve(inst, relax=True)
    assert np.all(lp.duals >= -1e-9)
    for n in range(inst.n_servers):
        cap = inst.capacity.copy()
        cap[n] += 0.01
        lp2 = solve(inst.with_capacity(cap), relax=True)
        predicted = lp.duals[n] * 0.01
        assert np.isclose(lp.latency_ms - lp2.latency_ms, predicted, rtol=1e-3, atol=1e-8)


def test_warm_start_does_not_change_optimum():
    inst = tiny(5)
    assert np.isclose(solve(inst, warm_start=greedy(inst).X).latency_ms, solve(inst).latency_ms)


# ---------- heuristics ----------

@pytest.mark.parametrize("seed", range(8))
def test_heuristics_feasible_and_not_better_than_optimum(seed):
    inst = tiny(seed)
    bf, _ = brute_force(inst)
    g = evaluate(inst, greedy(inst).X)
    sa = evaluate(inst, simulated_annealing(inst, iters=2000, seed=seed).X)
    for X in (popular_everywhere(inst).X, local_popular(inst).X, random_placement(inst, seed).X):
        assert evaluate(inst, X).feasible
    assert g.feasible and sa.feasible
    assert g.latency_ms >= bf - 1e-9 and sa.latency_ms >= bf - 1e-9
    assert sa.latency_ms <= g.latency_ms + 1e-12     # SA starts from greedy and returns the best seen


def test_greedy_optimal_with_unlimited_capacity():
    inst = generate_instance(n_videos=30, n_servers=3, n_regions=8, cap_frac=1.0, seed=2)
    X = greedy(inst).X
    assert X.all()                                    # everything fits, every pair has positive gain
    assert np.isclose(evaluate(inst, X).latency_ms, solve(inst).latency_ms)


@pytest.mark.parametrize("seed", range(6))
def test_highs_matches_brute_force(seed):
    inst = tiny(seed, cap_frac=[0.15, 0.3, 0.5][seed % 3])
    bf, _ = brute_force(inst)
    m = solve(inst, solver="highs")
    assert m.status == "optimal" and np.isclose(m.latency_ms, bf, rtol=1e-6, atol=1e-9)
    assert m.info["bound_latency_ms"] <= m.latency_ms + 1e-6


def test_aggregated_formulation_same_optimum_weaker_lp():
    inst = tiny(3)
    a, d = solve(inst, aggregated=True), solve(inst)
    assert np.isclose(a.latency_ms, d.latency_ms)
    assert solve(inst, relax=True, aggregated=True).latency_ms <= solve(inst, relax=True).latency_ms + 1e-9


# ---------- direct HiGHS model, greedy_plus, local search (D15, D16) ----------

from src import model_highs  # noqa: E402
from src.heuristics import greedy_plus, local_search  # noqa: E402


@pytest.mark.parametrize("seed", range(4))
def test_highs_direct_matches_brute_force(seed):
    inst = tiny(seed)
    opt, _ = brute_force(inst)
    res = model_highs.solve(inst)
    assert res.status == "optimal" and np.isclose(res.latency_ms, opt, atol=1e-7)
    lp = model_highs.solve(inst, relax=True)
    assert lp.latency_ms <= opt + 1e-7


@pytest.mark.parametrize("seed", range(3))
def test_highs_direct_lp_and_duals_equal_pulp(seed):
    inst = generate_instance(n_videos=30, n_servers=5, seed=seed)
    a, b = solve(inst, relax=True), model_highs.solve(inst, relax=True)
    assert np.isclose(a.latency_ms, b.latency_ms, atol=1e-6)
    assert np.allclose(a.duals, b.duals, atol=1e-5) and np.all(b.duals >= -1e-9)


def test_highs_warm_start_is_never_worse_than_the_start():
    inst = generate_instance(n_videos=300, n_servers=10, seed=2)
    g = greedy(inst).X
    res = model_highs.solve(inst, warm_start=g, time_limit=3.0)
    assert res.status in ("optimal", "time_limit")
    assert evaluate(inst, res.X).feasible
    assert res.latency_ms <= evaluate(inst, g).latency_ms + 1e-9


def test_start_vector_is_feasible():
    inst = generate_instance(n_videos=40, n_servers=5, seed=1)
    X = greedy(inst).X
    lp, idx = model_highs.build(inst)
    v = model_highs.start_vector(inst, X, idx)
    savings = -(np.asarray(lp.col_cost_) @ v) / model_highs.OBJ_SCALE
    assert np.isclose(no_cache_latency(inst) - savings, evaluate(inst, X).latency_ms)


@pytest.mark.parametrize("seed", range(4))
def test_local_search_feasible_and_monotone(seed):
    inst = generate_instance(n_videos=60, n_servers=5, cap_frac=0.05, seed=seed)
    g = greedy(inst).X
    ls = local_search(inst, g)
    e0, e1 = evaluate(inst, g), evaluate(inst, ls.X)
    assert e1.feasible and e1.latency_ms <= e0.latency_ms + 1e-12
    plus = greedy_plus(inst)
    assert evaluate(inst, plus.X).feasible and evaluate(inst, plus.X).latency_ms <= e1.latency_ms + 1e-12


@pytest.mark.parametrize("seed", range(4))
def test_greedy_plus_never_below_optimum(seed):
    inst = tiny(seed, cap_frac=0.25)
    opt, _ = brute_force(inst)
    assert evaluate(inst, greedy_plus(inst).X).latency_ms >= opt - 1e-9
    assert evaluate(inst, greedy(inst, per_gb=False).X).feasible
