# Which Video on Which Edge Server? — CDN Content Placement as a MILP

**CSE 413 Optimization Theory and Applications · Akdeniz University · Fall 2026–2027 · Nisanur Uysal (individual project)**

Video services keep copies of popular videos on edge cache servers near the users. Disks are limited, so the
operator must decide which video to store on which server. We minimize the **demand-weighted mean latency** for the
25 most populous Turkish provinces (real TÜİK 2025 population, real coordinates), with synthetic Zipf video demand.

| | |
|---|---|
| Model | MILP: binary placement `x[f,n]`, continuous assignment `y[r,f,n]`, disk capacity per server ([`docs/model.md`](docs/model.md)) |
| Class | Mixed-integer linear program, NP-hard (contains 0-1 knapsack) |
| Exact | Branch and bound with CBC (PuLP) and HiGHS; HiGHS also through a direct numpy model with a warm start (`src/model_highs.py`) |
| Bounds / duality | LP relaxation: lower bound, integrality gap, **shadow price of each server's disk** (ms saved per extra GB) |
| Heuristics | Lazy greedy (saving per GB), Greedy+ (best of ratio and unit-cost greedy + local search), simulated annealing |
| Baselines | Popular-everywhere, local-popular, random |

## Setup (Windows)

```bat
git clone https://github.com/Nis1029/cdn-video-caching-optimization.git
cd cdn-video-caching-optimization
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
```

Python 3.11 or newer (results were produced with 3.13.9). On Linux/macOS use `source .venv/bin/activate`.

## Reproducing the results

```bat
python -m experiments.run_all          :: all experiments (about 2 h; writes results/*.csv and figures/*.pdf)
python -m experiments.run_all --plot   :: only redraw the figures from the committed CSV files
python -m experiments.check_reproducibility  :: re-run every method on the stored instances and compare with results/*.csv (about 1.5 h)
python -m experiments.e3_sensitivity   :: a single experiment; --quick for a smoke test, --plot to redraw
```

| Script | Question | Outputs |
|---|---|---|
| `e0_formulation` | How much tighter is the disaggregated LP relaxation? | `e0_formulation.csv` |
| `e1_scalability` | Where does exact branch and bound stop being practical? | `e1_scalability.csv`, `e1_scalability.pdf` |
| `e2_quality` | How far are greedy, SA and the baselines from the optimum / LP bound? | `e2_quality.csv`, `e2_summary.csv`, `e2_quality.pdf` |
| `e3_sensitivity` | Does the LP shadow price predict the gain of extra disk (LP and MILP)? | `e3_*.csv`, `e3_sensitivity.pdf` |
| `e4_zipf` | How does popularity skew change the value of caching? | `e4_*.csv`, `e4_zipf.pdf` |
| `e5_robustness` | What if popularity is estimated from a small log, or drifts? | `e5_*.csv`, `e5_robustness.pdf` |
| `e6_baselines` | How much better than simple rules is the optimized placement? | `e6_*.csv`, `e6_baselines.pdf` |
| `e7_improvements` | Do Greedy+ and a warm-started MILP fix the weak points found in E1/E2? (reads E1/E2 results; `--workers` sets parallel processes) | `e7_*.csv`, `e7_improvements.pdf` |
| `example_map` | Placement on the map (paper figure) | `example_map.csv`, `example_map.pdf` |
| `graphical_abstract` | Graphical abstract | `figures/graphical_abstract.{pdf,png}` |

Every number in the paper comes from these files. Hardware and versions: `results/environment.txt`.
Setting `EXP_OUT=<folder>` writes outputs elsewhere (used for smoke tests).

## Live demo

```bat
jupyter notebook notebooks/demo.ipynb
```

Sliders for disk size, Zipf α, number of servers, extra disk in one city and the method (greedy, Greedy+ or MILP with 0.1 %
gap); the map and the shadow prices update after "Run". Jupyter and ipywidgets are included in `requirements.txt`.

## Repository layout

```
data/processed/cities.csv   real city data (sources: data/SOURCES.md)
src/                        data generation, MILP/LP model (PuLP and direct HiGHS), evaluator + brute force, heuristics, map drawing
experiments/                one script per experiment + run_all.py
tests/                      pytest: MILP == brute force, LP duals == finite differences, heuristic feasibility
results/, figures/          experiment outputs
paper/                      IEEE LaTeX source + compiled main.pdf (see paper/README.md)
slides/                     presentation (Beamer source + slides.pdf)
notebooks/demo.ipynb        live demo for the presentation
docs/                       model.md, decisions.md (decision log), ai_usage.md (AI usage log)
```

## Data and honesty notes

* Real: population and coordinates of the 25 cities. Synthetic (seeded): videos, popularity, sizes, capacities.
* Latency is derived from distance with stated assumptions (5 ms + 1.5 × great-circle distance at 200 km/ms, RTT);
  the origin is assumed in Frankfurt.
* MILP runs that hit the time limit are never reported as optimal.

## AI usage

AI tools (Claude Code) were used in this project; every use is logged in [`docs/ai_usage.md`](docs/ai_usage.md) and
summarized in the paper's AI Usage Statement, as required by the course policy.
