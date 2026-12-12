# CLAUDE.md

Guidance for Claude (and any AI assistant) working in this repository.

## Start and end of every session

**Start:** read the "Son durum" block in `PHASES.md`, then `docs/decisions.md` (do not reopen a recorded decision
unless the user asks) and `docs/model.md` before touching the model.

**End (or after a major step):** tick tasks and rewrite "Son durum" in `PHASES.md`; append new decisions to
`docs/decisions.md`; append AI usage to `docs/ai_usage.md`; run `python -m pytest -q`; commit. Push only verified work.

## Project in one paragraph

Individual term project for **CSE 413 Optimization Theory and Applications** (Akdeniz University, Fall 2026–2027),
student Nisanur UYSAL. **Video caching / CDN content placement**: choose which videos to store on which
capacity-limited edge server so that demand-weighted latency is minimal. Real Turkish cities (population,
coordinates) + synthetic Zipf demand. MILP (NP-hard, generalizes 0-1 knapsack), solved with PuLP + CBC; LP relaxation
for bounds and capacity shadow prices; greedy, baselines and optional simulated annealing.

## Deliverables

1. IEEE paper, max 10 pages, English (written on Overleaf; source copied to `paper/`).
2. Code that reproduces every number and figure (`src/`, `experiments/`, `run_all.py`).
3. Graphical abstract (`figures/graphical_abstract.*`).
4. 15-min presentation + live demo (`notebooks/demo.ipynb`).

Grading focus: model, choose a fitting method, implement, judge critically. Learning outcome 3: duality/KKT and
sensitivity analysis -> capacity shadow prices from the LP relaxation, clearly marked as approximate for the MILP.

## Rules

- Python 3.11+ (local: 3.13, Windows). Paths with `pathlib`, relative to the repo root.
- Randomness only via `numpy.random.default_rng(seed)`; every experiment takes `--seed`.
- Experiments write `results/*.csv` and `figures/*.pdf`; every number in the paper comes from those files.
- Every method's objective is recomputed with the common evaluator (`src/evaluate.py`).
- MILP runs that hit the time limit are reported as "not proven optimal", never as optimal.
- No invented data or statistics; synthetic data is labeled as synthetic. References must be real and verified.
- This is an individual project: no code copied from other projects (including the earlier team project).
- Communication with the student in Turkish; code, comments, commits and paper in English.
- Commits: Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `exp:`, `chore:`).
