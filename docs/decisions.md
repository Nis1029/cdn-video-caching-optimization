# Decision Log

Decisions and **why**. Add new ones at the bottom; never delete, add a new entry when one is reversed.

**D1 · 2026-12-13 · Topic: video caching / CDN content placement as a MILP**
Real computer engineering problem (networks, distributed systems); clean MILP; LP relaxation duals of the capacity
constraints answer "how much latency does 1 GB more disk in city n save" (learning outcome 3).

**D2 · 2026-12-13 · Savings form, pruned variables, disaggregated linking constraints** (Claude, accepted)
Code maximizes latency savings (equivalent, see `docs/model.md`). y variables only for λ > 0 and servers faster than
the origin. y ≤ x per (r, f, n) for a tight LP relaxation.

**D3 · 2026-12-13 · NP-hardness via 0-1 knapsack (one server, one region)**
Simple and exact; the looser "generalizes capacitated facility location" claim is not used.

**D4 · 2026-12-13 · Greedy guarantee stated with its assumptions**
The 1/2 guarantee known for distributed caching holds for equal-size files (partition matroid). With different
sizes (knapsack per server) plain ratio greedy has no such guarantee; the paper says so and cites only verified sources.

**D5 · 2026-12-13 · Tools: PuLP pinned to 2.9.0 (bundled CBC); paper on Overleaf**
PuLP 3.x no longer ships CBC. No local LaTeX installation.

**D6 · 2026-12-13 · Real data: TÜİK 2025 population of the 25 largest provinces, Wikipedia coordinates**
Sources and cross-checks in `data/SOURCES.md`. TÜİK's own bulletin page could not be read automatically; the
Turkish Wikipedia table cites TÜİK and two values were cross-checked against another page.

**D7 · 2026-12-13 · Latency model and origin**
RTT = 5 ms + 2 · 1.5 · distance / (200 km/ms). Origin in Frankfurt (major European hub), RTT 32–50 ms from the
cities; edge servers give 5–26 ms. All parameters are assumptions, stated in the paper. Servers are opened in a fixed
order (`SERVER_ORDER`): the five cities of the brief, then cities that cover the east and north, then by population.

**D8 · 2026-12-13 · Synthetic demand**
Zipf(α = 0.8) global popularity with a random rank per video; 30 % of the videos are regional (weight ×0.1 outside
one home region, out of the 7 official geographical regions); region demand ∝ population. Sizes U[0.5, 4] GB
(0.1 GB steps); each server stores 5 % of the catalogue by default. Demand normalized to 1, so the objective is the
mean latency per request in ms.

**D9 · 2026-12-13 · HiGHS added next to CBC; exact optimum only on small instances**
Measured: CBC proves optimality for |F| = 50 (|N| = 5) in ~60 s and hits 300 s from |F| = 100; HiGHS proves
|F| = 50 in ~7 s. Neither proves |F| ≥ 100 optimal at a 1e-6 (or 1e-4) relative gap in 300 s, although the LP gap
is only ~0.4 %: the instance has many near-equivalent knapsack fillings. With a 0.1 % gap tolerance HiGHS stops
in 8 s (|F| = 100) and 24 s (|F| = 200). So: exact comparisons (E2, E3) use |F| ≤ 50; larger instances use the LP
bound and a "0.1 %-gap MILP" (labelled as such, never called optimal). CBC stays the solver for the LP relaxation
and its duals (PuLP does not return HiGHS duals). CBC warm start from greedy did not help (CBC kept its own incumbent).

**D10 · 2026-12-13 · Heuristics**
Lazy greedy on saving per GB (Minoux's accelerated greedy; exact because the saving function is submodular). SA starts
from greedy, moves = remove / add / swap with demand-biased video choice; T0 = median |Δ| of probe moves. On the
|F| = 500 instance SA improved greedy by at most 0.05 %; it is kept as an honest negative result, not tuned further.
Baselines: popular-everywhere (brief), local-popular (each server caches the top videos of its own nearest regions —
a stronger, realistic rule added so the comparison is not only against a strawman), random.

**D11 · 2026-12-13 · Experiment runs**
E1 runs in one process, E2–E6 in a second process at the same time (16-core CPU, solvers single-threaded), so
runtimes can be slightly inflated; they are used for orders of magnitude only. Time limit 300 s for every MILP run.

**D12 · 2026-12-13 · SA tuned once, experiments restarted**
First SA version (swap = evict one video, T0 = median probe |Δ|) never improved greedy on |F| = 50 instances, where a
server holds only 2–3 videos and an improvement needs "one large video out, two small ones in". New swap: evict stored
videos in random order until the new one fits; T0 scaled by 0.01; 50 000 iterations (~1 s). Tuned on seeds 0–4 of the
|F| = 50, 5 %-capacity setting (mean gap to optimum 1.9 % greedy -> 1.2 % SA), which are also part of E2: a mild
tuning bias, stated in the paper. All experiments were restarted so every result uses the same SA.

**D13 · 2026-12-13 · Paper compiled on Overleaf, not locally**
No local LaTeX; downloading a TeX binary was not permitted in the overnight session. `paper/` holds the complete
source (IEEEtran class is provided by Overleaf); the student compiles it there.

**D14 · 2026-12-13 · Parallel runs, MILP without warm start**
After E2 took longer than planned (N = 10 instances hit the 300 s limit), E3–E6 were started in a third process
while E1 and E2 were still running; at most three single-threaded solver processes ran at once on the 16-core CPU.
MILP runs in E1 and E2 are started cold (no greedy warm start is passed; CBC ignored it in an earlier test, so
it was left out for both solvers), so a time-limited MILP can return a worse solution than greedy. This is reported as a finding, not hidden.

**D15 · 2026-12-13 · Second model builder: direct HiGHS (highspy) with warm start**
Code review found that the weakest result of E1/E2 (a cold, time-limited MILP can be far worse than greedy, e.g.
29.87 vs 13.34 ms) comes from the tooling, not from the method: PuLP's HiGHS interface accepts no warm start and
returns no duals, and PuLP builds the model in Python loops. `src/model_highs.py` builds the identical model as a CSR
matrix with numpy (1000 videos x 10 servers: 0.05 s instead of ~5 s), passes a feasible start with `setSolution` and
returns HiGHS duals. Unit tests check it against brute force and against the PuLP/CBC LP value and duals. Measured:
HiGHS's LP solve is not faster than CBC's on this LP (1000 x 10: ~90 s vs ~80 s), so the gain is the warm start and
the build time, not the LP. The PuLP model stays the reference for E0-E6; nothing already reported was re-run.

**D16 · 2026-12-13 · greedy_plus: best of two greedies + local search, instead of tuning SA further**
E2 showed greedy's classic knapsack weakness (a small video blocks a larger, more valuable one; up to 8 % above the
optimum). The standard fix for one knapsack is to take the better of the ratio greedy and the unit-cost greedy
(Khuller et al. 1999); we add a best-improvement local search (add, 1-1 swap, 2-1 swap, exact deltas because a move
only changes the latency of the moved videos). With one knapsack per server no approximation guarantee is claimed.
SA (D10, D12) is kept unchanged for comparison. Evaluated in a new experiment E7 that reuses the E1/E2 instances.
