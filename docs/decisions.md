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
