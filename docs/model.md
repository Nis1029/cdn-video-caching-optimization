# Mathematical Model

Single source of truth for the formulation. If code and this file disagree, fix one of them in the same commit.

## Problem

A video service places copies of videos on capacity-limited edge cache servers. A request from user region r for
video f is served by the closest server that holds f, or by the origin server, which always holds every video but
has the highest latency. Goal: choose which videos to store on which server, within disk capacities, so that the
**demand-weighted total latency** is minimal.

## Sets and parameters

| Symbol | Meaning |
|---|---|
| F | videos; size s_f (GB) |
| N | edge servers; capacity C_n (GB) |
| R | user regions (cities) |
| λ_{r,f} ≥ 0 | demand (requests) from region r for video f |
| d_{r,n} | latency (ms, RTT) between region r and server n |
| d_{r,0} | latency between region r and the origin (always available) |
| A_r = {n ∈ N : d_{r,n} < d_{r,0}} | servers that are useful for region r |
| g_{r,f,n} = λ_{r,f} (d_{r,0} − d_{r,n}) > 0 | latency saving if (r, f) is served by n instead of the origin |

## Decision variables

- x_{f,n} ∈ {0, 1}: video f is stored on server n.
- y_{r,f,n} ∈ [0, 1], n ∈ A_r: fraction of the demand (r, f) served by server n. The rest, y_{r,f,0} = 1 − Σ_n y_{r,f,n},
  is served by the origin.

Variables y are created only for λ_{r,f} > 0 and n ∈ A_r (a server slower than the origin is never used).

## Formulation (latency form, as in the brief)

min Σ_r Σ_f λ_{r,f} ( Σ_{n∈A_r} d_{r,n} y_{r,f,n} + d_{r,0} y_{r,f,0} )

s.t.
1. Σ_{n∈A_r} y_{r,f,n} + y_{r,f,0} = 1 for all (r, f)        (every request is served)
2. y_{r,f,n} ≤ x_{f,n} for all r, f, n ∈ A_r                  (serve only from a server holding the video)
3. Σ_f s_f x_{f,n} ≤ C_n for all n                            (disk capacity)
4. x binary, y ≥ 0

## Equivalent savings form (used in the code)

Substituting y_{r,f,0}:  total latency = L_0 − Σ g_{r,f,n} y_{r,f,n},  where L_0 = Σ_{r,f} λ_{r,f} d_{r,0}
(every request from the origin) is a constant. So

max Σ_{r,f,n∈A_r} g_{r,f,n} y_{r,f,n}
s.t.  Σ_{n∈A_r} y_{r,f,n} ≤ 1;  y_{r,f,n} ≤ x_{f,n};  Σ_f s_f x_{f,n} ≤ C_n;  x ∈ {0,1}, y ≥ 0.

Both forms have the same optimal x; the paper reports latency (ms per request), the code maximizes savings.

## Remarks

- **y need not be integer.** For fixed x the remaining problem splits per (r, f): put all of (r, f) on the closest
  server holding f. That LP has an integral optimum, so relaxing y loses nothing.
- **Strong formulation.** Constraint 2 is written per (r, f, n) (disaggregated). The aggregated version
  Σ_r y_{r,f,n} ≤ |R| x_{f,n} is valid for the MILP but has a much weaker LP relaxation.
- **Problem class:** mixed-integer linear program (MILP). **NP-hard:** with one server and one region
  (|N| = |R| = 1, d_{1,1} < d_{1,0}) the problem is max Σ_f λ_f (d_0 − d_1) x_f s.t. Σ_f s_f x_f ≤ C, i.e. the
  0-1 knapsack problem, so every knapsack instance is a special case.
- **Size:** up to |R|·|F|·|N| y-variables (25 · 5000 · 20 = 2.5 M). The exact MILP is therefore only run on small and
  medium instances; large instances use greedy and the LP bound (if the LP is still solvable).
- **LP relaxation and duality:** relaxing x ∈ [0,1] gives an upper bound on savings (lower bound on latency). The dual
  value μ_n of the capacity constraint 3 is the marginal saving per extra GB on server n. It is exact for the LP
  only (and only within the range where the basis does not change); for the MILP it is an estimate (experiment E3).

## Not modeled (limitations)

Server bandwidth / request load limits, time-varying demand, cost of copying content to servers, partial (chunk)
caching, routing between edge servers.
