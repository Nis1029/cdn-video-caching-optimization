# Phases

**Deadline:** see course page (> 24 h left on 2026-12-13) · **Presentation:** week 15 (15 min + live demo)

> **Son durum (13 Aralık):** Repo iskeleti, model dokümanı (`docs/model.md`), karar kaydı kuruldu.
> **Sıradaki:** şehir + gecikme verisi, MILP + brute force testleri.

## Phase 1 — Setup, data, model (h 0–4)
- [x] Repo skeleton, CLAUDE.md, PHASES.md, docs/
- [ ] GitHub repository + first push
- [ ] Pinned `requirements.txt`, README with setup steps
- [ ] Cities (TÜİK population, coordinates), latency matrix, synthetic Zipf demand (`src/data.py`)
- [ ] MILP + LP relaxation with duals (`src/model_milp.py`), evaluator (`src/evaluate.py`)
- [ ] Brute-force tests: MILP == brute force on tiny instances (`tests/`)

## Phase 2 — Heuristics (h 4–6)
- [ ] Greedy (saving per GB), baselines (most popular everywhere, random)
- [ ] (Optional) simulated annealing

## Phase 3 — Experiments E1–E6 (h 6–9)
- [ ] E1 scalability · E2 gaps + LP tightness · E3 capacity sensitivity (dual vs re-solve)
- [ ] E4 Zipf α · E5 robustness to popularity estimation error · E6 baselines
- [ ] `experiments/run_all.py`

## Phase 4 — Paper (h 9–15), graphical abstract, demo, final check
- [ ] Paper sections, AI Usage Statement, verified references
- [ ] Graphical abstract
- [ ] Demo notebook (change capacity / popularity, re-solve, show placement on a map)
- [ ] Clean-install test, final numbers checked against CSVs

## Cut list (if time runs out, in order)
1. Simulated annealing
2. E5 robustness → small sub-experiment
3. Map in the demo → table output
