# Phases

**Deadline:** 13 Dec 2026, 23:59 (per brief) · **Presentation:** week 15 (15 min + live demo)

> **Son durum (13 Aralık, sabah ~05:30):** Tüm deneyler (E0–E6) tamamlandı, sonuçlar `results/`, şekiller
> `figures/` altında. Makalenin tüm bölümleri yazıldı (özet, sonuçlar ve sonuç dahil); her sayı CSV'lerden kontrol
> edildi. Kod, testler (35/35 geçiyor), demo notebook ve graphical abstract hazır; her şey GitHub'da.
> Kararlar ve gerekçeleri: `docs/decisions.md` (D1–D14).
> **Nisa'nın yapması gerekenler:**
> 1. `docs/decisions.md`'yi oku; itiraz ettiğin karar varsa söyle.
> 2. Makaleyi Overleaf'te derle (`paper/README.md`), sayfa sayısını (≤ 10) ve şekil yerleşimini kontrol et.
>    Yerel LaTeX yoktu, bu yüzden makale hiç derlenmedi; küçük derleme hataları çıkabilir.
> 3. Makaledeki sayıları `results/*.csv` ile karşılaştır; AI Usage Statement'ı kendi ağzından onayla/düzenle.
> 4. Demo notebook'u bir kez çalıştır (`notebooks/demo.ipynb`).

## Phase 1 — Setup, data, model
- [x] Repo skeleton, CLAUDE.md, PHASES.md, docs/
- [x] GitHub repository (public) + pushes
- [x] Pinned `requirements.txt`, README with setup steps
- [x] Cities (TÜİK 2025 population, coordinates; `data/SOURCES.md`), latency matrix, synthetic Zipf demand
- [x] MILP + LP relaxation with duals (CBC), HiGHS option, evaluator, brute force
- [x] Tests: MILP == brute force (CBC and HiGHS), LP duals == finite differences, heuristics feasible

## Phase 2 — Heuristics
- [x] Lazy greedy, baselines (popular-everywhere, local-popular, random)
- [x] Simulated annealing (tuned once, D12)

## Phase 3 — Experiments
- [x] E0 formulation strength · E1 scalability · E2 quality · E3 sensitivity · E4 Zipf · E5 robustness · E6 baselines
- [x] `experiments/run_all.py`, example map

## Phase 4 — Paper, graphical abstract, demo
- [x] Paper source (`paper/`), references verified with Crossref
- [x] Graphical abstract
- [x] Demo notebook (executed once without errors)
- [ ] Compile on Overleaf, check page limit and layout (Nisa)
- [ ] Final read + submission (Nisa)

## Presentation
- [ ] Slides from paper figures
- [ ] Demo rehearsal (disk slider, extra GB in Ankara, MILP vs greedy)
- [ ] Possible questions: Why MILP? Why is y continuous? Why is the LP so tight? What does the dual mean for an
      integer problem? Why can't branch and bound close the last 0.4 %? Why is greedy so good here?
