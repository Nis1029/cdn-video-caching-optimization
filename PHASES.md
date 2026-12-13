# Phases

**Deadline:** 13 Dec 2026, 23:59 (per brief) · **Presentation:** week 15 (15 min + live demo)

> **Son durum (13 Aralık, akşam):** E0–E7 tamamlandı. Bu oturumda: (1) makaledeki sayılar `results/*.csv` ile tek tek
> karşılaştırıldı, 8 uyuşmazlık düzeltildi; (2) kod incelemesinden iki iyileştirme çıktı ve E7 ile ölçüldü:
> `greedy_plus` (iki greedy'nin iyisi + yerel arama; SA kalitesi milisaniyede) ve `src/model_highs.py` (doğrudan
> HiGHS modeli, warm start ile zaman limitli MILP artık greedy'den kötü dönmüyor) — D15, D16; (3) makale yerelde
> MiKTeX ile derlendi: 9 sayfa, uyarısız (`paper/main.pdf`); (4) sunum hazır: `slides/slides.pdf` (15 slayt);
> (5) demo notebook'a Greedy+ eklendi, MILP 20 s ile sınırlandı, notebook hatasız çalışıyor. Testler 52/52.
> **Nisa'nın yapması gerekenler:**
> 1. `docs/decisions.md` (özellikle D15, D16) ve makaledeki E7 bölümünü oku; itirazın varsa söyle.
> 2. `paper/main.pdf`'i baştan sona oku; AI Usage Statement'ı kendi ağzından onayla/düzenle (birinci şahıs
>    "I reviewed..." cümlesi senin yapman gereken kontrolü söylüyor).
> 3. Overleaf'te de derlemek istersen `figures/e7_improvements.pdf` dahil tüm şekilleri yükle.
> 4. Slaytları kendi anlatımına göre düzenle (`slides/slides.tex`), demoyu bir kez prova et.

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
- [x] E7 improvements: Greedy+ (local search), warm-started MILP with a direct HiGHS model
- [x] `experiments/run_all.py`, example map

## Phase 4 — Paper, graphical abstract, demo
- [x] Paper source (`paper/`), references verified with Crossref
- [x] Graphical abstract
- [x] Demo notebook (executed once without errors)
- [x] Compile and check page limit and layout (local MiKTeX: 9 pages, no warnings)
- [ ] Final read + submission (Nisa)

## Presentation
- [x] Slides from paper figures (`slides/`)
- [ ] Demo rehearsal (disk slider, extra GB in Ankara, MILP vs greedy)
- [ ] Possible questions: Why MILP? Why is y continuous? Why is the LP so tight? What does the dual mean for an
      integer problem? Why can't branch and bound close the last 0.4 %? Why is greedy so good here?
