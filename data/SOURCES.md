# Data sources

## `processed/cities.csv` (real data)

The 25 most populous provinces of Turkey.

- **population**: TÜİK Address Based Population Registration System (ADNKS), reference year 2025, as tabulated in the
  column "Nüfus (2025)" of https://tr.wikipedia.org/wiki/T%C3%BCrkiye%27nin_illeri (retrieved 2026-12-13).
  Cross-check: Istanbul 15,754,053 and Ankara 5,910,320 match the "31 December 2025" figures on
  https://en.wikipedia.org/wiki/Provinces_of_Turkey and https://en.wikipedia.org/wiki/Ankara.
  On the same page, the 26th province (Mardin, 903,576) is the largest one not included, so the list is the top 25.
- **lat, lon**: coordinates of the provincial capital (city centre) from the infobox of the English Wikipedia article of
  that city, `https://en.wikipedia.org/wiki/<City>` (Kocaeli -> Izmit, Hatay -> Antakya, Sakarya -> Adapazari,
  Sanliurfa -> Urfa), retrieved 2026-12-13.
- **region**: the official geographical region of Turkey the province belongs to (used only to create regional
  popularity differences in the synthetic demand).

## Origin server

Assumed to be in Frankfurt am Main, Germany (50.1109 N, 8.6821 E), a major European interconnection hub. This is a
modeling assumption, not a statement about any real service.

## Synthetic data (`src/data.py`)

Video popularity (Zipf), regional preferences, video sizes and server capacities are **synthetic** and generated with a
fixed seed. Latency is derived from great-circle distance with stated assumptions (see `docs/model.md`).
