# Paper (IEEE conference format)

Compile on Overleaf:

1. New Project → Upload Project → upload a zip that contains `main.tex`, `references.bib`, `sections/` and a
   `figures/` folder with the PDFs from the repository's `figures/` directory
   (`main.tex` looks for figures in `../figures/` and in `figures/`).
2. Compiler: pdfLaTeX. The `IEEEtran` class and bibliography style are built into Overleaf.

Locally (TeX Live / MiKTeX): `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
