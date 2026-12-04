# Final report (CVPR 2026 template)

New copy of the report, written from scratch for the final submission (due 5 Dec 2026).
The earlier draft in `../paper/` is left untouched.

**Title:** Who, Not What: Identity Dominates CLIP Features in Few-Shot Expression Recognition on Unseen Founders

## Build

```bash
uv run python scripts/plot_paper.py      # from the repo root: figures/*.pdf (needs data/ for the feature map)
cd paper_final && tectonic -X compile main.tex   # -> main.pdf
```

Overleaf: upload this whole folder and compile with pdfLaTeX (the default). The preamble detects the
engine: pdfLaTeX uses the template's own `times` fonts; XeTeX/LuaTeX (Tectonic) uses the TeX Gyre
clones of Times/Helvetica/Courier, which have the same metrics, so the page count is the same.

## Files

| File | What it is |
|---|---|
| `main.tex` | The whole report (one file): title + teaser, abstract, 6 sections, references, appendix |
| `preamble.tex` | CVPR 2026 kit preamble + the few packages/macros added for this report |
| `cvpr.sty`, `ieeenat_fullname.bst` | Official CVPR 2026 author kit, tag `CVPR2026-v1(latex)` (unchanged) |
| `main.bib` | References; every entry checked (the 4 `VERIFY` entries of the old draft are completed) |
| `figures/` | Vector PDFs from `scripts/plot_paper.py`: the poster v3 charts redrawn at column width |

## Course rules (Project_Rules) checklist

- 6 pages + references: main text ends on page 6; references start on page 6.
- Appendix after the references holds only figures and tables (no prose).
- CVPR 2026 template, camera-ready layout with page numbers (named authors, no line numbers),
  as in the CVF open-access versions in `../paper examples/`.
- Sections: Abstract, Introduction, Related Work, Methodology, Datasets, Experiments and Results, Conclusions.
- GitHub link at the end of the abstract.
- Every number comes from the committed tables in `../results/tables/` (see `../results/README.md`).

## Where the figures come from

| Paper figure | Source design |
|---|---|
| Fig. 1 teaser | poster v3 panels 2 + 3 (face trio, "subtract the person") |
| Fig. 2 pipeline | poster v3 pipeline strip |
| Fig. 3 benchmark | poster `chart_classes` |
| Fig. 4 feature map | poster `chart_featuremap` |
| Fig. 5 learning curve | poster `chart_kcurve` (+ global-mean control) |
| Fig. 6 leakage | poster `chart_leakage` |
| Fig. 7 kappa | poster `chart_kappa` |
| Fig. A1 results | poster `chart_results` |
| Fig. A2 talking errors | poster v3 error-analysis panel |
| Fig. A3 confusion | redrawn in the poster palette from `results/tables/eval/headline/*/confusion.csv` |

The teaser and Fig. A2 contain frames of copyrighted footage (academic illustration), so the
figures and the compiled PDF stay git-ignored, like `../paper/`. Only the text sources
(`main.tex`, `main.bib`, `preamble.tex`, this README) and three figures without frames
(`pipeline.pdf`, `classes.pdf`, `results_chart.pdf`) are committed.
