# Quarter 1 report

`final_report.pdf` is the Quarter 1 report, written in the checkpoint's LaTeX style with abstract, introduction, methods, results, and discussion. `final_report.tex` is its editable source. `figures/` contains the 14 original figures extracted losslessly from `checkpoint.pdf`.

The final report combines the original checkpoint experiments with the completed DSMLP MNIST NA-RFM adaptation. The extension has six methods, three paired sampling seeds, and 1,000 images per method/seed, evaluated against a fixed set of 2,000 held-out test digits. Measured findings include weak RFM-only control, modest gains from adding RFM to noise alignment, and better accuracy, feature distance, and sampling speed from CFG in this implementation. The source uses a standard article layout matching the checkpoint, as requested; it is not a verified copy of the course's unavailable Overleaf template.

Supporting code is in `src/na_rfm.py` and `scripts/run_na_rfm.py`, with a DSMLP notebook in `notebooks/`. Retained evidence and provenance are under `results/na_rfm_mnist/`. From the repository root, `python scripts/summarize_na_rfm.py` validates the aggregate, per-seed JSON, and CSV and regenerates `report/na_rfm_results.tex` and `report/na_rfm_diagnostics.tex`. Add `--check` to verify those tables without modifying them. These table files must accompany `final_report.tex` when compiling.

From the repository root, build with a LaTeX installation containing `latexmk`, AMS math, geometry, graphicx, booktabs, and hyperref. Latin Modern is used if installed; otherwise the document uses the default LaTeX fonts, allowing DSMLP installations without `lmodern.sty` to compile:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=tmp/pdfs report/final_report.tex
```

`final_report_source.zip` contains the source and figures for Overleaf. Upload the ZIP and select `final_report.tex` as the main document. The source also compiles from the `report/` directory.
