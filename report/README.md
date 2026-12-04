# Quarter 1 report

`final_report.pdf` is my Quarter 1 report. I follow my checkpoint's LaTeX style and include an abstract, introduction, methods, results, and discussion. `final_report.tex` is the editable source. I kept the 14 original figures from `checkpoint.pdf` in `figures/` without changing their image data.

I combine my original checkpoint experiments with the MNIST NA-RFM extension I ran on DSMLP. I compare six methods with three matching sampling seeds and 1,000 images per method and seed. The reference has 2,000 held-out test digits. RFM alone has little effect on class accuracy, adding RFM to noise alignment gives a small improvement, and CFG does better on accuracy, feature distance, and sampling time. I use a standard article layout matching my checkpoint. I have not verified it against the course's linked Overleaf template.

My experiment code is in `src/na_rfm.py` and `scripts/run_na_rfm.py`, with a DSMLP notebook in `notebooks/`. I saved the results and run details under `results/na_rfm_mnist/`. From the repository root, `python scripts/summarize_na_rfm.py` checks the combined results against the per-seed JSON and CSV, then rebuilds `report/na_rfm_results.tex` and `report/na_rfm_diagnostics.tex`. Add `--check` to check the tables without editing them. Both table files are needed to compile `final_report.tex`.

From the repository root, build with a LaTeX installation containing `latexmk`, AMS math, geometry, graphicx, booktabs, and hyperref. Latin Modern is used if installed; otherwise the document uses the default LaTeX fonts, allowing DSMLP installations without `lmodern.sty` to compile:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=tmp/pdfs report/final_report.tex
```

`final_report_source.zip` contains the source and figures for Overleaf. Upload the ZIP and select `final_report.tex` as the main document. The source also compiles from the `report/` directory.
