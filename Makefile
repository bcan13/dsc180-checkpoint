PYTHON ?= python3

.PHONY: verify report reproduce

verify:
	$(PYTHON) scripts/summarize_na_rfm.py --check
	$(PYTHON) -m unittest discover -s tests -v

report:
	$(PYTHON) scripts/summarize_na_rfm.py
	latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=tmp/pdfs report/final_report.tex
	cp tmp/pdfs/final_report.pdf report/final_report.pdf

# Full GPU reproduction from a fresh project copy; this trains the original
# models before fitting the extension, so no private checkpoint path is needed.
reproduce:
	$(PYTHON) scripts/run_cifar.py --stage sweep
	$(PYTHON) scripts/run_cifar.py --stage train
	$(PYTHON) scripts/run_mnist.py train --epochs 3
	$(PYTHON) scripts/run_mnist.py evaluate --epochs 3
	$(PYTHON) scripts/run_na_rfm.py all --checkpoint artifacts/mnist/epoch003.pt
