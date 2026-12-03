# Quarter 1: diffusion guidance and memorization - Brian Can

This project continues my EDM checkpoint. I keep the CIFAR guidance, subset training, memorization, and MNIST CFG experiments, then add NA-RFM to the trained MNIST model. The final report covers both parts.

## MNIST extension on DSMLP

I ran the extension on DSMLP and saved the results in [`results/na_rfm_mnist/`](results/na_rfm_mnist/). I compare six methods using three sampling seeds and 1,000 images per method and seed (18,000 images total). Average accuracy is 75.20% for noise alignment, 76.77% for combined NA-RFM, and 99.37% for CFG. Combined steering also takes longer than CFG in this code. [`report/final_report.pdf`](report/final_report.pdf) explains the methods, results, and limitations. The results folder's README lists the run settings and source files.

These commands check the saved results and rebuild the report tables and PDF without a GPU:

```bash
python scripts/summarize_na_rfm.py
python scripts/summarize_na_rfm.py --check
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=tmp/pdfs report/final_report.tex
```

You can also use `make verify` to check the results and run tests. `make report` rebuilds the tables and PDF, then updates `report/final_report.pdf`.

If you have a **fresh copy with no saved weights**, install the dependencies below and run `make reproduce` on a CUDA GPU. This runs the four original experiment commands, then `python scripts/run_na_rfm.py all --checkpoint artifacts/mnist/epoch003.pt`. It trains the MNIST model before running the extension, so you do not need access to my saved DSMLP weights. This is the full experiment run and can take a while. Different hardware or software may give slightly different results. If you already have saved outputs, use the individual commands below to resume the work you need.

To use Jupyter, upload the updated code to DSMLP and open [`notebooks/na_rfm_mnist_dsmlp.ipynb`](notebooks/na_rfm_mnist_dsmlp.ipynb) in a GPU session. Set `CHECKPOINT` to the saved MNIST EMA file, `epoch003.pt`. The notebook checks the code, fits the steering directions, runs the six methods, makes plots, and saves `na_rfm_results.zip`.

The added code is in [`src/na_rfm.py`](src/na_rfm.py) and [`scripts/run_na_rfm.py`](scripts/run_na_rfm.py). It applies [NA-RFM](https://arxiv.org/abs/2602.11395v2) to the course MNIST model using the null label, which means no digit is requested from the model. This changes the dataset and model from the paper's CIFAR/ImageNet experiments. The code combines PCA noise alignment with a learned change to the final encoder block's activations. The diffusion model's weights stay fixed. It also centers and rescales the RFM features and rescales the learned feature metric after each iteration. These choices are saved with the steering files and explained in the report.

From the repository root on DSMLP:

```bash
python -m unittest discover -s tests -v
python scripts/run_na_rfm.py prepare --checkpoint /path/to/epoch003.pt
python scripts/run_na_rfm.py evaluate --checkpoint /path/to/epoch003.pt
```

The default settings use 100 training examples per digit to fit steering, 1,000 generated images per method and seed, and three matching sampling seeds. Feature distance uses 2,000 test digits as the reference. The six methods are unconditional sampling, conditional sampling, CFG at weight 2, noise alignment alone, RFM alone, and combined NA-RFM. The notebook and `--help` describe the settings. Fitting time and sampling time are saved separately. The new reference differs from the checkpoint's training reference, so the distance scores from the two experiments are not directly comparable.

Rerun `evaluate` to resume an evaluation with the same settings. Use a new `--output` directory if you change them. If you choose guidance strengths based on the final evaluation scores, report that tuning when discussing the results.

The runner saves `steering.pt`, fitting and evaluation JSON, generated image arrays, `summary.csv`, and plots in `artifacts/na_rfm_mnist/`. SHA-256 hashes identify the model and steering files used for the run. As in the original experiment, MNIST downloads into `data/MNIST/` and the frozen evaluator into `dsc180-d32-mnist-guidance-lab/`. The completed run's metrics and plots are included in `results/na_rfm_mnist/`. The larger steering files and image arrays remain on DSMLP.

On DSMLP, `/opt/conda/bin/python` had a working copy of PyTorch 2.2.1+cu121. Python first tried to load a broken copy from `~/.local`. To avoid that problem, use `PYTHONNOUSERSITE=1 /opt/conda/bin/python` in place of `python` for terminal commands. For Jupyter, use that interpreter in a kernel with `PYTHONNOUSERSITE=1`. This uses the working installation without reinstalling packages. The saved results do not record the GPU model, so sampling times may differ on another GPU.

## Original checkpoint experiments

DSC 180 D32, Fall 2026. I ran the CIFAR-10 EDM and MNIST labs to study guidance, sample quality, and memorization. I evaluated six CIFAR guidance weights, trained balanced CIFAR subsets of 100 and 1,000 images for 20,000 updates each, and trained MNIST from scratch on 60,000 digits for three epochs. I omitted the optional full-data CIFAR run.

## Included files

The project includes `scripts/`, `src/`, `tests/`, `Makefile`, the original CIFAR notebook, the extension notebook in `notebooks/`, `requirements.txt`, `NOTES.md`, `AI_USE.pdf`, saved results, and both reports. Edit `report/final_report.tex` to change the final report. Its two generated table files contain the NA-RFM results. `report/final_report_source.zip` includes the source and figures for Overleaf.

`artifacts/`, `downloads/`, `data/`, and the MNIST weights folder are **not included**. The scripts create these folders when the experiments run.

## Reproduction

I used Python 3.11.9, PyTorch 2.2.1+cu121, torchvision 0.17.1, and a GTX 1080 Ti on DSMLP. Reproduction requires an NVIDIA GPU and a compatible PyTorch/CUDA installation. The remaining dependencies install with:

```bash
python -m pip install -r requirements.txt
```

The following commands run from the repository root. During execution:

- CIFAR downloads about 720 MB of checksum-verified data, EDM code, models, and evaluation assets into `downloads/`.
- MNIST downloads through torchvision into `data/MNIST/`. Evaluation downloads the frozen classifier into `dsc180-d32-mnist-guidance-lab/`.
- The runners create `artifacts/cifar/` and `artifacts/mnist/` for generated figures, metrics, and training checkpoints. These outputs and downloaded assets are excluded by `.gitignore`.

| Outputs generated by each command | Command |
|---|---|
| Pretrained CIFAR grids, trajectories, and guidance accuracy/FID/class-wise FID | `python scripts/run_cifar.py --stage sweep` |
| CIFAR subset loss/FID, nearest training images, and trained CFG grids | `python scripts/run_cifar.py --stage train` |
| MNIST training and loss curve | `python scripts/run_mnist.py train --epochs 3` |
| MNIST guidance accuracy, feature distance, and sample grid | `python scripts/run_mnist.py evaluate --epochs 3` |

CIFAR evaluation uses 1,000 images per guidance weight and snapshot. Both subset models use 10% label dropout and batch 64. MNIST evaluation uses 1,000 balanced requests per weight, 32 sampling steps, and the course evaluator's 128-dimensional features against all 60,000 training digits. I used weights 0, 1, 1.5, 2, 3, 4 for CIFAR and 0, 1, 2, 4 for MNIST. The scores use different feature spaces and are not comparable across datasets.

I retained the original training states on DSMLP; they are not in this submission. In a fresh copy, the MNIST training command creates `artifacts/mnist/epoch003.pt`, which the evaluation command loads. The commands regenerate the results summarized in `NOTES.md` and shown in `report/checkpoint.pdf`.

## Human and AI contributions

I supplied the materials, selected the required-only scope, and ran and monitored the experiments, including uploads and troubleshooting logs. I used OpenAI Codex for code adaptation, experiment runners, debugging, settings, literature summaries, plots and tables, and analysis. The original models and lab code came from the course and research authors. The AI workflow is documented in `AI_USE.pdf` and source credits are below.

## Sources

I used the supplied DSC 180 D32 CIFAR and MNIST labs. The CIFAR runner executes the original notebook; `src/cifar_training.py` adapts its training loop. `src/mnist_guidance_lab.py` preserves the MNIST helper code, including the U-Net, evaluator, and sampler. I used Codex for the added implementation, analysis, and report drafting; `AI_USE.pdf` records that workflow.

EDM code and weights come from [NVlabs/edm](https://github.com/NVlabs/edm), pinned commit `008a4e5316c8e3bfe61a62f874bddba254295afb`. Downloaded NVIDIA code retains its CC BY-NC-SA 4.0 terms. I assert no new license over course materials.

References include [Karras et al., EDM](https://arxiv.org/abs/2206.00364), [Ho et al., DDPM](https://arxiv.org/abs/2006.11239), [Ho and Salimans, CFG](https://arxiv.org/abs/2207.12598), [Heusel et al., FID](https://arxiv.org/abs/1706.08500), and [Wang et al., NA-RFM](https://arxiv.org/abs/2602.11395v2). The added NA-RFM code follows the paper and uses the [authors' implementation](https://github.com/isotrivial/na-rfm) as a reference. Their source code is not copied into this repository. Full references are in the report.
