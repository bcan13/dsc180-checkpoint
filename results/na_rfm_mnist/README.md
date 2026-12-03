# Completed DSMLP MNIST steering experiment

These files were supplied by Brian Can as `na_rfm_results.zip` after executing the project notebook on DSMLP. They are measured results, not synthetic test outputs. The original checkpoint experiments are recorded separately in `report/checkpoint.pdf` and `NOTES.md`.

Archive SHA-256: `59cef2a50326a26b9cc2ec6db8bf85b69fbf4871276ca757795630b8ff8b76f4`.

Model SHA-256: `02c05dc3005e1fc3dd1a7b32761ee9bdc2590773e4a06dcfe330ed889bbbb5da`.

Steering asset SHA-256: `85b1ae92373a3a19944cba91d5a23278e3f3e7618540e5436905d53e0f28024c`.

## Protocol and evidence

- `evaluation.json`: all 18 method/seed records, summary means and sample standard deviations, protocol, evaluator reference accuracy, and preparation time.
- `evaluation_protocol.json`: matching evaluation configuration and hashes.
- `fit_metrics.json`: fitting configuration and each digit's three-iteration validation history. Each fit uses 160 fitting examples and 40 validation examples; iteration 1 was selected for all digits.
- Individual method/seed JSON files: redundant records used to check the aggregate.
- `summary.csv`: six summary rows; values agree with recomputation from the per-seed metrics.
- `comparison.png` and `sample_grid.png`: figures exported by the GPU runner. The grid uses seed 2026 and requests digits 0--9 across columns.

Each method generates 1,000 images at each of seeds 2026, 2027, and 2028 (18,000 images total), using 32 DDIM steps and batch 64. Steering is fitted to 100 training images per digit with fitting seed 123. Feature FD uses 200 held-out test digits per class, selected with seed 456. The frozen evaluator reaches 99.25% accuracy on this reference. This differs from the checkpoint's 60,000-training-digit feature reference, so absolute distances across the two protocols are not directly comparable.

The measured environment is CUDA with PyTorch 2.2.1+cu121. The export does not contain a GPU model identifier or isolated performance profiles. Sampling times exclude evaluator work and the single 1.288-second offline fit, but include implementation overhead and transfers. Error bars summarize three sampling seeds with one trained model and one steering fit, not independent training runs or confidence intervals.

## Verification and reproduction

From the repository root:

```bash
python scripts/summarize_na_rfm.py --check
python -m unittest discover -s tests -v
```

To rerun image generation, use `notebooks/na_rfm_mnist_dsmlp.ipynb` or the commands in the root README. The original run used `/home/brcan/edm-checkpoint/artifacts/mnist/epoch003.pt`. The large `steering.pt` and generated image arrays are intentionally absent from this lightweight export; keep the DSMLP `artifacts/na_rfm_mnist/` directory for auditing. The model hash can identify whether recovered weights match the recorded model; rerunning training may not reproduce that hash across environments.

This is a MNIST adaptation on a label-dropout model's null-label branch, not reproduction of the paper's unconditional CIFAR/ImageNet benchmarks. Noise alignment accounts for most of the measured steering gain, while RFM alone remains near chance. Do not describe these results as outperforming CFG or reproducing the published inference speedups.
