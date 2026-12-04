# Completed DSMLP MNIST steering experiment

I ran the project notebook on DSMLP and saved these files in `na_rfm_results.zip`. They contain the measured results from that run. I recorded my original checkpoint experiments separately in `report/checkpoint.pdf` and `NOTES.md`.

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

I generated 1,000 images per method at seeds 2026, 2027, and 2028 (18,000 images total), using 32 DDIM steps and batch 64. I fit steering with 100 training images per digit and fitting seed 123. For feature FD, I selected 200 held-out test digits per class with seed 456. The frozen evaluator reaches 99.25% accuracy on this reference. My checkpoint uses all 60,000 training digits as the feature reference, so I do not directly compare distance scores between the two experiments.

I used CUDA with PyTorch 2.2.1+cu121. I did not save the GPU model or separate timings for each part of the code. Sampling times exclude the evaluator and the single 1.288-second fit, but include calculations and data transfers during sampling. My error bars show variation across three sampling seeds using one trained model and one steering fit. They do not describe separately trained models or confidence intervals.

## Verification and reproduction

From the repository root:

```bash
python scripts/summarize_na_rfm.py --check
python -m unittest discover -s tests -v
```

To repeat image generation, use `notebooks/na_rfm_mnist_dsmlp.ipynb` or the commands in the root README. For this run, I used `/home/brcan/edm-checkpoint/artifacts/mnist/epoch003.pt`. I kept the large `steering.pt` file and generated image arrays in the DSMLP `artifacts/na_rfm_mnist/` directory. The model hash identifies the weights I used. Training again on another environment may produce a different hash.

I adapted NA-RFM to a label-dropout MNIST model using its null-label predictions. This changes the setup from the paper's unconditional CIFAR/ImageNet experiments. In my runs, noise alignment provides most of the steering improvement, while RFM alone stays near chance. My results do not outperform CFG or reproduce the paper's reported speedups.
