# Experiment notes

I ran the experiments on Colab and DSMLP and used Codex to analyze the saved outputs and draft these observations. The figures and tables are included in `report/checkpoint.pdf`. Generated output folders and checkpoints are not included in this submission; the README commands recreate them.

## CIFAR guidance

At w=1.5, label accuracy was 98.5%, overall FID was 30.89, and class-wise FID was 106.93. This gives a useful compromise: w=3 reached 99.4% accuracy but worsened overall FID to 35.10. The 0.01 FID difference between w=1 and w=1.5 is too small to interpret without repeated runs.

## Trajectory answers

I recorded three paired cat trajectories at w=1 and w=4 with seed 2.

1. At w=1, the first two examples are clearly cat-like around sigma=1.1 and the third around 3.3. At w=4, the second becomes recognizable around 3.3, but the first stays ambiguous until about 1.1. Stronger guidance does not reveal the class earlier in every example.
2. Main structure is mostly stable around sigma=0.3, with small refinements below 0.06. At 0.06, mean RMS distance from the clean estimate to the final image is 0.0107 for w=1 and 0.0152 for w=4.
3. At low noise, w=4 increases contrast and changes markings, pose, and background. It changes the trajectory rather than only sharpening a fixed image.

These semantic thresholds are qualitative observations drafted with Codex assistance.

## Subset training

FID rose from 75.06 to 111.10 for 100 training images and from 92.08 to 131.89 for 1,000 images, despite falling training loss. The 100-image model nearly copied training examples: generated median nearest-image distance was 1.20 versus 23.67 for held-out images. The 1,000-image model gave 13.92 versus 21.25, with blur and some close matches. Higher class accuracy does not establish generalization.

## MNIST

At w=1, accuracy was 90.0% and feature distance was 93.54. At w=2, accuracy reached 99.6% with distance 94.49. At w=4, accuracy reached 100% but distance worsened to 259.89. Three epochs do not establish convergence. All comparisons use one training seed and one evaluation noise bank, without confidence intervals.
