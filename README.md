# Reducing Data for Vision Foundation Models
### Data-Efficiency of Self-Supervised Learning with DINO Multi-Crop

This repository contains the code, result CSVs, and figure-generation notebooks for a BSc thesis on DINO data-efficiency at sub-ImageNet scale. The study measures DINO with a ViT-Tiny/8 backbone pretrained on Tiny-ImageNet subsets between 1K and 100K images at 64×64 resolution, ablating the multi-crop view budget ($N_\text{local}$) across data scale, training duration, and downstream task category.

## Repository structure

```
code/
  models/          DINO model (dino.py)
  data/            Subset construction; 8 nested-split index JSONs
  notebooks/       DINO pretraining notebooks per (split × N_local × seed)
  linear_probing/  CIFAR-10 linear probe protocol + utilities
  knn_eval/        Tiny-ImageNet weighted k-NN evaluation
  evaluation/      Linear-probe, k-NN, and VTAB-1k evaluation notebooks
  parity_check/    Numerical parity tests vs facebookresearch/dino
  shared_config.py, requirements.txt

results/           CSVs powering every paper figure (7 files)
figures/           Figure-generation notebooks (Figs 3–7)
```

## Getting the code

```bash
git clone https://github.com/Leonid-Margulis-03/RP.git
cd RP
pip install -r code/requirements.txt
```

## Reproducing the figures

Run the notebooks in `figures/` against the CSVs in `results/`. No retraining required.

## Reproducing the full study

1. Download Tiny-ImageNet and CIFAR-10 (handled by the utility scripts).
2. Generate the 8 nested subsets: `code/data/generate_splits.py`.
3. Run a DINO pretraining notebook from `code/notebooks/`.
4. Evaluate with `code/linear_probing/`, `code/knn_eval/`, or `code/evaluation/`.
5. Plot with the notebooks in `figures/`.

Experiments ran on a single NVIDIA A100-40GB; a 200-epoch pretraining run takes roughly 24 hours.

## Parity check

`code/parity_check/parity_check.ipynb` validates the DINO implementation against the official reference (`facebookresearch/dino`) on six numerical tests (ViT forward, DINO loss, EMA teacher update, centering-buffer update, teacher-temperature warmup, multi-crop augmentation tensors). All six match the reference to within $10^{-5}$. Clone the upstream repository separately to run.
