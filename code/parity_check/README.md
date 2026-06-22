# Parity Check — `dino_pretrain.ipynb` vs `facebookresearch/dino`

Isolated verification that the user's hand-port of DINO (in `../reducing-data-in-visual-ai/models/dino.py`) produces numerically equivalent results to the official `facebookresearch/dino` reference implementation.

## What this folder is

- `parity_check.ipynb` — the verification notebook (run on Colab; A100 not required, CPU is fine)
- `dino-ref/` — facebookresearch/dino clone, created at first notebook run, gitignored
- `parity_batch.pkl` — deterministic input batch pickled by the notebook for reproducibility, gitignored

## How to run

1. Sync this folder to Drive (already done if you're reading this on Drive).
2. On Colab, open `parity_check.ipynb` and "Run all".
3. First run: clones `facebookresearch/dino` into `dino-ref/` (~30s). Subsequent runs skip.
4. Final cell prints a PASS/FAIL table. If FAIL → debug before launching 100-epoch curve runs.

## What is being tested

Six tests, all with the same shared HF ViT backbone for both paths:
1. **DINOHead architecture parity** — weight copy + forward match to <1e-5
2. **DINOLoss value parity** — same inputs → loss within ±0.01
3. **DINOLoss view-pair selection** — averages over pairs where teacher view ≠ student view
4. **Backward parity** — grad norm on first head Linear within ±5%
5. **EMA teacher update parity** — manual EMA step matches to <1e-6
6. **Centering update parity** — manual center EMA step matches to <1e-6

## What is NOT tested

- The HuggingFace `ViTModel` backbone (not hand-ported, well-tested library).
- The `MultiCropTransform` random augmentations (stochastic; tested only structurally — output shapes, normalization).
- Multi-epoch training dynamics (out of scope for a one-step parity check).

## Cleanup

After parity passes you can delete `dino-ref/` and `parity_batch.pkl`. Keep this folder, the notebook, and a screenshot/copy of the PASS table for the paper's reproducibility appendix.
