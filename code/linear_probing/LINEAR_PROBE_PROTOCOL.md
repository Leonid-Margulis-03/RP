# Linear-Probe Evaluation Protocol — CIFAR-10

## Purpose

Evaluate any SSL-pretrained ViT-Tiny/8 backbone on CIFAR-10 via the linear-probe protocol, producing one number per (method, pretraining-fraction) condition for our shared learning curve.

## Architecture

- **Backbone:** ViT-Tiny/8 at 64×64 input — `image_size=64, patch_size=8, hidden_size=192, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768`. Use whatever ViT library you used during pretraining (timm, HuggingFace, custom — doesn't matter as long as the shape/params are identical). Output should be the **post-final-LayerNorm CLS token**, shape `[B, 192]`.
- **Classifier:** a single `nn.Linear(192, 10)`. PyTorch default init is fine.
- **Freezing:** backbone in `.eval()`, every backbone parameter `.requires_grad_(False)`. Only the linear head trains.

## Dataset

- **Source:** CIFAR-10 (50K train / 10K test).
- **Resize:** to **64×64** (matches ViT-Tiny/8 patch grid: 8×8 = 64 tokens).
- **Normalization:** ImageNet stats, `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
- **Train transform:** `Resize(64) → RandomHorizontalFlip(p=0.5) → ToTensor → Normalize`.
- **Test transform:** `Resize(64) → ToTensor → Normalize` (no flip).

> ⚠️ Note: DINO App. B.2 strictly prescribes NO augmentation. I currently include `RandomHorizontalFlip` — minor deviation from the paper. If you want exact B.2 faithfulness, drop the flip. Either is acceptable as long as the whole team agrees and uses the same transform.

## Optimizer & schedule

- **Optimizer:** plain `torch.optim.SGD`.
  - `momentum = 0.9`
  - `weight_decay = 0.0`  (paper: no WD on linear-probe head)
- **Learning rate — linear scaling rule:**
  ```python
  EVAL_LR_BASE = 0.1
  EVAL_LR = EVAL_LR_BASE * EVAL_BATCH / 256
  ```
  Example: batch=512 → LR=0.20; batch=128 → LR=0.05.
  This matches DINO App. B.2 and MoCo v3 `main_lincls.py`.
- **Schedule:** `CosineAnnealingLR(optim, T_max=EVAL_EPOCHS, eta_min=0)`. Smoothly decays from `EVAL_LR` to 0 over all training epochs.

## Training loop

- **Epochs:** 100
- **Batch size:** 512 if running on A100; 128 if on a laptop GPU. Either is fine — LR scales accordingly.
- **drop_last:** `True` on the train loader (49 664 train samples per epoch at batch=512); `False` on the test loader.
- **Per-epoch:** standard SGD step on cross-entropy loss; after each epoch, evaluate top-1 accuracy on the test set. `sched.step()` once per epoch.
- **AMP (optional, GPU-dependent):** bf16 autocast around the frozen backbone forward is fine on A100 / Ampere+. Skip for laptop / older GPUs.
- **Seed:** `0` for everything (`random`, `numpy`, `torch`, `cuda`).

## Random-init baseline (mandatory)

For each method, also run the same protocol on a **freshly-initialized ViT-Tiny/8 with no pretraining loaded**. This is the floor we compare against to demonstrate pretraining contributes.

> ⚠️ The init scheme matters for this baseline. I use HuggingFace ViTModel defaults (`trunc_normal_(std=0.02)` for all weights including CLS and learnable positional embeddings). Teams using different libraries (timm + MoCo-v3 init, with fixed 2D sin-cos PE + near-zero CLS) will get a higher random-init number (~45% vs ~36%) because of architectural choices, NOT because of the pretraining. **Use the same backbone library + init as you used during pretraining** so your random-init floor is a fair baseline for your specific method.

## Conditions to evaluate

Per method, run the protocol on **each** of:
- `fraction = 1024`
- `fraction = 2048`
- `fraction = 4096`
- `fraction = 8192`
- `fraction = 16384`
- `fraction = 32768`
- `fraction = 0` (random-init baseline, no checkpoint loaded)

7 rows per method.

## Reported metric

**Best test top-1 accuracy across all 100 epochs** (not final-epoch accuracy). This is forgiving of minor convergence noise and is what DINO B.2 reports.

## Output: CSV row schema

Append one row per condition to a shared `evaluation/results.csv` with this header:

```
method,fraction,seed,epochs,eval_dataset,eval_method,accuracy,checkpoint_path,wallclock_pretrain_s,wallclock_eval_s,git_sha,timestamp
```

Example rows:
```
dino,1024,0,100,cifar10,linear_probe,33.5300,reducing-data-in-visual-ai/checkpoints/1024/dino_e100.pt,,773.3,,2026-05-12T12:49:36
random_init,0,0,100,cifar10,linear_probe,36.5600,,,772.4,,2026-05-12T14:07:14
```

- `method`: your method name (`dino`, `moco_v3`, `simclr`, `random_init` for the baseline)
- `fraction`: pretraining sample count (0 for random init)
- `seed`: 0
- `epochs`: 100
- `eval_dataset`: `cifar10`
- `eval_method`: `linear_probe`
- `accuracy`: best test top-1 to 4 decimal places (as a percentage, e.g. 36.5600 means 36.56%)
- `checkpoint_path`: path to the SSL checkpoint (empty for random init)
- `wallclock_pretrain_s`: optional, pretraining wallclock if known
- `wallclock_eval_s`: linear-probe eval wallclock in seconds
- `git_sha`: optional, commit hash for traceability
- `timestamp`: ISO 8601 (`datetime.now().isoformat(timespec="seconds")`)

## Key code references (from `eval_linear_probe.ipynb`)

Optimizer setup:
```python
optim = torch.optim.SGD(
    classifier.parameters(),
    lr=EVAL_LR, momentum=0.9, weight_decay=0.0,
)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=100, eta_min=0)
```

LR scaling (must be computed AFTER you know your batch size):
```python
EVAL_LR = 0.1 * EVAL_BATCH / 256
```

Per-batch step:
```python
with torch.no_grad():
    feat = backbone(imgs)               # frozen forward, [B, 192]
logits = classifier(feat)               # [B, 10]
loss = F.cross_entropy(logits, labels)
optim.zero_grad(); loss.backward(); optim.step()
```

After each epoch:
```python
sched.step()
test_acc = evaluate(backbone, classifier, test_loader, device)
best_test_acc = max(best_test_acc, test_acc)
```

## Optional speed-up — feature caching

If you keep the train transform **deterministic** (i.e. drop `RandomHorizontalFlip`), you can extract all 50K train features + 10K test features through the frozen backbone **once**, cache them in GPU memory (~38MB for train + ~7MB for test), and train the linear head on the cached tensors for all 100 epochs. This reduces per-condition wallclock from ~13 min to ~1.5 min on A100 (~10× speedup, mathematically equivalent results provided transforms are deterministic and backbone is frozen + in eval mode).

## Wallclock estimate

- A100, no caching, with flip: ~13 min per condition × 7 = **~90 min per method**
- A100, with caching, no flip: ~1.5 min per condition × 7 = **~10–15 min per method**

## Summary of paper-faithfulness

| Component | Status |
|---|---|
| SGD momentum 0.9, no weight decay | ✅ Matches DINO B.2 / MoCo v3 main_lincls.py |
| LR = 0.1 × batch/256 (linear scaling rule) | ✅ Matches |
| Cosine schedule to 0 | ✅ Matches |
| 100 epochs | ✅ Matches typical SSL linear-probe runs |
| Best test top-1 reporting | ✅ Standard |
| Frozen backbone, single Linear head only | ✅ Matches |
| RandomHorizontalFlip on train | ⚠️ Mild deviation from B.2 (which says no augmentation) — drop it for strict paper-faithfulness or to enable caching |
