# Linear-Probe Evaluation

Isolated CIFAR-10 linear-probe evaluation for DINO pretrained checkpoints.

## What's here

- `eval_linear_probe.ipynb` — main eval notebook
- `cifar10_utils.py` — CIFAR-10 dataloader at 64×64
- `linear_probe_checkpoints/` — trained linear-head checkpoints (one per pretraining SPLIT)

## How it works

The notebook:
1. Loads a DINO teacher backbone from `../reducing-data-in-visual-ai/checkpoints/{SPLIT}/dino_e100.pt`
2. Freezes the backbone, attaches a single `nn.Linear(192, 10)` head
3. Trains the head on CIFAR-10 (rescaled to 64×64, ImageNet normalization)
4. Reports best test top-1 accuracy across `EVAL_EPOCHS` epochs (default 100)
5. Saves the head to `linear_probe_checkpoints/{SPLIT}/head_e100_s0.pt`
6. Appends a row to `../evaluation/results.csv`

## How to run

The notebook supports two modes:

### Single-run mode (debugging / one checkpoint at a time)

Edit `CHECKPOINT_SPLIT` in Cell 3 to one of `{1024, 2048, 4096, 8192, 16384, 32768, None}`, then Run All. Cells 11-19 run the full single-eval pipeline for that one condition. ~13 min on A100 / ~30 min on laptop 3060.

Repeat for each value of `CHECKPOINT_SPLIT` if you want the full curve.

### Batch mode (full sweep in one execution)

Run cells 1-9 (setup), then **skip cells 11-19** and run the **batch-mode cell at the end of the notebook**. It loops over all 7 conditions (`1024, 2048, 4096, 8192, 16384, 32768, None`) sequentially, training a fresh linear head for each. Writes 7 rows to `../evaluation/results.csv` and saves 7 head checkpoints to `linear_probe_checkpoints/{FRACTION}/`.

Expected wallclock: ~90 min on A100, ~3-4 hr on laptop. Keep the Colab tab in foreground for the A100 run (laptop sleep / browser idle reaper will kill the session — see the keep-alive JS snippet in the project notes).

For most workflows, **batch mode is the right choice** — it gives you the full curve in one execution. Single-run mode is for debugging a specific checkpoint or inspecting training dynamics one condition at a time.

## Isolation

This pipeline reads from `../reducing-data-in-visual-ai/` (via `sys.path`) and writes ONLY to:
- `linear_probe_checkpoints/` (here)
- `../evaluation/results.csv`

It never modifies any file in `../reducing-data-in-visual-ai/`, `../parity_check/`, or `../myFiles/`.

## Paper-faithful linear-probe protocol

Per Caron et al. 2021 §B.2:
- **Teacher backbone**, frozen, `.eval()` mode
- Single `nn.Linear(192, 10)` head (no hidden layers)
- SGD + momentum 0.9, weight decay 0
- Cosine LR schedule, no warmup
- Default 100 epochs, LR 0.01, batch 128
- Light augmentation: `Resize + RandomHorizontalFlip` for train; `Resize` only for test
- Report best test top-1 across epochs

## Cleanup

If you ever want to delete the entire eval pipeline, just `rm -r linear_probing/`. Won't affect anything else.

## Mixed-Precision (AMP) Strategy

The eval notebook uses bf16 autocast on A100 (for speed) but fp32 on laptop GPUs. This is intentional and differs slightly from the pretraining notebook's AMP setup. The reason: linear-probe runs are short (~5 min/checkpoint on a 3060), so the complexity of mixed precision isn't worth the few minutes saved on the laptop path, whereas the A100 sweep across 7 conditions benefits meaningfully from bf16.

### What gets wrapped in autocast (and what doesn't)

| Component             | Precision   | Reason                                  |
|-----------------------|-------------|------------------------------------------|
| Backbone forward      | bf16 (A100) | Expensive (11.6M-param ViT-Tiny forward); A100 tensor cores accelerate bf16 matmuls |
| Linear head forward   | fp32        | Tiny (2k params); fp32 is more stable and adds zero meaningful cost |
| Loss + backward       | fp32        | Backward only flows through the 2k-param head; fp16 would be pointless |
| Classifier params     | fp32        | The thing being trained; numerical stability matters |

The autocast context in the code is **only around `backbone(imgs)`**, not around the classifier or the loss. After the autocast block, `feat = feat.float()` casts the bf16 features back to fp32 before they reach the classifier.

### Why no GradScaler in eval (but yes in pretraining laptop path)

`GradScaler` is a workaround for fp16 gradient underflow. In the eval pipeline:
- The backbone is frozen (`requires_grad_(False)`) — NO gradients flow through it at all
- The classifier is in fp32 — gradients are computed in fp32, no underflow possible

So `GradScaler` is **never needed in the eval pipeline**, regardless of GPU.

In pretraining, the gradients flow through the full student network (which is much larger). fp16 gradient underflow IS a real risk on non-bf16 GPUs (like the laptop RTX 3060 path), so the pretraining notebook uses `GradScaler(enabled=USE_GRAD_SCALER)` — enabled on fp16 (laptop), disabled (passthrough) on bf16 (A100).

### Why laptop path is fp32-only here (but mixed-precision in pretraining)

|                           | Pretraining (laptop)    | Linear probe (laptop)         |
|---------------------------|-------------------------|-------------------------------|
| Wallclock without AMP     | ~3-4 hr per 100-ep run  | ~5 min per checkpoint         |
| AMP speedup on RTX 3060   | ~1.5-2× (saves hours)   | ~1.5-2× (saves 2-3 minutes)   |
| Complexity added          | GradScaler bookkeeping  | Same                          |
| Worth it?                 | Yes                     | Not really                    |

For the 5-min linear-probe eval, the laptop's complexity-vs-savings trade tilts against AMP. The notebook's default keeps the laptop path simple: fp32, no autocast, no scaler. The A100 path opts in to bf16 autocast (the speedup matters more for the longer runs across 7 conditions).

### Code-level summary

```python
# In both the training loop and evaluate() function:
imgs = imgs.to(device, non_blocking=True)
labels = labels.to(device, non_blocking=True)

with torch.no_grad():
    with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
        feat = backbone(imgs)        # only this is in bf16 (on A100) / fp32 (on laptop)
    if USE_AMP:
        feat = feat.float()          # cast back so the classifier stays in fp32

# Outside autocast - everything below in fp32:
logits = classifier(feat)
loss = F.cross_entropy(logits, labels)
loss.backward()                       # grad flows only through the 2k-param head
```

### When to override

If a user wants AMP on the laptop anyway (e.g., they have a 3060/4070/etc. and want the extra speed), they can manually set `USE_AMP = True` in Cell 4 after the hardware-detection block runs. The eval pipeline doesn't need a `GradScaler` either way.
