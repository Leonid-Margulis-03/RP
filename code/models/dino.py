"""DINO components extracted from notebooks/dino_pretrain.ipynb.

ViTBackbone, DINOHead, MultiCropTransform, DINOLoss â€” paper-faithful.
"""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import torchvision.transforms as T
from PIL import Image as PILImage
from transformers import ViTModel, ViTConfig
import kornia.augmentation as KA

from shared_config import VIT_TINY_8_KWARGS


class ViTBackbone(nn.Module):
    """Wraps HuggingFace ViTModel; forward returns the [CLS] token (dim=192)."""

    def __init__(self):
        super().__init__()
        cfg = ViTConfig(**VIT_TINY_8_KWARGS, num_labels=0)
        self.vit = ViTModel(cfg)

    def forward(self, x):  # x: [B, 3, H, W]
        return self.vit(pixel_values=x).last_hidden_state[:, 0]  # [B, 192]


class DINOHead(nn.Module):
    """DINO projection head: MLP â†’ L2-norm â†’ weight-normed linear."""

    def __init__(self,
                 in_dim: int = 192,
                 hidden: int = 2048,
                 bottleneck: int = 256,
                 out_dim: int = 4096):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, bottleneck),
        )
        # Use the new parametrization-based weight_norm. The legacy
        # nn.utils.weight_norm replaces .weight with a non-leaf tensor,
        # which breaks copy.deepcopy (see PyTorch PR #103001).
        self.last_layer = nn.utils.parametrizations.weight_norm(
            nn.Linear(bottleneck, out_dim, bias=False)
        )
        # Freeze the magnitude (g) at 1.0; only the direction (v) trains.
        # New API: parametrizations.weight.original0 = g, original1 = v.
        g = self.last_layer.parametrizations.weight.original0
        g.requires_grad_(False)
        g.data.fill_(1.0)

    def forward(self, x):  # x: [B, in_dim]
        x = self.mlp(x)                         # [B, bottleneck]
        x = F.normalize(x, dim=-1, p=2)         # L2-normalise
        x = self.last_layer(x)                  # [B, out_dim]
        return x


class MultiCropTransform:
    """Paper-exact DINO multi-crop augmentation (Caron et al. 2021, Table 8 + repo).

    Three different transforms â€” augmentation is asymmetric across the views:
      - global_1: Gaussian blur applied always (p=1.0)
      - global_2: blur p=0.1 + solarize p=0.2
      - local:    blur p=0.5
    Color jitter, grayscale, and horizontal flip are shared across all three.
    """

    def __init__(self, global_size: int = 64, local_size: int = 32, n_local: int = 6):
        self.n_local = n_local
        flip_color_jitter = T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomApply([T.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
            T.RandomGrayscale(p=0.2),
        ])
        normalize = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        # Paper uses kernel_size=23 on 224Ã—224 (~10% of width). For our 64Ã—64
        # inputs, kernel=5 keeps the same proportion (~8% of width).
        blur = T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))

        # global view 1 â€” always-on Gaussian blur
        self.global_1 = T.Compose([
            T.RandomResizedCrop(global_size, scale=(0.4, 1.0),
                                interpolation=T.InterpolationMode.BICUBIC),
            flip_color_jitter,
            T.RandomApply([blur], p=1.0),
            normalize,
        ])
        # global view 2 â€” blur p=0.1, solarize p=0.2
        self.global_2 = T.Compose([
            T.RandomResizedCrop(global_size, scale=(0.4, 1.0),
                                interpolation=T.InterpolationMode.BICUBIC),
            flip_color_jitter,
            T.RandomApply([blur], p=0.1),
            T.RandomSolarize(threshold=128, p=0.2),
            normalize,
        ])
        # local views â€” blur p=0.5
        self.local = T.Compose([
            T.RandomResizedCrop(local_size, scale=(0.05, 0.4),
                                interpolation=T.InterpolationMode.BICUBIC),
            flip_color_jitter,
            T.RandomApply([blur], p=0.5),
            normalize,
        ])

    def __call__(self, img):
        # The shared loader's ViTDatasetWrapper passes through whatever HF
        # gives us, which is normally a PIL.Image. Defensively unwrap dicts
        # and convert non-PIL inputs.
        if isinstance(img, dict):
            img = img["image"]
        if not isinstance(img, PILImage.Image):
            img = PILImage.fromarray(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        views = [self.global_1(img), self.global_2(img)]
        views += [self.local(img) for _ in range(self.n_local)]
        return views  # list of tensors: 2Ã—[3,64,64] + n_localÃ—[3,32,32]


class KorniaMultiCropAug(nn.Module):
    """GPU-side multi-crop augmentation, parameter-equivalent to MultiCropTransform.

    Input:  raw image tensor [B, 3, H, W] in [0, 1] range (e.g., from ToTensor()).
    Output: (globals_, locals_) where
              globals_: list of 2 tensors, each [B, 3, global_size, global_size], normalized.
              locals_:  list of n_local tensors, each [B, 3, local_size, local_size], normalized.

    Asymmetric blur exactly matches MultiCropTransform: global_1 p=1.0, global_2 p=0.1, local p=0.5.
    Solarize p=0.2 on global_2 only. Threshold 128/255 = 0.5 in [0,1] space.
    Normalize is the LAST step.
    """

    def __init__(self, global_size: int = 64, local_size: int = 32, n_local: int = 6):
        super().__init__()
        self.n_local = n_local
        mean = torch.tensor([0.485, 0.456, 0.406])
        std = torch.tensor([0.229, 0.224, 0.225])

        # Global view 1 - blur p=1.0
        self.global_1 = KA.AugmentationSequential(
            KA.RandomResizedCrop(size=(global_size, global_size), scale=(0.4, 1.0),
                                  resample="bicubic"),
            KA.RandomHorizontalFlip(p=0.5),
            KA.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8),
            KA.RandomGrayscale(p=0.2),
            KA.RandomGaussianBlur(kernel_size=(5, 5), sigma=(0.1, 2.0), p=1.0),
            KA.Normalize(mean=mean, std=std),
            same_on_batch=False,
        )
        # Global view 2 - blur p=0.1, solarize p=0.2
        self.global_2 = KA.AugmentationSequential(
            KA.RandomResizedCrop(size=(global_size, global_size), scale=(0.4, 1.0),
                                  resample="bicubic"),
            KA.RandomHorizontalFlip(p=0.5),
            KA.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8),
            KA.RandomGrayscale(p=0.2),
            KA.RandomGaussianBlur(kernel_size=(5, 5), sigma=(0.1, 2.0), p=0.1),
            KA.RandomSolarize(thresholds=(0.5, 0.5), additions=0.0, p=0.2),
            KA.Normalize(mean=mean, std=std),
            same_on_batch=False,
        )
        # Local view - blur p=0.5
        self.local = KA.AugmentationSequential(
            KA.RandomResizedCrop(size=(local_size, local_size), scale=(0.05, 0.4),
                                  resample="bicubic"),
            KA.RandomHorizontalFlip(p=0.5),
            KA.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8),
            KA.RandomGrayscale(p=0.2),
            KA.RandomGaussianBlur(kernel_size=(5, 5), sigma=(0.1, 2.0), p=0.5),
            KA.Normalize(mean=mean, std=std),
            same_on_batch=False,
        )

    @torch.no_grad()
    def forward(self, x):
        # x: [B, 3, H, W] float tensor in [0, 1]
        globals_ = [self.global_1(x), self.global_2(x)]
        locals_ = [self.local(x) for _ in range(self.n_local)]
        return globals_, locals_


class DINOLoss(nn.Module):
    """DINO self-distillation loss with centering."""

    def __init__(self,
                 out_dim: int,
                 teacher_temp: float,
                 student_temp: float,
                 center_mom: float):
        super().__init__()
        self.teacher_temp = teacher_temp
        self.student_temp = student_temp
        self.center_mom = center_mom
        self.register_buffer("center", torch.zeros(1, out_dim))

    def forward(self,
                student_outs: List[torch.Tensor],
                teacher_outs: List[torch.Tensor]) -> torch.Tensor:
        """Average cross-entropy over all cross-view pairs (teacher_idx != student_idx).

        teacher_outs : list of 2 tensors, each [B, OUT_DIM]  (global views)
        student_outs : list of 2+N_LOCAL tensors, each [B, OUT_DIM]
        """
        # Teacher: centre-subtract then temperature-scale â†’ softmax, detached
        teacher_sm = [
            F.softmax((t.detach() - self.center) / self.teacher_temp, dim=-1)
            for t in teacher_outs
        ]
        # Student: temperature-scale â†’ log-softmax
        student_lsm = [
            F.log_softmax(s / self.student_temp, dim=-1)
            for s in student_outs
        ]

        total_loss = 0.0
        n_pairs = 0
        for t_idx, t_sm in enumerate(teacher_sm):          # 2 global teachers
            for s_idx, s_lsm in enumerate(student_lsm):    # 2+N_LOCAL students
                if t_idx == s_idx:                          # skip same-view pairs
                    continue
                loss = -(t_sm * s_lsm).sum(dim=-1).mean()  # cross-entropy
                total_loss += loss
                n_pairs += 1

        return total_loss / n_pairs

    @torch.no_grad()
    def update_center(self, teacher_cat: torch.Tensor):
        """EMA update of the centering buffer.

        teacher_cat: concatenated teacher outputs over the batch, [B*n_global, OUT_DIM].
        """
        batch_center = teacher_cat.float().mean(dim=0, keepdim=True)
        self.center = self.center * self.center_mom + batch_center * (1 - self.center_mom)


class DictToTupleDataset(Dataset):
    """Unwraps ViTDatasetWrapper dicts into (views, label) tuples.

    ViTDatasetWrapper.__getitem__ returns:
        {'pixel_values': List[Tensor], 'label': int}
    We remap that to (List[Tensor], int) so the training loop is clean.
    """
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        return item["pixel_values"], item["label"]


def multicrop_collate(batch):
    """batch: list of (views, label) where views is a list of 2+N_LOCAL tensors.
    Returns (views_stacked, labels):
      views_stacked: list of length 2+N_LOCAL, each entry [B, 3, H, W].
      labels: LongTensor [B].
    """
    views_list, labels = zip(*batch)  # two tuples, each of length B
    n_views = len(views_list[0])
    # For each view index, stack across the batch dimension
    views_stacked = [torch.stack([views_list[b][v] for b in range(len(views_list))], dim=0)
                     for v in range(n_views)]
    labels = torch.tensor(labels, dtype=torch.long)
    return views_stacked, labels

