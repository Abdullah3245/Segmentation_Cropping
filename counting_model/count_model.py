"""
Surgical needle bundle counter
══════════════════════════════════════════════════════════════════════════════

Model: EfficientNet-B0 backbone + regression head (see MODEL CHOICE section).

Training strategy: leave-one-out cross-validation (LOOCV), because we only
have 19 images. Each fold trains on 18 images and evaluates on 1.

Preprocessing: auto-crop to the non-background region so the network sees
the needle bundle at full resolution rather than a tiny speck on white.

══════════════════════════════════════════════════════════════════════════════
MODEL CHOICE
══════════════════════════════════════════════════════════════════════════════

Recommended (this script):
  EfficientNet-B0    5.3M params  ImageNet pretrained  torchvision
    Fast, memory-efficient, strong pretrained features for texture/structure.
    With 19 images freeze the backbone entirely; only train the regression head.

Other options to consider:
  ResNet-18          11M params   Simpler baseline, well understood.
  MobileNetV3-Small  2.5M params  Fastest inference, slightly lower accuracy.
  CLIP ViT-B/32      86M params   Semantic understanding; swap in via
                                  `pip install open_clip_torch`.

When you have ≥100 images, unfreeze the last 2–3 EfficientNet blocks:
  for name, p in model.named_parameters():
      if "features.6" in name or "features.7" in name:
          p.requires_grad = True

══════════════════════════════════════════════════════════════════════════════
ZERO-SHOT OPTIONS (no training data needed)
══════════════════════════════════════════════════════════════════════════════

1. GPT-4o / Claude (see count_zeroshot_vlm.py)
   encode image as base64 → ask "how many needles?" → parse integer.
   Most reliable. Requires API key.

2. SAM 2 auto mask generator (already in approach2_sam2_auto.py)
   Count non-background segments. Works well because background is plain.
   No API key needed.

3. CounTR  github.com/Verg-Avesta/CounTR
   Purpose-built few-shot/zero-shot counter. Provide 3 exemplar patches
   and it localises + counts arbitrary objects.
   `pip install timm` (already installed) + clone repo.

══════════════════════════════════════════════════════════════════════════════
"""

import re, os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR   = Path("./segmented_images")
CKPT_DIR   = Path("./outputs/count_model")
CKPT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE   = 224
EPOCHS     = 150
LR         = 3e-3
BATCH_SIZE = 8        # small dataset, use all in one batch if possible
DEVICE     = "mps" if torch.backends.mps.is_available() else "cpu"

# ── Helpers ───────────────────────────────────────────────────────────────────
def parse_label(path: Path) -> int:
    """Extract count from filename: '4.6.png' → 6"""
    parts = path.stem.split(".")
    return int(parts[1])

def autocrop(img: Image.Image, pad: int = 12) -> Image.Image:
    """Crop out the plain background, leaving just the needle bundle."""
    gray  = np.array(img.convert("L"))
    # Background: near-white (>240) or near-black (<15)
    fg    = (gray > 15) & (gray < 240)
    rows  = np.any(fg, axis=1)
    cols  = np.any(fg, axis=0)
    if not rows.any():          # blank image — return as-is
        return img
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    H, W   = gray.shape
    r0 = max(0, r0 - pad);  r1 = min(H, r1 + pad)
    c0 = max(0, c0 - pad);  c1 = min(W, c1 + pad)
    return img.crop((c0, r0, c1, r1))

# ── Transforms ────────────────────────────────────────────────────────────────
_mean = [0.485, 0.456, 0.406]
_std  = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Lambda(autocrop),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(45),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(_mean, _std),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),  # must be after ToTensor
])

eval_tf = transforms.Compose([
    transforms.Lambda(autocrop),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(_mean, _std),
])

# ── Dataset ───────────────────────────────────────────────────────────────────
class NeedleDataset(Dataset):
    def __init__(self, paths: list[Path], transform=None):
        self.paths     = paths
        self.labels    = [parse_label(p) for p in paths]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img   = Image.open(self.paths[idx]).convert("RGB")
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        if self.transform:
            img = self.transform(img)
        return img, label

# ── Model ─────────────────────────────────────────────────────────────────────
def build_model() -> nn.Module:
    """EfficientNet-B0 with backbone frozen, regression head trainable."""
    backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)

    # Freeze entire backbone — only regression head trains
    # When you have ≥100 images, also unfreeze features.6 and features.7
    for p in backbone.parameters():
        p.requires_grad = False

    in_features = backbone.classifier[1].in_features   # 1280
    backbone.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, 1),
    )
    return backbone

# ── Training loop ─────────────────────────────────────────────────────────────
def train_one_fold(train_paths, val_path, fold_idx):
    model     = build_model().to(DEVICE)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.HuberLoss(delta=1.0)   # robust to occasional label noise

    train_ds = NeedleDataset(train_paths, transform=train_tf)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    val_img   = eval_tf(Image.open(val_path).convert("RGB"))
    val_label = parse_label(val_path)

    for epoch in range(EPOCHS):
        model.train()
        for imgs, labels in train_dl:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            loss = criterion(model(imgs).squeeze(), labels)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        scheduler.step()

    # Evaluate on held-out image
    model.eval()
    with torch.no_grad():
        pred_raw  = model(val_img.unsqueeze(0).to(DEVICE)).item()
    pred_int  = max(1, round(pred_raw))
    error     = abs(pred_int - val_label)
    print(f"  Fold {fold_idx:2d}  true={val_label:2d}  "
          f"pred_raw={pred_raw:5.2f}  pred={pred_int:2d}  |error|={error}")
    return val_label, pred_int, error

# ── LOOCV ─────────────────────────────────────────────────────────────────────
all_paths = sorted(DATA_DIR.glob("*.*.*"))   # matches X.Y.ext
print(f"Found {len(all_paths)} images")
for p in all_paths:
    print(f"  {p.name:20s}  count={parse_label(p)}")

print(f"\nLeave-one-out cross-validation on {DEVICE}\n")

true_counts, pred_counts, errors = [], [], []

for i, val_path in enumerate(all_paths):
    train_paths = [p for j, p in enumerate(all_paths) if j != i]
    t, p_int, e = train_one_fold(train_paths, val_path, i + 1)
    true_counts.append(t)
    pred_counts.append(p_int)
    errors.append(e)

mae   = np.mean(errors)
within1 = np.mean([e <= 1 for e in errors]) * 100
within2 = np.mean([e <= 2 for e in errors]) * 100

print(f"\n── LOOCV Results ────────────────────────────────")
print(f"  MAE          : {mae:.2f}")
print(f"  Within ±1    : {within1:.0f}%")
print(f"  Within ±2    : {within2:.0f}%")
print(f"  Exact match  : {np.mean([e == 0 for e in errors])*100:.0f}%")

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(true_counts, pred_counts, zorder=3, s=60)
lim = [0, max(max(true_counts), max(pred_counts)) + 1]
axes[0].plot(lim, lim, "r--", label="perfect")
axes[0].set_xlabel("True count"); axes[0].set_ylabel("Predicted count")
axes[0].set_title(f"LOOCV predictions  MAE={mae:.2f}")
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].bar(range(len(errors)), errors, color=["green" if e == 0 else "orange" if e <= 1 else "red" for e in errors])
axes[1].axhline(mae, color="blue", linestyle="--", label=f"MAE={mae:.2f}")
axes[1].set_xlabel("Sample index"); axes[1].set_ylabel("|Error|")
axes[1].set_title("Absolute error per sample")
axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
out = CKPT_DIR / "loocv_results.jpg"
plt.savefig(str(out), dpi=150, bbox_inches="tight")
print(f"\nSaved plot → {out}")
plt.show()

# ── Final model trained on ALL data ──────────────────────────────────────────
print("\nTraining final model on ALL 19 images...")
model = build_model().to(DEVICE)
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
criterion = nn.HuberLoss(delta=1.0)
full_dl = DataLoader(NeedleDataset(all_paths, transform=train_tf),
                     batch_size=BATCH_SIZE, shuffle=True)

for epoch in range(EPOCHS):
    model.train()
    for imgs, labels in full_dl:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        loss = criterion(model(imgs).squeeze(), labels)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    scheduler.step()

ckpt = CKPT_DIR / "needle_counter.pt"
torch.save(model.state_dict(), str(ckpt))
print(f"Saved final model → {ckpt}")
print("\nTo run inference on a new image:")
print("  model.load_state_dict(torch.load('outputs/count_model/needle_counter.pt'))")
print("  pred = max(1, round(model(eval_tf(autocrop(img)).unsqueeze(0)).item()))")
