"""
Approach 2: SAM 2 Automatic Mask Generator
No text prompts — SAM 2 tiles point queries across the image and filters
by predicted IoU + stability score. Works purely on edge contrast.

Tuning knobs vs defaults:
  points_stride       16  (was 32) — denser grid, catches more regions
  conf_thres          0.70 (was 0.88) — less strict, keeps more masks
  stability_score_thresh 0.85 (was 0.95) — less strict
  crop_nms_thresh     0.50 (was 0.70) — aggressively removes duplicates early

Post-processing mask IoU NMS removes any remaining duplicates.
"""
import torch, cv2, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import SAM

# ── Config ────────────────────────────────────────────────────────────────────
IMAGE_PATH    = Path("./raw_images/full_image.jpeg")
OUT_OVERLAY   = Path("./outputs/approach2_sam2_auto.jpg")
OUT_GRID      = Path("./outputs/approach2_sam2_auto_grid.jpg")
OUT_OVERLAY.parent.mkdir(exist_ok=True)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Device: {DEVICE}")

# Post-processing NMS: remove masks whose IoU with a larger mask exceeds this
IOU_NMS_THRESH = 0.40

# ── Run SAM 2 in segment-everything mode ──────────────────────────────────────
# ultralytics validates args via get_cfg before they reach generate(), so we
# can't pass generate-specific kwargs through model(). Monkeypatch generate
# temporarily to inject the tuning parameters.
from ultralytics.models.sam.predict import SAM2Predictor as _SAM2P

_orig_generate = _SAM2P.generate

def _tuned_generate(self, im, **kwargs):
    return _orig_generate(
        self, im,
        points_stride=16,            # denser point grid → catches more regions
        conf_thres=0.70,             # keep lower-confidence masks
        stability_score_thresh=0.85, # less strict stability filter
        crop_nms_thresh=0.50,        # remove duplicates earlier (internal NMS)
        **kwargs,
    )

_SAM2P.generate = _tuned_generate

sam     = SAM("sam2_b.pt")
results = sam(str(IMAGE_PATH), device=DEVICE, imgsz=1024)

_SAM2P.generate = _orig_generate  # restore

img  = cv2.cvtColor(cv2.imread(str(IMAGE_PATH)), cv2.COLOR_BGR2RGB)
H, W = img.shape[:2]

if results[0].masks is None:
    print("No masks returned.")
    raise SystemExit(1)

raw_masks = results[0].masks.data.cpu().numpy()  # (N, H, W) float
print(f"SAM 2 raw output: {len(raw_masks)} masks")

# ── Post-processing: IoU-based NMS ───────────────────────────────────────────
def mask_iou_nms(masks: np.ndarray, iou_thresh: float) -> list[int]:
    """Greedy NMS on binary masks. Larger area = higher priority (kept first)."""
    if len(masks) == 0:
        return []
    binary  = masks > 0.5
    areas   = binary.sum(axis=(1, 2))
    order   = np.argsort(areas)[::-1]   # largest first
    keep, suppressed = [], set()
    for i in order:
        if i in suppressed:
            continue
        keep.append(int(i))
        mi = binary[i]
        for j in order:
            if j in suppressed or j == i:
                continue
            mj       = binary[j]
            inter    = (mi & mj).sum()
            union    = (mi | mj).sum()
            if union > 0 and inter / union > iou_thresh:
                suppressed.add(int(j))
    return keep

keep_idx  = mask_iou_nms(raw_masks, IOU_NMS_THRESH)
masks     = raw_masks[keep_idx]
print(f"After IoU NMS (thresh={IOU_NMS_THRESH}): {len(masks)} masks kept")

# ── Per-mask stats ────────────────────────────────────────────────────────────
stats = []
for mask in masks:
    binary   = mask > 0.5
    area     = int(binary.sum())
    ys, xs   = np.where(binary)
    if len(xs) == 0:
        continue
    stats.append(dict(
        mask=binary,
        cx=int(xs.mean()), cy=int(ys.mean()),
        x1=int(xs.min()), y1=int(ys.min()),
        x2=int(xs.max()), y2=int(ys.max()),
        area=area,
    ))

stats.sort(key=lambda d: d["area"], reverse=True)
print(f"\n{'#':>3}  {'area':>8}  bbox")
for i, s in enumerate(stats):
    print(f"{i+1:>3}  {s['area']:>8,}  ({s['x1']},{s['y1']}) → ({s['x2']},{s['y2']})")

# ── Colours ───────────────────────────────────────────────────────────────────
rng    = np.random.default_rng(7)
colors = rng.integers(60, 230, (len(stats), 3))

# ── Figure 1: side-by-side overlay (matches approach 1 style) ────────────────
overlay = img.copy()
for s, color in zip(stats, colors):
    overlay[s["mask"]] = color
blended = cv2.addWeighted(img, 0.35, overlay, 0.65, 0)

for i, (s, color) in enumerate(zip(stats, colors)):
    contours, _ = cv2.findContours(
        s["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(blended, contours, -1, color.tolist(), 2)
    # Double-stroke number for readability
    for thickness, col in [(2, (0, 0, 0)), (1, (255, 255, 255))]:
        cv2.putText(blended, str(i + 1), (s["cx"] - 8, s["cy"] + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, thickness + 1)

fig1, axes1 = plt.subplots(1, 2, figsize=(18, 8))
axes1[0].imshow(img);     axes1[0].set_title("Original");                           axes1[0].axis("off")
axes1[1].imshow(blended); axes1[1].set_title(f"SAM 2 Auto — {len(stats)} segments"); axes1[1].axis("off")
plt.tight_layout()
fig1.savefig(str(OUT_OVERLAY), dpi=150, bbox_inches="tight")
print(f"\nSaved overlay → {OUT_OVERLAY}")

# ── Figure 2: individual crops grid ──────────────────────────────────────────
n    = len(stats)
cols = min(n, 4)
rows = (n + cols - 1) // cols
pad  = 8

fig2, axes2 = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
axes2 = np.array(axes2).flatten()

for i, (s, color) in enumerate(zip(stats, colors)):
    x1c = max(0, s["x1"] - pad);  y1c = max(0, s["y1"] - pad)
    x2c = min(W, s["x2"] + pad);  y2c = min(H, s["y2"] + pad)

    crop      = img[y1c:y2c, x1c:x2c].copy()
    mask_crop = s["mask"][y1c:y2c, x1c:x2c]
    dimmed    = (crop * 0.25).astype(np.uint8)
    result    = np.where(mask_crop[:, :, None], crop, dimmed)
    cv2.rectangle(result, (pad, pad),
                  (x2c - x1c - pad - 1, y2c - y1c - pad - 1),
                  color.tolist(), 1)

    axes2[i].imshow(result)
    axes2[i].set_title(f"#{i+1}  {s['area']:,} px", fontsize=9)
    axes2[i].axis("off")

for j in range(len(stats), len(axes2)):
    axes2[j].axis("off")

plt.suptitle(f"SAM 2 Auto — individual segments (sorted by area)", fontsize=12)
plt.tight_layout()
fig2.savefig(str(OUT_GRID), dpi=150, bbox_inches="tight")
print(f"Saved grid    → {OUT_GRID}")

plt.show()
