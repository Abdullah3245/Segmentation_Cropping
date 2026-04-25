"""
Approach 1: Grounding DINO + SAM 2
Text-prompted open-vocabulary detection → SAM 2 mask refinement.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TUNING GUIDE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. TEXT_PROMPTS  (most impactful)
   Grounding DINO is very sensitive to phrasing. Each phrase in a prompt must
   end with a period. More specific → fewer but better boxes; more generic →
   more boxes but more noise.
   Try: "surgical needle." / "curved needle." / "suture needle." / "needle."
   Try grouping: "left needle cluster. right needle cluster."  (2 large boxes)

2. BOX_THRESHOLD  (default 0.20)
   Minimum confidence score to keep a detection box.
   ↓ lower  → more boxes, may add noise / false positives
   ↑ higher → fewer boxes, only the most confident detections

3. TEXT_THRESHOLD  (default 0.15)
   Token-level alignment threshold used alongside BOX_THRESHOLD.
   Usually fine to keep at ~0.75 × BOX_THRESHOLD.

4. GDINO_MODEL  (default "base")
   "IDEA-Research/grounding-dino-base"  — faster, less accurate
   "IDEA-Research/grounding-dino-tiny"  — even faster, coarser
   (A "large" variant doesn't exist publicly yet.)

5. SAM_MODEL  (default "sam2_b.pt")
   "sam2_b.pt"   — SAM 2 Base  (~154 MB, good balance)
   "sam2_l.pt"   — SAM 2 Large (~900 MB, finer masks, slower)
   "sam2.1_b.pt" — SAM 2.1 Base (improved, same size)
   "sam2.1_l.pt" — SAM 2.1 Large

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
import torch, cv2, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from ultralytics import SAM

# ── Config — edit these to tune ───────────────────────────────────────────────
IMAGE_PATH = Path("./raw_images/full_image.jpeg")
OUT_OVERLAY = Path("./outputs/approach1_grounded_sam2.jpg")
OUT_GRID    = Path("./outputs/approach1_grounded_sam2_grid.jpg")
OUT_OVERLAY.parent.mkdir(exist_ok=True)

GDINO_DEVICE = "cpu"   # Grounding DINO more stable on CPU (Apple Silicon)
SAM_DEVICE   = "mps" if torch.backends.mps.is_available() else "cpu"
GDINO_MODEL  = "IDEA-Research/grounding-dino-base"
SAM_MODEL    = "sam2_b.pt"

# Progressively broader prompts — stops at the first one that yields detections
TEXT_PROMPTS = [
    "surgical needle. curved suture needle.",
    "needle. curved needle. metal needle.",
    "metal instrument. curved metal rod. thin metal rod.",
]
BOX_THRESHOLD  = 0.20   # ↓ more boxes  ↑ fewer/cleaner boxes
TEXT_THRESHOLD = 0.15   # keep ~0.75 × BOX_THRESHOLD

# ── 1a. Grounding DINO ────────────────────────────────────────────────────────
print(f"Loading Grounding DINO on {GDINO_DEVICE}...")
gdino_id  = "IDEA-Research/grounding-dino-base"
processor = AutoProcessor.from_pretrained(gdino_id)
gdino     = AutoModelForZeroShotObjectDetection.from_pretrained(gdino_id).to(GDINO_DEVICE)
gdino.eval()

pil_img  = Image.open(IMAGE_PATH).convert("RGB")
W, H     = pil_img.size
print(f"Image: {W}×{H}")

boxes_xyxy, scores_all, labels_all = [], [], []

for text in TEXT_PROMPTS:
    print(f"\nPrompt: '{text}'")
    inputs = processor(images=pil_img, text=text, return_tensors="pt")
    with torch.no_grad():
        outputs = gdino(**inputs)

    # transformers 5.x renamed box_threshold → threshold
    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD,
        target_sizes=[(H, W)],
    )[0]

    if len(results["boxes"]) > 0:
        boxes_xyxy = results["boxes"].cpu().numpy().tolist()
        scores_all = results["scores"].cpu().numpy().tolist()
        labels_all = results["labels"]
        print(f"  → {len(boxes_xyxy)} detections")
        for s, l, b in zip(scores_all, labels_all, boxes_xyxy):
            print(f"     {l:30s}  score={s:.3f}  box={[round(v) for v in b]}")
        break
    else:
        print("  → 0 detections, trying next prompt...")

if not boxes_xyxy:
    print("\nNo detections from any prompt. Try lowering BOX_THRESHOLD further.")
    raise SystemExit(1)

# ── 1b. SAM 2 refinement ─────────────────────────────────────────────────────
print(f"\nRunning SAM 2 on {len(boxes_xyxy)} boxes (device={SAM_DEVICE})...")
sam         = SAM("sam2_b.pt")
sam_results = sam(str(IMAGE_PATH), bboxes=boxes_xyxy, device=SAM_DEVICE)

if sam_results[0].masks is None:
    print("SAM 2 returned no masks.")
    raise SystemExit(1)

masks = sam_results[0].masks.data.cpu().numpy()  # (N, H, W) float
print(f"SAM 2 produced {len(masks)} masks")

# ── Visualisation ─────────────────────────────────────────────────────────────
img     = cv2.cvtColor(cv2.imread(str(IMAGE_PATH)), cv2.COLOR_BGR2RGB)
overlay = img.copy()
rng     = np.random.default_rng(42)
colors  = rng.integers(80, 230, (len(masks), 3))

for mask, color in zip(masks, colors):
    overlay[mask > 0.5] = color

blended = cv2.addWeighted(img, 0.4, overlay, 0.6, 0)

for i, (mask, b, color) in enumerate(zip(masks, boxes_xyxy, colors)):
    x1, y1, x2, y2 = [int(v) for v in b]
    cv2.rectangle(blended, (x1, y1), (x2, y2), color.tolist(), 2)
    ys, xs = np.where(mask > 0.5)
    if len(xs):
        cx, cy = int(xs.mean()), int(ys.mean())
        cv2.putText(blended, str(i + 1), (cx - 8, cy + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

# ── Figure 1: side-by-side overlay ───────────────────────────────────────────
fig1, axes1 = plt.subplots(1, 2, figsize=(18, 8))
axes1[0].imshow(img);     axes1[0].set_title("Original");                          axes1[0].axis("off")
axes1[1].imshow(blended); axes1[1].set_title(f"Grounded SAM 2 — {len(masks)} instances"); axes1[1].axis("off")
plt.tight_layout()
fig1.savefig(str(OUT_OVERLAY), dpi=150, bbox_inches="tight")
print(f"\nSaved overlay → {OUT_OVERLAY}")

# ── Figure 2: individual crops grid ──────────────────────────────────────────
n    = len(masks)
cols = min(n, 4)
rows = (n + cols - 1) // cols
pad  = 8

fig2, axes2 = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
axes2 = np.array(axes2).flatten()

for i, (mask, b, color) in enumerate(zip(masks, boxes_xyxy, colors)):
    x1, y1, x2, y2 = [int(v) for v in b]
    x1c = max(0, x1 - pad);  y1c = max(0, y1 - pad)
    x2c = min(W, x2 + pad);  y2c = min(H, y2 + pad)

    crop      = img[y1c:y2c, x1c:x2c].copy()
    mask_crop = mask[y1c:y2c, x1c:x2c] > 0.5
    dimmed    = (crop * 0.25).astype(np.uint8)
    result    = np.where(mask_crop[:, :, None], crop, dimmed)
    cv2.rectangle(result, (pad, pad),
                  (x2c - x1c - pad - 1, y2c - y1c - pad - 1),
                  color.tolist(), 1)

    area = int((mask > 0.5).sum())
    axes2[i].imshow(result)
    axes2[i].set_title(f"#{i+1}  score={scores_all[i]:.2f}  {area:,} px", fontsize=9)
    axes2[i].axis("off")

for j in range(n, len(axes2)):
    axes2[j].axis("off")

plt.suptitle("Grounded SAM 2 — individual instances (sorted by detection order)", fontsize=12)
plt.tight_layout()
fig2.savefig(str(OUT_GRID), dpi=150, bbox_inches="tight")
print(f"Saved grid    → {OUT_GRID}")

plt.show()
