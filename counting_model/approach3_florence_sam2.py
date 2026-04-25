"""
Approach 3: Florence-2 Large + SAM 2
Open-vocabulary detection via Florence-2 → SAM 2 mask refinement.

Fix for transformers 5.x: TokenizersBackend.additional_special_tokens monkeypatch
must be applied before any Florence-2 import.
"""
# ── Monkeypatch (must run before AutoProcessor for Florence-2) ────────────────
from transformers.tokenization_utils_tokenizers import TokenizersBackend
from tokenizers import AddedToken

def _get_ast(self):
    try:
        return object.__getattribute__(self, '_ast_list')
    except AttributeError:
        return []

def _set_ast(self, value):
    object.__setattr__(self, '_ast_list', list(value))
    existing = set(self._tokenizer.get_vocab().keys())
    new = [AddedToken(t, special=True) for t in value if t not in existing]
    if new:
        self._tokenizer.add_special_tokens(new)

TokenizersBackend.additional_special_tokens = property(_get_ast, _set_ast)
# ─────────────────────────────────────────────────────────────────────────────

import torch, cv2, numpy as np, matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM
from ultralytics import SAM

# ── Config ────────────────────────────────────────────────────────────────────
IMAGE_PATH = Path("./raw_images/full_image.jpeg")
OUT_PATH   = Path("./outputs/approach3_florence_sam2.jpg")
OUT_PATH.parent.mkdir(exist_ok=True)

# Florence-2 MPS has instability with some ops — CPU is safer
FL_DEVICE  = "cpu"
SAM_DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE      = torch.float32

# ── 3a. Load Florence-2 ───────────────────────────────────────────────────────
print("Loading Florence-2-large (first run ~1.5 GB download)...")
fl_model = AutoModelForCausalLM.from_pretrained(
    "microsoft/Florence-2-large",
    trust_remote_code=True,
    torch_dtype=DTYPE,
).to(FL_DEVICE).eval()

fl_proc = AutoProcessor.from_pretrained(
    "microsoft/Florence-2-large", trust_remote_code=True)
print("Florence-2 loaded.")

pil_img = Image.open(IMAGE_PATH).convert("RGB")
W, H    = pil_img.size
print(f"Image: {W}×{H}")

# ── 3b. Run detection — try multiple tasks ────────────────────────────────────
# Florence-2 task strings that can localise objects:
#   <OPEN_VOCABULARY_DETECTION>  — needs a text query
#   <CAPTION_TO_PHRASE_GROUNDING> — grounds caption phrases to boxes
#   <OD>                          — standard object detection (COCO classes)
#   <DENSE_REGION_CAPTION>        — detects and captions dense regions

TASKS = [
    ("<OPEN_VOCABULARY_DETECTION>", "surgical needle"),
    ("<OPEN_VOCABULARY_DETECTION>", "curved metal needle"),
    ("<OPEN_VOCABULARY_DETECTION>", "metal instrument"),
    ("<DENSE_REGION_CAPTION>",      ""),   # no user text needed
]

boxes_xyxy, box_labels = [], []

for task, user_text in TASKS:
    prompt = task + user_text
    print(f"\nTask: {task!r}  query: {user_text!r}")
    inputs = fl_proc(text=prompt, images=pil_img, return_tensors="pt").to(FL_DEVICE)

    with torch.no_grad():
        gen_ids = fl_model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=2048,
            do_sample=False,
            num_beams=3,
        )

    gen_text = fl_proc.batch_decode(gen_ids, skip_special_tokens=False)[0]
    parsed   = fl_proc.post_process_generation(gen_text, task=task, image_size=(W, H))
    result   = parsed.get(task, {})

    boxes_xyxy = result.get("bboxes", [])
    box_labels = result.get("bboxes_labels", result.get("labels", []))

    print(f"  → {len(boxes_xyxy)} detections")
    for lbl, box in zip(box_labels, boxes_xyxy):
        print(f"     {str(lbl):35s}  box={[round(v) for v in box]}")

    if boxes_xyxy:
        break
    else:
        print("  → 0 detections, trying next task...")

if not boxes_xyxy:
    print("\nFlorence-2 found nothing. The model may not generalise to surgical needles.")
    raise SystemExit(1)

# ── 3c. SAM 2 refinement ─────────────────────────────────────────────────────
print(f"\nRunning SAM 2 on {len(boxes_xyxy)} boxes (device={SAM_DEVICE})...")
sam         = SAM("sam2_b.pt")
sam_results = sam(str(IMAGE_PATH), bboxes=boxes_xyxy, device=SAM_DEVICE)

if sam_results[0].masks is None:
    print("SAM 2 returned no masks.")
    raise SystemExit(1)

masks = sam_results[0].masks.data.cpu().numpy()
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
        lbl = str(box_labels[i]) if i < len(box_labels) else str(i + 1)
        cv2.putText(blended, lbl[:12], (cx - 8, cy + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

fig, axes = plt.subplots(1, 2, figsize=(18, 8))
axes[0].imshow(img);      axes[0].set_title("Original");                        axes[0].axis("off")
axes[1].imshow(blended);  axes[1].set_title(f"Florence-2 + SAM 2 — {len(masks)} instances"); axes[1].axis("off")

plt.tight_layout()
plt.savefig(str(OUT_PATH), dpi=150, bbox_inches="tight")
print(f"\nSaved → {OUT_PATH}")
plt.show()
