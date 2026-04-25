"""
Zero-shot needle counting via GPT-4o (or any OpenAI-compatible VLM).
Requires: OPENAI_API_KEY environment variable.

Also demonstrates SAM 2 auto-mask counting (no API key needed).
"""
import io, os, base64, re, tempfile
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

DATA_DIR = Path("./segmented_images")

def parse_label(path: Path) -> int:
    return int(path.stem.split(".")[1])

def autocrop(img: Image.Image, pad: int = 12) -> Image.Image:
    """Crop out the plain background, leaving just the needle bundle."""
    import numpy as np
    gray = np.array(img.convert("L"))
    fg   = (gray > 15) & (gray < 240)
    rows = np.any(fg, axis=1)
    cols = np.any(fg, axis=0)
    if not rows.any():
        return img
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    H, W   = gray.shape
    r0 = max(0, r0 - pad);  r1 = min(H, r1 + pad)
    c0 = max(0, c0 - pad);  c1 = min(W, c1 + pad)
    return img.crop((c0, r0, c1, r1))

def encode_pil(img: Image.Image) -> str:
    """Encode a PIL image to base64 PNG."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

# ── Method A: GPT-4o ─────────────────────────────────────────────────────────
def count_with_gpt4o(paths: list[Path]) -> list[int]:
    from openai import OpenAI
    client = OpenAI()
    preds  = []
    for path in paths:
        cropped = autocrop(Image.open(path).convert("RGB"))
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": (
                        "This image shows a bundle of surgical suture needles "
                        "on a plain background. Count the individual needles "
                        "visible in the bundle. Reply with ONLY a single integer."
                    )},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{encode_pil(cropped)}",
                                   "detail": "high"}},
                ],
            }],
            max_tokens=10,
        )
        raw  = response.choices[0].message.content.strip()
        nums = re.findall(r"\d+", raw)
        pred = int(nums[0]) if nums else -1
        print(f"  {path.name:20s}  true={parse_label(path):2d}  gpt4o={pred:2d}")
        preds.append(pred)
    return preds

# ── Method B: SAM 2 auto-mask count (no API key) ─────────────────────────────
def count_with_sam2(paths: list[Path]) -> list[int]:
    import torch
    from ultralytics import SAM
    from ultralytics.models.sam.predict import SAM2Predictor as _SAM2P

    DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
    sam    = SAM("sam2_b.pt")

    _orig = _SAM2P.generate
    def _tuned(self, im, **kw):
        return _orig(self, im, points_stride=8, conf_thres=0.60,
                     stability_score_thresh=0.80, crop_nms_thresh=0.45, **kw)
    _SAM2P.generate = _tuned

    preds = []
    for path in paths:
        cropped = autocrop(Image.open(path).convert("RGB"))
        # SAM requires a file path, so write the crop to a temp file
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
        cropped.save(tmp_path)
        try:
            results = sam(tmp_path, device=DEVICE, imgsz=640)
        finally:
            os.unlink(tmp_path)
        _SAM2P.generate = _orig   # restore after first call sets up predictor
        n_masks = len(results[0].masks) if results[0].masks is not None else 0
        # The background is always one of the largest masks — subtract 1
        pred    = max(1, n_masks - 1)
        print(f"  {path.name:20s}  true={parse_label(path):2d}  sam2={pred:2d}  (raw={n_masks})")
        preds.append(pred)

    return preds

# ── Evaluate ──────────────────────────────────────────────────────────────────
def evaluate(method_name, true_counts, pred_counts):
    errors   = [abs(t - p) for t, p in zip(true_counts, pred_counts)]
    mae      = np.mean(errors)
    within1  = np.mean([e <= 1 for e in errors]) * 100
    print(f"\n── {method_name} ──────────────────────────────────")
    print(f"  MAE         : {mae:.2f}")
    print(f"  Within ±1   : {within1:.0f}%")
    print(f"  Exact match : {np.mean([e == 0 for e in errors])*100:.0f}%")
    return errors

# ── Main ──────────────────────────────────────────────────────────────────────
all_paths   = sorted(DATA_DIR.glob("*.*.*"))
true_counts = [parse_label(p) for p in all_paths]

results = {}

# SAM 2 (always available)
print("Running SAM 2 zero-shot counting...")
sam_preds     = count_with_sam2(all_paths)
sam_errors    = evaluate("SAM 2 auto-mask", true_counts, sam_preds)
results["SAM 2"] = (sam_preds, sam_errors)

# GPT-4o (needs API key)
if os.environ.get("OPENAI_API_KEY"):
    print("\nRunning GPT-4o zero-shot counting...")
    gpt_preds  = count_with_gpt4o(all_paths)
    gpt_errors = evaluate("GPT-4o", true_counts, gpt_preds)
    results["GPT-4o"] = (gpt_preds, gpt_errors)
else:
    print("\nSet OPENAI_API_KEY to also run GPT-4o.")

# ── Plot ──────────────────────────────────────────────────────────────────────
n_methods = len(results)
fig, axes = plt.subplots(1, n_methods, figsize=(7 * n_methods, 5))
if n_methods == 1:
    axes = [axes]

for ax, (name, (preds, errors)) in zip(axes, results.items()):
    mae = np.mean(errors)
    ax.scatter(true_counts, preds, zorder=3, s=60)
    lim = [0, max(max(true_counts), max(preds)) + 1]
    ax.plot(lim, lim, "r--", label="perfect")
    ax.set_xlabel("True count"); ax.set_ylabel("Predicted count")
    ax.set_title(f"{name} — MAE={mae:.2f}")
    ax.legend(); ax.grid(True, alpha=0.3)

plt.tight_layout()
out = Path("./outputs/count_model/zeroshot_results.jpg")
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(str(out), dpi=150, bbox_inches="tight")
print(f"\nSaved → {out}")
plt.show()
