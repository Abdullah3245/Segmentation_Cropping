"""
SAM 2 automatic mask generator — segment-everything mode.
Tuning params mirror approach2_sam2_auto.py.
"""
from __future__ import annotations
import numpy as np
import torch
import cv2
from pathlib import Path
from PIL import Image

from ..protocols import SegmentResult


def _mask_iou_nms(masks: np.ndarray, iou_thresh: float) -> list[int]:
    """Greedy NMS on binary masks. Larger area = higher priority."""
    if len(masks) == 0:
        return []
    binary = masks > 0.5
    areas  = binary.sum(axis=(1, 2))
    order  = np.argsort(areas)[::-1]
    keep, suppressed = [], set()
    for i in order:
        if i in suppressed:
            continue
        keep.append(int(i))
        mi = binary[i]
        for j in order:
            if j in suppressed or j == i:
                continue
            mj    = binary[j]
            inter = (mi & mj).sum()
            union = (mi | mj).sum()
            if union > 0 and inter / union > iou_thresh:
                suppressed.add(int(j))
    return keep


class SAM2SegmentAgent:
    def __init__(
        self,
        model_path: str = "sam2_b.pt",
        imgsz: int = 1024,
        iou_nms_thresh: float = 0.40,
        points_stride: int = 16,
        conf_thres: float = 0.70,
        stability_score_thresh: float = 0.85,
        crop_nms_thresh: float = 0.50,
        crop_pad: int = 8,
    ):
        self.model_path             = model_path
        self.imgsz                  = imgsz
        self.iou_nms_thresh         = iou_nms_thresh
        self.points_stride          = points_stride
        self.conf_thres             = conf_thres
        self.stability_score_thresh = stability_score_thresh
        self.crop_nms_thresh        = crop_nms_thresh
        self.crop_pad               = crop_pad

    def segment(self, image_path: str, out_dir: Path) -> list[SegmentResult]:
        from ultralytics import SAM
        from ultralytics.models.sam.predict import SAM2Predictor as _SAM2P

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"[segmentation] [device: {device}]  [model: {self.model_path}]")

        # Inject tuned generate() params via monkeypatch (same trick as approach2)
        _orig = _SAM2P.generate
        params = dict(
            points_stride          = self.points_stride,
            conf_thres             = self.conf_thres,
            stability_score_thresh = self.stability_score_thresh,
            crop_nms_thresh        = self.crop_nms_thresh,
        )

        def _tuned(self_inner, im, **kwargs):
            return _orig(self_inner, im, **params, **kwargs)

        _SAM2P.generate = _tuned
        sam     = SAM(self.model_path)
        results = sam(str(image_path), device=device, imgsz=self.imgsz)
        _SAM2P.generate = _orig

        img  = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]

        if results[0].masks is None:
            print("[segmentation] [warning] no masks returned")
            return []

        raw_masks = results[0].masks.data.cpu().numpy()
        print(f"[segmentation] [raw masks: {len(raw_masks)}]")

        keep_idx = _mask_iou_nms(raw_masks, self.iou_nms_thresh)
        masks    = raw_masks[keep_idx]
        print(f"[segmentation] [after NMS (iou>{self.iou_nms_thresh}): {len(masks)} masks]")

        segments: list[SegmentResult] = []
        pad = self.crop_pad

        for mask in masks:
            binary = mask > 0.5
            area   = int(binary.sum())
            ys, xs = np.where(binary)
            if len(xs) == 0:
                continue

            x1c = max(0, int(xs.min()) - pad)
            y1c = max(0, int(ys.min()) - pad)
            x2c = min(W, int(xs.max()) + pad)
            y2c = min(H, int(ys.max()) + pad)

            crop      = img[y1c:y2c, x1c:x2c].copy()
            mask_crop = binary[y1c:y2c, x1c:x2c]
            dimmed    = (crop * 0.25).astype(np.uint8)
            # foreground lit, background dimmed — same visual as approach2 grid
            result    = np.where(mask_crop[:, :, None], crop, dimmed)

            segments.append(SegmentResult(
                idx       = 0,            # assigned after sorting
                crop      = Image.fromarray(result),
                crop_path = Path(""),     # assigned after sorting
                area      = area,
            ))

        # Sort largest-first (consistent with approach2)
        segments.sort(key=lambda s: s.area, reverse=True)

        crops_dir = out_dir / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)

        for i, seg in enumerate(segments):
            seg.idx       = i
            seg.crop_path = crops_dir / f"seg_{i + 1:03d}.png"
            seg.crop.save(str(seg.crop_path))

        print(f"[segmentation] [crops saved → {crops_dir}/]")
        return segments
