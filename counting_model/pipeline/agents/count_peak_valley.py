"""
Peak/valley counting agent — no model, no API key, fully local.

Makes N horizontal passes through the crop at evenly-spaced vertical
positions.  Each pass extracts the grayscale intensity profile along that
row, smooths it, then counts brightness peaks (bright = metallic tool,
dark = gap or dimmed background).  The final count is the average across
all passes, rounded to the nearest integer.

The SAM2 crops already have the background dimmed to 25%, so peaks in
the intensity profile correspond cleanly to foreground tool shafts.
"""
from __future__ import annotations
import asyncio
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from ..protocols import SegmentResult


class PeakValleyCountAgent:
    def __init__(
        self,
        n_passes:        int   = 5,
        smoothing_sigma: float = 1.5,
        min_prominence:  float = 15.0,
        min_distance:    int   = 8,
        pass_range:      tuple[float, float] = (0.25, 0.75),
    ):
        """
        n_passes        Number of horizontal scan lines.
        smoothing_sigma Gaussian sigma applied before peak detection (pixels).
        min_prominence  Minimum peak prominence to count as a tool (0–255 scale).
        min_distance    Minimum horizontal gap between peaks (pixels).
        pass_range      (lo, hi) as fractions of image height — avoids the very
                        top (handles/clasps cluster) and very bottom (splayed tips).
        """
        self.n_passes        = n_passes
        self.smoothing_sigma = smoothing_sigma
        self.min_prominence  = min_prominence
        self.min_distance    = min_distance
        self.pass_range      = pass_range

    async def count(self, seg: SegmentResult) -> tuple[int, str]:
        # Yield once so concurrent tasks stay interleaved during the CPU work
        await asyncio.sleep(0)

        gray    = np.array(seg.crop.convert("L"), dtype=np.float32)
        H, W    = gray.shape
        lo, hi  = self.pass_range

        # Row indices for each pass
        ys = [
            int(H * t)
            for t in np.linspace(lo, hi, self.n_passes)
        ]

        pass_counts: list[int] = []
        for y in ys:
            y = min(y, H - 1)
            row      = gray[y, :]
            smoothed = gaussian_filter1d(row, sigma=self.smoothing_sigma)
            peaks, _ = find_peaks(
                smoothed,
                prominence = self.min_prominence,
                distance   = self.min_distance,
            )
            pass_counts.append(len(peaks))

        avg = float(np.mean(pass_counts))
        n   = max(0, round(avg))

        detail = (
            f"rows={ys}  "
            f"counts={pass_counts}  "
            f"avg={avg:.2f}  "
            f"→ {n}"
        )
        return n, detail
