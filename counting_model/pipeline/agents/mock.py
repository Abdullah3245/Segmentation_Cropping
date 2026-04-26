"""
Mock agents for testing the pipeline without any API key.
SAM2 handles segmentation; these stubs replace the classify/count agents.
"""
from __future__ import annotations
import asyncio

from ..protocols import SegmentResult

# 1-based image indices to pass through as "surgical tool" — all others → no
KEEP_INDICES = {1, 4, 5, 6}


class MockClassifyAgent:
    """Passes only the segments at the fixed 1-based indices in KEEP_INDICES."""
    async def classify(self, seg: SegmentResult) -> tuple[bool, str]:
        await asyncio.sleep(0)
        one_based = seg.idx + 1
        if one_based in KEEP_INDICES:
            return True, f"yes [mock — keeping image {one_based}]"
        return False, f"no [mock — skipping image {one_based}]"


class MockCountAgent:
    """Placeholder — not used when --count-backend peak-valley is set."""
    async def count(self, seg: SegmentResult) -> tuple[int, str]:
        raise NotImplementedError("MockCountAgent is a placeholder; use --count-backend peak-valley")
