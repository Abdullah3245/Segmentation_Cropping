"""
Shared dataclasses and Protocol interfaces.
Inject any conforming implementation into run_pipeline() — the orchestrator
never imports a concrete agent directly.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable
from PIL import Image


@dataclass
class SegmentResult:
    idx: int          # 0-based position in area-sorted list
    crop: Image.Image # masked crop: foreground lit, background dimmed
    crop_path: Path   # saved PNG on disk — shown in logs so user can inspect
    area: int         # foreground pixel count


@runtime_checkable
class SegmentAgent(Protocol):
    def segment(self, image_path: str, out_dir: Path) -> list[SegmentResult]: ...


@runtime_checkable
class ClassifyAgent(Protocol):
    async def classify(self, segment: SegmentResult) -> tuple[bool, str]:
        """Return (is_surgical_tool, raw_response_text)."""
        ...


@runtime_checkable
class CountAgent(Protocol):
    async def count(self, segment: SegmentResult) -> tuple[int, str]:
        """Return (count, raw_response_text)."""
        ...
