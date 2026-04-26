"""
Async orchestrator: runs classify + count concurrently across all segments.

Log format (interleaved when running async):
  [image 3/9 | crops/seg_003.png] [agent call] [classify]
  [image 3/9 | crops/seg_003.png] [agent output] [yes]
  [image 3/9 | crops/seg_003.png] [agent call] [count]
  [image 3/9 | crops/seg_003.png] [agent output] [14]
"""
from __future__ import annotations
import asyncio, shutil
from pathlib import Path

from .protocols import SegmentAgent, ClassifyAgent, CountAgent, SegmentResult


def _tag(seg: SegmentResult, total: int) -> str:
    return f"[image {seg.idx + 1}/{total} | {seg.crop_path.name}]"


async def _process_one(
    seg: SegmentResult,
    total: int,
    classify_agent: ClassifyAgent,
    count_agent: CountAgent,
) -> int:
    tag = _tag(seg, total)

    print(f"{tag} [agent call] [classify]")
    is_tool, classify_raw = await classify_agent.classify(seg)
    label = "yes" if is_tool else "no"
    print(f"{tag} [agent output] [{label}]  ← {classify_raw!r}")

    if not is_tool:
        return 0

    print(f"{tag} [agent call] [count]")
    n, count_raw = await count_agent.count(seg)
    print(f"{tag} [agent output] [{n}]  ← {count_raw!r}")
    return n


async def run_pipeline(
    image_path: str,
    out_dir: Path,
    segment_agent: SegmentAgent,
    classify_agent: ClassifyAgent,
    count_agent: CountAgent,
) -> int:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    print(f"\n[segmentation] [start] [{image_path}]")
    segments = segment_agent.segment(image_path, out_dir)
    total = len(segments)
    print(f"[segmentation] [done]  [{total} segments → {out_dir}/]\n")

    if total == 0:
        print("[pipeline] [done] [0 segments produced — nothing to count]")
        return 0

    tasks = [
        _process_one(seg, total, classify_agent, count_agent)
        for seg in segments
    ]
    counts = await asyncio.gather(*tasks)

    grand_total = sum(counts)
    contributing = [(seg, c) for seg, c in zip(segments, counts) if c > 0]

    print(f"\n{'─' * 60}")
    print(f"[pipeline] [done]")
    for seg, c in contributing:
        print(f"  {_tag(seg, total)}  →  {c} tools")
    print(f"  {'─' * 30}")
    print(f"  TOTAL: {grand_total} surgical tools")
    print(f"{'─' * 60}\n")

    return grand_total
