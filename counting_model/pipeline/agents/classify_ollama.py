"""
Ollama classify agent — local, free, no API key.
Recommended model: llama3.2-vision  (ollama pull llama3.2-vision)
"""
from __future__ import annotations
import io
import ollama
from PIL import Image

from ..protocols import SegmentResult

_PROMPT = (
    "Does this image contain surgical instruments "
    "(such as scissors, retractors, needle holders, forceps, "
    "or similar metallic surgical tools)? "
    "Reply with ONLY 'yes' or 'no'."
)


def _to_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class OllamaClassifyAgent:
    def __init__(
        self,
        model:    str = "llama3.2-vision",
        min_area: int = 3_000,
        host:     str = "http://localhost:11434",
    ):
        self.model    = model
        self.min_area = min_area
        self.client   = ollama.AsyncClient(host=host)

    async def classify(self, seg: SegmentResult) -> tuple[bool, str]:
        if seg.area < self.min_area:
            return False, f"skipped (area {seg.area} < {self.min_area})"

        response = await self.client.chat(
            model    = self.model,
            messages = [{
                "role":    "user",
                "content": _PROMPT,
                "images":  [_to_bytes(seg.crop)],
            }],
        )
        raw     = response.message.content.strip()
        is_tool = raw.lower().startswith("y")
        return is_tool, raw
