"""
Ollama counting agent — local, free, no API key.
Recommended model: llama3.2-vision  (ollama pull llama3.2-vision)
"""
from __future__ import annotations
import io, re
import ollama
from PIL import Image

from ..protocols import SegmentResult

_PROMPT = (
    "This image shows one or more surgical instruments. "
    "Count the total number of individual instruments visible. "
    "Reply with ONLY a single integer — no words, no punctuation."
)


def _to_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class OllamaCountAgent:
    def __init__(
        self,
        model: str = "llama3.2-vision",
        host:  str = "http://localhost:11434",
    ):
        self.model  = model
        self.client = ollama.AsyncClient(host=host)

    async def count(self, seg: SegmentResult) -> tuple[int, str]:
        response = await self.client.chat(
            model    = self.model,
            messages = [{
                "role":    "user",
                "content": _PROMPT,
                "images":  [_to_bytes(seg.crop)],
            }],
        )
        raw  = response.message.content.strip()
        nums = re.findall(r"\d+", raw)
        n    = int(nums[0]) if nums else 0
        return n, raw
