"""
GPT-4o counting agent: counts individual surgical instruments in a crop.
"""
from __future__ import annotations
import io, base64, re
from openai import AsyncOpenAI
from PIL import Image

from ..protocols import SegmentResult

_SYSTEM = (
    "You are a surgical instrument counting assistant. "
    "Answer with a single integer only."
)

_USER = (
    "This image shows a group of surgical instruments "
    "(scissors, retractors, needle holders, or similar). "
    "Count the total number of individual instruments visible. "
    "Reply with ONLY a single integer — no words, no punctuation."
)


def _encode(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class GPT4oCountAgent:
    def __init__(self, model: str = "gpt-4o"):
        self.client = AsyncOpenAI()
        self.model  = model

    async def count(self, segment: SegmentResult) -> tuple[int, str]:
        response = await self.client.chat.completions.create(
            model    = self.model,
            messages = [
                {"role": "system", "content": _SYSTEM},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _USER},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url":    f"data:image/png;base64,{_encode(segment.crop)}",
                                "detail": "high",
                            },
                        },
                    ],
                },
            ],
            max_tokens = 10,
        )
        raw  = response.choices[0].message.content.strip()
        nums = re.findall(r"\d+", raw)
        n    = int(nums[0]) if nums else 0
        return n, raw
