"""
GPT-4o classifier: decides whether a SAM2 crop contains surgical tools.
Small segments are fast-rejected before any API call.
"""
from __future__ import annotations
import io, base64
from openai import AsyncOpenAI
from PIL import Image

from ..protocols import SegmentResult

_SYSTEM = (
    "You are a surgical instrument identification assistant. "
    "Answer with a single word only."
)

_USER = (
    "Does this image show one or more surgical instruments "
    "(e.g. scissors, retractors, needle holders, forceps, or similar "
    "metallic surgical tools)? Reply with ONLY 'yes' or 'no'."
)


def _encode(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class GPT4oClassifyAgent:
    def __init__(self, model: str = "gpt-4o", min_area: int = 3_000):
        self.client   = AsyncOpenAI()
        self.model    = model
        self.min_area = min_area

    async def classify(self, segment: SegmentResult) -> tuple[bool, str]:
        # Skip obviously tiny / background segments without spending an API call
        if segment.area < self.min_area:
            return False, f"skipped (area {segment.area} < {self.min_area})"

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
                                "detail": "low",
                            },
                        },
                    ],
                },
            ],
            max_tokens = 5,
        )
        raw     = response.choices[0].message.content.strip()
        is_tool = raw.lower().startswith("y")
        return is_tool, raw
