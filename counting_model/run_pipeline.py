"""
Surgical tool counting pipeline
================================
  python run_pipeline.py [IMAGE] [--backend BACKEND] [--count-backend BACKEND] [options]

Classify backends  (--backend)
--------------
  gpt4o   (default) GPT-4o classify + count.  Requires OPENAI_API_KEY.
  ollama             llama3.2-vision classify + count.  Requires ollama running.
                     Install: brew install ollama && ollama pull llama3.2-vision
  mock               SAM2 segments, fixed classifier (images 1,4,5,6 only).

Count backends  (--count-backend)
--------------
  same              Use whichever count model the --backend implies (default).
  peak-valley        Horizontal peak/valley analysis — no model, no API key.

Examples
--------
  # fully local, no API key:
  python run_pipeline.py --backend mock --count-backend peak-valley

  # SAM2 segments + Ollama classify + peak/valley count:
  python run_pipeline.py --backend ollama --count-backend peak-valley

  # SAM2 segments + GPT-4o classify + peak/valley count:
  OPENAI_API_KEY=sk-... python run_pipeline.py --count-backend peak-valley

Steps
-----
1. SAM 2 auto-mask segments the image into per-object crops (saved to disk).
2. Classify each crop: surgical tool or not?
3. Count instruments in each passing crop.
4. Sum all counts and report.

Classification and counting calls run concurrently via asyncio.
Log lines will interleave across images — each line shows the crop filename
so you can open outputs/pipeline_run/crops/seg_NNN.png to inspect it.
"""
from __future__ import annotations
import argparse, asyncio, os
from pathlib import Path

from pipeline.orchestrator import run_pipeline
from pipeline.protocols import SegmentAgent, ClassifyAgent, CountAgent
from pipeline.agents.segment_sam2       import SAM2SegmentAgent
from pipeline.agents.classify_gpt4o     import GPT4oClassifyAgent
from pipeline.agents.count_gpt4o        import GPT4oCountAgent
from pipeline.agents.classify_ollama    import OllamaClassifyAgent
from pipeline.agents.count_ollama       import OllamaCountAgent
from pipeline.agents.count_peak_valley  import PeakValleyCountAgent
from pipeline.agents.mock               import MockClassifyAgent, MockCountAgent, KEEP_INDICES


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SAM2 surgical tool counter")
    p.add_argument(
        "image",
        nargs   = "?",
        default = "raw_images/full_image.jpeg",
        help    = "Path to input image (default: raw_images/full_image.jpeg)",
    )
    p.add_argument(
        "--backend",
        choices = ["gpt4o", "ollama", "mock"],
        default = "gpt4o",
        help    = "Classify (and default count) backend (default: gpt4o)",
    )
    p.add_argument(
        "--count-backend",
        choices = ["same", "peak-valley"],
        default = "same",
        help    = "Override the count agent independently (default: same as --backend)",
    )

    # SAM2 options
    p.add_argument("--model-path", default="sam2_b.pt", help="SAM 2 checkpoint")
    p.add_argument("--min-area",   type=int, default=3_000,
                   help="Skip SAM crops smaller than this many pixels (default: 3000)")

    # GPT-4o options
    p.add_argument("--gpt-model", default="gpt-4o",
                   help="OpenAI model for classify + count (default: gpt-4o)")

    # Ollama options
    p.add_argument("--ollama-model", default="llama3.2-vision",
                   help="Ollama model name (default: llama3.2-vision)")
    p.add_argument("--ollama-host",  default="http://localhost:11434",
                   help="Ollama server URL (default: http://localhost:11434)")

    # Peak/valley options
    p.add_argument("--pv-passes",      type=int,   default=5,
                   help="Number of horizontal passes for peak/valley count (default: 5)")
    p.add_argument("--pv-sigma",       type=float, default=1.5,
                   help="Gaussian smoothing sigma for peak/valley (default: 1.5)")
    p.add_argument("--pv-prominence",  type=float, default=15.0,
                   help="Min peak prominence for peak/valley 0-255 (default: 15)")
    p.add_argument("--pv-distance",    type=int,   default=4,
                   help="Min px between peaks for peak/valley (default: 8)")

    p.add_argument("--out-dir", default="outputs/pipeline_run",
                   help="Directory for crops and results (default: outputs/pipeline_run)")
    return p.parse_args()


async def main() -> None:
    args = _parse()

    segment_agent:  SegmentAgent
    classify_agent: ClassifyAgent
    count_agent:    CountAgent

    # ── Classify + default count agent ───────────────────────────────────────
    if args.backend == "mock":
        print(f"[pipeline] [backend: mock]  [keeping images: {sorted(KEEP_INDICES)}]")
        segment_agent  = SAM2SegmentAgent(model_path=args.model_path)
        classify_agent = MockClassifyAgent()
        count_agent    = MockCountAgent()

    elif args.backend == "ollama":
        print(f"[pipeline] [backend: ollama]  [model: {args.ollama_model}]")
        segment_agent  = SAM2SegmentAgent(model_path=args.model_path)
        classify_agent = OllamaClassifyAgent(
            model=args.ollama_model, min_area=args.min_area, host=args.ollama_host)
        count_agent    = OllamaCountAgent(
            model=args.ollama_model, host=args.ollama_host)

    else:  # gpt4o
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit(
                "ERROR: OPENAI_API_KEY not set.\n"
                "Try:  --backend mock  or  --backend ollama"
            )
        print(f"[pipeline] [backend: gpt4o]  [model: {args.gpt_model}]")
        segment_agent  = SAM2SegmentAgent(model_path=args.model_path)
        classify_agent = GPT4oClassifyAgent(model=args.gpt_model, min_area=args.min_area)
        count_agent    = GPT4oCountAgent(model=args.gpt_model)

    # ── Override count agent if requested ────────────────────────────────────
    if args.count_backend == "peak-valley":
        print(
            f"[pipeline] [count-backend: peak-valley]  "
            f"[passes={args.pv_passes}  sigma={args.pv_sigma}  "
            f"prominence={args.pv_prominence}  distance={args.pv_distance}]"
        )
        count_agent = PeakValleyCountAgent(
            n_passes        = args.pv_passes,
            smoothing_sigma = args.pv_sigma,
            min_prominence  = args.pv_prominence,
            min_distance    = args.pv_distance,
        )

    print()
    await run_pipeline(
        image_path     = args.image,
        out_dir        = Path(args.out_dir),
        segment_agent  = segment_agent,
        classify_agent = classify_agent,
        count_agent    = count_agent,
    )


if __name__ == "__main__":
    asyncio.run(main())
