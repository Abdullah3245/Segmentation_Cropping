# Surgical Tool Counting Pipeline

Counts surgical instruments in an image using a three-stage pipeline:

1. **Segment** — SAM 2 auto-mask splits the image into per-object crops (saved to `outputs/pipeline_run/crops/`)
2. **Classify** — an agent decides whether each crop contains surgical tools
3. **Count** — an agent counts the instruments in each passing crop
4. **Sum** — all counts are added and reported

Classify and count calls run concurrently — log lines interleave across images in real time.

---

## Setup

```bash
cd /Users/home/Segmentation_Cropping
source .venv/bin/activate
cd counting_model
```

---

## Commands

### Grid crop + peak/valley

No models, no API key. Tiles the image into a 3×3 grid, classifies corner
cells as non-tool, and counts via horizontal peak/valley analysis.

```bash
python3 run_pipeline.py --backend mock --count-backend peak-valley
```

### Ollama + peak/valley

Local vision model (llama3.2-vision) classifies each SAM2 crop; peak/valley
analysis counts. No API key needed.

```bash
python3 run_pipeline.py --backend ollama --count-backend peak-valley
```

### Ollama + Ollama

Local vision model handles both classification and counting.

```bash
python3 run_pipeline.py --backend ollama
```

### GPT-4o + GPT-4o

GPT-4o handles both classification and counting.

```bash
OPENAI_API_KEY=sk-... python3 run_pipeline.py --backend gpt4o
```

---

## Ollama setup

```bash
brew install ollama
ollama pull llama3.2-vision
```

---

## All options

```
usage: run_pipeline.py [IMAGE] [--backend BACKEND] [--count-backend BACKEND] [options]

positional:
  IMAGE                     Input image (default: raw_images/full_image.jpeg)

backends:
  --backend     gpt4o       GPT-4o classify + count (requires OPENAI_API_KEY)
                ollama       llama3.2-vision classify + count
                mock         3×3 grid tile, no models

  --count-backend  same     Use whichever count the --backend implies (default)
                   peak-valley  Horizontal peak/valley analysis, no model needed

SAM2:
  --model-path PATH         SAM 2 checkpoint (default: sam2_b.pt)
  --min-area   N            Skip crops smaller than N pixels (default: 3000)

GPT-4o:
  --gpt-model  NAME         OpenAI model (default: gpt-4o)

Ollama:
  --ollama-model NAME       Ollama model (default: llama3.2-vision)
  --ollama-host  URL        Ollama server (default: http://localhost:11434)

Mock:
  --mock-grid  N            Grid size N×N (default: 3)

Peak/valley:
  --pv-passes     N         Horizontal scan lines (default: 5)
  --pv-sigma      F         Gaussian smoothing sigma (default: 1.5)
  --pv-prominence F         Min peak prominence 0-255 (default: 15.0)
  --pv-distance   N         Min pixels between peaks (default: 8)

Output:
  --out-dir   PATH          Output directory (default: outputs/pipeline_run)
```

## Example Output

```bash
((.venv) ) ist-00288:counting_model home$ python3 run_pipeline.py --backend mock --count-backend peak-valley
[pipeline] [backend: mock]  [keeping images: [1, 4, 5, 6]]
[pipeline] [count-backend: peak-valley]  [passes=5  sigma=1.5  prominence=15.0  distance=4]


[segmentation] [start] [raw_images/full_image.jpeg]
[segmentation] [device: mps]  [model: sam2_b.pt]

image 1/1 /Users/home/Segmentation_Cropping/counting_model/raw_images/full_image.jpeg: 1024x1024 1 0, 1 1, 1 2, 1 3, 1 4, 1 5, 1 6, 1 7, 1 8, 1 9, 1 10, 1 11, 1 12, 1 13, 5097.1ms
Speed: 162.0ms preprocess, 5097.1ms inference, 57.5ms postprocess per image at shape (1, 3, 1024, 1024)
[segmentation] [raw masks: 14]
[segmentation] [after NMS (iou>0.4): 9 masks]
[segmentation] [crops saved → outputs/pipeline_run/crops/]
[segmentation] [done]  [9 segments → outputs/pipeline_run/]

[image 1/9 | seg_001.png] [agent call] [classify]
[image 2/9 | seg_002.png] [agent call] [classify]
[image 3/9 | seg_003.png] [agent call] [classify]
[image 4/9 | seg_004.png] [agent call] [classify]
[image 5/9 | seg_005.png] [agent call] [classify]
[image 6/9 | seg_006.png] [agent call] [classify]
[image 7/9 | seg_007.png] [agent call] [classify]
[image 8/9 | seg_008.png] [agent call] [classify]
[image 9/9 | seg_009.png] [agent call] [classify]
[image 1/9 | seg_001.png] [agent output] [yes]  ← 'yes [mock — keeping image 1]'
[image 1/9 | seg_001.png] [agent call] [count]
[image 2/9 | seg_002.png] [agent output] [no]  ← 'no [mock — skipping image 2]'
[image 3/9 | seg_003.png] [agent output] [no]  ← 'no [mock — skipping image 3]'
[image 4/9 | seg_004.png] [agent output] [yes]  ← 'yes [mock — keeping image 4]'
[image 4/9 | seg_004.png] [agent call] [count]
[image 5/9 | seg_005.png] [agent output] [yes]  ← 'yes [mock — keeping image 5]'
[image 5/9 | seg_005.png] [agent call] [count]
[image 6/9 | seg_006.png] [agent output] [yes]  ← 'yes [mock — keeping image 6]'
[image 6/9 | seg_006.png] [agent call] [count]
[image 7/9 | seg_007.png] [agent output] [no]  ← 'no [mock — skipping image 7]'
[image 8/9 | seg_008.png] [agent output] [no]  ← 'no [mock — skipping image 8]'
[image 9/9 | seg_009.png] [agent output] [no]  ← 'no [mock — skipping image 9]'
[image 1/9 | seg_001.png] [agent output] [41]  ← 'rows=[103, 155, 207, 258, 310]  counts=[37, 48, 47, 46, 29]  avg=41.40  → 41'
[image 4/9 | seg_004.png] [agent output] [28]  ← 'rows=[71, 107, 143, 178, 214]  counts=[13, 33, 33, 31, 31]  avg=28.20  → 28'
[image 5/9 | seg_005.png] [agent output] [23]  ← 'rows=[94, 141, 188, 235, 282]  counts=[18, 28, 27, 29, 13]  avg=23.00  → 23'
[image 6/9 | seg_006.png] [agent output] [13]  ← 'rows=[69, 104, 139, 174, 209]  counts=[6, 13, 14, 14, 16]  avg=12.60  → 13'

────────────────────────────────────────────────────────────
[pipeline] [done]
  [image 1/9 | seg_001.png]  →  41 tools
  [image 4/9 | seg_004.png]  →  28 tools
  [image 5/9 | seg_005.png]  →  23 tools
  [image 6/9 | seg_006.png]  →  13 tools
  ──────────────────────────────
  TOTAL: 105 surgical tools
────────────────────────────────────────────────────────────
```
