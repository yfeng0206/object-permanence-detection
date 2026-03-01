# Object Permanence Detection

A video analysis pipeline that detects **object permanence anomalies** — physically impossible events like a red ball going into a cup but a yellow ball coming out, or objects appearing from empty containers.

The pipeline tracks objects through occlusion, containment, and disappearance using **SAM2** for mask propagation, **RT-DETR** for detection, and **DINOv2** for re-identification, then generates a narrative event log that an LLM evaluates for violations of object permanence.

## Demo

Sample output on `cgt_frames_0002.mp4` (308 frames, 640x480 @ 30fps) — 10 objects tracked with SAM2 mask overlays, bounding boxes, and event annotations:

https://github.com/yfeng0206/object-permanence-detection/raw/main/sample_output/output.mp4

> The annotated video shows color-coded SAM2 masks for each tracked object (cup, knife, fork, spoon, bowl, potted plant, person, sports ball, dining table). Events like `TrackBorn`, `TrackLost`, `TrackReappeared`, and `TrackTerminated` are logged as objects appear, get occluded, reappear, or exit the frame. A narrative event log and per-object descriptions are generated automatically.

### Sample Frame

![Sample annotated frame](sample_output/frames/frame_0000.png)

### Sample Object Crop

![Sports ball crop](sample_output/objects/obj_012_sports_ball/frame_0085.png)

## Pipeline Architecture

```
Video Frames
     │
     ▼
┌─────────────────────────────────────┐
│  Phase 1: AMG Seeding (frame 0)    │  SAM2 automatic mask generation
│  Phase 2: RT-DETR Detection Sweep  │  Detect objects on every frame
│  Phase 3: Validation & Filtering   │  Match AMG masks ↔ RT-DETR boxes
│  Phase 4a: SAM2 Pass 1             │  Propagate AMG seeds through video
│  Phase 4b: Build AMG Galleries    │  DINOv2 embeddings for AMG objects
│  Phase 4c: Iterative Discovery    │  Discover → track → merge, one at a time
│  Phase 5: Frame Processing         │  Drift detection + event generation
│  Phase 6: Post-Hoc Merge          │  Temporal exclusivity safety net
└─────────────────────────────────────┘
     │
     ▼
Outputs: tracked video, event log, narrative log, per-object galleries, event clips
```

### Key Features

- **SAM2 mask tracking** — pixel-level object segmentation propagated through every frame
- **RT-DETR object detection** — validates AMG seeds, discovers new mid-video objects
- **DINOv2 re-identification** — multi-frame gallery embedding with EMA prototypes
- **Disappearance classification** — categorizes events as `ExitedFrame`, `ContainedLikely`, `CoveredBy`, `CarriedLikely`, `OccludedLikely`
- **Narrative event log** — natural language descriptions of all events ("the sports ball was likely placed into the cup")
- **Per-object descriptions** — auto-generated markdown profiles with color, shape, size, and lifecycle
- **Drift detection** — removes SAM2 masks that drift to background
- **Temporal merge** — deduplicates same-class tracks with multi-frame gallery comparison
- **Per-object galleries** — crops, masks, embeddings, and text descriptions for each tracked object
- **Event clips** — short MP4 clips for each birth/loss/reappearance/termination event

## Sample Results

On the included sample video (`cgt_frames_0002.mp4`, 308 frames, 640x480 @ 30fps):

| Metric | Value |
|--------|-------|
| Objects tracked | 10 |
| Object classes | cup (x2), knife, potted plant, bowl, fork, spoon, person, sports ball, dining table |
| Seeds from AMG | 7 |
| Seeds from RT-DETR | 3 (discovered mid-video) |
| Events detected | 24 (10 born, 3 lost, 2 reappeared, 9 terminated) |
| Disappearance reasons | ExitedFrame (1), ContainedLikely (2) |
| Duplicate tracks | 0 |

### Disappearance Events Detected

- **Person** (frame 101): `ExitedFrame` — hand moved out of view, moving upward and to the right
- **Sports ball** (frame 126): `ContainedLikely` — placed into the cup (track #0)
- **Sports ball** (frame 303): `ContainedLikely` — placed into the cup (track #9)

### Reappearance Events

- **Person** (frame 104): reappeared after 3 frames, previously exited frame
- **Sports ball** (frame 255): reappeared after 129 frames, previously contained in cup

### Narrative Event Log

The pipeline generates a human-readable narrative log (`event_log_narrative.txt`) that describes events in natural language:

```
at 2.8s (frame 84): A small, rectangular, brown sports ball (track #12) appeared in the scene.
at 4.2s (frame 126): the small, rectangular, brown sports ball (track #12) was likely placed into
  the medium, rectangular, teal cup (track #0).
at 8.5s (frame 255): the small, rectangular, brown sports ball (track #12) reappeared, after 129
  frames, previously contained in the medium, rectangular, teal cup (track #0).
```

### Per-Object Description

Each tracked object gets an auto-generated markdown description (`objects/obj_*/description.txt`):

```markdown
# Object #12: A small, rectangular, brown sports ball

## Appearance
- **Primary color**: brown
- **Colors**: brown (69%), tan (31%)
- **Shape**: rectangular (circularity=0.69, solidity=0.90)
- **Size**: small (2016 px)

## Lifecycle
- **First seen**: frame 84
- **Last seen**: frame 288
- **Final state**: LOST
- **Disappearance**: ContainedLikely — caused by the light gray cup (track #9)
```

A structured `description.json` is also saved alongside for programmatic access.

## Setup

### Prerequisites

- Python 3.10+
- PyTorch 2.0+ (CUDA recommended for speed; CPU works but is slow)

### Installation

```bash
git clone https://github.com/yfeng0206/object-permanence-detection.git
cd object-permanence-detection

pip install -r requirements.txt
```

### Download Model Weights

You need two model files in the `models/` directory:

1. **SAM2 checkpoint** (~149 MB):
   ```bash
   # Download sam2.1_hiera_tiny.pt from Facebook Research
   wget -P models/ https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
   ```

2. **RT-DETR-X** (~130 MB):
   ```bash
   # Downloads automatically on first run via ultralytics, or manually:
   wget -P models/ https://github.com/ultralytics/assets/releases/download/v8.2.0/rtdetr-x.pt
   ```

3. **DINOv2** — downloaded automatically via `torch.hub` on first run (~85 MB, cached in `~/.cache/torch/hub/`).

### Add Your Videos

Place MP4 video files in `data/videos/`:

```
data/videos/
├── cgt_frames_0002.mp4    # included sample
└── your_video.mp4         # add your own
```

## Usage

### Quick Test (50 frames)

```bash
python -m src.test_pipeline
```

### Full Test (all frames)

```bash
python -m src.test_pipeline --full
```

### Run on a Video

```bash
# Default sample video, all frames
python -m src.run

# Custom video
python -m src.run --video your_video.mp4

# Limit frames
python -m src.run --max-frames 100

# Use GPU (recommended)
python -m src.run --device cuda

# Adjust detection stride (faster but may miss objects)
python -m src.run --det-stride 5
```

### GPU vs CPU Performance

| Device | 308 frames | Per frame |
|--------|-----------|-----------|
| CPU (i7) | ~4 hours | ~50s |
| RTX 3070 | ~20 min | ~4s |
| RTX 4090 | ~8 min | ~1.5s |

GPU is **strongly recommended**. The bottleneck is SAM2 mask propagation, which is 10-20x faster on GPU.

## Output Structure

Each run creates a timestamped folder in `outputs/`:

```
outputs/20260228_pipeline/
├── output.mp4                  # Annotated video with mask overlays
├── pipeline_results.json       # Full results (tracks, events, config)
├── event_log.jsonl             # One event per line (for streaming)
├── event_log_narrative.txt     # Human-readable narrative event log
├── frames/
│   └── frame_0000.png          # Sampled annotated frames
├── events/
│   ├── frame0000_TrackBorn_t0_cup.mp4
│   ├── frame0101_TrackLost_t11_person_ExitedFrame.mp4
│   └── ...                     # 2-second clips per event
└── objects/
    ├── obj_000_cup/
    │   ├── description.txt     # Markdown object description
    │   ├── description.json    # Structured object metadata
    │   ├── embedding.npy       # DINOv2 prototype (384-D)
    │   ├── embedding_history.npy
    │   ├── frame_0000.png      # Cropped appearances
    │   └── frame_0000_masked.png
    ├── obj_012_sports_ball/
    └── ...
```

### Event Log Format

Each line in `event_log.jsonl` is a JSON object:

```json
{"event": "TrackBorn", "frame": 0, "track_id": 0, "class": "cup"}
{"event": "TrackLost", "frame": 126, "track_id": 12, "class": "sports ball", "reason": "ContainedLikely", "other_track_id": 0, "details": {"last_bbox": [421, 124, 469, 141], "velocity": [-2.75, 3.25], "color": [163, 79, 75], "size": "small", "other_track_id": 0, "other_class": "cup"}}
{"event": "TrackReappeared", "frame": 255, "track_id": 12, "class": "sports ball", "other_track_id": 0, "details": {"lost_at": 126, "gap_frames": 129, "disappearance_reason": "ContainedLikely", "disappearance_other_id": 0, "disappearance_other_class": "cup"}}
{"event": "TrackTerminated", "frame": 307, "track_id": 0, "class": "cup"}
```

## Configuration

All parameters are in `src/config.py`. Key settings:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `device` | `"cpu"` | `"cpu"` or `"cuda"` |
| `det_stride` | `1` | RT-DETR runs every N frames |
| `det_confirm_frames` | `15` | Frames needed to confirm new object |
| `reid_embed_thresh` | `0.6` | DINOv2 similarity threshold for re-ID |
| `missing_thresh_frames` | `15` | Frames before declaring track "lost" |
| `drift_sim_thresh` | `0.30` | SAM2 drift detection threshold |
| `drift_check_stride` | `10` | Check drift every N frames |

## Project Structure

```
object-permanence-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── data/videos/          # Input videos
├── models/               # Model weights (gitignored)
├── outputs/              # Pipeline outputs (gitignored)
├── prompts/              # LLM evaluation prompts
│   └── object_permanence_eval.txt
├── sample_output/        # Pre-computed sample results
│   ├── output.mp4
│   ├── pipeline_results.json
│   ├── event_log.jsonl
│   ├── event_log_narrative.txt
│   ├── frames/
│   ├── events/
│   └── objects/
└── src/                  # Pipeline source code
    ├── __init__.py
    ├── config.py          # All configuration parameters
    ├── pipeline.py        # Main orchestration (6 phases, iterative discovery)
    ├── detector.py        # RT-DETR wrapper + object discovery (early stopping)
    ├── embedder.py        # DINOv2 embeddings + appearance
    ├── event_engine.py    # WMOT-style event classification
    ├── visualizer.py      # Annotation + mask overlay
    ├── narrative.py       # Natural language event log + object descriptions
    ├── data_types.py      # TrackRecord, EventRecord, enums
    ├── run.py             # CLI entry point
    └── test_pipeline.py   # End-to-end test suite
```

## LLM Evaluation: Object Permanence Violation Detection

The narrative event log is designed to be fed directly to an LLM to detect **object permanence violations** — events that are physically impossible, such as a red ball going into a cup but a yellow ball coming out.

A few-shot evaluation prompt is included at `prompts/object_permanence_eval.txt`. To use it:

```bash
# Concatenate the prompt with your narrative log and send to an LLM
cat prompts/object_permanence_eval.txt sample_output/event_log_narrative.txt
```

The prompt instructs the LLM to check for four types of violations:

| Violation Type | Example | Severity |
|---------------|---------|----------|
| `identity_mismatch` | Red ball goes into cup, blue ball comes out | error |
| `unexplained_appearance` | Object appears from a container nothing was placed into | error |
| `unexplained_disappearance` | Object goes into container and never comes back | warning |
| `impossible_event` | Object in two places at once | error |

If all events are physically consistent, the LLM reports `PASS`.

For the sample video, the expected result is PASS — the sports ball goes into a cup, and the same sports ball comes back out of that same cup.

## How It Works

### Phase 1-3: Seeding
SAM2's Automatic Mask Generator (AMG) segments frame 0 into candidate objects. Each mask is validated against RT-DETR detections — masks that don't overlap any detected object (IoU > 0.5) are discarded as background.

### Phase 4: Iterative SAM2 Tracking
- **Pass 1**: Propagate AMG seeds through all frames
- **Phase 4b**: Build DINOv2 galleries for AMG objects from SAM2 mask crops
- **Phase 4c**: Iterative discovery loop — on each iteration:
  1. Build live bounding boxes from current masks
  2. RT-DETR discovers the *first* unmatched object (early stopping)
  3. DINOv2 re-ID checks if it matches a lost track or is truly new
  4. Run a single-object SAM2 mini-pass to track just that object
  5. Merge masks into the existing coverage (no overwriting)
  6. Build gallery from SAM2 mask crops, then repeat

### Phase 5: Event Detection
For each frame, the event engine checks every tracked object:
- **TrackBorn**: Object appears for the first time
- **TrackLost**: Object disappears — classified as `ExitedFrame`, `ContainedLikely`, `CoveredBy`, `CarriedLikely`, or `OccludedLikely` based on velocity, position, and nearby objects
- **TrackReappeared**: Previously lost object becomes visible again
- **TrackTerminated**: Object was visible when the video ends

Drift detection monitors DINOv2 similarity between current crops and the track prototype. If similarity drops below 0.30, the mask is flagged as drifted and excluded from tracking.

### Phase 6: Post-Hoc Merge & Narrative
Same-class track pairs with embedding similarity >= 0.35 and temporal overlap < 0.2 (never visible on the same frame) are merged as duplicates. A narrative event log and per-object descriptions are generated from the final track data.

## License

MIT
