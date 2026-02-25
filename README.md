# Object Permanence Pipeline (V7)

A video analysis pipeline that tracks objects through occlusion, containment, and disappearance events using **SAM2** (Segment Anything Model 2) for mask propagation, **RT-DETR** for object detection, and **DINOv2** for visual re-identification.

The pipeline answers the question: *"When an object disappears from view, what happened to it?"* — was it contained in a cup, covered by a hand, or did it exit the frame?

## Demo

Sample output on `cgt_frames_0002.mp4` (308 frames, 640x480 @ 30fps) — 11 objects tracked with SAM2 mask overlays, bounding boxes, and event annotations:

https://github.com/user-attachments/assets/sample_output/output.mp4

<video src="sample_output/output.mp4" controls width="640">
  Your browser does not support the video tag.
</video>

> The annotated video shows color-coded SAM2 masks for each tracked object (cup, knife, fork, spoon, bowl, potted plant, person, sports ball, dining table). Events like `TrackBorn`, `TrackLost`, and `TrackTerminated` are logged as objects appear, get occluded, or exit the frame.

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
│  Phase 4b: Discover New Objects    │  RT-DETR finds objects missed by AMG
│  Phase 4c: Re-ID & Merge          │  DINOv2 multi-frame gallery matching
│  Phase 4d: SAM2 Pass 2            │  Propagate all seeds (AMG + detector)
│  Phase 5: Frame Processing         │  Drift detection + event generation
│  Phase 6: Post-Hoc Merge          │  Temporal exclusivity safety net
└─────────────────────────────────────┘
     │
     ▼
Outputs: tracked video, event log, per-object galleries, event clips
```

### Key Features

- **SAM2 mask tracking** — pixel-level object segmentation propagated through every frame
- **RT-DETR object detection** — validates AMG seeds, discovers new mid-video objects
- **DINOv2 re-identification** — multi-frame gallery embedding with EMA prototypes
- **Disappearance classification** — categorizes events as `ExitedFrame`, `ContainedLikely`, `CoveredBy`
- **Drift detection** — removes SAM2 masks that drift to background (V7)
- **Temporal merge** — deduplicates same-class tracks with multi-frame gallery comparison (V7)
- **Per-object galleries** — crops, masks, embeddings, and text descriptions for each tracked object
- **Event clips** — short MP4 clips for each birth/loss/termination event

## Sample Results

On the included sample video (`cgt_frames_0002.mp4`, 308 frames, 640x480 @ 30fps):

| Metric | Value |
|--------|-------|
| Objects tracked | 11 |
| Object classes | cup (x2), knife, potted plant, bowl, fork, spoon (x2), person, sports ball, dining table |
| Seeds from AMG | 7 |
| Seeds from RT-DETR | 4 (discovered mid-video) |
| AMG backgrounds discarded | 10 |
| Events detected | 25 (11 births, 4 losses, 10 terminations) |
| Disappearance reasons | ExitedFrame (1), ContainedLikely (2), CoveredBy (1) |
| Duplicate tracks | 0 (down from 5 in V6) |
| Test suite | 51/51 passed |

### Disappearance Events Detected

- **Person** (frame 100): `ExitedFrame` — hand moved out of view
- **Sports ball** (frame 126): `ContainedLikely` — placed near cup/plant cluster
- **Spoon** (frame 296): `ContainedLikely` — dropped into container area
- **Sports ball** (frame 304): `CoveredBy` — occluded by overlapping objects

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
python -m v7.test_pipeline
```

### Full Test (all frames)

```bash
python -m v7.test_pipeline --full
```

### Run on a Video

```bash
# Default sample video, all frames
python -m v7.run

# Custom video
python -m v7.run --video your_video.mp4

# Limit frames
python -m v7.run --max-frames 100

# Use GPU (recommended)
python -m v7.run --device cuda

# Adjust detection stride (faster but may miss objects)
python -m v7.run --det-stride 5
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
outputs/20260224_150438_v7_pipeline/
├── output.mp4                  # Annotated video with mask overlays
├── pipeline_results.json       # Full results (tracks, events, config)
├── event_log.jsonl             # One event per line (for streaming)
├── frames/
│   └── frame_0000.png          # Sampled annotated frames
├── events/
│   ├── frame0000_TrackBorn_t0_cup.mp4
│   ├── frame0100_TrackLost_t10_person.mp4
│   └── ...                     # 2-second clips per event
└── objects/
    ├── obj_000_cup/
    │   ├── description.txt     # Natural language description
    │   ├── embedding.npy       # DINOv2 prototype (384-D)
    │   ├── embedding_history.npy
    │   ├── frame_0000.png      # Cropped appearances
    │   └── frame_0000_masked.png
    ├── obj_001_knife/
    └── ...
```

### Event Log Format

Each line in `event_log.jsonl` is a JSON object:

```json
{"event": "TrackBorn", "frame": 0, "track_id": 0, "class": "cup"}
{"event": "TrackLost", "frame": 100, "track_id": 10, "class": "person", "reason": "ExitedFrame", "details": {"last_bbox": [469, 0, 633, 18], "velocity": [27.5, -6.0], "color": [133, 94, 86], "size": "small"}}
{"event": "TrackTerminated", "frame": 307, "track_id": 0, "class": "cup"}
```

## Configuration

All parameters are in `v7/config.py`. Key settings:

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
object-permanence-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── data/videos/          # Input videos
├── models/               # Model weights (gitignored)
├── outputs/              # Pipeline outputs (gitignored)
├── sample_output/        # Pre-computed sample results
│   ├── output.mp4
│   ├── pipeline_results.json
│   └── event_log.jsonl
└── v7/
    ├── __init__.py
    ├── config.py          # All configuration parameters
    ├── pipeline.py        # Main orchestration (6 phases)
    ├── detector.py        # RT-DETR wrapper + object discovery
    ├── embedder.py        # DINOv2 embeddings + appearance
    ├── event_engine.py    # WMOT-style event classification
    ├── visualizer.py      # Annotation + mask overlay
    ├── data_types.py      # TrackRecord, EventRecord, enums
    ├── run.py             # CLI entry point
    └── test_pipeline.py   # End-to-end test suite (51 tests)
```

## How It Works

### Phase 1-3: Seeding
SAM2's Automatic Mask Generator (AMG) segments frame 0 into candidate objects. Each mask is validated against RT-DETR detections — masks that don't overlap any detected object (IoU > 0.5) are discarded as background.

### Phase 4: Multi-Pass SAM2 Tracking
- **Pass 1**: Propagate AMG seeds through all frames
- **Phase 4b**: RT-DETR discovers objects that appear mid-video (e.g., a hand entering the scene)
- **Phase 4c**: DINOv2 multi-frame gallery matching merges duplicates and links detector objects to existing tracks
- **Pass 2**: Re-propagate all seeds (AMG + detector) together

### Phase 5: Event Detection
For each frame, the event engine checks every tracked object:
- **TrackBorn**: Object appears for the first time
- **TrackLost**: Object disappears — classified as `ExitedFrame`, `ContainedLikely`, or `CoveredBy` based on velocity, position, and nearby objects
- **TrackTerminated**: Object was visible when the video ends

Drift detection (V7) monitors DINOv2 similarity between current crops and the track prototype. If similarity drops below 0.30, the mask is flagged as drifted and excluded from tracking.

### Phase 6: Post-Hoc Merge
Same-class track pairs with embedding similarity >= 0.35 and temporal overlap < 0.2 (never visible on the same frame) are merged as duplicates.

## License

MIT
