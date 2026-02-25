"""CLI entry point for the V7 SAM+RT-DETR pipeline."""

import argparse
import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from v7.config import PipelineConfig
from v7.pipeline import Pipeline


def main():
    parser = argparse.ArgumentParser(description="V7 SAM+RT-DETR Pipeline")
    parser.add_argument("--video", type=str, default=None, help="Video filename")
    parser.add_argument("--max-frames", type=int, default=0, help="Max frames (0=all)")
    parser.add_argument("--device", type=str, default="cpu", help="Device")
    parser.add_argument("--det-stride", type=int, default=5,
                        help="RT-DETR detection stride (frames)")
    parser.add_argument("--reseed-interval", type=int, default=60,
                        help="Reseed interval in frames (0=disabled)")
    args = parser.parse_args()

    cfg = PipelineConfig(
        max_frames=args.max_frames,
        device=args.device,
        det_stride=args.det_stride,
        reseed_interval_frames=args.reseed_interval,
    )
    if args.video:
        cfg.video_name = args.video

    Pipeline(cfg).run()


if __name__ == "__main__":
    main()
