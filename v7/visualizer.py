"""Annotation drawing helpers — with mask overlays for SAM-based pipeline."""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

from .config import PipelineConfig
from .data_types import TrackRecord

np.random.seed(42)
_PALETTE = [
    (np.random.randint(50, 255), np.random.randint(50, 255), np.random.randint(50, 255))
    for _ in range(256)
]

_EVENT_COLORS = {
    "TrackBorn":            (0, 200, 0),
    "TrackLost":            (0, 0, 220),
    "TrackReappeared":      (200, 180, 0),
    "ObjectReidentified":   (0, 220, 220),
    "TrackTerminated":      (128, 128, 128),
}

_BANNER_DURATION = 45


class PipelineVisualizer:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self._banners: list[tuple[int, str, tuple]] = []

    def push_events(self, events, frame_idx):
        for ev in events:
            etype = ev.get("event", "")
            tid = ev.get("track_id", "?")
            cls = ev.get("class", "")
            color = _EVENT_COLORS.get(etype, (200, 200, 200))

            if etype == "TrackBorn":
                text = f"+ BORN  #{tid} {cls}"
            elif etype == "TrackLost":
                reason = ev.get("reason", "")
                text = f"x LOST  #{tid} {cls} [{reason}]"
            elif etype == "TrackReappeared":
                text = f"> REAPPEARED  #{tid} {cls}"
            elif etype == "ObjectReidentified":
                d = ev.get("details", {})
                matched = d.get("matched_lost_track_id", "?")
                conf = d.get("confidence", 0)
                text = f"= RE-ID #{tid} {cls} -> #{matched} ({conf:.2f})"
            elif etype == "TrackTerminated":
                continue
            else:
                text = f"  {etype} #{tid} {cls}"

            self._banners.append((frame_idx + _BANNER_DURATION, text, color))

    def annotate_frame(self, frame_bgr, tracked, track_registry, frame_idx,
                       masks_by_id=None):
        vis = frame_bgr.copy()

        # Draw mask overlays
        if masks_by_id and self.cfg.vis_show_masks:
            for obj_id, mask in masks_by_id.items():
                if mask is None or mask.sum() == 0:
                    continue
                color = _PALETTE[obj_id % len(_PALETTE)]
                overlay = np.zeros_like(vis)
                overlay[mask] = color
                cv2.addWeighted(vis, 1.0, overlay, self.cfg.vis_mask_alpha, 0, vis)

        # Draw mask contours
        if masks_by_id and self.cfg.vis_show_contours:
            for obj_id, mask in masks_by_id.items():
                if mask is None or mask.sum() == 0:
                    continue
                color = _PALETTE[obj_id % len(_PALETTE)]
                contours, _ = cv2.findContours(
                    mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(vis, contours, -1, color, 2)

        # Draw bboxes, labels, trails
        if tracked.tracker_id is not None and len(tracked) > 0:
            for i in range(len(tracked)):
                tid = int(tracked.tracker_id[i])
                bbox = tracked.xyxy[i].astype(int)
                x1, y1, x2, y2 = bbox
                color = _PALETTE[tid % len(_PALETTE)]

                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

                rec = track_registry.get(tid)
                label = f"#{tid}"
                if rec:
                    label = f"#{tid} {rec.class_name}"
                    if rec.size_category:
                        label += f" [{rec.size_category}]"
                    if rec.confirmed_by_detector:
                        label += " *"
                cv2.putText(vis, label, (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

                if rec and rec.dominant_color:
                    swatch_bgr = (rec.dominant_color[2], rec.dominant_color[1], rec.dominant_color[0])
                    sx1, sy1 = x2 - 18, y1 + 2
                    cv2.rectangle(vis, (sx1, sy1), (sx1 + 16, sy1 + 10), swatch_bgr, -1)
                    cv2.rectangle(vis, (sx1, sy1), (sx1 + 16, sy1 + 10), (255, 255, 255), 1)

                if self.cfg.vis_show_trails and rec and rec.centroid_history:
                    pts = rec.centroid_history[-self.cfg.trail_length:]
                    for j in range(1, len(pts)):
                        p1 = (int(pts[j - 1][1]), int(pts[j - 1][2]))
                        p2 = (int(pts[j][1]), int(pts[j][2]))
                        thickness = max(1, j // 5)
                        cv2.line(vis, p1, p2, color, thickness, cv2.LINE_AA)

        self._draw_event_banners(vis, frame_idx)
        self._draw_frame_info(vis, frame_idx, track_registry)
        return vis

    def _draw_event_banners(self, vis, frame_idx):
        self._banners = [(exp, txt, c) for exp, txt, c in self._banners if exp > frame_idx]
        w = vis.shape[1]
        y_offset = 20

        for expire, text, color in self._banners:
            remaining = expire - frame_idx
            alpha = min(1.0, remaining / (_BANNER_DURATION * 0.3))
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            x = w - tw - 12
            y = y_offset + th

            overlay = vis.copy()
            cv2.rectangle(overlay, (x - 4, y_offset - 2), (w - 4, y_offset + th + 4),
                          (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.55 * alpha, vis, 1 - 0.55 * alpha, 0, vis)

            text_color = tuple(int(c * alpha) for c in color)
            cv2.putText(vis, text, (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, text_color, 1, cv2.LINE_AA)
            y_offset += th + 8

    @staticmethod
    def _draw_frame_info(vis, frame_idx, track_registry):
        h = vis.shape[0]
        active = sum(1 for r in track_registry.values() if r.state.name == "ACTIVE")
        lost = sum(1 for r in track_registry.values() if r.state.name == "LOST")
        info = f"Frame {frame_idx}  |  Active: {active}  Lost: {lost}  [SAM2+RTDETR]"

        overlay = vis.copy()
        cv2.rectangle(overlay, (0, h - 24), (400, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, vis, 0.5, 0, vis)
        cv2.putText(vis, info, (10, h - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
