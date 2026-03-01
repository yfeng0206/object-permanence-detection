"""WMOT-style event engine — spatial history + disappearance classification + re-ID."""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

import numpy as np
import supervision as sv

from .config import PipelineConfig
from .data_types import (
    DisappearanceReason,
    EventRecord,
    EventType,
    RelationSnapshot,
    SpatialRelation,
    TrackRecord,
    TrackState,
)


class EventEngine:
    """Produce EventRecords using per-frame spatial relationship history."""

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.events: list[EventRecord] = []
        self._known_ids: set[int] = set()
        self._relation_history: list[RelationSnapshot] = []
        self._history_max_frames: int = 30

    def process_frame(
        self,
        frame_idx: int,
        tracked: sv.Detections,
        track_registry: dict[int, TrackRecord],
        frame_hw: tuple[int, int],
    ) -> list[EventRecord]:
        new_events: list[EventRecord] = []
        h, w = frame_hw

        active_ids = set()
        active_bboxes: dict[int, list] = {}

        if tracked.tracker_id is not None:
            for i in range(len(tracked)):
                tid = int(tracked.tracker_id[i])
                active_ids.add(tid)
                active_bboxes[tid] = tracked.xyxy[i].tolist()

        self._record_spatial_relations(frame_idx, active_bboxes, track_registry)

        # Birth and reappearance
        if tracked.tracker_id is not None:
            for i in range(len(tracked)):
                tid = int(tracked.tracker_id[i])

                if tid not in self._known_ids:
                    self._known_ids.add(tid)
                    rec = track_registry.get(tid)
                    cls = rec.class_name if rec else ""
                    ev = EventRecord(
                        event_type=EventType.TRACK_BORN,
                        frame_idx=frame_idx,
                        track_id=tid,
                        class_name=cls,
                    )
                    new_events.append(ev)

                rec = track_registry.get(tid)
                if rec and rec.state == TrackState.LOST:
                    reappear_details = {
                        "lost_at": rec.lost_at_frame,
                        "gap_frames": frame_idx - rec.lost_at_frame
                        if rec.lost_at_frame else None,
                        "disappearance_reason": rec.disappearance_reason.value
                        if rec.disappearance_reason else None,
                    }
                    if rec.disappearance_other_id is not None:
                        reappear_details["disappearance_other_id"] = rec.disappearance_other_id
                        other_rec = track_registry.get(rec.disappearance_other_id)
                        if other_rec:
                            reappear_details["disappearance_other_class"] = other_rec.class_name
                    ev = EventRecord(
                        event_type=EventType.TRACK_REAPPEARED,
                        frame_idx=frame_idx,
                        track_id=tid,
                        class_name=rec.class_name,
                        details=reappear_details,
                        other_track_id=rec.disappearance_other_id,
                    )
                    new_events.append(ev)

        # Disappearance events
        for tid, rec in track_registry.items():
            if rec.state != TrackState.ACTIVE:
                continue
            if tid in active_ids:
                continue
            gap = frame_idx - rec.last_frame
            if gap < self.cfg.missing_thresh_frames:
                continue

            pre_loss_relations = self._get_pre_loss_relations(tid, rec.last_frame)
            nearby_ids = list(set(
                r.track_b if r.track_a == tid else r.track_a
                for r in pre_loss_relations
                if r.relation != SpatialRelation.NONE
            ))
            rec.last_nearby_tracks = nearby_ids

            reason, other_id = self._classify_disappearance_wmot(
                rec, tracked, track_registry, (h, w), pre_loss_relations
            )
            rec.disappearance_reason = reason
            rec.disappearance_other_id = other_id

            details = {
                "last_bbox": rec.last_bbox,
                "velocity": rec.velocity,
                "nearby_tracks": nearby_ids,
                "color": rec.dominant_color,
                "size": rec.size_category,
            }
            if other_id is not None:
                other_rec = track_registry.get(other_id)
                details["other_track_id"] = other_id
                if other_rec:
                    details["other_class"] = other_rec.class_name

            ev = EventRecord(
                event_type=EventType.TRACK_LOST,
                frame_idx=frame_idx,
                track_id=tid,
                class_name=rec.class_name,
                reason=reason,
                details=details,
                other_track_id=other_id,
            )
            new_events.append(ev)
            rec.state = TrackState.LOST
            rec.lost_at_frame = frame_idx

        # Prune old history
        cutoff = frame_idx - self._history_max_frames
        self._relation_history = [
            r for r in self._relation_history if r.frame_idx >= cutoff
        ]

        self.events.extend(new_events)
        return new_events

    def _record_spatial_relations(self, frame_idx, active_bboxes, registry):
        ids = list(active_bboxes.keys())
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a_id, b_id = ids[i], ids[j]
                a_box, b_box = active_bboxes[a_id], active_bboxes[b_id]

                iou = self._bbox_iou(a_box, b_box)
                a_in_b = self._containment_ratio(a_box, b_box)
                b_in_a = self._containment_ratio(b_box, a_box)

                if a_in_b > 0.7:
                    relation = SpatialRelation.INSIDE
                elif b_in_a > 0.7:
                    relation = SpatialRelation.CONTAINS
                elif iou > 0.05:
                    relation = SpatialRelation.OVERLAPPING
                elif self._bbox_distance(a_box, b_box) < 50:
                    relation = SpatialRelation.ADJACENT
                else:
                    continue

                snap = RelationSnapshot(
                    frame_idx=frame_idx,
                    track_a=a_id,
                    track_b=b_id,
                    relation=relation,
                    iou=round(iou, 4),
                    containment_ratio=round(max(a_in_b, b_in_a), 4),
                )
                self._relation_history.append(snap)

    def _get_pre_loss_relations(self, track_id, last_frame, lookback=10):
        start = last_frame - lookback
        return [
            r for r in self._relation_history
            if (r.track_a == track_id or r.track_b == track_id)
            and start <= r.frame_idx <= last_frame
        ]

    def _classify_disappearance_wmot(self, lost, current_dets, registry, frame_hw,
                                     pre_loss_relations):
        """Returns (reason, other_id) — other_id is the track that caused disappearance."""
        h, w = frame_hw
        bbox = lost.last_bbox
        if bbox is None:
            return DisappearanceReason.LOST_UNKNOWN, None

        x1, y1, x2, y2 = bbox
        margin = self.cfg.edge_margin_px

        # 1. Exited frame
        near_edge = (x1 < margin or y1 < margin or
                     x2 > w - margin or y2 > h - margin)
        if near_edge:
            if lost.velocity is not None:
                vx, vy = lost.velocity
                if (x1 < margin and vx < 0) or (x2 > w - margin and vx > 0) or \
                   (y1 < margin and vy < 0) or (y2 > h - margin and vy > 0):
                    return DisappearanceReason.EXITED_FRAME, None
            return DisappearanceReason.EXITED_FRAME, None

        # 2. Covered by
        for rel in pre_loss_relations:
            other_id = rel.track_b if rel.track_a == lost.track_id else rel.track_a
            other = registry.get(other_id)
            if other is None or other.state != TrackState.ACTIVE:
                continue
            if other.class_name in self.cfg.hand_classes:
                continue
            if other.class_name in self.cfg.container_classes:
                continue
            if rel.relation in (SpatialRelation.OVERLAPPING, SpatialRelation.INSIDE):
                if other.last_centroid and lost.last_centroid:
                    if other.last_centroid[1] <= lost.last_centroid[1]:
                        return DisappearanceReason.COVERED_BY, other_id

        # 3. Contained likely
        for rel in pre_loss_relations:
            other_id = rel.track_b if rel.track_a == lost.track_id else rel.track_a
            other = registry.get(other_id)
            if other is None or other.class_name not in self.cfg.container_classes:
                continue
            if other.state != TrackState.ACTIVE:
                continue
            if rel.relation in (SpatialRelation.INSIDE, SpatialRelation.OVERLAPPING,
                                SpatialRelation.ADJACENT):
                return DisappearanceReason.CONTAINED_LIKELY, other_id

        # 4. Carried likely
        for tid, rec in registry.items():
            if rec.state != TrackState.ACTIVE or rec.class_name not in self.cfg.hand_classes:
                continue
            if rec.last_bbox and self._bbox_iou(bbox, rec.last_bbox) > self.cfg.overlap_iou_thresh:
                return DisappearanceReason.CARRIED_LIKELY, tid
        for rel in pre_loss_relations:
            other_id = rel.track_b if rel.track_a == lost.track_id else rel.track_a
            other = registry.get(other_id)
            if other and other.class_name in self.cfg.hand_classes:
                if rel.relation in (SpatialRelation.OVERLAPPING, SpatialRelation.INSIDE):
                    return DisappearanceReason.CARRIED_LIKELY, other_id

        # 5. Occluded likely
        for tid, rec in registry.items():
            if tid == lost.track_id or rec.state != TrackState.ACTIVE:
                continue
            if rec.last_bbox and self._bbox_iou(bbox, rec.last_bbox) > self.cfg.overlap_iou_thresh:
                return DisappearanceReason.OCCLUDED_LIKELY, tid

        return DisappearanceReason.LOST_UNKNOWN, None

    @staticmethod
    def _bbox_iou(a, b):
        x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
        x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    @staticmethod
    def _containment_ratio(inner, outer):
        x1 = max(inner[0], outer[0]); y1 = max(inner[1], outer[1])
        x2 = min(inner[2], outer[2]); y2 = min(inner[3], outer[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        inner_area = (inner[2] - inner[0]) * (inner[3] - inner[1])
        return inter / inner_area if inner_area > 0 else 0.0

    @staticmethod
    def _bbox_distance(a, b):
        dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
        dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
        return (dx ** 2 + dy ** 2) ** 0.5
