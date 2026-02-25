"""Core data structures for the v7 pipeline."""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import numpy as np


# -- Enums ---------------------------------------------------------------

class TrackState(Enum):
    ACTIVE = auto()
    LOST = auto()
    TERMINATED = auto()


class EventType(Enum):
    TRACK_BORN = "TrackBorn"
    TRACK_LOST = "TrackLost"
    TRACK_REAPPEARED = "TrackReappeared"
    TRACK_TERMINATED = "TrackTerminated"
    OBJECT_REIDENTIFIED = "ObjectReidentified"


class DisappearanceReason(Enum):
    EXITED_FRAME = "ExitedFrame"
    OCCLUDED_LIKELY = "OccludedLikely"
    CONTAINED_LIKELY = "ContainedLikely"
    CARRIED_LIKELY = "CarriedLikely"
    COVERED_BY = "CoveredBy"
    LOST_UNKNOWN = "LostUnknown"


# -- Spatial relationship tracking ----------------------------------------

class SpatialRelation(Enum):
    OVERLAPPING = "Overlapping"
    INSIDE = "Inside"
    CONTAINS = "Contains"
    ADJACENT = "Adjacent"
    ABOVE = "Above"
    NONE = "None"


@dataclass
class RelationSnapshot:
    frame_idx: int
    track_a: int
    track_b: int
    relation: SpatialRelation
    iou: float = 0.0
    containment_ratio: float = 0.0


# -- Data classes ---------------------------------------------------------

@dataclass
class TrackRecord:
    """Per-track persistent state."""
    track_id: int
    class_name: str
    class_id: int
    state: TrackState = TrackState.ACTIVE

    # Lifecycle
    first_frame: int = 0
    last_frame: int = 0
    frames_seen: int = 0
    lost_at_frame: Optional[int] = None

    # Geometry history (last known)
    last_bbox: Optional[list] = None
    last_centroid: Optional[list] = None
    velocity: Optional[list] = None

    # DINOv2 embedding prototype (EMA)
    prototype: Optional[np.ndarray] = None
    embed_count: int = 0
    embed_history: list = field(default_factory=list)

    # Centroid history for trail visualization
    centroid_history: list = field(default_factory=list)

    # -- Object appearance attributes ------------------------------------
    dominant_color: Optional[list] = None
    size_category: str = ""
    area_px: int = 0
    aspect_ratio: float = 0.0

    # -- SAM mask metadata -----------------------------------------------
    mask_area: int = 0
    seed_frame: int = 0

    # -- Detection confirmation ------------------------------------------
    confirmed_by_detector: bool = False
    det_confidence: float = 0.0
    source: str = "amg"  # "amg" or "detector"

    # -- Re-ID -----------------------------------------------------------
    matched_lost_track_id: Optional[int] = None
    reid_confidence: float = 0.0

    # -- Disappearance context -------------------------------------------
    disappearance_reason: Optional[DisappearanceReason] = None
    last_nearby_tracks: list = field(default_factory=list)

    # -- SAM2 drift detection (v7) ----------------------------------------
    drifted: bool = False

    # -- Post-hoc merge (v7) ----------------------------------------------
    merged_into: Optional[int] = None


@dataclass
class EventRecord:
    """A single pipeline event."""
    event_type: EventType
    frame_idx: int
    track_id: int
    class_name: str = ""
    reason: Optional[DisappearanceReason] = None
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {
            "event": self.event_type.value,
            "frame": self.frame_idx,
            "track_id": self.track_id,
            "class": self.class_name,
        }
        if self.reason is not None:
            d["reason"] = self.reason.value
        if self.details:
            d["details"] = self.details
        return d
