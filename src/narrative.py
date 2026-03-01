"""Human-readable narrative event log and object descriptions for LLM reasoning."""

from __future__ import annotations

from .data_types import DisappearanceReason, EventType, TrackRecord, TrackState

# Classes used to infer other_track_id from nearby_tracks when not explicitly set
_CONTAINER_CLASSES = {"cup", "bowl", "vase", "bottle", "potted plant"}
_HAND_CLASSES = {"person"}


def _describe_track(tid: int, registry: dict) -> str:
    """Inline object description: 'the small, round, blue cup (track #0)'."""
    rec = registry.get(tid)
    if rec is None:
        return f"unknown object (track #{tid})"
    if rec.description_text:
        # Turn "A small, round, blue cup" into "the small, round, blue cup"
        desc = rec.description_text
        if desc.startswith("A "):
            desc = "the " + desc[2:]
        elif desc.startswith("An "):
            desc = "the " + desc[3:]
        return f"{desc} (track #{tid})"
    return f"the {rec.class_name} (track #{tid})"


def _describe_velocity(velocity) -> str:
    """Describe velocity as human-readable direction: 'moving upward and to the left'."""
    if velocity is None or len(velocity) != 2:
        return ""
    vx, vy = velocity
    parts = []
    if abs(vy) > 1:
        parts.append("upward" if vy < 0 else "downward")
    if abs(vx) > 1:
        parts.append("to the left" if vx < 0 else "to the right")
    if not parts:
        return ""
    return "moving " + " and ".join(parts)


def _format_frame_time(frame: int, fps: float) -> str:
    """Format frame as 'at 4.2s (frame 126)'."""
    if fps > 0:
        t = frame / fps
        return f"at {t:.1f}s (frame {frame})"
    return f"at frame {frame}"


def _infer_other_from_nearby(nearby_tracks, registry, target_classes):
    """Infer the causal other track from nearby_tracks by matching class sets.

    Used as fallback when other_track_id is not explicitly set (old logs).
    """
    if not nearby_tracks:
        return None
    for nt in nearby_tracks:
        rec = registry.get(nt)
        if rec and rec.class_name in target_classes:
            return nt
    return None


def event_to_sentence(event: dict, registry: dict, fps: float) -> str:
    """Convert a single event dict to a natural-language sentence."""
    etype = event.get("event", "")
    frame = event.get("frame", 0)
    tid = event.get("track_id", 0)
    reason = event.get("reason", "")
    details = event.get("details", {})
    other_tid = event.get("other_track_id")
    # Also check details for other_track_id (both old and new formats)
    if other_tid is None:
        other_tid = details.get("other_track_id")
    nearby = details.get("nearby_tracks", [])

    time_str = _format_frame_time(frame, fps)
    subj = _describe_track(tid, registry)

    if etype == "TrackBorn":
        rec = registry.get(tid)
        if rec and rec.description_text:
            return f"{time_str}: {rec.description_text} (track #{tid}) appeared in the scene."
        return f"{time_str}: {subj} appeared in the scene."

    if etype == "TrackLost":
        if reason == "ExitedFrame":
            vel_str = _describe_velocity(details.get("velocity"))
            if vel_str:
                return f"{time_str}: {subj} exited the frame, {vel_str}."
            return f"{time_str}: {subj} exited the frame."

        # For causal reasons, resolve other_tid (explicit or inferred from nearby)
        if reason == "ContainedLikely":
            if other_tid is None:
                other_tid = _infer_other_from_nearby(nearby, registry, _CONTAINER_CLASSES)
            if other_tid is not None:
                other = _describe_track(other_tid, registry)
                return f"{time_str}: {subj} was likely placed into {other}."
            return f"{time_str}: {subj} was likely placed into a container."

        if reason == "CoveredBy":
            if other_tid is None:
                # CoveredBy = non-container, non-hand object
                exclude = _CONTAINER_CLASSES | _HAND_CLASSES
                for nt in nearby:
                    rec = registry.get(nt)
                    if rec and rec.class_name not in exclude:
                        other_tid = nt
                        break
            if other_tid is not None:
                other = _describe_track(other_tid, registry)
                return f"{time_str}: {subj} was covered by {other}."
            return f"{time_str}: {subj} was covered by another object."

        if reason == "CarriedLikely":
            if other_tid is None:
                other_tid = _infer_other_from_nearby(nearby, registry, _HAND_CLASSES)
            if other_tid is not None:
                other = _describe_track(other_tid, registry)
                return f"{time_str}: {subj} was likely picked up by {other}."
            return f"{time_str}: {subj} was likely picked up."

        if reason == "OccludedLikely":
            if other_tid is None:
                # Any nearby active track could be the occluder
                for nt in nearby:
                    if nt != tid and registry.get(nt):
                        other_tid = nt
                        break
            if other_tid is not None:
                other = _describe_track(other_tid, registry)
                return f"{time_str}: {subj} was occluded behind {other}."
            return f"{time_str}: {subj} was occluded behind another object."

        return f"{time_str}: {subj} disappeared (reason: {reason or 'unknown'})."

    if etype == "TrackReappeared":
        gap = details.get("gap_frames")
        prev_reason = details.get("disappearance_reason", "")
        prev_other = details.get("disappearance_other_id")
        # Fallback: infer from registry if the track has disappearance_other_id
        if prev_other is None:
            rec = registry.get(tid)
            if rec and rec.disappearance_other_id is not None:
                prev_other = rec.disappearance_other_id
            if rec and not prev_reason and rec.disappearance_reason:
                prev_reason = rec.disappearance_reason.value
        parts = [f"{time_str}: {subj} reappeared"]
        if gap:
            parts.append(f"after {gap} frames")
        if prev_reason and prev_other is not None:
            other = _describe_track(prev_other, registry)
            reason_verb = {
                "ContainedLikely": "contained in",
                "CoveredBy": "covered by",
                "CarriedLikely": "carried by",
                "OccludedLikely": "occluded by",
            }.get(prev_reason, "near")
            parts.append(f"previously {reason_verb} {other}")
        elif prev_reason:
            parts.append(f"after {prev_reason}")
        return ", ".join(parts) + "."

    if etype == "TrackTerminated":
        rec = registry.get(tid)
        frames_seen = rec.frames_seen if rec else 0
        return f"{time_str}: {subj} tracking ended after {frames_seen} frames."

    if etype == "ObjectReidentified":
        matched = details.get("matched_lost_track_id")
        if matched is not None:
            old = _describe_track(matched, registry)
            return f"{time_str}: {subj} was re-identified as {old}."
        return f"{time_str}: {subj} was re-identified with a previously lost track."

    return f"{time_str}: {subj} — {etype}."


def generate_narrative(event_log: list, registry: dict, fps: float) -> str:
    """Generate full narrative document from event log.

    Sections: Header, Scene Objects, Event Timeline.
    """
    lines = []
    lines.append("# Object Permanence — Narrative Event Log")
    lines.append("")

    # Scene Objects
    lines.append("## Scene Objects")
    lines.append("")
    active_tracks = {
        tid: rec for tid, rec in registry.items()
        if rec.merged_into is None and rec.frames_seen >= 1
    }
    for tid in sorted(active_tracks.keys()):
        rec = active_tracks[tid]
        desc = rec.description_text or rec.class_name
        lines.append(f"- **Track #{tid}**: {desc} "
                      f"(frames {rec.first_frame}–{rec.last_frame}, "
                      f"{rec.frames_seen} observations)")
    lines.append("")

    # Event Timeline
    lines.append("## Event Timeline")
    lines.append("")
    for ev in event_log:
        sentence = event_to_sentence(ev, registry, fps)
        lines.append(f"- {sentence}")
    lines.append("")

    return "\n".join(lines)


def generate_object_narrative(track: TrackRecord, registry: dict) -> str:
    """Generate per-object markdown description for description.txt."""
    lines = []
    tid = track.track_id
    desc = track.description_text or track.class_name
    lines.append(f"# Object #{tid}: {desc}")
    lines.append("")

    # Appearance
    lines.append("## Appearance")
    lines.append("")
    if track.dominant_color_name:
        lines.append(f"- **Primary color**: {track.dominant_color_name}")
    if track.dominant_colors:
        color_parts = []
        for c in track.dominant_colors:
            color_parts.append(f"{c['name']} ({c['fraction']:.0%})")
        lines.append(f"- **Colors**: {', '.join(color_parts)}")
    shape = track.shape_descriptor.get("shape", "")
    if shape:
        circ = track.shape_descriptor.get("circularity", 0)
        sol = track.shape_descriptor.get("solidity", 0)
        lines.append(f"- **Shape**: {shape} (circularity={circ:.2f}, solidity={sol:.2f})")
    if track.size_category:
        lines.append(f"- **Size**: {track.size_category} ({track.area_px} px)")
    lines.append("")

    # Detection
    lines.append("## Detection")
    lines.append("")
    lines.append(f"- **Class**: {track.class_name}")
    lines.append(f"- **Source**: {track.source}")
    lines.append(f"- **Confirmed by detector**: {track.confirmed_by_detector}")
    if track.det_confidence > 0:
        lines.append(f"- **Confidence**: {track.det_confidence:.3f}")
    lines.append("")

    # Lifecycle
    lines.append("## Lifecycle")
    lines.append("")
    lines.append(f"- **First seen**: frame {track.first_frame}")
    lines.append(f"- **Last seen**: frame {track.last_frame}")
    lines.append(f"- **Frames observed**: {track.frames_seen}")
    lines.append(f"- **Final state**: {track.state.name}")
    if track.disappearance_reason:
        reason_text = track.disappearance_reason.value
        if track.disappearance_other_id is not None:
            other = _describe_track(track.disappearance_other_id, registry)
            lines.append(f"- **Disappearance**: {reason_text} — caused by {other}")
        else:
            lines.append(f"- **Disappearance**: {reason_text}")
    if track.matched_lost_track_id is not None:
        lines.append(f"- **Re-identified as**: track #{track.matched_lost_track_id} "
                      f"(confidence={track.reid_confidence:.4f})")
    lines.append("")

    return "\n".join(lines)
