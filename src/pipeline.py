"""Iterative multi-pass SAM2 discovery pipeline.

Flow:
  Phase 1: Load video, extract frames
  Phase 2: RT-DETR detection sweep (every frame)
  Phase 3: AMG seeding on frame 0 + RT-DETR validation + merge
  Phase 4: SAM2 propagation Pass 1 (AMG seeds from frame 0)
  Phase 4b: Build AMG galleries from Pass 1 masks
  Phase 4c: Iterative discovery loop — discover one object at a time,
            track just that object, merge masks, re-discover with updated coverage
  Phase 5: Frame-by-frame processing — events, embeddings, visualization, drift detection
  Phase 6: Post-processing — post-hoc temporal merge, deduplicate, galleries, results
"""

from __future__ import annotations

import gc
import json
import shutil
import time
import cv2
import numpy as np
import torch
from collections import deque, defaultdict
from datetime import datetime
from pathlib import Path

from .config import PipelineConfig
from .data_types import EventRecord, EventType, TrackRecord, TrackState
from .detector import ObjectDetector, mask_to_bbox, bbox_iou
from .embedder import (
    DINOv2Embedder,
    masked_crop,
    update_track_appearance,
)
from .event_engine import EventEngine
from .narrative import generate_narrative, generate_object_narrative
from .visualizer import PipelineVisualizer


def _mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = (m1 & m2).sum()
    union = (m1 | m2).sum()
    return float(inter) / float(union) if union > 0 else 0.0


def _save_object_crop(objects_dir, track, frame_rgb, frame_idx, bbox, mask=None,
                      crop_padding=15):
    safe_class = track.class_name.replace(" ", "_")
    folder = objects_dir / f"obj_{track.track_id:03d}_{safe_class}"
    folder.mkdir(exist_ok=True)

    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1p, y1p = max(0, x1 - crop_padding), max(0, y1 - crop_padding)
    x2p, y2p = min(w, x2 + crop_padding), min(h, y2 + crop_padding)
    if x2p <= x1p or y2p <= y1p:
        return

    crop = frame_rgb[y1p:y2p, x1p:x2p].copy()
    if mask is not None:
        mask_crop = mask[y1p:y2p, x1p:x2p]
        masked = crop.copy()
        masked[~mask_crop] = 0
        cv2.imwrite(str(folder / f"frame_{frame_idx:04d}_masked.png"),
                     cv2.cvtColor(masked, cv2.COLOR_RGB2BGR))

    cv2.imwrite(str(folder / f"frame_{frame_idx:04d}.png"),
                 cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))


def _write_object_description(objects_dir, track, track_registry=None):
    safe_class = track.class_name.replace(" ", "_")
    folder = objects_dir / f"obj_{track.track_id:03d}_{safe_class}"
    folder.mkdir(exist_ok=True)

    registry = track_registry or {}

    # Narrative markdown description
    from .narrative import generate_object_narrative
    narrative_md = generate_object_narrative(track, registry)
    with open(folder / "description.txt", "w", encoding="utf-8") as f:
        f.write(narrative_md)

    # Structured JSON for programmatic access
    desc_json = {
        "track_id": track.track_id,
        "class_name": track.class_name,
        "description": track.description_text,
        "state": track.state.name,
        "source": track.source,
        "confirmed_by_detector": track.confirmed_by_detector,
        "det_confidence": round(track.det_confidence, 3),
        "dominant_color_rgb": track.dominant_color,
        "dominant_color_name": track.dominant_color_name,
        "dominant_colors": track.dominant_colors,
        "shape_descriptor": track.shape_descriptor,
        "size_category": track.size_category,
        "area_px": track.area_px,
        "mask_area": track.mask_area,
        "first_frame": track.first_frame,
        "last_frame": track.last_frame,
        "frames_seen": track.frames_seen,
        "disappearance_reason": track.disappearance_reason.value
        if track.disappearance_reason else None,
        "disappearance_other_id": track.disappearance_other_id,
        "matched_lost_track_id": track.matched_lost_track_id,
        "reid_confidence": round(track.reid_confidence, 4) if track.reid_confidence else 0,
        "merged_into": track.merged_into,
    }
    import json as _json
    with open(folder / "description.json", "w", encoding="utf-8") as f:
        _json.dump(desc_json, f, indent=2, default=str)

    if track.prototype is not None:
        np.save(str(folder / "embedding.npy"), track.prototype)
    if track.embed_history:
        np.save(str(folder / "embedding_history.npy"), np.stack(track.embed_history))


def _write_event_clip(events_dir, frame_buffer, event_frame, clip_radius,
                      label, fps, width, height):
    clip_frames = [(idx, f) for idx, f in frame_buffer if
                   event_frame - clip_radius <= idx <= event_frame + clip_radius]
    if not clip_frames:
        return
    clip_frames.sort(key=lambda x: x[0])
    clip_path = events_dir / f"frame{event_frame:04d}_{label}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(clip_path), fourcc, fps, (width, height))
    for _, frame in clip_frames:
        writer.write(frame)
    writer.release()


def _check_duplicate_tracks(tracks, embedder, cfg):
    """Warn-only duplicate detection. Does NOT merge — if duplicates appear,
    it means our earlier checks (bbox IoU, DINOv2 re-ID) have a bug."""
    min_frames = 3
    class_groups = defaultdict(list)
    for tid, rec in tracks.items():
        if rec.prototype is None:
            continue
        if rec.frames_seen < min_frames:
            continue
        class_groups[rec.class_name].append(tid)

    warnings = []
    warn_thresh = 0.50

    for cls, tids in class_groups.items():
        if len(tids) <= 1:
            continue
        tids.sort(key=lambda t: (tracks[t].first_frame, -tracks[t].frames_seen))

        for i in range(len(tids)):
            rec_a = tracks[tids[i]]
            for j in range(i + 1, len(tids)):
                rec_b = tracks[tids[j]]

                if rec_a.embed_history and rec_b.embed_history:
                    sims = [embedder.cosine_sim(ea, eb)
                            for ea in rec_a.embed_history for eb in rec_b.embed_history]
                    avg_sim = float(np.mean(sims))
                elif rec_a.prototype is not None and rec_b.prototype is not None:
                    avg_sim = embedder.cosine_sim(rec_a.prototype, rec_b.prototype)
                else:
                    continue

                color_sim = 1.0 - embedder.color_distance(rec_a.dominant_color, rec_b.dominant_color)
                size_sim = 1.0 if rec_a.size_category == rec_b.size_category else 0.0
                combined = 0.6 * avg_sim + 0.2 * color_sim + 0.2 * size_sim

                if combined >= warn_thresh and avg_sim >= 0.4:
                    warnings.append((tids[i], tids[j], cls, avg_sim, color_sim,
                                     size_sim, combined))
                    print(f"    WARNING: possible duplicate "
                          f"#{tids[i]} & #{tids[j]} ({cls}) "
                          f"embed={avg_sim:.3f} color={color_sim:.3f} "
                          f"size={size_sim:.1f} combined={combined:.3f}")
    return warnings


def _temporal_overlap_ratio(frames_a: list, frames_b: list) -> float:
    """Fraction of frames where both tracks are detected simultaneously."""
    set_a = set(frames_a)
    set_b = set(frames_b)
    both = len(set_a & set_b)
    either = len(set_a | set_b)
    return both / either if either > 0 else 0.0


def _run_single_object_pass(cfg, temp_frames_dir, obj_id, seeds):
    """Run SAM2 video predictor for a single object with one or more seeds.

    Args:
        cfg: PipelineConfig
        temp_frames_dir: path to extracted JPEG frames
        obj_id: integer object id
        seeds: list of dicts with {mask, seed_frame} — supports multiple seeds for re-ID

    Returns:
        {frame_idx: mask_bool} for frames where mask area > min_mask_area_px
    """
    from sam2.build_sam import build_sam2_video_predictor

    predictor = build_sam2_video_predictor(
        cfg.sam2_cfg, str(cfg.sam2_checkpoint_path),
        device=torch.device(cfg.device)
    )
    state = predictor.init_state(video_path=str(temp_frames_dir))

    for s in seeds:
        predictor.add_new_mask(
            state,
            frame_idx=s["seed_frame"],
            obj_id=obj_id,
            mask=s["mask"],
        )

    obj_masks = {}
    for sub_idx, obj_ids, video_res_masks in predictor.propagate_in_video(state):
        for idx_in_list, oid in enumerate(obj_ids):
            if int(oid) == obj_id:
                mask_logits = video_res_masks[idx_in_list, 0]
                mask_bool = (mask_logits > cfg.mask_score_thresh).cpu().numpy()
                if mask_bool.sum() > cfg.min_mask_area_px:
                    obj_masks[sub_idx] = mask_bool

    del predictor, state
    gc.collect()
    return obj_masks


def _merge_masks(frame_masks_all, obj_id, obj_masks):
    """Merge a single object's masks into the global mask dict (no overwrite)."""
    for fi, mask in obj_masks.items():
        if fi not in frame_masks_all:
            frame_masks_all[fi] = {}
        frame_masks_all[fi][obj_id] = mask


def _build_gallery_from_masks(obj_id, frame_masks_all, all_frames_rgb, embedder,
                               cfg, n_frames):
    """Build a DINOv2 gallery for one object from SAM2 mask crops.

    Returns:
        (gallery_list, prototype_array) or ([], None) if no valid frames
    """
    gallery = []
    for fi in range(0, n_frames, cfg.dino_stride):
        mask = frame_masks_all.get(fi, {}).get(obj_id)
        if mask is not None and mask.sum() > cfg.min_mask_area_px:
            bbox = mask_to_bbox(mask)
            crop = masked_crop(all_frames_rgb[fi], bbox, cfg.crop_padding,
                               cfg.crop_size, mask=mask)
            gallery.append(embedder.embed(crop))
    prototype = np.mean(gallery, axis=0) if gallery else None
    return gallery, prototype


def _build_live_bboxes(frame_masks_all, min_mask_area_px):
    """Build {frame_idx: {obj_id: bbox}} from current mask state."""
    live_bboxes_per_frame = {}
    for fi, masks in frame_masks_all.items():
        bboxes = {}
        for obj_id, mask in masks.items():
            if mask.sum() > min_mask_area_px:
                bboxes[obj_id] = mask_to_bbox(mask)
        if bboxes:
            live_bboxes_per_frame[fi] = bboxes
    return live_bboxes_per_frame


class Pipeline:
    """AMG + iterative RT-DETR discovery + SAM2 tracking pipeline."""

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

    def run(self) -> str:
        cfg = self.cfg
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = cfg.tests_dir / f"{timestamp}_pipeline"
        run_dir.mkdir(parents=True, exist_ok=True)

        print("=" * 60)
        print("Pipeline: AMG (frame 0) -> iterative RT-DETR discovery -> SAM2 tracking")
        print(f"  AMG initial seeding: frame 0")
        print(f"  RT-DETR detection: every {cfg.det_stride} frame(s), conf={cfg.rtdetr_conf}")
        print(f"  Continuous confirm: {cfg.det_confirm_frames} frames")
        print(f"  SAM2 mask tracking: ON")
        print(f"  DINOv2 re-ID: ON")
        print(f"  Event engine (WMOT): ON")
        print(f"Output : {run_dir}")
        print(f"Video  : {cfg.video_path}")
        print("=" * 60)

        frames_dir = run_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        objects_dir = run_dir / "objects"
        objects_dir.mkdir(parents=True, exist_ok=True)
        events_dir = run_dir / "events"
        events_dir.mkdir(parents=True, exist_ok=True)

        # ================================================================
        # Phase 1: Load video
        # ================================================================
        cap = cv2.VideoCapture(str(cfg.video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        vid_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_hw = (vid_h, vid_w)
        total_pixels = vid_w * vid_h
        max_frames = cfg.max_frames if cfg.max_frames > 0 else total_frames
        print(f"Video: {total_frames} frames, {vid_w}x{vid_h}, {vid_fps:.1f} fps")

        print("Loading frames into memory...")
        all_frames_rgb = []
        all_frames_bgr = []
        while True:
            ret, frame = cap.read()
            if not ret or len(all_frames_rgb) >= max_frames:
                break
            all_frames_bgr.append(frame)
            all_frames_rgb.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        n_frames = len(all_frames_rgb)
        print(f"Loaded {n_frames} frames")

        # Write JPEGs for SAM2 video predictor
        temp_frames_dir = run_dir / "_temp_frames"
        temp_frames_dir.mkdir(exist_ok=True)
        print("Extracting frames to temp directory...")
        for i in range(n_frames):
            cv2.imwrite(str(temp_frames_dir / f"{i:06d}.jpg"), all_frames_bgr[i])

        t_start = time.time()

        # ================================================================
        # Phase 2: RT-DETR detection sweep (every frame)
        # ================================================================
        print(f"\n--- Phase 2: RT-DETR detection sweep (stride={cfg.det_stride}) ---")
        detector = ObjectDetector(cfg)
        det_results = detector.detect_sweep(all_frames_bgr, n_frames)
        n_det_frames = len(det_results)
        total_dets = sum(len(d) for d in det_results.values())
        print(f"  {n_det_frames} frames scanned, {total_dets} total detections")

        # ================================================================
        # Phase 3: AMG seeding on frame 0 + RT-DETR validation
        # ================================================================
        print(f"\n--- Phase 3: AMG seeding (frame 0 only) + RT-DETR validation ---")
        from sam2.build_sam import build_sam2
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

        sam2_img = build_sam2(cfg.sam2_cfg, str(cfg.sam2_checkpoint_path),
                              device=torch.device(cfg.device))
        amg = SAM2AutomaticMaskGenerator(
            sam2_img,
            points_per_side=cfg.amg_points_per_side,
            points_per_batch=cfg.amg_points_per_batch,
            pred_iou_thresh=cfg.amg_pred_iou_thresh,
            stability_score_thresh=cfg.amg_stability_thresh,
            stability_score_offset=0.7,
            crop_n_layers=0,
            box_nms_thresh=0.7,
            min_mask_region_area=100,
        )

        # AMG on frame 0 ONLY (no reseeding)
        print(f"  AMG on frame 0...")
        t0 = time.time()
        raw_masks = amg.generate(all_frames_rgb[0])
        print(f"    Raw: {len(raw_masks)} masks ({time.time()-t0:.1f}s)")

        # Filter by area
        filtered = []
        for m in raw_masks:
            ratio = m["area"] / total_pixels
            if cfg.amg_min_area_ratio <= ratio <= cfg.amg_max_area_ratio:
                m["_score"] = m["predicted_iou"] * m["stability_score"]
                filtered.append(m)
        filtered.sort(key=lambda x: x["_score"], reverse=True)

        # Dedup among themselves
        deduped = []
        for m in filtered:
            mask_bool = m["segmentation"].astype(bool)
            duplicate = False
            for kept in deduped:
                if _mask_iou(mask_bool, kept["segmentation"].astype(bool)) > cfg.amg_overlap_iou_thresh:
                    duplicate = True
                    break
            if not duplicate:
                deduped.append(m)

        # Store as seeds
        amg_seeds = {}
        next_obj_id = 0
        for m in deduped[:cfg.max_seed_objects]:
            mask_bool = m["segmentation"].astype(bool)
            bbox = mask_to_bbox(mask_bool)
            amg_seeds[next_obj_id] = {
                "mask": mask_bool,
                "seed_frame": 0,
                "score": m["_score"],
                "bbox": bbox,
                "area": int(m["area"]),
            }
            next_obj_id += 1

        del sam2_img, amg
        gc.collect()
        print(f"  AMG candidates: {len(amg_seeds)} seeds")

        # --- 3b: Validate against RT-DETR ---
        print(f"\n  --- Validating AMG seeds against RT-DETR ---")
        validated_seeds, merge_groups, matched_det_keys = detector.validate_seeds(
            amg_seeds, det_results, total_pixels
        )

        amg_discarded = len(amg_seeds) - len(validated_seeds)
        print(f"    AMG seeds:  {len(amg_seeds)}")
        print(f"    Confirmed:  {len(validated_seeds)} (by RT-DETR)")
        print(f"    Discarded:  {amg_discarded} (no RT-DETR match = background)")
        for oid, seed in validated_seeds.items():
            print(f"      obj{oid} (frame {seed['seed_frame']}): "
                  f"{seed.get('class_name','?')} conf={seed.get('det_confidence',0):.2f} "
                  f"IoU={seed.get('match_iou',0):.2f}")

        # --- 3c: Merge over-segmented seeds ---
        if merge_groups:
            print(f"\n  --- Merging over-segmented seeds ---")
            for key, obj_ids in merge_groups.items():
                best_oid = max(obj_ids, key=lambda o: validated_seeds[o]["score"])
                others = [o for o in obj_ids if o != best_oid]
                print(f"    Merge group: {obj_ids} -> keep #{best_oid} "
                      f"({validated_seeds[best_oid].get('class_name','?')}), "
                      f"drop {others}")
                best_mask = validated_seeds[best_oid]["mask"].copy()
                for oid in others:
                    if oid in validated_seeds:
                        best_mask = best_mask | validated_seeds[oid]["mask"]
                        del validated_seeds[oid]
                validated_seeds[best_oid]["mask"] = best_mask
                validated_seeds[best_oid]["bbox"] = mask_to_bbox(best_mask)
                validated_seeds[best_oid]["area"] = int(best_mask.sum())

        n_amg_final = len(validated_seeds)
        if validated_seeds:
            next_obj_id = max(validated_seeds.keys()) + 1
        print(f"\n  Final AMG seeds: {n_amg_final} objects")

        # Release RT-DETR model to free memory (discover_new_objects only needs cfg)
        detector.release()
        gc.collect()

        # ================================================================
        # Phase 4: SAM2 propagation Pass 1 (AMG seeds from frame 0)
        # ================================================================
        print(f"\n--- Phase 4: SAM2 propagation Pass 1 ({n_amg_final} AMG objects) ---")
        from sam2.build_sam import build_sam2_video_predictor

        predictor = build_sam2_video_predictor(
            cfg.sam2_cfg, str(cfg.sam2_checkpoint_path),
            device=torch.device(cfg.device)
        )

        print("Initializing inference state...")
        state = predictor.init_state(video_path=str(temp_frames_dir))

        print("Adding AMG seed masks...")
        for obj_id, seed in validated_seeds.items():
            predictor.add_new_mask(
                state,
                frame_idx=0,
                obj_id=obj_id,
                mask=seed["mask"],
            )

        print("Propagating Pass 1...")
        t0 = time.time()
        frame_masks_all = {}

        for sub_idx, obj_ids, video_res_masks in predictor.propagate_in_video(state):
            masks_this_frame = {}
            for idx_in_list, obj_id in enumerate(obj_ids):
                obj_id = int(obj_id)
                mask_logits = video_res_masks[idx_in_list, 0]
                mask_bool = (mask_logits > cfg.mask_score_thresh).cpu().numpy()
                masks_this_frame[obj_id] = mask_bool
            frame_masks_all[sub_idx] = masks_this_frame

            if sub_idx % 50 == 0 or sub_idx == n_frames - 1:
                n_present = sum(1 for m in masks_this_frame.values()
                                if m.sum() > cfg.min_mask_area_px)
                print(f"  Frame {sub_idx}/{n_frames}: "
                      f"{n_present}/{n_amg_final} objects present")

        prop_time = time.time() - t0
        print(f"Pass 1 done in {prop_time:.1f}s")

        del predictor, state
        gc.collect()

        # ================================================================
        # Phase 4b: Build AMG galleries from Pass 1 masks
        # ================================================================
        print(f"\n--- Phase 4b: Build AMG galleries (DINOv2) ---")
        embedder = DINOv2Embedder(cfg)

        for oid, seed in validated_seeds.items():
            gallery, prototype = _build_gallery_from_masks(
                oid, frame_masks_all, all_frames_rgb, embedder, cfg, n_frames
            )
            seed["gallery"] = gallery
            seed["prototype"] = prototype
            if gallery:
                print(f"    obj{oid} ({seed.get('class_name','?')}): "
                      f"{len(gallery)} gallery embeddings")

        # ================================================================
        # Phase 4c: Iterative discovery loop
        # ================================================================
        print(f"\n--- Phase 4c: Iterative discovery (max {cfg.max_discovery_iterations} iterations) ---")

        matched_det_keys_iter = set(matched_det_keys)
        reid_matches = 0
        n_new_det = 0
        n_skipped_active = 0
        n_temporal_merges = 0
        iteration = 0

        while iteration < cfg.max_discovery_iterations:
            iteration += 1

            # 1. Build live bboxes from current mask state
            live_bboxes_per_frame = _build_live_bboxes(
                frame_masks_all, cfg.min_mask_area_px
            )

            # 2. Discover one new object (early_stop=True)
            new_det_objects = detector.discover_new_objects(
                det_results, live_bboxes_per_frame, total_pixels,
                matched_det_keys_iter, early_stop=True
            )

            if not new_det_objects:
                print(f"  Iteration {iteration}: no more new objects — done")
                break

            obj_info = new_det_objects[0]
            det = obj_info["det"]
            frame = obj_info["frame"]
            bbox = det["bbox"]
            x1, y1, x2, y2 = [int(v) for v in bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(vid_w, x2), min(vid_h, y2)

            print(f"  Iteration {iteration}: {det['class_name']} at frame {frame} "
                  f"(conf={det['confidence']:.2f}, "
                  f"continuous={obj_info.get('continuous_length', '?')} frames)")

            # 3. Bbox IoU filter against SAM2 masks at seed frame
            masks_at = frame_masks_all.get(frame, {})
            overlaps_sam2 = False
            for oid, mask in masks_at.items():
                if mask.sum() < cfg.min_mask_area_px:
                    continue
                tb = mask_to_bbox(mask)
                if bbox_iou(bbox, tb) > cfg.det_match_iou:
                    overlaps_sam2 = True
                    print(f"    Filtered: overlaps SAM2 obj{oid}")
                    break

            # Add det_keys to handled set regardless of outcome
            obj_det_keys = obj_info.get("det_keys", [])
            matched_det_keys_iter.update(obj_det_keys)

            if overlaps_sam2:
                continue

            # 4. Build detection gallery (~10 sampled crops, DINOv2 embed)
            per_frame_dets = obj_info.get("per_frame_dets", {})
            det_gallery_frames = sorted(per_frame_dets.keys())
            sample_stride = max(1, len(det_gallery_frames) // 10)
            gallery_sample = det_gallery_frames[::sample_stride]

            det_gallery = []
            for gf in gallery_sample:
                det_g = per_frame_dets[gf]
                bbox_g = [int(v) for v in det_g["bbox"]]
                crop_g = masked_crop(all_frames_rgb[gf], bbox_g,
                                     cfg.crop_padding, cfg.crop_size)
                det_gallery.append(embedder.embed(crop_g))

            if det_gallery:
                proto = np.mean(det_gallery, axis=0)
            else:
                crop = masked_crop(all_frames_rgb[frame], [x1, y1, x2, y2],
                                   cfg.crop_padding, cfg.crop_size)
                proto = embedder.embed(crop)
                det_gallery = [proto]

            # 5. Re-ID check against ALL validated_seeds galleries (same class)
            best_id = None
            best_sim = 0.0
            best_is_active = False
            per_seed_sim: dict[int, float] = {}

            for oid, seed in validated_seeds.items():
                if seed.get("class_name") != det["class_name"]:
                    continue
                gallery = seed.get("gallery", [])
                seed_proto = seed.get("prototype")
                if not gallery and seed_proto is None:
                    continue

                if gallery and det_gallery:
                    max_sim = max(
                        embedder.cosine_sim(dg, sg)
                        for dg in det_gallery for sg in gallery
                    )
                elif gallery:
                    max_sim = max(embedder.cosine_sim(proto, g) for g in gallery)
                else:
                    max_sim = embedder.cosine_sim(proto, seed_proto)

                per_seed_sim[oid] = max_sim

                if max_sim > best_sim and max_sim >= cfg.reid_embed_thresh:
                    best_sim = max_sim
                    best_id = oid
                    mask_at = frame_masks_all.get(frame, {}).get(oid)
                    best_is_active = (mask_at is not None
                                      and mask_at.sum() > cfg.min_mask_area_px)

            # Temporal exclusivity fallback
            new_frames = obj_info.get("frames_seen", [])
            if best_id is None and new_frames:
                temporal_best_id = None
                temporal_best_sim = 0.0
                temporal_best_active = False
                for oid, seed in validated_seeds.items():
                    if seed.get("class_name") != det["class_name"]:
                        continue
                    existing_frames = seed.get("det_frames_seen", [])
                    if not existing_frames:
                        continue
                    sim_val = per_seed_sim.get(oid, 0.0)
                    if sim_val < cfg.relaxed_reid_thresh:
                        continue
                    overlap = _temporal_overlap_ratio(new_frames, existing_frames)
                    if overlap < cfg.temporal_overlap_thresh:
                        if sim_val > temporal_best_sim:
                            temporal_best_sim = sim_val
                            temporal_best_id = oid
                            mask_at = frame_masks_all.get(frame, {}).get(oid)
                            temporal_best_active = (mask_at is not None
                                                    and mask_at.sum() > cfg.min_mask_area_px)
                if temporal_best_id is not None:
                    best_id = temporal_best_id
                    best_sim = temporal_best_sim
                    best_is_active = temporal_best_active
                    n_temporal_merges += 1
                    print(f"    Temporal merge: -> obj{best_id} "
                          f"(sim={best_sim:.3f}, temporally exclusive)")

            rect_mask = np.zeros((vid_h, vid_w), dtype=bool)
            rect_mask[y1:y2, x1:x2] = True

            # DECISION A: Skip (matches active)
            if best_id is not None and best_is_active:
                n_skipped_active += 1
                print(f"    Skip: matches ACTIVE obj{best_id} "
                      f"({validated_seeds[best_id].get('class_name','?')}, "
                      f"sim={best_sim:.3f})")
                continue

            # DECISION B: Re-ID (matches lost) — run mini-pass with original + extra seeds
            elif best_id is not None and not best_is_active:
                reid_matches += 1
                print(f"    Re-ID: -> LOST obj{best_id} "
                      f"({validated_seeds[best_id].get('class_name','?')}, "
                      f"sim={best_sim:.3f}) — running mini-pass")

                mini_seeds = [{"mask": validated_seeds[best_id]["mask"],
                               "seed_frame": validated_seeds[best_id]["seed_frame"]}]
                mini_seeds.append({"mask": rect_mask, "seed_frame": frame})

                obj_masks = _run_single_object_pass(
                    cfg, temp_frames_dir, best_id, mini_seeds
                )
                _merge_masks(frame_masks_all, best_id, obj_masks)

                gallery, prototype = _build_gallery_from_masks(
                    best_id, frame_masks_all, all_frames_rgb, embedder, cfg, n_frames
                )
                validated_seeds[best_id]["gallery"] = gallery
                validated_seeds[best_id]["prototype"] = prototype
                print(f"    Re-ID obj{best_id}: {len(obj_masks)} mask frames, "
                      f"{len(gallery)} gallery embeds")

            # DECISION C: New object — run mini-pass, build gallery from SAM2 masks
            else:
                new_obj_id = next_obj_id
                next_obj_id += 1
                n_new_det += 1

                validated_seeds[new_obj_id] = {
                    "mask": rect_mask,
                    "seed_frame": frame,
                    "score": det["confidence"],
                    "bbox": [x1, y1, x2, y2],
                    "area": int(rect_mask.sum()),
                    "confirmed": True,
                    "class_name": det["class_name"],
                    "class_id": det["class_id"],
                    "det_confidence": det["confidence"],
                    "match_iou": 1.0,
                    "source": "detector",
                    "det_frames_seen": det_gallery_frames,
                }

                print(f"    New: obj{new_obj_id} {det['class_name']} at frame {frame}")

                obj_masks = _run_single_object_pass(
                    cfg, temp_frames_dir, new_obj_id,
                    [{"mask": rect_mask, "seed_frame": frame}]
                )
                _merge_masks(frame_masks_all, new_obj_id, obj_masks)

                # Build gallery from SAM2 masks (not det crops)
                gallery, prototype = _build_gallery_from_masks(
                    new_obj_id, frame_masks_all, all_frames_rgb, embedder, cfg, n_frames
                )
                validated_seeds[new_obj_id]["gallery"] = gallery
                validated_seeds[new_obj_id]["prototype"] = prototype
                print(f"    obj{new_obj_id}: {len(obj_masks)} mask frames, "
                      f"{len(gallery)} gallery embeds")

        # End of iterative loop
        print(f"\n  Discovery complete: {iteration} iterations")
        print(f"  Skipped (active match): {n_skipped_active}")
        print(f"  Re-ID matches (lost): {reid_matches}")
        print(f"  Temporal exclusivity merges: {n_temporal_merges}")
        print(f"  New detector objects: {n_new_det}")

        all_seeds = validated_seeds
        seed_frames_list = sorted(set(s["seed_frame"] for s in all_seeds.values()))

        shutil.rmtree(str(temp_frames_dir), ignore_errors=True)

        # ================================================================
        # Phase 5: Frame-by-frame processing
        # ================================================================
        print(f"\n--- Phase 5: Frame processing ({n_frames} frames) ---")

        print(f"  DINOv2 embedder ready (embed_dim={embedder.embed_dim})")

        event_engine = EventEngine(cfg)
        visualizer = PipelineVisualizer(cfg)

        # Create track records
        tracks: dict[int, TrackRecord] = {}
        for obj_id, seed in all_seeds.items():
            cls_name = seed.get("class_name", "unknown")
            cls_id = seed.get("class_id", -1)
            source = seed.get("source", "amg")
            tracks[obj_id] = TrackRecord(
                track_id=obj_id,
                class_name=cls_name,
                class_id=cls_id,
                state=TrackState.ACTIVE,
                first_frame=seed["seed_frame"],
                last_frame=seed["seed_frame"],
                frames_seen=0,
                seed_frame=seed["seed_frame"],
                mask_area=seed["area"],
                confirmed_by_detector=seed.get("confirmed", False),
                det_confidence=seed.get("det_confidence", 0.0),
                source=source,
            )

        # Video writer
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(
            str(run_dir / "output.mp4"), fourcc, vid_fps, (vid_w, vid_h)
        )

        clip_radius = int(cfg.event_clip_secs * vid_fps)
        frame_buffer: deque = deque(maxlen=clip_radius * 2 + 1)
        pending_clips = []

        event_log = []

        # Layer 2 prep: track which frames each track has a visible mask
        mask_presence_frames: dict[int, list[int]] = defaultdict(list)
        n_drift_removals = 0

        import supervision as sv

        for fi in range(n_frames):
            frame_rgb = all_frames_rgb[fi]
            frame_bgr = all_frames_bgr[fi]

            masks_this = frame_masks_all.get(fi, {})

            active_ids = set()
            for obj_id, mask in masks_this.items():
                area = int(mask.sum())
                if area >= cfg.min_mask_area_px:
                    seed = all_seeds.get(obj_id)
                    if seed and fi >= seed["seed_frame"]:
                        active_ids.add(obj_id)
                        mask_presence_frames[obj_id].append(fi)

            # --- Layer 3: SAM2 drift detection ---
            if fi > 0 and fi % cfg.drift_check_stride == 0:
                drifted_this_frame = set()
                for obj_id in list(active_ids):
                    rec = tracks.get(obj_id)
                    if rec is None or rec.prototype is None:
                        continue
                    mask = masks_this.get(obj_id)
                    if mask is None or mask.sum() == 0:
                        continue
                    bbox = mask_to_bbox(mask)
                    if bbox == [0, 0, 0, 0]:
                        continue
                    crop = masked_crop(frame_rgb, bbox, cfg.crop_padding,
                                       cfg.crop_size, mask=mask)
                    emb = embedder.embed(crop)
                    sim = embedder.cosine_sim(emb, rec.prototype)
                    if sim < cfg.drift_sim_thresh:
                        drifted_this_frame.add(obj_id)
                        rec.drifted = True
                        n_drift_removals += 1
                    else:
                        rec.drifted = False
                if drifted_this_frame:
                    active_ids -= drifted_this_frame
                    # Also remove from mask_presence_frames for this frame
                    for obj_id in drifted_this_frame:
                        if mask_presence_frames[obj_id] and mask_presence_frames[obj_id][-1] == fi:
                            mask_presence_frames[obj_id].pop()

            # Update track records
            for obj_id in active_ids:
                rec = tracks.get(obj_id)
                if rec is None:
                    continue

                mask = masks_this.get(obj_id)
                if mask is None or mask.sum() == 0:
                    continue
                bbox = mask_to_bbox(mask)
                if bbox == [0, 0, 0, 0]:
                    continue

                cx = (bbox[0] + bbox[2]) / 2
                cy = (bbox[1] + bbox[3]) / 2

                if rec.last_centroid is not None and rec.last_frame < fi:
                    dt = fi - rec.last_frame
                    rec.velocity = [
                        (cx - rec.last_centroid[0]) / dt,
                        (cy - rec.last_centroid[1]) / dt,
                    ]

                rec.last_bbox = bbox
                rec.last_centroid = [cx, cy]
                rec.last_frame = fi
                rec.frames_seen += 1
                # NOTE: state reset to ACTIVE happens AFTER event engine
                # so that reappearance detection can see the LOST state.
                rec.mask_area = int(mask.sum())
                rec.centroid_history.append((fi, cx, cy))
                if len(rec.centroid_history) > cfg.trail_length * 2:
                    rec.centroid_history = rec.centroid_history[-cfg.trail_length:]

            # Build sv.Detections
            if active_ids:
                xyxy_list = []
                tracker_ids = []
                class_ids = []
                for obj_id in sorted(active_ids):
                    rec = tracks.get(obj_id)
                    if rec and rec.last_bbox:
                        xyxy_list.append(rec.last_bbox)
                        tracker_ids.append(obj_id)
                        class_ids.append(rec.class_id)
                tracked_dets = sv.Detections(
                    xyxy=np.array(xyxy_list, dtype=np.float32),
                    class_id=np.array(class_ids, dtype=int),
                    confidence=np.ones(len(xyxy_list), dtype=np.float32),
                )
                tracked_dets.tracker_id = np.array(tracker_ids, dtype=int)
            else:
                tracked_dets = sv.Detections.empty()

            # Appearance updates + crop saving (skip drifted tracks)
            if fi % cfg.dino_stride == 0:
                for obj_id in active_ids:
                    rec = tracks.get(obj_id)
                    if rec is None or rec.last_bbox is None:
                        continue
                    if rec.drifted:
                        continue  # Layer 3: don't pollute gallery with drifted crops
                    mask = masks_this.get(obj_id)
                    update_track_appearance(rec, frame_rgb, rec.last_bbox, frame_hw, mask)
                    crop = masked_crop(frame_rgb, rec.last_bbox, cfg.crop_padding,
                                       cfg.crop_size, mask=mask)
                    emb = embedder.embed(crop)
                    embedder.update_prototype(rec, emb)

                    if rec.class_name not in cfg.ignore_classes:
                        _save_object_crop(objects_dir, rec, frame_rgb, fi,
                                          rec.last_bbox, mask=mask,
                                          crop_padding=cfg.crop_padding)

            # Event engine (runs BEFORE state reset so it can detect reappearances)
            new_events = event_engine.process_frame(fi, tracked_dets, tracks, frame_hw)
            for ev in new_events:
                event_log.append(ev.to_dict())

            # NOW reset reappeared tracks to ACTIVE (after event engine saw LOST state)
            for obj_id in active_ids:
                rec = tracks.get(obj_id)
                if rec is not None and rec.state == TrackState.LOST:
                    rec.state = TrackState.ACTIVE
                    rec.lost_at_frame = None

            # Visualise
            frame_events_dicts = event_log[-len(new_events):] if new_events else []
            visualizer.push_events(frame_events_dicts, fi)

            active_masks = {oid: masks_this[oid] for oid in active_ids if oid in masks_this}
            vis = visualizer.annotate_frame(frame_bgr, tracked_dets, tracks, fi,
                                            masks_by_id=active_masks)
            video_writer.write(vis)
            frame_buffer.append((fi, vis.copy()))

            # Event clips
            all_frame_events = frame_events_dicts or []
            for ev_d in all_frame_events:
                etype = ev_d.get("event", "")
                if etype == "TrackTerminated":
                    continue
                tid = ev_d.get("track_id", 0)
                cls = ev_d.get("class", "")
                reason = ev_d.get("reason", "")
                label = f"{etype}_t{tid}_{cls}"
                if reason:
                    label += f"_{reason}"
                label = label.replace(" ", "_")
                pending_clips.append((fi, fi + clip_radius, label, ev_d))

            still_pending = []
            for ev_frame, expire, label, ev_d in pending_clips:
                if fi >= expire:
                    _write_event_clip(events_dir, frame_buffer, ev_frame,
                                      clip_radius, label, vid_fps, vid_w, vid_h)
                else:
                    still_pending.append((ev_frame, expire, label, ev_d))
            pending_clips = still_pending

            if fi % cfg.vis_stride == 0 or fi == 0:
                cv2.imwrite(str(frames_dir / f"frame_{fi:04d}.png"), vis)

            if fi % 50 == 0:
                n_active = sum(1 for r in tracks.values() if r.state == TrackState.ACTIVE)
                print(f"  Frame {fi:4d}/{n_frames}: active={len(active_ids)} "
                      f"tracked={n_active} events={len(new_events)} reids={reid_matches}")

        video_writer.release()

        # Flush remaining event clips
        for ev_frame, expire, label, ev_d in pending_clips:
            _write_event_clip(events_dir, frame_buffer, ev_frame,
                              clip_radius, label, vid_fps, vid_w, vid_h)
        n_clips = len([f for f in events_dir.iterdir() if f.suffix == ".mp4"])

        elapsed = time.time() - t_start
        print(f"\nProcessed {n_frames} frames in {elapsed:.1f}s "
              f"({n_frames / max(elapsed, 0.01):.1f} FPS)")
        print(f"Video saved: {run_dir / 'output.mp4'}")
        print(f"Event clips: {n_clips} clips")

        # ================================================================
        # Phase 6: Post-processing
        # ================================================================

        for tid, rec in tracks.items():
            if rec.state == TrackState.ACTIVE:
                rec.state = TrackState.TERMINATED
                ev = EventRecord(
                    event_type=EventType.TRACK_TERMINATED,
                    frame_idx=n_frames - 1,
                    track_id=tid,
                    class_name=rec.class_name,
                )
                event_log.append(ev.to_dict())

        # --- Layer 2: Post-hoc temporal merge ---
        print(f"\n--- Phase 6 pre-pass: post-hoc temporal merge ---")
        print(f"  Drift removals during Phase 5: {n_drift_removals}")
        n_posthoc_merges = 0
        min_frames_for_merge = 3
        class_groups = defaultdict(list)
        for tid, rec in tracks.items():
            if rec.merged_into is not None:
                continue
            if rec.frames_seen < min_frames_for_merge:
                continue
            if rec.prototype is None:
                continue
            class_groups[rec.class_name].append(tid)

        for cls, tids in class_groups.items():
            if len(tids) <= 1:
                continue
            tids.sort(key=lambda t: tracks[t].first_frame)
            for i in range(len(tids)):
                tid_a = tids[i]
                rec_a = tracks[tid_a]
                if rec_a.merged_into is not None:
                    continue
                for j in range(i + 1, len(tids)):
                    tid_b = tids[j]
                    rec_b = tracks[tid_b]
                    if rec_b.merged_into is not None:
                        continue

                    # Compute embedding similarity
                    if rec_a.embed_history and rec_b.embed_history:
                        sims = [embedder.cosine_sim(ea, eb)
                                for ea in rec_a.embed_history
                                for eb in rec_b.embed_history]
                        avg_sim = float(np.mean(sims))
                    else:
                        avg_sim = embedder.cosine_sim(rec_a.prototype, rec_b.prototype)

                    if avg_sim < cfg.posthoc_embed_thresh:
                        continue

                    # Compute mask temporal overlap
                    frames_a = mask_presence_frames.get(tid_a, [])
                    frames_b = mask_presence_frames.get(tid_b, [])
                    if not frames_a or not frames_b:
                        continue
                    overlap = _temporal_overlap_ratio(frames_a, frames_b)
                    if overlap < cfg.posthoc_temporal_overlap_max:
                        # Merge: keep earlier track, absorb later
                        rec_b.merged_into = tid_a
                        n_posthoc_merges += 1
                        print(f"    Merged: #{tid_b} -> #{tid_a} ({cls}) "
                              f"embed={avg_sim:.3f} temporal_overlap={overlap:.3f}")

        if n_posthoc_merges:
            print(f"  Post-hoc merges: {n_posthoc_merges}")
        else:
            print(f"  No post-hoc merges needed")

        print("\n--- Post-processing: duplicate check (warn only) ---")
        dup_warnings = _check_duplicate_tracks(tracks, embedder, cfg)

        object_tracks = {tid: rec for tid, rec in tracks.items()
                        if rec.merged_into is None}
        unique_ids = {tid for tid, rec in object_tracks.items()
                      if rec.frames_seen >= 3}
        print(f"  Total tracks: {len(object_tracks)}")
        print(f"  Unique objects (≥3 frames): {len(unique_ids)}")
        if dup_warnings:
            print(f"  *** {len(dup_warnings)} POTENTIAL DUPLICATES DETECTED ***")
            print(f"  *** This means earlier checks have a bug — investigate ***")
        else:
            print(f"  No duplicates detected")

        # Generate description_text for all non-merged tracks
        for rec in tracks.values():
            if rec.merged_into is not None:
                continue
            parts = []
            if rec.size_category:
                parts.append(rec.size_category)
            shape = rec.shape_descriptor.get("shape", "")
            if shape:
                parts.append(shape)
            if rec.dominant_color_name:
                parts.append(rec.dominant_color_name)
            parts.append(rec.class_name)
            if len(parts) > 1:
                rec.description_text = "A " + ", ".join(parts[:-1]) + " " + parts[-1]
            else:
                rec.description_text = "A " + parts[0]

        # Write per-object descriptions (narrative markdown + JSON)
        for tid, rec in tracks.items():
            _write_object_description(objects_dir, rec, tracks)
        n_obj_folders = len([d for d in objects_dir.iterdir() if d.is_dir()])
        print(f"Object gallery: {n_obj_folders} object folders")

        # Save results
        with open(run_dir / "event_log.jsonl", "w") as f:
            for ev in event_log:
                f.write(json.dumps(ev, default=str) + "\n")

        # Narrative event log
        narrative = generate_narrative(event_log, tracks, vid_fps)
        with open(run_dir / "event_log_narrative.txt", "w", encoding="utf-8") as f:
            f.write(narrative)

        track_summary = {}
        for tid, rec in tracks.items():
            entry = {
                "class": rec.class_name,
                "description": rec.description_text,
                "first_frame": rec.first_frame,
                "last_frame": rec.last_frame,
                "frames_seen": rec.frames_seen,
                "state": rec.state.name,
                "seed_frame": rec.seed_frame,
                "mask_area": rec.mask_area,
                "source": rec.source,
                "confirmed_by_detector": rec.confirmed_by_detector,
                "det_confidence": round(rec.det_confidence, 3),
                "has_prototype": rec.prototype is not None,
                "embed_count": rec.embed_count,
                "dominant_color_rgb": rec.dominant_color,
                "dominant_color_name": rec.dominant_color_name,
                "dominant_colors": rec.dominant_colors,
                "shape_descriptor": rec.shape_descriptor,
                "size_category": rec.size_category,
                "area_px": rec.area_px,
                "aspect_ratio": rec.aspect_ratio,
                "matched_lost_track_id": rec.matched_lost_track_id,
                "reid_confidence": round(rec.reid_confidence, 4) if rec.reid_confidence else 0,
                "disappearance_reason": rec.disappearance_reason.value
                if rec.disappearance_reason else None,
                "disappearance_other_id": rec.disappearance_other_id,
                "ignored": rec.class_name in cfg.ignore_classes,
                "drifted": rec.drifted,
                "merged_into": rec.merged_into,
            }
            track_summary[str(tid)] = entry

        event_types_count = {}
        for ev in event_log:
            t = ev["event"]
            event_types_count[t] = event_types_count.get(t, 0) + 1

        reason_counts = {}
        for ev in event_log:
            if ev.get("reason"):
                r = ev["reason"]
                reason_counts[r] = reason_counts.get(r, 0) + 1

        n_from_det = sum(1 for s in all_seeds.values() if s.get("source") == "detector")
        n_seeds_confirmed = sum(1 for s in all_seeds.values()
                                if s.get("confirmed", False))

        results = {
            "video": cfg.video_name,
            "timestamp": timestamp,
            "device": cfg.device,
            "total_frames": n_frames,
            "elapsed_sec": round(elapsed, 2),
            "video_fps": round(vid_fps, 2),
            "processing_fps": round(n_frames / max(elapsed, 0.01), 2),
            "sam_backend": "sam2",
            "detector": "rtdetr-x",
            "total_seeds": len(all_seeds),
            "seed_frames": seed_frames_list,
            "seeds_from_amg": n_amg_final,
            "seeds_from_detector": n_from_det,
            "seeds_confirmed": n_seeds_confirmed + n_amg_final,
            "amg_discarded": amg_discarded,
            "reid_matches": reid_matches,
            "unique_objects": len(unique_ids),
            "raw_tracks": len(object_tracks),
            "duplicate_warnings": len(dup_warnings),
            "discovery_iterations": iteration,
            "temporal_merges_4c": n_temporal_merges,
            "posthoc_merges_6": n_posthoc_merges,
            "drift_removals": n_drift_removals,
            "config": {
                "sam2_cfg": cfg.sam2_cfg,
                "sam2_checkpoint": cfg.sam2_checkpoint,
                "rtdetr_model": cfg.rtdetr_model,
                "rtdetr_conf": cfg.rtdetr_conf,
                "det_stride": cfg.det_stride,
                "det_confirm_frames": cfg.det_confirm_frames,
                "dino_model": cfg.dino_model,
                "dino_stride": cfg.dino_stride,
                "missing_thresh_frames": cfg.missing_thresh_frames,
                "reid_embed_thresh": cfg.reid_embed_thresh,
            },
            "tracks": track_summary,
            "event_summary": event_types_count,
            "disappearance_reasons": reason_counts,
            "events": event_log,
        }
        with open(run_dir / "pipeline_results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=str)

        # Print summary
        print(f"\n{'='*60}")
        print(f"PIPELINE COMPLETE")
        print(f"Output   : {run_dir}")
        print(f"Seeds    : {len(all_seeds)} total "
              f"({n_amg_final} AMG + {n_from_det} detector, "
              f"{reid_matches} re-ID merges)")
        print(f"Tracks   : {len(tracks)} total, {len(object_tracks)} objects "
              f"(excl. merged), {len(unique_ids)} unique")
        n_merged = sum(1 for r in tracks.values() if r.merged_into is not None)
        print(f"Merges   : {n_temporal_merges} temporal (4c) + {n_posthoc_merges} post-hoc (6) "
              f"= {n_merged} total merged tracks")
        print(f"Drift    : {n_drift_removals} drift removals during Phase 5")
        if dup_warnings:
            print(f"WARN     : {len(dup_warnings)} potential duplicates (not merged — check earlier logic)")
        print(f"Events   : {len(event_log)}  {event_types_count}")
        print(f"Disappearance reasons: {reason_counts}")
        print(f"Re-ID matches: {reid_matches}")
        print(f"Runtime  : {elapsed:.1f}s ({n_frames / max(elapsed, 0.01):.1f} FPS)")
        print(f"{'='*60}")

        del embedder, event_engine, visualizer
        gc.collect()

        return str(run_dir)
