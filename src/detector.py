"""RT-DETR object detector — validates SAM masks and discovers new objects."""

from __future__ import annotations

import gc
import numpy as np

from .config import PipelineConfig


def bbox_iou(a: list, b: list) -> float:
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def mask_to_bbox(mask: np.ndarray) -> list:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


class ObjectDetector:
    """RT-DETR-X wrapper for object detection and validation."""

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self._model = None
        self.class_names: dict = {}

    def _load(self):
        from ultralytics import RTDETR
        self._model = RTDETR(str(self.cfg.rtdetr_model_path))
        self.class_names = self._model.names

    def detect(self, frame_bgr: np.ndarray) -> list[dict]:
        """Run detection on a single frame.

        Returns list of dicts: {bbox, class_name, class_id, confidence}
        """
        if self._model is None:
            self._load()

        results = self._model(frame_bgr, conf=self.cfg.rtdetr_conf, verbose=False)[0]
        detections = []
        for i in range(len(results.boxes)):
            det = {
                "bbox": results.boxes.xyxy[i].tolist(),
                "class_name": self.class_names.get(int(results.boxes.cls[i]), "unknown"),
                "class_id": int(results.boxes.cls[i]),
                "confidence": float(results.boxes.conf[i]),
            }
            detections.append(det)
        return detections

    def detect_sweep(self, frames_bgr: list, n_frames: int) -> dict[int, list[dict]]:
        """Run detection on every det_stride-th frame.

        Returns {frame_idx: [detections]}
        """
        if self._model is None:
            self._load()

        all_dets = {}
        det_frames = list(range(0, n_frames, self.cfg.det_stride))
        for fi in det_frames:
            dets = self.detect(frames_bgr[fi])
            all_dets[fi] = dets
            if fi % 50 == 0:
                print(f"    Det frame {fi}/{n_frames}: {len(dets)} detections")
        return all_dets

    def validate_seeds(
        self,
        seeds: dict[int, dict],
        det_results: dict[int, list[dict]],
        total_pixels: int,
    ) -> tuple[dict[int, dict], dict[int, list[int]], set]:
        """Validate AMG seeds against detector results.

        For each seed, check if any detector bbox overlaps its mask bbox.
        Also detect when multiple seeds map to one detector bbox (merge candidates).

        Args:
            seeds: {obj_id: {mask, seed_frame, score, bbox, area}}
            det_results: {frame_idx: [detections]}
            total_pixels: frame area for filtering

        Returns:
            validated_seeds: seeds that were confirmed by detector
            merge_groups: {det_key: [obj_ids]} — multiple seeds matching one detection
            matched_det_keys: set of (frame_idx, det_idx) already matched to seeds
        """
        match_iou = self.cfg.det_match_iou

        # For each seed, find best matching detection on nearest det frame
        seed_to_det = {}  # obj_id -> best detection dict
        det_to_seeds = {}  # (frame_idx, det_idx) -> [obj_ids]

        for obj_id, seed in seeds.items():
            sf = seed["seed_frame"]
            # Find closest detection frame
            det_frames = sorted(det_results.keys())
            closest = min(det_frames, key=lambda f: abs(f - sf))
            dets = det_results.get(closest, [])

            seed_bbox = seed["bbox"]
            if seed_bbox == [0, 0, 0, 0]:
                continue

            best_iou = 0.0
            best_det_idx = -1
            best_det = None

            for di, det in enumerate(dets):
                iou = bbox_iou(seed_bbox, det["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_det_idx = di
                    best_det = det

            if best_iou >= match_iou and best_det is not None:
                seed_to_det[obj_id] = {**best_det, "match_iou": best_iou}
                key = (closest, best_det_idx)
                det_to_seeds.setdefault(key, []).append(obj_id)

        # Build validated seeds
        validated = {}
        for obj_id, seed in seeds.items():
            if obj_id in seed_to_det:
                det = seed_to_det[obj_id]
                seed["confirmed"] = True
                seed["class_name"] = det["class_name"]
                seed["class_id"] = det["class_id"]
                seed["det_confidence"] = det["confidence"]
                seed["match_iou"] = det["match_iou"]
                validated[obj_id] = seed
            # else: not confirmed → discard

        # Find merge groups (multiple seeds → one detection)
        merge_groups = {}
        for key, obj_ids in det_to_seeds.items():
            if len(obj_ids) > 1:
                merge_groups[key] = obj_ids

        matched_det_keys = set(det_to_seeds.keys())

        return validated, merge_groups, matched_det_keys

    def discover_new_objects(
        self,
        det_results: dict[int, list[dict]],
        live_track_bboxes_per_frame: dict[int, dict[int, list]],
        total_pixels: int,
        matched_det_keys: set = None,
        early_stop: bool = False,
    ) -> list[dict]:
        """Discover detector objects not matched by any existing track.

        Uses frame-by-frame IoU tracking across consecutive detection frames.
        Requires det_confirm_frames continuous detections (allowing a small gap)
        before confirming an object.  Seeds at the first frame of the confirmed
        continuous stretch.

        Args:
            det_results: {frame_idx: [detections]}
            live_track_bboxes_per_frame: {frame_idx: {obj_id: [x1,y1,x2,y2]}}
            total_pixels: frame area for filtering
            matched_det_keys: (frame_idx, det_idx) pairs already matched to seeds
            early_stop: if True, return immediately when the first track is confirmed

        Returns:
            list of new object dicts with frame, det, n_appearances, frames_seen,
            continuous_length, det_keys
        """
        if matched_det_keys is None:
            matched_det_keys = set()

        match_iou = self.cfg.det_match_iou
        track_iou = 0.65     # IoU threshold for frame-to-frame identity matching
        confirm_frames = self.cfg.det_confirm_frames
        det_stride = max(1, self.cfg.det_stride)
        max_gap = 2 * det_stride  # tolerate 2-frame gap for robustness

        # ------------------------------------------------------------------
        # Step 1: Filter detections per frame
        # ------------------------------------------------------------------
        filtered_per_frame: dict[int, list] = {}
        for fi in sorted(det_results.keys()):
            dets = det_results[fi]
            frame_dets = []
            for di, det in enumerate(dets):
                if (fi, di) in matched_det_keys:
                    continue
                bbox = det["bbox"]
                det_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                if det_area / total_pixels < self.cfg.det_new_obj_min_area:
                    continue
                if det["class_name"] in self.cfg.ignore_classes:
                    continue

                # Check overlap against LIVE track bboxes on this frame
                overlaps_track = False
                frame_bboxes = live_track_bboxes_per_frame.get(fi, {})
                for oid, track_bbox in frame_bboxes.items():
                    if bbox_iou(bbox, track_bbox) > match_iou:
                        overlaps_track = True
                        break
                if overlaps_track:
                    continue

                frame_dets.append({"det": det, "det_idx": di})
            filtered_per_frame[fi] = frame_dets

        # ------------------------------------------------------------------
        # Step 2: Frame-by-frame IoU tracking
        # ------------------------------------------------------------------
        active_tracks: list[dict] = []   # {class_name, bbox, frames, last_frame}
        finished_tracks: list[dict] = []

        for fi in sorted(filtered_per_frame.keys()):
            dets = filtered_per_frame[fi]

            # Finalize stale tracks (gap exceeded)
            still_active = []
            for trk in active_tracks:
                if fi - trk["last_frame"] > max_gap:
                    finished_tracks.append(trk)
                else:
                    still_active.append(trk)
            active_tracks = still_active

            # Greedy IoU matching — highest IoU first
            pairs = []
            for di, d in enumerate(dets):
                for ti, trk in enumerate(active_tracks):
                    if trk["class_name"] != d["det"]["class_name"]:
                        continue
                    iou_val = bbox_iou(d["det"]["bbox"], trk["bbox"])
                    if iou_val > track_iou:
                        pairs.append((iou_val, di, ti))
            pairs.sort(reverse=True)

            matched_di: set[int] = set()
            matched_ti: set[int] = set()
            for iou_val, di, ti in pairs:
                if di in matched_di or ti in matched_ti:
                    continue
                d = dets[di]
                active_tracks[ti]["bbox"] = d["det"]["bbox"]
                active_tracks[ti]["frames"].append((fi, d["det"], d["det_idx"]))
                active_tracks[ti]["last_frame"] = fi
                matched_di.add(di)
                matched_ti.add(ti)

            # Create new tracks for unmatched detections
            for di, d in enumerate(dets):
                if di not in matched_di:
                    active_tracks.append({
                        "class_name": d["det"]["class_name"],
                        "bbox": list(d["det"]["bbox"]),
                        "frames": [(fi, d["det"], d["det_idx"])],
                        "last_frame": fi,
                    })

            # Early stopping: return first confirmed track immediately
            if early_stop:
                for trk in active_tracks:
                    if len(trk["frames"]) >= confirm_frames:
                        frame_to_det = {}
                        det_keys_out = []
                        for f, det, di in trk["frames"]:
                            frame_to_det[f] = det
                            det_keys_out.append((f, di))
                        det_frames = sorted(frame_to_det.keys())
                        seed_det = frame_to_det[det_frames[0]]
                        return [{
                            "frame": det_frames[0],
                            "det": seed_det,
                            "n_appearances": len(det_frames),
                            "frames_seen": det_frames,
                            "continuous_length": len(det_frames),
                            "per_frame_dets": frame_to_det,
                            "det_keys": det_keys_out,
                        }]

        # Flush remaining active tracks
        finished_tracks.extend(active_tracks)

        # ------------------------------------------------------------------
        # Step 3: Find continuous stretches → confirm objects
        # ------------------------------------------------------------------
        new_objects = []

        for trk in finished_tracks:
            det_frames = sorted(set(fi for fi, _, _ in trk["frames"]))
            if len(det_frames) < confirm_frames:
                continue

            # Frame → detection lookup + det_keys accumulation
            frame_to_det: dict[int, dict] = {}
            det_keys_out = []
            for fi, det, di in trk["frames"]:
                frame_to_det[fi] = det
                det_keys_out.append((fi, di))

            # Find continuous runs (gap ≤ max_gap between consecutive detections)
            runs: list[tuple] = []   # (start, end, n_dets)
            run_start = det_frames[0]
            run_end = det_frames[0]
            run_count = 1

            for fi in det_frames[1:]:
                if fi - run_end <= max_gap:
                    run_end = fi
                    run_count += 1
                else:
                    runs.append((run_start, run_end, run_count))
                    run_start = fi
                    run_end = fi
                    run_count = 1
            runs.append((run_start, run_end, run_count))

            # Confirm the first run that meets the threshold
            for start, end, count in runs:
                if count >= confirm_frames:
                    seed_det = frame_to_det.get(start)
                    if seed_det is None:
                        continue
                    new_objects.append({
                        "frame": start,
                        "det": seed_det,
                        "n_appearances": len(det_frames),
                        "frames_seen": det_frames,
                        "continuous_length": count,
                        "per_frame_dets": dict(frame_to_det),
                        "det_keys": det_keys_out,
                    })
                    break   # one seed per track (earliest confirmed run)

        return new_objects

    def release(self):
        del self._model
        self._model = None
        gc.collect()
