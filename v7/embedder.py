"""DINOv2 embedding + EMA prototype + re-ID gallery matching + appearance attributes."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .config import PipelineConfig
from .data_types import TrackRecord


def preprocess_for_dino(crop_rgb: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(crop_rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (tensor - mean) / std


def masked_crop(frame_rgb: np.ndarray, bbox: list, padding: int = 15,
                target_size: int = 224, mask: np.ndarray | None = None) -> np.ndarray:
    import cv2
    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)
    if x2 <= x1 or y2 <= y1:
        return np.zeros((target_size, target_size, 3), dtype=np.uint8)
    crop = frame_rgb[y1:y2, x1:x2].copy()
    if mask is not None:
        mask_crop = mask[y1:y2, x1:x2]
        crop[~mask_crop] = 0
    return cv2.resize(crop, (target_size, target_size))


def extract_dominant_color(frame_rgb, bbox, mask=None):
    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return [0, 0, 0]
    crop = frame_rgb[y1:y2, x1:x2]
    if mask is not None:
        mask_crop = mask[y1:y2, x1:x2]
        pixels = crop[mask_crop]
    else:
        brightness = crop.mean(axis=2)
        pixels = crop[brightness > 15]
    if len(pixels) == 0:
        return [0, 0, 0]
    return [int(v) for v in pixels.mean(axis=0)]


def compute_size_category(bbox, frame_hw):
    x1, y1, x2, y2 = bbox
    obj_area = (x2 - x1) * (y2 - y1)
    frame_area = frame_hw[0] * frame_hw[1]
    if frame_area == 0:
        return "unknown"
    ratio = obj_area / frame_area
    if ratio < 0.02:
        return "small"
    elif ratio < 0.10:
        return "medium"
    return "large"


def compute_bbox_attributes(bbox):
    x1, y1, x2, y2 = bbox
    bw = max(0, x2 - x1)
    bh = max(0, y2 - y1)
    area = int(bw * bh)
    aspect = round(bw / bh, 3) if bh > 0 else 0.0
    return area, aspect


def update_track_appearance(track, frame_rgb, bbox, frame_hw, mask=None):
    track.dominant_color = extract_dominant_color(frame_rgb, bbox, mask)
    track.size_category = compute_size_category(bbox, frame_hw)
    track.area_px, track.aspect_ratio = compute_bbox_attributes(bbox)


class DINOv2Embedder:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.model = torch.hub.load(
            "facebookresearch/dinov2", cfg.dino_model, verbose=False
        )
        self.model.eval()
        self.model.to(cfg.device)
        with torch.no_grad():
            dummy = torch.randn(1, 3, cfg.crop_size, cfg.crop_size).to(cfg.device)
            self.embed_dim = self.model(dummy).shape[1]

    def embed(self, crop_rgb):
        tensor = preprocess_for_dino(crop_rgb).unsqueeze(0).to(self.cfg.device)
        with torch.no_grad():
            emb = self.model(tensor).squeeze(0).cpu().numpy()
        return emb

    def update_prototype(self, track, embedding):
        if track.prototype is None:
            track.prototype = embedding.copy()
        else:
            alpha = self.cfg.ema_alpha
            track.prototype = alpha * track.prototype + (1 - alpha) * embedding
        track.embed_count += 1
        track.embed_history.append(embedding.copy())

    def cosine_sim(self, a, b):
        a_n = a / (np.linalg.norm(a) + 1e-8)
        b_n = b / (np.linalg.norm(b) + 1e-8)
        return float(np.dot(a_n, b_n))

    def color_distance(self, color_a, color_b):
        if not color_a or not color_b:
            return 1.0
        diff = np.array(color_a, dtype=float) - np.array(color_b, dtype=float)
        return float(np.linalg.norm(diff) / 441.67)

    def multi_cue_match(self, track, candidates, embedding, embed_thresh=0.4):
        best_id = None
        best_score = -1.0
        best_details = {}

        for tid, cand in candidates.items():
            if cand.prototype is None:
                continue

            if cand.embed_history:
                sims = [self.cosine_sim(embedding, h) for h in cand.embed_history]
                emb_sim = float(np.mean(sims))
            else:
                emb_sim = self.cosine_sim(embedding, cand.prototype)

            color_sim = 1.0 - self.color_distance(track.dominant_color, cand.dominant_color)
            size_sim = 1.0 if track.size_category == cand.size_category else 0.0
            score = 0.6 * emb_sim + 0.2 * color_sim + 0.2 * size_sim

            details = {
                "candidate_track_id": tid,
                "candidate_class": cand.class_name,
                "embedding_sim": round(emb_sim, 4),
                "color_sim": round(color_sim, 4),
                "size_sim": round(size_sim, 4),
                "combined_score": round(score, 4),
            }

            if score > best_score:
                best_score = score
                best_id = tid
                best_details = details

        if best_id is not None and best_score >= self.cfg.reid_combined_thresh:
            emb_sim = best_details.get("embedding_sim", 0)
            if emb_sim >= embed_thresh:
                return best_id, best_score, best_details

        return None, best_score, best_details
