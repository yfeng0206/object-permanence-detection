"""DINOv2 embedding + EMA prototype + re-ID gallery matching + appearance attributes."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .config import PipelineConfig
from .data_types import TrackRecord

# -- Named color table ---------------------------------------------------

NAMED_COLORS = {
    "red": (255, 0, 0), "dark red": (139, 0, 0), "orange": (255, 165, 0),
    "yellow": (255, 255, 0), "green": (0, 128, 0), "dark green": (0, 100, 0),
    "light green": (144, 238, 144), "blue": (0, 0, 255), "light blue": (173, 216, 230),
    "dark blue": (0, 0, 139), "teal": (0, 128, 128), "purple": (128, 0, 128),
    "pink": (255, 192, 203), "brown": (139, 69, 19), "tan": (210, 180, 140),
    "white": (255, 255, 255), "light gray": (192, 192, 192), "gray": (128, 128, 128),
    "dark gray": (64, 64, 64), "black": (0, 0, 0), "silver": (192, 192, 192),
    "gold": (255, 215, 0), "beige": (245, 245, 220), "navy": (0, 0, 128),
    "olive": (128, 128, 0), "maroon": (128, 0, 0),
}

_COLOR_ARRAY = np.array(list(NAMED_COLORS.values()), dtype=np.float64)
_COLOR_NAMES = list(NAMED_COLORS.keys())


def rgb_to_named_color(rgb) -> str:
    """Map an RGB triplet to the nearest named color (Euclidean distance)."""
    if rgb is None or len(rgb) != 3:
        return ""
    arr = np.array(rgb, dtype=np.float64)
    dists = np.linalg.norm(_COLOR_ARRAY - arr, axis=1)
    return _COLOR_NAMES[int(np.argmin(dists))]


def extract_dominant_colors(frame_rgb, bbox, mask=None, n_colors=2):
    """Extract top-N dominant colors using hand-rolled k-means (numpy only).

    Returns list of {"rgb": [R,G,B], "name": "blue", "fraction": 0.65}.
    """
    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return []
    crop = frame_rgb[y1:y2, x1:x2]
    if mask is not None:
        mask_crop = mask[y1:y2, x1:x2]
        pixels = crop[mask_crop].astype(np.float64)
    else:
        brightness = crop.mean(axis=2)
        pixels = crop[brightness > 15].astype(np.float64)
    if len(pixels) < n_colors:
        return []

    # Subsample for speed
    max_px = 1000
    if len(pixels) > max_px:
        idx = np.random.default_rng(42).choice(len(pixels), max_px, replace=False)
        pixels = pixels[idx]

    # k-means (10 iterations)
    rng = np.random.default_rng(0)
    centers = pixels[rng.choice(len(pixels), n_colors, replace=False)].copy()
    for _ in range(10):
        dists = np.linalg.norm(pixels[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        for k in range(n_colors):
            members = pixels[labels == k]
            if len(members) > 0:
                centers[k] = members.mean(axis=0)

    # Compute fractions and sort by dominance
    dists = np.linalg.norm(pixels[:, None, :] - centers[None, :, :], axis=2)
    labels = np.argmin(dists, axis=1)
    results = []
    for k in range(n_colors):
        frac = float((labels == k).sum()) / len(labels)
        rgb_int = [int(round(v)) for v in centers[k]]
        results.append({
            "rgb": rgb_int,
            "name": rgb_to_named_color(rgb_int),
            "fraction": round(frac, 3),
        })
    results.sort(key=lambda x: -x["fraction"])
    return results


def compute_mask_shape(mask):
    """Compute shape descriptors from a SAM2 binary mask using cv2 contours.

    Returns {"shape": "round", "circularity": 0.85, "solidity": 0.95, "aspect_ratio": 1.1}.
    """
    import cv2
    if mask is None or mask.sum() == 0:
        return {}
    mask_u8 = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {}
    # Use largest contour
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area < 10:
        return {}
    perimeter = cv2.arcLength(contour, True)
    circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0.0
    _, _, bw, bh = cv2.boundingRect(contour)
    aspect_ratio = bw / bh if bh > 0 else 1.0

    # Map to shape label
    if circularity > 0.75:
        shape = "round"
    elif aspect_ratio > 2.5 or aspect_ratio < 0.4:
        shape = "elongated"
    elif solidity < 0.7:
        shape = "irregular"
    else:
        shape = "rectangular"

    return {
        "shape": shape,
        "circularity": round(float(circularity), 3),
        "solidity": round(float(solidity), 3),
        "aspect_ratio": round(float(aspect_ratio), 3),
    }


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
    track.dominant_color_name = rgb_to_named_color(track.dominant_color)
    track.dominant_colors = extract_dominant_colors(frame_rgb, bbox, mask)
    track.size_category = compute_size_category(bbox, frame_hw)
    track.area_px, track.aspect_ratio = compute_bbox_attributes(bbox)
    if mask is not None:
        track.shape_descriptor = compute_mask_shape(mask)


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
