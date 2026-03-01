"""Pipeline configuration — all knobs in one place."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PipelineConfig:
    # -- Paths ------------------------------------------------------------
    project_root: Path = Path(__file__).resolve().parent.parent
    video_dir: Path = None
    model_dir: Path = None
    tests_dir: Path = None
    video_name: str = "cgt_frames_0002.mp4"

    # -- SAM2 -------------------------------------------------------------
    sam2_cfg: str = "configs/sam2.1/sam2.1_hiera_t.yaml"
    sam2_checkpoint: str = "sam2.1_hiera_tiny.pt"

    # AMG params
    amg_points_per_side: int = 16
    amg_points_per_batch: int = 64
    amg_pred_iou_thresh: float = 0.6
    amg_stability_thresh: float = 0.75
    amg_min_area_ratio: float = 0.005
    amg_max_area_ratio: float = 0.15
    amg_overlap_iou_thresh: float = 0.7
    max_seed_objects: int = 20  # raised — detector will filter

    # Mid-video reseeding
    reseed_interval_frames: int = 60
    new_object_iou_thresh: float = 0.3

    # Propagation
    mask_score_thresh: float = 0.0
    min_mask_area_px: int = 50

    # -- RT-DETR (object detector / validator) ----------------------------
    rtdetr_model: str = "rtdetr-x.pt"
    rtdetr_conf: float = 0.6
    det_stride: int = 1            # run detector every N frames (1 = every frame)
    det_match_iou: float = 0.50    # min IoU to match detector bbox to SAM mask
    det_confirm_frames: int = 15   # require N continuous det-frames to confirm new object
    det_new_obj_min_area: float = 0.003  # min area ratio for detector-discovered objects
    max_discovery_iterations: int = 50  # safety limit on iterative discovery loop

    # -- DINOv2 -----------------------------------------------------------
    dino_model: str = "dinov2_vits14"
    dino_embed_dim: int = 384
    dino_stride: int = 5
    crop_size: int = 224
    crop_padding: int = 15
    ema_alpha: float = 0.8

    # -- Event engine -----------------------------------------------------
    missing_thresh_frames: int = 15
    edge_margin_px: int = 30
    overlap_iou_thresh: float = 0.15
    container_classes: list = field(default_factory=lambda: [
        "cup", "bowl", "vase", "bottle", "potted plant",
    ])
    hand_classes: list = field(default_factory=lambda: ["person"])
    ignore_classes: list = field(default_factory=list)

    # -- Re-ID ------------------------------------------------------------
    reid_embed_thresh: float = 0.6
    reid_combined_thresh: float = 0.6
    temporal_overlap_thresh: float = 0.2   # max frame overlap to be "temporally exclusive"
    relaxed_reid_thresh: float = 0.35      # relaxed embed thresh for temporally exclusive pairs

    # -- Post-hoc temporal merge (Phase 6) ---------------------------------
    posthoc_temporal_overlap_max: float = 0.2  # max mask temporal overlap to merge
    posthoc_embed_thresh: float = 0.35         # min embed sim to consider merging

    # -- SAM2 drift detection (Phase 5) ------------------------------------
    drift_check_stride: int = 10    # check drift every N frames
    drift_sim_thresh: float = 0.30  # min sim to prototype; below = drifted

    # -- Visualization ----------------------------------------------------
    vis_stride: int = 30
    vis_show_trails: bool = True
    vis_show_masks: bool = True
    vis_show_contours: bool = True
    vis_mask_alpha: float = 0.35
    trail_length: int = 20
    event_clip_secs: float = 2.0

    # -- Runtime ----------------------------------------------------------
    device: str = "cpu"
    max_frames: int = 0

    def __post_init__(self):
        self.video_dir = self.project_root / "data" / "videos"
        self.model_dir = self.project_root / "models"
        self.tests_dir = self.project_root / "outputs"

    @property
    def video_path(self) -> Path:
        return self.video_dir / self.video_name

    @property
    def sam2_checkpoint_path(self) -> Path:
        return self.model_dir / self.sam2_checkpoint

    @property
    def rtdetr_model_path(self) -> Path:
        # Check models/ first, then obj_detection_comparison/
        p = self.model_dir / self.rtdetr_model
        if p.exists():
            return p
        return p
