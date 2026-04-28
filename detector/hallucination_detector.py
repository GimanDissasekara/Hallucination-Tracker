"""
hallucination_detector.py
==========================
Detects geometry hallucinations in multi-view rendered images using a
combination of:

  1. **CLIP Semantic Consistency**  – cosine similarity between view embeddings;
     high variance → semantic drift → Janus / multi-face hallucination.

  2. **Depth Discontinuity Score**  – laplacian of depth map reveals floating
     geometry and disconnected surface patches.

  3. **Normal Consistency Score**   – reconstructed surface normals from depth
     should vary smoothly; sudden flips signal surface inversions.

  4. **Silhouette Asymmetry Score** – opposite views of a symmetric object
     (0° vs 180°) should have similar silhouette area; large difference → Janus.

  5. **Edge Density Variance**      – view-wise Canny edge density; extreme
     variance signals structural inconsistency across viewpoints.

Each detector produces a per-view scalar score (higher = more anomalous),
plus a global geometry hallucination score in [0, 1].
"""

import logging
import math
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

import numpy as np
import cv2
from scipy.ndimage import laplace
from skimage.metrics import structural_similarity as ssim

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Data Structures
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ViewScore:
    """Per-view hallucination scores (all in [0, 1], higher = worse)."""
    view_id:              int
    azimuth_deg:          float
    elevation_deg:        float
    clip_deviation:       float = 0.0   # semantic drift from mean embedding
    depth_discontinuity:  float = 0.0   # surface float / disconnected patches
    normal_inconsistency: float = 0.0   # surface normal flip severity
    silhouette_asymmetry: float = 0.0   # left-right or opposite-view asymmetry
    edge_density:         float = 0.0   # normalised Canny edge density
    composite_score:      float = 0.0   # weighted combination


@dataclass
class HallucinationReport:
    """Aggregate report for one 3D mesh across all views."""
    mesh_name:             str
    n_views:               int
    view_scores:           List[ViewScore]
    global_score:          float          # overall hallucination severity [0,1]
    janus_detected:        bool
    floater_detected:      bool
    normal_flip_detected:  bool
    worst_view_id:         int
    summary:               str
    # Raw arrays for downstream loss computation
    clip_similarities:     np.ndarray = field(default_factory=lambda: np.array([]))
    depth_maps:            List[np.ndarray] = field(default_factory=list)


# ──────────────────────────────────────────────────────────────────────────────
# Individual Detectors
# ──────────────────────────────────────────────────────────────────────────────

class _CLIPConsistencyDetector:
    """
    Encodes each rendered view with CLIP and measures per-view deviation from
    the mean embedding. High deviation → semantic view inconsistency (Janus).

    Falls back to SSIM-based consistency if CLIP is not available.
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._model = None
        self._preprocess = None
        self._available = False
        self._try_load_clip()

    def _try_load_clip(self):
        try:
            import torch, clip  # noqa: F401
            self._model, self._preprocess = clip.load("ViT-B/32", device=self.device)
            self._model.eval()
            self._available = True
            logger.info("CLIP loaded on %s.", self.device)
        except ImportError:
            logger.warning("CLIP not available; falling back to SSIM consistency.")

    def compute(self, renders: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns:
            similarities : [N] cosine similarity of each view to mean embedding.
            deviations   : [N] 1 - similarity (used as anomaly score).
        """
        if self._available:
            return self._clip_compute(renders)
        return self._ssim_fallback(renders)

    def _clip_compute(self, renders):
        import torch
        import clip
        from PIL import Image

        images = [Image.fromarray(r["color"][:, :, :3]) for r in renders]
        tensors = torch.stack([self._preprocess(img) for img in images]).to(self.device)

        with torch.no_grad():
            feats = self._model.encode_image(tensors).float()
            feats = feats / (feats.norm(dim=-1, keepdim=True) + 1e-8)

        mean_feat = feats.mean(dim=0, keepdim=True)
        mean_feat = mean_feat / (mean_feat.norm() + 1e-8)
        sims = (feats @ mean_feat.T).squeeze().cpu().numpy()
        devs = 1.0 - np.clip(sims, 0.0, 1.0)
        return sims, devs

    def _ssim_fallback(self, renders):
        grays = [
            cv2.cvtColor(r["color"][:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            for r in renders
        ]
        mean_gray = np.mean(grays, axis=0)
        sims = np.array([
            ssim(g, mean_gray, data_range=1.0) for g in grays
        ])
        devs = 1.0 - np.clip(sims, 0.0, 1.0)
        return sims, devs


class _DepthDiscontinuityDetector:
    """
    Applies a Laplacian filter to each depth map.  
    Large absolute Laplacian values indicate depth discontinuities
    caused by floating geometry or disconnected surfaces.
    """

    def compute(self, depth_map: np.ndarray) -> float:
        """
        Args:
            depth_map: [H, W] float32 depth values (0 = no surface).

        Returns:
            Normalised discontinuity score in [0, 1].
        """
        valid_mask = depth_map > 0.0
        if valid_mask.sum() < 100:
            return 0.0

        # Normalise depth to [0,1]
        d_min, d_max = depth_map[valid_mask].min(), depth_map[valid_mask].max()
        norm_depth = np.where(
            valid_mask,
            (depth_map - d_min) / (d_max - d_min + 1e-8),
            0.0,
        )

        lap = np.abs(laplace(norm_depth))
        score = float(lap[valid_mask].mean())
        return min(score * 10.0, 1.0)   # scale empirically


class _NormalConsistencyDetector:
    """
    Estimates surface normals from the depth map using finite differences
    and measures the fraction of pixels with inverted Z-normals (back-facing).
    Back-facing normals visible in front-facing views → surface inversions.
    """

    def compute(self, depth_map: np.ndarray) -> float:
        """
        Returns:
            Fraction of valid pixels with anomalous (inverted) normals [0, 1].
        """
        h, w = depth_map.shape
        dz_dy = np.gradient(depth_map, axis=0)
        dz_dx = np.gradient(depth_map, axis=1)

        # Normal in camera space: [-dz/dx, -dz/dy, 1]
        nx = -dz_dx
        ny = -dz_dy
        nz = np.ones_like(depth_map)
        magnitude = np.sqrt(nx**2 + ny**2 + nz**2) + 1e-8
        nz_norm = nz / magnitude

        valid = depth_map > 0.0
        if valid.sum() < 100:
            return 0.0

        # Inverted normals have nz < 0 (facing away from camera)
        n_inverted = (nz_norm[valid] < 0).sum()
        return float(n_inverted) / valid.sum()


class _SilhouetteAsymmetryDetector:
    """
    Compares silhouette masks of paired opposing views (azimuth 0° vs 180°,
    90° vs 270°, etc.).  
    A symmetric object should have nearly equal silhouette areas.
    Large area ratios → asymmetric geometry → Janus hallucination.
    """

    def compute_pair(
        self,
        depth_a: np.ndarray,
        depth_b: np.ndarray,
    ) -> float:
        """
        Args:
            depth_a, depth_b: Depth maps of two opposing views.

        Returns:
            Asymmetry score in [0, 1].
        """
        mask_a = (depth_a > 0).astype(np.float32)
        mask_b = (depth_b > 0).astype(np.float32)
        area_a = mask_a.sum()
        area_b = mask_b.sum()
        if area_a + area_b < 1:
            return 0.0
        asymmetry = abs(area_a - area_b) / (max(area_a, area_b) + 1e-8)
        return float(asymmetry)

    def compute_all(
        self,
        renders: List[Dict],
    ) -> np.ndarray:
        """
        Compute per-view silhouette asymmetry by pairing each view with its
        nearest azimuth-opposite.

        Returns:
            asymmetry_scores: [N] per-view score.
        """
        n = len(renders)
        scores = np.zeros(n)
        azimuths = np.array([r["azimuth_deg"] for r in renders])
        depths   = [r["depth"] for r in renders]

        for i in range(n):
            target_az = (azimuths[i] + 180.0) % 360.0
            diff = np.abs(azimuths - target_az)
            j = int(np.argmin(diff))
            scores[i] = self.compute_pair(depths[i], depths[j])
        return scores


class _EdgeDensityDetector:
    """
    Computes normalised Canny edge density per view.  
    High variance across views indicates structural inconsistency.
    """

    def compute(self, color_img: np.ndarray) -> float:
        gray = cv2.cvtColor(color_img[:, :, :3], cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, threshold1=50, threshold2=150)
        density = float(edges.sum()) / (edges.shape[0] * edges.shape[1] * 255)
        return density


# ──────────────────────────────────────────────────────────────────────────────
# Main Detector
# ──────────────────────────────────────────────────────────────────────────────

# Composite score weights  (must sum to 1.0)
_WEIGHTS = {
    "clip_deviation":       0.35,
    "depth_discontinuity":  0.25,
    "normal_inconsistency": 0.20,
    "silhouette_asymmetry": 0.15,
    "edge_density_var":     0.05,
}

# Anomaly thresholds
_JANUS_THRESHOLD          = 0.40   # silhouette asymmetry mean
_FLOATER_THRESHOLD        = 0.30   # depth discontinuity mean
_NORMAL_FLIP_THRESHOLD    = 0.15   # normal inconsistency mean


class GeometryHallucinationDetector:
    """
    High-level detector that orchestrates all sub-detectors and produces a
    consolidated HallucinationReport.

    Usage
    -----
    >>> detector = GeometryHallucinationDetector()
    >>> report   = detector.detect(renders, mesh_name="bunny")
    >>> print(report.global_score, report.janus_detected)
    """

    def __init__(self, clip_device: str = "cpu"):
        self._clip   = _CLIPConsistencyDetector(device=clip_device)
        self._depth  = _DepthDiscontinuityDetector()
        self._normal = _NormalConsistencyDetector()
        self._silh   = _SilhouetteAsymmetryDetector()
        self._edge   = _EdgeDensityDetector()

    # ------------------------------------------------------------------
    def detect(
        self,
        renders: List[Dict],
        mesh_name: str = "mesh",
    ) -> HallucinationReport:
        """
        Run all detectors on a list of multi-view renders.

        Args:
            renders:   Output of MultiViewRenderer.render_mesh().
            mesh_name: Label for the report.

        Returns:
            HallucinationReport with per-view and global scores.
        """
        n = len(renders)
        logger.info(f"Running hallucination detection on {n} views …")

        # ── 1. CLIP Semantic Consistency ──────────────────────────────
        clip_sims, clip_devs = self._clip.compute(renders)

        # ── 2. Depth Discontinuity ────────────────────────────────────
        depth_disc = np.array([
            self._depth.compute(r["depth"]) for r in renders
        ])

        # ── 3. Normal Consistency ─────────────────────────────────────
        normal_inc = np.array([
            self._normal.compute(r["depth"]) for r in renders
        ])

        # ── 4. Silhouette Asymmetry ───────────────────────────────────
        silh_asym = self._silh.compute_all(renders)

        # ── 5. Edge Density ───────────────────────────────────────────
        edge_dens = np.array([
            self._edge.compute(r["color"]) for r in renders
        ])
        edge_var_score = float(np.var(edge_dens))
        edge_var_score = min(edge_var_score * 100.0, 1.0)

        # ── Composite per-view score ──────────────────────────────────
        composites = (
            _WEIGHTS["clip_deviation"]       * clip_devs
            + _WEIGHTS["depth_discontinuity"]  * depth_disc
            + _WEIGHTS["normal_inconsistency"] * normal_inc
            + _WEIGHTS["silhouette_asymmetry"] * silh_asym
            + _WEIGHTS["edge_density_var"]     * np.full(n, edge_var_score)
        )

        # ── Build per-view scores ─────────────────────────────────────
        view_scores: List[ViewScore] = []
        for i, r in enumerate(renders):
            view_scores.append(ViewScore(
                view_id              = r["view_id"],
                azimuth_deg          = r["azimuth_deg"],
                elevation_deg        = r["elevation_deg"],
                clip_deviation       = float(clip_devs[i]),
                depth_discontinuity  = float(depth_disc[i]),
                normal_inconsistency = float(normal_inc[i]),
                silhouette_asymmetry = float(silh_asym[i]),
                edge_density         = float(edge_dens[i]),
                composite_score      = float(composites[i]),
            ))

        # ── Global score ──────────────────────────────────────────────
        global_score   = float(composites.mean())
        worst_view_id  = int(np.argmax(composites))

        janus_detected       = float(silh_asym.mean())  >= _JANUS_THRESHOLD
        floater_detected     = float(depth_disc.mean()) >= _FLOATER_THRESHOLD
        normal_flip_detected = float(normal_inc.mean()) >= _NORMAL_FLIP_THRESHOLD

        flags = []
        if janus_detected:       flags.append("Janus/multi-face geometry")
        if floater_detected:     flags.append("floating surface patches")
        if normal_flip_detected: flags.append("surface normal inversions")
        summary = (
            f"Global hallucination score: {global_score:.3f}. "
            + (f"Detected: {', '.join(flags)}." if flags else "No major artifacts detected.")
        )

        report = HallucinationReport(
            mesh_name             = mesh_name,
            n_views               = n,
            view_scores           = view_scores,
            global_score          = global_score,
            janus_detected        = janus_detected,
            floater_detected      = floater_detected,
            normal_flip_detected  = normal_flip_detected,
            worst_view_id         = worst_view_id,
            summary               = summary,
            clip_similarities     = clip_sims,
            depth_maps            = [r["depth"] for r in renders],
        )

        logger.info(summary)
        return report
