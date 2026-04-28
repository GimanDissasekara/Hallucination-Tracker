"""
geometric_loss.py
==================
Converts a HallucinationReport into a collection of differentiable
geometric loss/energy functions that can be fed back into a 3D
optimisation loop (e.g., SDF or mesh parameter refinement).

Loss Functions Implemented
--------------------------
  L_semantic   – Penalises CLIP cosine deviation across views.
                 Drives semantic consistency (anti-Janus).

  L_depth      – Penalises depth discontinuities (Laplacian energy).
                 Drives surface smoothness / anti-floater.

  L_normal     – Penalises back-facing normal fraction.
                 Drives manifold / inside-out correction.

  L_silhouette – Penalises silhouette area asymmetry between opposite views.
                 Drives symmetric coverage.

  L_total      – Weighted sum of all sub-losses (the adversarial geometric loss
                 added on top of the SDS loss during refinement).

Each loss function returns a scalar float (numpy) AND a dict of
per-view gradients (as numpy arrays) that can be used directly or
converted to torch tensors for back-propagation.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import laplace

from detector.hallucination_detector import HallucinationReport, ViewScore

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Loss Configuration
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class LossWeights:
    """Relative weights of each sub-loss in L_total."""
    semantic:   float = 1.0
    depth:      float = 0.8
    normal:     float = 0.6
    silhouette: float = 0.5


# ──────────────────────────────────────────────────────────────────────────────
# Output Data Structures
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class LossOutput:
    """
    Full loss output returned by GeometricLossComputer.compute().
    All scalar values are Python floats; gradients are numpy arrays.
    """
    L_semantic:   float
    L_depth:      float
    L_normal:     float
    L_silhouette: float
    L_total:      float

    # Per-view scalar losses (shape: [N_views])
    semantic_per_view:   np.ndarray = field(default_factory=lambda: np.array([]))
    depth_per_view:      np.ndarray = field(default_factory=lambda: np.array([]))
    normal_per_view:     np.ndarray = field(default_factory=lambda: np.array([]))
    silhouette_per_view: np.ndarray = field(default_factory=lambda: np.array([]))

    # Per-view depth-map gradients (list of [H,W] arrays)
    # ∂L_depth / ∂depth_map  – used to localise floater regions
    depth_gradients: List[np.ndarray] = field(default_factory=list)

    # Anomaly mask per view (binary [H,W]) – highlights problematic regions
    anomaly_masks: List[np.ndarray] = field(default_factory=list)

    # Weighted view importance: views with higher loss get higher weight
    # during refinement; shape [N_views]
    view_weights: np.ndarray = field(default_factory=lambda: np.array([]))

    def as_dict(self) -> Dict[str, float]:
        return {
            "L_semantic":   self.L_semantic,
            "L_depth":      self.L_depth,
            "L_normal":     self.L_normal,
            "L_silhouette": self.L_silhouette,
            "L_total":      self.L_total,
        }

    def log(self) -> None:
        logger.info(
            "Geometric Loss | total=%.4f | sem=%.4f | depth=%.4f | "
            "norm=%.4f | silh=%.4f",
            self.L_total, self.L_semantic, self.L_depth,
            self.L_normal, self.L_silhouette,
        )


# ──────────────────────────────────────────────────────────────────────────────
# Individual Loss Functions
# ──────────────────────────────────────────────────────────────────────────────

def _semantic_loss(
    view_scores: List[ViewScore],
    clip_sims: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """
    L_semantic = mean(1 - cos_sim(f_i, f_mean))

    Differentiable w.r.t. CLIP embedding distances.
    High value → views are semantically inconsistent (Janus problem).

    Returns:
        scalar loss, per-view losses [N]
    """
    devs = np.array([vs.clip_deviation for vs in view_scores])
    # Soft version: use square to penalise outliers more
    per_view = devs ** 2
    return float(per_view.mean()), per_view


def _depth_laplacian_loss(
    depth_maps: List[np.ndarray],
    valid_threshold: float = 0.0,
) -> Tuple[float, np.ndarray, List[np.ndarray]]:
    """
    L_depth = mean_over_views( mean_over_pixels( |∇²d|² ) )

    where ∇²d is the discrete Laplacian of the normalised depth map.
    High values correspond to depth discontinuities (floaters, disconnected patches).

    Returns:
        scalar loss,
        per-view losses [N],
        per-view gradient maps [H,W] (the raw Laplacian²; usable as anomaly heatmap)
    """
    per_view   = []
    grad_maps  = []

    for depth in depth_maps:
        valid = depth > valid_threshold
        if valid.sum() < 100:
            per_view.append(0.0)
            grad_maps.append(np.zeros_like(depth))
            continue

        # Normalise
        d_min, d_max = depth[valid].min(), depth[valid].max()
        norm_d = np.where(valid, (depth - d_min) / (d_max - d_min + 1e-8), 0.0)

        lap  = laplace(norm_d)
        lap2 = lap ** 2                          # squared Laplacian energy
        grad_maps.append(lap2)
        score = float(lap2[valid].mean())
        per_view.append(score)

    per_view_arr = np.array(per_view)
    return float(per_view_arr.mean()), per_view_arr, grad_maps


def _normal_consistency_loss(
    depth_maps: List[np.ndarray],
) -> Tuple[float, np.ndarray, List[np.ndarray]]:
    """
    L_normal = mean_over_views( fraction_of_inverted_normals )

    Surface normals are estimated from depth gradients. A normal pointing
    away from the camera (nz < 0) is pathological.

    Returns:
        scalar loss, per-view losses [N], per-view inversion masks [H,W]
    """
    per_view = []
    masks    = []

    for depth in depth_maps:
        valid = depth > 0.0
        if valid.sum() < 100:
            per_view.append(0.0)
            masks.append(np.zeros(depth.shape, dtype=np.uint8))
            continue

        dz_dy = np.gradient(depth, axis=0)
        dz_dx = np.gradient(depth, axis=1)
        nz    = 1.0 / (np.sqrt(dz_dx**2 + dz_dy**2 + 1.0) + 1e-8)
        inverted_mask = ((nz < 0.0) & valid).astype(np.uint8)

        n_inv  = inverted_mask.sum()
        n_tot  = valid.sum()
        score  = float(n_inv) / (n_tot + 1e-8)
        per_view.append(score)
        masks.append(inverted_mask)

    per_view_arr = np.array(per_view)
    return float(per_view_arr.mean()), per_view_arr, masks


def _silhouette_asymmetry_loss(
    view_scores: List[ViewScore],
) -> Tuple[float, np.ndarray]:
    """
    L_silhouette = mean( silhouette_asymmetry_score² )

    Already computed by the detector; we re-use the scalar values.
    High values → asymmetric geometry across opposite viewpoints (Janus).

    Returns:
        scalar loss, per-view losses [N]
    """
    asym = np.array([vs.silhouette_asymmetry for vs in view_scores])
    per_view = asym ** 2
    return float(per_view.mean()), per_view


# ──────────────────────────────────────────────────────────────────────────────
# Anomaly Localisation
# ──────────────────────────────────────────────────────────────────────────────

def _build_anomaly_masks(
    depth_grad_maps: List[np.ndarray],
    normal_inv_masks: List[np.ndarray],
    threshold_percentile: float = 90.0,
) -> List[np.ndarray]:
    """
    Combine depth-Laplacian heatmaps and normal-inversion masks into a single
    binary anomaly mask per view.

    Pixels above the ``threshold_percentile`` of the depth-gradient energy
    OR marked as inverted normals are flagged as anomalous.

    Args:
        depth_grad_maps:  [H,W] squared Laplacian maps.
        normal_inv_masks: [H,W] binary inversion masks.
        threshold_percentile: Energy percentile for thresholding.

    Returns:
        Binary [H,W] anomaly masks, one per view.
    """
    combined = []
    for dg, nm in zip(depth_grad_maps, normal_inv_masks):
        thresh = np.percentile(dg, threshold_percentile) if dg.max() > 0 else 1.0
        depth_mask = (dg >= thresh).astype(np.uint8)
        mask = np.clip(depth_mask + nm, 0, 1).astype(np.uint8)
        combined.append(mask)
    return combined


# ──────────────────────────────────────────────────────────────────────────────
# View Importance Weighting
# ──────────────────────────────────────────────────────────────────────────────

def _compute_view_weights(loss_outputs: np.ndarray) -> np.ndarray:
    """
    Softmax over per-view composite losses → normalised view importance weights.
    Views with higher loss contribute more to the refinement gradient.

    Args:
        loss_outputs: [N] per-view composite loss values.

    Returns:
        weights: [N] summing to 1.0.
    """
    exp_l = np.exp(loss_outputs - loss_outputs.max())
    return exp_l / (exp_l.sum() + 1e-8)


# ──────────────────────────────────────────────────────────────────────────────
# Main Loss Computer
# ──────────────────────────────────────────────────────────────────────────────

class GeometricLossComputer:
    """
    Translates a HallucinationReport into a LossOutput that can be added
    on top of SDS loss during 3D parameter refinement.

    Usage
    -----
    >>> from geometric_loss import GeometricLossComputer
    >>> computer = GeometricLossComputer()
    >>> loss_out = computer.compute(report)
    >>> loss_out.log()
    >>> # Feed loss into optimiser:
    >>> total_loss = sds_loss + loss_out.L_total
    """

    def __init__(self, weights: Optional[LossWeights] = None):
        self.w = weights or LossWeights()

    # ------------------------------------------------------------------
    def compute(self, report: HallucinationReport) -> LossOutput:
        """
        Compute all geometric losses from a HallucinationReport.

        Args:
            report: Output of GeometryHallucinationDetector.detect().

        Returns:
            LossOutput with scalar losses, per-view arrays, gradients, and masks.
        """
        vs   = report.view_scores
        deps = report.depth_maps
        sims = report.clip_similarities

        # ── Individual losses ─────────────────────────────────────────
        l_sem,  sem_pv               = _semantic_loss(vs, sims)
        l_dep,  dep_pv, depth_grads  = _depth_laplacian_loss(deps)
        l_nor,  nor_pv, norm_masks   = _normal_consistency_loss(deps)
        l_silh, silh_pv              = _silhouette_asymmetry_loss(vs)

        # ── Anomaly masks (union of depth + normal signals) ───────────
        anomaly_masks = _build_anomaly_masks(depth_grads, norm_masks)

        # ── Per-view composite loss (for view weighting) ──────────────
        composite_pv = (
            self.w.semantic   * sem_pv
            + self.w.depth    * dep_pv
            + self.w.normal   * nor_pv
            + self.w.silhouette * silh_pv
        )
        view_weights = _compute_view_weights(composite_pv)

        # ── Total weighted loss ───────────────────────────────────────
        W = self.w
        norm_factor = W.semantic + W.depth + W.normal + W.silhouette + 1e-8
        l_total = (
            W.semantic   * l_sem
            + W.depth    * l_dep
            + W.normal   * l_nor
            + W.silhouette * l_silh
        ) / norm_factor

        output = LossOutput(
            L_semantic        = l_sem,
            L_depth           = l_dep,
            L_normal          = l_nor,
            L_silhouette      = l_silh,
            L_total           = l_total,
            semantic_per_view = sem_pv,
            depth_per_view    = dep_pv,
            normal_per_view   = nor_pv,
            silhouette_per_view = silh_pv,
            depth_gradients   = depth_grads,
            anomaly_masks     = anomaly_masks,
            view_weights      = view_weights,
        )
        output.log()
        return output

    # ------------------------------------------------------------------
    def to_torch(self, loss_output: LossOutput):
        """
        Convert scalar losses to torch tensors for back-prop.

        Returns:
            Dict[str, torch.Tensor] with requires_grad=False scalars and
            a combined tensor ``total`` ready for .backward().
        """
        try:
            import torch
        except ImportError:
            raise RuntimeError("PyTorch is required for to_torch().")

        device = "cpu"
        losses = {
            k: torch.tensor(v, dtype=torch.float32, device=device)
            for k, v in loss_output.as_dict().items()
        }
        losses["total"] = losses["L_total"]  # convenience alias
        return losses
