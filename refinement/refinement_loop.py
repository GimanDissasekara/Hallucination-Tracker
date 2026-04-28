"""
refinement_loop.py
==================
Grounded Refinement Loop: iteratively renders → detects → computes loss →
updates geometry until the global hallucination score drops below a target
threshold or max iterations are reached.

This module **simulates** the parameter update step because actual SDF/mesh
differentiable refinement (via pytorch3d / nvdiffrast) is hardware-specific.
The loop is structured so you can plug in your real optimiser.

Flow per Iteration
------------------
  render  →  detect  →  loss  →  perturb/refine mesh  →  repeat

The geometric loss (L_total) is meant to be added to your SDS loss:
    L_optimise = L_SDS + λ * L_total
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np
import trimesh

from renderer.multi_view_renderer import MultiViewRenderer
from detector.hallucination_detector import GeometryHallucinationDetector, HallucinationReport
from loss.geometric_loss import GeometricLossComputer, LossOutput, LossWeights

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class RefinementConfig:
    """Configuration for the iterative refinement loop."""
    max_iterations:    int   = 10       # Hard stop
    target_score:      float = 0.10     # Stop early if global_score < target
    lambda_geom:       float = 1.0      # Weight of geometric loss vs SDS loss
    render_width:      int   = 512
    render_height:     int   = 512
    n_azimuth:         int   = 8
    elevations_deg:    List[float] = field(default_factory=lambda: [-20.0, 0.0, 30.0])
    camera_radius:     float = 2.5
    save_intermediate: bool  = True     # Save renders each iteration
    output_dir:        str   = "output"
    clip_device:       str   = "cpu"
    loss_weights:      LossWeights = field(default_factory=LossWeights)


# ──────────────────────────────────────────────────────────────────────────────
# Per-Iteration Record
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class IterationRecord:
    iteration:    int
    global_score: float
    loss_total:   float
    loss_semantic:   float
    loss_depth:      float
    loss_normal:     float
    loss_silhouette: float
    elapsed_sec:  float
    converged:    bool


# ──────────────────────────────────────────────────────────────────────────────
# Refinement Loop
# ──────────────────────────────────────────────────────────────────────────────

class RefinementLoop:
    """
    Orchestrates the render → detect → compute loss → refine cycle.

    Parameters
    ----------
    config : RefinementConfig
        All hyper-parameters for the loop.
    refine_fn : callable, optional
        Your custom mesh/SDF refinement function with signature:
            mesh_out = refine_fn(mesh, loss_output, report, iteration)
        If None, a mock Laplacian smoothing step is used.

    Usage
    -----
    >>> loop = RefinementLoop(config)
    >>> history = loop.run("3d_samples/bunny.ply")
    >>> loop.print_summary(history)
    """

    def __init__(
        self,
        config: Optional[RefinementConfig] = None,
        refine_fn: Optional[Callable] = None,
    ):
        self.cfg = config or RefinementConfig()
        self._refine_fn = refine_fn or _default_laplacian_smooth

        self._renderer = MultiViewRenderer(
            width          = self.cfg.render_width,
            height         = self.cfg.render_height,
            n_azimuth      = self.cfg.n_azimuth,
            elevations_deg = self.cfg.elevations_deg,
            camera_radius  = self.cfg.camera_radius,
        )
        self._detector = GeometryHallucinationDetector(
            clip_device=self.cfg.clip_device
        )
        self._loss_computer = GeometricLossComputer(
            weights=self.cfg.loss_weights
        )

    # ------------------------------------------------------------------
    def run(
        self,
        mesh_path: str,
    ) -> List[IterationRecord]:
        """
        Run the full refinement loop on a single mesh.

        Args:
            mesh_path: Path to input .ply / .obj / .tri mesh.

        Returns:
            List of IterationRecord (one per iteration).
        """
        mesh_name = Path(mesh_path).stem
        logger.info("=" * 60)
        logger.info(f"Starting refinement loop: {mesh_name}")
        logger.info("=" * 60)

        # Load mesh once; refinement modifies in-place
        from renderer.multi_view_renderer import load_and_normalise_mesh
        mesh = load_and_normalise_mesh(mesh_path)

        history: List[IterationRecord] = []

        for it in range(self.cfg.max_iterations):
            t0 = time.perf_counter()
            logger.info(f"\n── Iteration {it+1}/{self.cfg.max_iterations} ──")

            # ── Step 1: Multi-View Render ─────────────────────────────
            save_dir = None
            if self.cfg.save_intermediate:
                save_dir = str(
                    Path(self.cfg.output_dir) / mesh_name / f"iter_{it+1:02d}"
                )
            renders = self._renderer.render_mesh.__func__(
                self._renderer,
                _trimesh_to_temp_file(mesh, mesh_name),
            )
            if save_dir:
                self._renderer.save_renders(renders, save_dir)

            # ── Step 2: Detect Hallucinations ─────────────────────────
            report: HallucinationReport = self._detector.detect(
                renders, mesh_name=mesh_name
            )

            # ── Step 3: Compute Geometric Loss ────────────────────────
            loss_out: LossOutput = self._loss_computer.compute(report)

            elapsed = time.perf_counter() - t0
            converged = report.global_score < self.cfg.target_score

            record = IterationRecord(
                iteration        = it + 1,
                global_score     = report.global_score,
                loss_total       = loss_out.L_total,
                loss_semantic    = loss_out.L_semantic,
                loss_depth       = loss_out.L_depth,
                loss_normal      = loss_out.L_normal,
                loss_silhouette  = loss_out.L_silhouette,
                elapsed_sec      = elapsed,
                converged        = converged,
            )
            history.append(record)

            logger.info(
                f"  global_score={report.global_score:.4f}  "
                f"L_total={loss_out.L_total:.4f}  "
                f"[sem={loss_out.L_semantic:.3f} dep={loss_out.L_depth:.3f} "
                f"nor={loss_out.L_normal:.3f} silh={loss_out.L_silhouette:.3f}]"
            )

            if converged:
                logger.info(
                    f"  ✓ Converged at iteration {it+1} "
                    f"(score {report.global_score:.4f} < "
                    f"target {self.cfg.target_score})."
                )
                break

            # ── Step 4: Refine Geometry ───────────────────────────────
            logger.info("  Refining geometry …")
            mesh = self._refine_fn(mesh, loss_out, report, it)

        return history

    # ------------------------------------------------------------------
    @staticmethod
    def print_summary(history: List[IterationRecord]) -> None:
        """Print a formatted convergence table."""
        print("\n" + "=" * 72)
        print(f"{'Iter':>5} {'GlobalScore':>12} {'L_total':>10} {'L_sem':>8} "
              f"{'L_dep':>8} {'L_nor':>8} {'L_silh':>8} {'Time(s)':>8}")
        print("-" * 72)
        for r in history:
            print(
                f"{r.iteration:>5d} {r.global_score:>12.4f} "
                f"{r.loss_total:>10.4f} {r.loss_semantic:>8.4f} "
                f"{r.loss_depth:>8.4f} {r.loss_normal:>8.4f} "
                f"{r.loss_silhouette:>8.4f} {r.elapsed_sec:>8.2f}"
            )
        print("=" * 72)
        final = history[-1]
        status = "CONVERGED" if final.converged else "MAX ITER REACHED"
        print(f"Status: {status}  |  Final score: {final.global_score:.4f}\n")


# ──────────────────────────────────────────────────────────────────────────────
# Default Mock Refinement (Laplacian Smoothing)
# ──────────────────────────────────────────────────────────────────────────────

def _default_laplacian_smooth(
    mesh: trimesh.Trimesh,
    loss_out: LossOutput,
    report: HallucinationReport,
    iteration: int,
) -> trimesh.Trimesh:
    """
    Fallback refinement: apply Laplacian smoothing weighted by the
    per-view geometric loss magnitude.

    In a real system, replace this with:
      - SDF parameter gradient update (torch autograd)
      - Mesh vertex displacement via pytorch3d / nvdiffrast
      - Any differentiable renderer's back-prop step.

    The anomaly_masks from loss_out can localise *which* vertices to update.

    Args:
        mesh:      Current trimesh geometry.
        loss_out:  LossOutput with gradient heatmaps and view weights.
        report:    HallucinationReport for context.
        iteration: Current loop iteration.

    Returns:
        Refined trimesh (same topology, updated vertex positions).
    """
    # Smooth strength scales with total loss
    strength = float(np.clip(loss_out.L_total * 0.1, 0.01, 0.3))
    logger.debug(f"Laplacian smooth strength={strength:.4f}")

    # Build adjacency graph
    verts   = mesh.vertices.copy()
    faces   = mesh.faces
    n_verts = len(verts)
    new_verts = verts.copy()

    # Vertex → neighbour mapping (sparse)
    neighbours: dict = {i: set() for i in range(n_verts)}
    for f in faces:
        a, b, c = f
        neighbours[a].update([b, c])
        neighbours[b].update([a, c])
        neighbours[c].update([a, b])

    for i, nbrs in neighbours.items():
        if not nbrs:
            continue
        mean_pos = np.mean(verts[list(nbrs)], axis=0)
        new_verts[i] = (1.0 - strength) * verts[i] + strength * mean_pos

    refined = trimesh.Trimesh(
        vertices=new_verts,
        faces=faces,
        process=False,
    )
    return refined


# ──────────────────────────────────────────────────────────────────────────────
# Helper: write trimesh to a temp file for re-rendering
# ──────────────────────────────────────────────────────────────────────────────

def _trimesh_to_temp_file(mesh: trimesh.Trimesh, name: str) -> str:
    """Export trimesh to a temp .ply file and return its path."""
    import tempfile, os
    tmp_dir  = tempfile.gettempdir()
    tmp_path = os.path.join(tmp_dir, f"_refine_{name}.ply")
    mesh.export(tmp_path)
    return tmp_path
