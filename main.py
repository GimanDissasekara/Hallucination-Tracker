"""
main.py
=======
Entry point for EXP_03 – Multi-View Render → Hallucination Detection →
Geometric Loss → Refinement Loop.

Run
---
    python main.py --mesh 3d_samples/bunny.ply --iterations 5
    python main.py --all                  # run on all samples in 3d_samples/
    python main.py --mesh 3d_samples/dragon.ply --no-refine
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

# ── Module imports ────────────────────────────────────────────────────────────
from renderer.multi_view_renderer import MultiViewRenderer
from detector.hallucination_detector import GeometryHallucinationDetector
from loss.geometric_loss import GeometricLossComputer, LossWeights
from refinement.refinement_loop import RefinementLoop, RefinementConfig

console = Console()

# ──────────────────────────────────────────────────────────────────────────────
# Logging Setup
# ──────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level    = logging.INFO,
    format   = "%(message)s",
    handlers = [RichHandler(rich_tracebacks=True)],
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="EXP_03: Multi-View Renderer + Hallucination Detector + Geometric Loss"
    )
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--mesh",  type=str, help="Path to a single mesh file.")
    grp.add_argument("--all",   action="store_true",
                     help="Process all meshes in 3d_samples/.")

    p.add_argument("--samples-dir", default="3d_samples",
                   help="Directory of sample meshes (default: 3d_samples/)")
    p.add_argument("--output-dir",  default="output",
                   help="Output directory (default: output/)")
    p.add_argument("--iterations",  type=int, default=5,
                   help="Max refinement iterations (default: 5).")
    p.add_argument("--target-score", type=float, default=0.10,
                   help="Early-stop when global_score < this (default: 0.10).")
    p.add_argument("--n-azimuth",   type=int, default=8,
                   help="Camera azimuth count (default: 8 → 24 views total).")
    p.add_argument("--width",  type=int, default=512)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--no-refine",   action="store_true",
                   help="Detect + compute loss only; skip refinement.")
    p.add_argument("--device", default="cpu",
                   help="CLIP device: 'cpu' or 'cuda' (default: cpu).")
    p.add_argument("--debug",  action="store_true", help="Enable debug logging.")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Single-Mesh Pipeline (No Refinement)
# ──────────────────────────────────────────────────────────────────────────────

def run_detect_only(mesh_path: str, args) -> None:
    """Render → detect → compute loss; print results without refinement."""
    mesh_name = Path(mesh_path).stem
    console.rule(f"[bold cyan]{mesh_name}")

    # Render
    renderer = MultiViewRenderer(
        width          = args.width,
        height         = args.height,
        n_azimuth      = args.n_azimuth,
    )
    save_dir = os.path.join(args.output_dir, mesh_name, "renders")
    renders  = renderer.render_mesh(mesh_path, save_dir=save_dir)

    # Detect
    detector = GeometryHallucinationDetector(clip_device=args.device)
    report   = detector.detect(renders, mesh_name=mesh_name)

    # Loss
    loss_comp = GeometricLossComputer()
    loss_out  = loss_comp.compute(report)

    # Print
    _print_report(report)
    _print_loss(loss_out)


# ──────────────────────────────────────────────────────────────────────────────
# Refinement Pipeline
# ──────────────────────────────────────────────────────────────────────────────

def run_with_refinement(mesh_path: str, args) -> None:
    """Full render → detect → loss → refine loop."""
    cfg = RefinementConfig(
        max_iterations    = args.iterations,
        target_score      = args.target_score,
        render_width      = args.width,
        render_height     = args.height,
        n_azimuth         = args.n_azimuth,
        output_dir        = args.output_dir,
        clip_device       = args.device,
        save_intermediate = True,
    )
    loop    = RefinementLoop(config=cfg)
    history = loop.run(mesh_path)
    RefinementLoop.print_summary(history)


# ──────────────────────────────────────────────────────────────────────────────
# Pretty Printing
# ──────────────────────────────────────────────────────────────────────────────

def _print_report(report) -> None:
    table = Table(title="Hallucination Report", show_header=True,
                  header_style="bold magenta")
    table.add_column("View", justify="right", style="cyan")
    table.add_column("Az°",  justify="right")
    table.add_column("El°",  justify="right")
    table.add_column("CLIP dev", justify="right")
    table.add_column("Depth disc", justify="right")
    table.add_column("Normal inc", justify="right")
    table.add_column("Silh asym", justify="right")
    table.add_column("Composite", justify="right", style="bold yellow")

    for vs in report.view_scores:
        composite_style = "bold red" if vs.composite_score > 0.4 else "white"
        table.add_row(
            str(vs.view_id),
            f"{vs.azimuth_deg:.0f}",
            f"{vs.elevation_deg:.0f}",
            f"{vs.clip_deviation:.3f}",
            f"{vs.depth_discontinuity:.3f}",
            f"{vs.normal_inconsistency:.3f}",
            f"{vs.silhouette_asymmetry:.3f}",
            f"[{composite_style}]{vs.composite_score:.3f}[/{composite_style}]",
        )

    console.print(table)
    console.print(f"\n[bold]Summary:[/bold] {report.summary}")
    console.print(f"  Janus detected:       [{'red' if report.janus_detected else 'green'}]{report.janus_detected}[/]")
    console.print(f"  Floater detected:     [{'red' if report.floater_detected else 'green'}]{report.floater_detected}[/]")
    console.print(f"  Normal flip detected: [{'red' if report.normal_flip_detected else 'green'}]{report.normal_flip_detected}[/]")
    console.print(f"  Global score:         [bold yellow]{report.global_score:.4f}[/bold yellow]\n")


def _print_loss(loss_out) -> None:
    console.print("[bold cyan]Geometric Loss Values[/bold cyan]")
    console.print(f"  L_semantic   = {loss_out.L_semantic:.6f}")
    console.print(f"  L_depth      = {loss_out.L_depth:.6f}")
    console.print(f"  L_normal     = {loss_out.L_normal:.6f}")
    console.print(f"  L_silhouette = {loss_out.L_silhouette:.6f}")
    console.print(f"  [bold]L_total      = {loss_out.L_total:.6f}[/bold]")
    console.print(f"\n  View weights (softmax): {loss_out.view_weights.round(3)}\n")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".ply", ".obj", ".tri"}

def main():
    args = parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    os.makedirs(args.output_dir, exist_ok=True)

    # Collect mesh paths
    if args.all:
        samples_dir = Path(args.samples_dir)
        mesh_paths  = [
            str(p) for p in samples_dir.iterdir()
            if p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        if not mesh_paths:
            logger.error(f"No supported meshes found in {args.samples_dir}")
            sys.exit(1)
        logger.info(f"Found {len(mesh_paths)} meshes to process.")
    else:
        mesh_paths = [args.mesh]

    # Process
    for mesh_path in mesh_paths:
        if not Path(mesh_path).exists():
            logger.warning(f"File not found, skipping: {mesh_path}")
            continue

        if args.no_refine:
            run_detect_only(mesh_path, args)
        else:
            run_with_refinement(mesh_path, args)

    console.print("\n[bold green]✓ All done.[/bold green]")


if __name__ == "__main__":
    main()
