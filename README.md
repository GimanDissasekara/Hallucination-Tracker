# EXP\_03 — Multi-View Renderer & Geometry Hallucination Detector

> **Research:** Adversarial Geometric Distillation (AGD) Framework  
> Detects geometry hallucinations in 3D-generated assets and generates differentiable loss functions for feed-forward refinement.

---

## Architecture Overview

```
Input Mesh (.ply / .obj / .tri)
        │
        ▼
┌──────────────────────────────┐
│   Multi-View Renderer        │  pyrender  → 24 RGB+Depth views
│   (renderer/)                │  (8 azimuth × 3 elevation)
└──────────────┬───────────────┘
               │  [renders: color + depth]
               ▼
┌──────────────────────────────┐
│  Geometry Hallucination      │  5 detectors → per-view scores
│  Detector (detector/)        │  + HallucinationReport
└──────────────┬───────────────┘
               │  [report]
               ▼
┌──────────────────────────────┐
│  Geometric Loss Computer     │  4 differentiable losses
│  (loss/)                     │  → LossOutput + anomaly masks
└──────────────┬───────────────┘
               │  L_total = L_SDS + λ · L_geom
               ▼
┌──────────────────────────────┐
│  Refinement Loop             │  Iterative render→detect→refine
│  (refinement/)               │  Pluggable optimiser interface
└──────────────────────────────┘
```

---

## Modules

| Module | File | Description |
|---|---|---|
| **Renderer** | `renderer/multi_view_renderer.py` | Generates 24 RGBA+depth views using pyrender |
| **Detector** | `detector/hallucination_detector.py` | 5-detector ensemble for geometry hallucinations |
| **Loss** | `loss/geometric_loss.py` | Differentiable loss functions + anomaly masks |
| **Refinement** | `refinement/refinement_loop.py` | Iterative render→detect→loss→refine pipeline |
| **Entry** | `main.py` | CLI entry point |

---

## Hallucination Detectors

| # | Detector | Measures | Catches |
|---|---|---|---|
| 1 | **CLIP Semantic Consistency** | Cosine deviation between CLIP view embeddings | Janus faces, semantic drift |
| 2 | **Depth Discontinuity** | Squared Laplacian of depth map | Floaters, disconnected patches |
| 3 | **Normal Consistency** | Fraction of back-facing surface normals | Inside-out surfaces, flipped normals |
| 4 | **Silhouette Asymmetry** | Area ratio of opposite-view silhouettes | Asymmetric Janus geometry |
| 5 | **Edge Density Variance** | Canny edge density variance across views | Structural view inconsistency |

---

## Loss Functions

| Loss | Formula | Drives |
|---|---|---|
| `L_semantic` | `mean((1 - CLIP_cosine_sim)²)` | Semantic view consistency |
| `L_depth` | `mean(|∇²d|²)` — squared Laplacian | Surface smoothness, anti-floater |
| `L_normal` | `fraction of inverted normals` | Manifold consistency |
| `L_silhouette` | `mean(silhouette_asymmetry²)` | Symmetric geometry coverage |
| **`L_total`** | `Σ wᵢ · Lᵢ / Σwᵢ` | Combined adversarial geometric loss |

The total loss is designed to be added on top of SDS loss:
```
L_optimise = L_SDS + λ · L_total
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

> **Windows note:** pyrender requires a working OpenGL context.  
> Set the environment variable before running:
> ```powershell
> $env:PYOPENGL_PLATFORM = "egl"   # GPU / EGL
> # or
> $env:PYOPENGL_PLATFORM = "osmesa" # CPU offscreen
> ```

### 2. Run on a Single Mesh (Detect Only)
```bash
python main.py --mesh 3d_samples/bunny.ply --no-refine
```

### 3. Run with Refinement Loop
```bash
python main.py --mesh 3d_samples/dragon.ply --iterations 10 --target-score 0.08
```

### 4. Batch Process All Samples
```bash
python main.py --all --iterations 5
```

### 5. Use CUDA for CLIP (faster)
```bash
python main.py --mesh 3d_samples/horse.ply --device cuda
```

---

## Output Structure

```
output/
└── bunny/
    ├── renders/              # detect-only renders
    │   ├── view_000_az000_el-20_color.png
    │   ├── view_000_az000_el-20_depth.npy
    │   └── ...
    └── iter_01/              # refinement iteration renders
        ├── view_000_az000_el-20_color.png
        └── ...
```

---

## Plugging In Your Own Optimiser

Replace the default Laplacian smooth with your SDF/mesh optimiser:

```python
from refinement.refinement_loop import RefinementLoop, RefinementConfig
from loss.geometric_loss import LossOutput
from detector.hallucination_detector import HallucinationReport
import trimesh

def my_sdf_refine(
    mesh: trimesh.Trimesh,
    loss_out: LossOutput,
    report: HallucinationReport,
    iteration: int,
) -> trimesh.Trimesh:
    # loss_out.depth_gradients  →  per-view depth-Laplacian heatmaps [H,W]
    # loss_out.anomaly_masks    →  binary anomaly regions [H,W]
    # loss_out.view_weights     →  importance weight per view [N]
    # loss_out.L_total          →  scalar to minimise via autograd
    # report.worst_view_id      →  index of most-hallucinated view
    ...
    return refined_mesh

loop = RefinementLoop(config=RefinementConfig(max_iterations=20), refine_fn=my_sdf_refine)
history = loop.run("3d_samples/bunny.ply")
```

---

## Dependencies

### Core Rendering
| Package | Version | Purpose |
|---|---|---|
| `pyrender` | 0.1.45 | OpenGL offscreen multi-view rendering |
| `trimesh` | 4.4.1 | Mesh loading (.ply, .obj, .tri) & processing |
| `pyglet` | 1.5.29 | pyrender backend |
| `PyOpenGL` | 3.1.7 | OpenGL Python bindings |

### Numerical / Image
| Package | Version | Purpose |
|---|---|---|
| `numpy` | 1.26.4 | Array math |
| `scipy` | 1.13.0 | Laplacian filter, spatial ops |
| `scikit-image` | 0.23.2 | SSIM fallback metric |
| `opencv-python` | 4.9.0 | Canny edges, colour conversion |
| `Pillow` | 10.3.0 | Image I/O |

### Deep Learning
| Package | Version | Purpose |
|---|---|---|
| `torch` | 2.3.0 | Tensor ops, loss feed-forward |
| `torchvision` | 0.18.0 | Image transforms |
| `CLIP` | latest | Semantic view consistency |

### Visualisation
| Package | Version | Purpose |
|---|---|---|
| `matplotlib` | 3.9.0 | Loss curves, heatmaps |
| `rich` | 13.7.1 | Pretty CLI output |

### 3D Geometry (Optional)
| Package | Purpose |
|---|---|
| `open3d` | Normal estimation, ICP, curvature |
| `pyvista` | VTK mesh analysis, genus computation |
| `pytorch3d` | Differentiable rendering (Linux/GPU) |

---

## Sample Meshes Included

| File | Format | Vertices (approx) |
|---|---|---|
| `bunny.ply` | PLY | ~70K |
| `dragon.ply` | PLY | ~430K |
| `happy.ply` | PLY | ~540K |
| `hand.ply` | PLY | ~330K |
| `blade.ply` | PLY | ~1.1M |
| `horse.ply` | PLY | ~50K |
| `elepham.obj` | OBJ | ~90K |
| `ateneam.obj` | OBJ | ~30K |
| `venusm.obj` | OBJ | ~100K |
| `mba1.obj` | OBJ | medium |
| `mba2.obj` | OBJ | medium |
| `balls.tri` | TRI | small |
| `pots.tri` | TRI | small |
| `fullcsie.tri` | TRI | medium |

---

## Cite

If this pipeline helps your research:
```bibtex
@misc{agd2026,
  title  = {Adversarial Geometric Distillation: Hallucination Detection and Refinement for 3D Generative Models},
  author = {Your Name},
  year   = {2026},
}
```
"# Hallucination-Tracker" 
