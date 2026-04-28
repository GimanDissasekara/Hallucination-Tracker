"""
multi_view_renderer.py
======================
Generates diverse 2D projections of a 3D mesh from multiple camera
angles using pyrender (OpenGL offscreen rendering via OSMesa on Linux
or EGL/WGL on Windows/Mac).

Supported formats: .ply, .obj, .tri (converted via trimesh)
"""

import os
import sys
import math
import logging
from pathlib import Path
from typing import List, Tuple, Optional, Dict

# --- Platform-specific PyOpenGL workaround ---
if sys.platform.startswith('win'):
    if "PYOPENGL_PLATFORM" in os.environ:
        del os.environ["PYOPENGL_PLATFORM"]

import numpy as np
import trimesh
import pyrender
from PIL import Image

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Camera Pose Generation
# ──────────────────────────────────────────────────────────────────────────────

def _rotation_matrix_y(theta: float) -> np.ndarray:
    """4x4 rotation matrix around the Y-axis (azimuth)."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([
        [ c, 0, s, 0],
        [ 0, 1, 0, 0],
        [-s, 0, c, 0],
        [ 0, 0, 0, 1],
    ], dtype=np.float64)


def _rotation_matrix_x(phi: float) -> np.ndarray:
    """4x4 rotation matrix around the X-axis (elevation)."""
    c, s = math.cos(phi), math.sin(phi)
    return np.array([
        [1,  0,  0, 0],
        [0,  c, -s, 0],
        [0,  s,  c, 0],
        [0,  0,  0, 1],
    ], dtype=np.float64)


def _look_at(eye: np.ndarray, center: np.ndarray,
             up: np.ndarray) -> np.ndarray:
    """Compute OpenGL look-at camera pose matrix (4x4)."""
    f = center - eye
    f = f / (np.linalg.norm(f) + 1e-8)
    r = np.cross(f, up)
    r = r / (np.linalg.norm(r) + 1e-8)
    u = np.cross(r, f)

    pose = np.eye(4)
    pose[:3, 0] = r
    pose[:3, 1] = u
    pose[:3, 2] = -f
    pose[:3, 3] = eye
    return pose


def generate_camera_poses(
    n_azimuth: int = 8,
    elevations_deg: List[float] = [-20.0, 0.0, 30.0],
    radius: float = 2.5,
) -> List[Dict]:
    """
    Generate a structured set of camera poses on a sphere around the origin.

    Args:
        n_azimuth:       Number of azimuth angles (evenly spaced 360°).
        elevations_deg:  List of elevation angles in degrees.
        radius:          Camera distance from origin (normalised mesh scale).

    Returns:
        List of dicts with keys: 'pose' (4x4 ndarray), 'azimuth_deg', 'elevation_deg'.
    """
    poses = []
    for elev_deg in elevations_deg:
        elev_rad = math.radians(elev_deg)
        for i in range(n_azimuth):
            az_rad = 2 * math.pi * i / n_azimuth
            az_deg = math.degrees(az_rad)

            # Spherical → Cartesian
            x = radius * math.cos(elev_rad) * math.sin(az_rad)
            y = radius * math.sin(elev_rad)
            z = radius * math.cos(elev_rad) * math.cos(az_rad)

            eye = np.array([x, y, z], dtype=np.float64)
            center = np.zeros(3)
            up = np.array([0, 1, 0], dtype=np.float64)
            pose = _look_at(eye, center, up)

            poses.append({
                "pose": pose,
                "azimuth_deg": az_deg,
                "elevation_deg": elev_deg,
            })

    logger.debug(f"Generated {len(poses)} camera poses.")
    return poses


# ──────────────────────────────────────────────────────────────────────────────
# Mesh Loading & Normalisation
# ──────────────────────────────────────────────────────────────────────────────

def load_and_normalise_mesh(mesh_path: str) -> trimesh.Trimesh:
    """
    Load a mesh from .ply / .obj / .tri and centre + scale it to unit sphere.

    Args:
        mesh_path: Absolute or relative path to the mesh file.

    Returns:
        Normalised trimesh.Trimesh object.
    """
    ext = Path(mesh_path).suffix.lower()
    logger.info(f"Loading mesh: {mesh_path}  (format: {ext})")

    mesh = trimesh.load(mesh_path, force="mesh")

    if isinstance(mesh, trimesh.Scene):
        # Flatten scene to single mesh
        mesh = trimesh.util.concatenate(
            [g for g in mesh.geometry.values()
             if isinstance(g, trimesh.Trimesh)]
        )

    # Centre at origin
    mesh.apply_translation(-mesh.centroid)

    # Scale to fit inside unit sphere
    scale = 1.0 / (mesh.bounding_sphere.primitive.radius + 1e-8)
    mesh.apply_scale(scale)

    logger.info(
        f"Mesh loaded: {len(mesh.vertices)} verts, "
        f"{len(mesh.faces)} faces."
    )
    return mesh


# ──────────────────────────────────────────────────────────────────────────────
# Pyrender Scene Setup
# ──────────────────────────────────────────────────────────────────────────────

def build_pyrender_scene(
    mesh: trimesh.Trimesh,
    add_wireframe: bool = False,
) -> pyrender.Scene:
    """
    Construct a pyrender scene from a trimesh object with lighting.

    Args:
        mesh:          Normalised trimesh geometry.
        add_wireframe: Overlay wireframe for debugging.

    Returns:
        pyrender.Scene ready for rendering.
    """
    scene = pyrender.Scene(
        ambient_light=np.array([0.3, 0.3, 0.3, 1.0]),
        bg_color=np.array([0.1, 0.1, 0.1, 1.0]),
    )

    # Convert trimesh → pyrender mesh (smooth normals)
    material = pyrender.MetallicRoughnessMaterial(
        metallicFactor=0.1,
        roughnessFactor=0.7,
        baseColorFactor=(0.8, 0.75, 0.7, 1.0),
    )
    render_mesh = pyrender.Mesh.from_trimesh(mesh, material=material, smooth=True)
    scene.add(render_mesh)

    # Three-point lighting rig
    _add_lights(scene)

    return scene


def _add_lights(scene: pyrender.Scene) -> None:
    """Add a 3-point lighting rig to the scene."""
    light_poses = [
        np.array([[1,0,0, 2.0],[0,1,0, 2.0],[0,0,1, 2.0],[0,0,0,1]], dtype=float),
        np.array([[1,0,0,-2.0],[0,1,0, 1.0],[0,0,1, 1.0],[0,0,0,1]], dtype=float),
        np.array([[1,0,0, 0.0],[0,1,0,-2.0],[0,0,1, 2.0],[0,0,0,1]], dtype=float),
    ]
    intensities = [3.0, 1.5, 1.0]
    for pose, intensity in zip(light_poses, intensities):
        light = pyrender.DirectionalLight(color=np.ones(3), intensity=intensity)
        scene.add(light, pose=pose)


# ──────────────────────────────────────────────────────────────────────────────
# Multi-View Renderer
# ──────────────────────────────────────────────────────────────────────────────

class MultiViewRenderer:
    """
    Renders a 3D mesh from multiple camera viewpoints and returns
    RGBA images together with depth maps and camera metadata.

    Usage
    -----
    >>> renderer = MultiViewRenderer(width=512, height=512)
    >>> results  = renderer.render_mesh("3d_samples/bunny.ply")
    >>> renderer.save_renders(results, "output/bunny")
    """

    def __init__(
        self,
        width: int = 512,
        height: int = 512,
        n_azimuth: int = 8,
        elevations_deg: Optional[List[float]] = None,
        camera_radius: float = 2.5,
        fov_deg: float = 45.0,
    ):
        self.width = width
        self.height = height
        self.n_azimuth = n_azimuth
        self.elevations_deg = elevations_deg or [-20.0, 0.0, 30.0]
        self.camera_radius = camera_radius
        self.fov_deg = fov_deg

        # Handle platform-specific offscreen rendering
        if sys.platform.startswith('win'):
            import pyglet
            pyglet.options['shadow_window'] = False
            self._hidden_window = pyglet.window.Window(width=width, height=height, visible=False)
            self._r = pyrender.Renderer(width, height)
        else:
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
            self._r = pyrender.OffscreenRenderer(width, height)
            self._hidden_window = None
        logger.info(
            f"MultiViewRenderer ready: {width}x{height}, "
            f"{n_azimuth} azimuths × {len(self.elevations_deg)} elevations "
            f"= {n_azimuth * len(self.elevations_deg)} views."
        )

    # ------------------------------------------------------------------
    def render_mesh(
        self,
        mesh_path: str,
        save_dir: Optional[str] = None,
    ) -> List[Dict]:
        """
        Load a mesh and render it from all camera positions.

        Args:
            mesh_path: Path to .ply / .obj / .tri file.
            save_dir:  If provided, PNG renders are saved here automatically.

        Returns:
            List of dicts, each containing:
              - 'color'         : np.ndarray [H,W,4] uint8  RGBA
              - 'depth'         : np.ndarray [H,W]   float32 depth map
              - 'azimuth_deg'   : float
              - 'elevation_deg' : float
              - 'pose'          : np.ndarray [4,4]
              - 'view_id'       : int
        """
        mesh    = load_and_normalise_mesh(mesh_path)
        scene   = build_pyrender_scene(mesh)
        poses   = generate_camera_poses(
            self.n_azimuth, self.elevations_deg, self.camera_radius
        )

        # Camera node
        camera = pyrender.PerspectiveCamera(
            yfov=math.radians(self.fov_deg),
            znear=0.01,
            zfar=100.0,
        )
        cam_node = scene.add(camera, pose=np.eye(4))

        results = []
        for idx, cam_info in enumerate(poses):
            scene.set_pose(cam_node, pose=cam_info["pose"])
            if hasattr(self, '_hidden_window') and self._hidden_window is not None:
                self._hidden_window.switch_to()
                color, depth = self._r.render(scene, flags=pyrender.RenderFlags.OFFSCREEN)
            else:
                color, depth = self._r.render(scene)

            result = {
                "color":         color.astype(np.uint8),
                "depth":         depth.astype(np.float32),
                "azimuth_deg":   cam_info["azimuth_deg"],
                "elevation_deg": cam_info["elevation_deg"],
                "pose":          cam_info["pose"],
                "view_id":       idx,
            }
            results.append(result)

        scene.remove_node(cam_node)

        if save_dir:
            mesh_name = Path(mesh_path).stem
            self.save_renders(results, os.path.join(save_dir, mesh_name))

        logger.info(f"Rendered {len(results)} views for '{mesh_path}'.")
        return results

    # ------------------------------------------------------------------
    def save_renders(
        self,
        results: List[Dict],
        output_dir: str,
    ) -> None:
        """
        Save rendered colour images (PNG) and depth maps (NPY) to disk.

        Args:
            results:    Output of render_mesh().
            output_dir: Directory to save into (created if absent).
        """
        os.makedirs(output_dir, exist_ok=True)
        for r in results:
            vid  = r["view_id"]
            az   = int(r["azimuth_deg"])
            elev = int(r["elevation_deg"])
            stem = f"view_{vid:03d}_az{az:03d}_el{elev:+03d}"

            # Colour PNG (drop alpha channel for standard PNG)
            img = Image.fromarray(r["color"][:, :, :3])
            img.save(os.path.join(output_dir, f"{stem}_color.png"))

            # Depth NPY
            np.save(os.path.join(output_dir, f"{stem}_depth.npy"), r["depth"])

        logger.info(f"Saved {len(results)} renders -> {output_dir}")

    # ------------------------------------------------------------------
    def __del__(self):
        try:
            self._r.delete()
        except Exception:
            pass
        if hasattr(self, '_hidden_window') and self._hidden_window is not None:
            try:
                self._hidden_window.close()
            except Exception:
                pass
