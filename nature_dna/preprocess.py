"""Cleaning and normalising point clouds (numpy + scipy, no Open3D needed)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def auto_voxel(pts: np.ndarray, divisions: int = 250) -> float:
    """A voxel size relative to the object: bounding-box diagonal / divisions.
    Makes the tool scale-independent (a 2 cm pine cone and a 20 m tree both work)."""
    diag = np.linalg.norm(pts.max(0) - pts.min(0))
    return float(diag / divisions)


def voxel_downsample(pts: np.ndarray, voxel: float) -> np.ndarray:
    """Replace all points inside each voxel by their centroid."""
    keys = np.floor((pts - pts.min(0)) / voxel).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out = np.zeros((counts.size, 3))
    np.add.at(out, inv, pts)
    return out / counts[:, None]


def remove_outliers(pts: np.ndarray, k: int = 16, std_ratio: float = 2.0) -> np.ndarray:
    """Statistical outlier removal: drop points whose mean distance to their k
    neighbours is more than `std_ratio` standard deviations above the average."""
    tree = cKDTree(pts)
    d, _ = tree.query(pts, k=k + 1)
    mean_d = d[:, 1:].mean(1)
    keep = mean_d < mean_d.mean() + std_ratio * mean_d.std()
    return pts[keep]


def normalise(pts: np.ndarray):
    """Move the base of the object to the origin (lowest point at z=0, centred in XY).
    Returns points and the translation applied (so results can be moved back)."""
    shift = np.array([-np.median(pts[:, 0]), -np.median(pts[:, 1]), -pts[:, 2].min()])
    return pts + shift, shift


def preprocess(pts: np.ndarray, voxel: float | None = None, outlier_k: int = 16,
               outlier_std: float = 2.0):
    """Full cleaning step. Returns (clean_points, info dict)."""
    n0 = len(pts)
    voxel = voxel or auto_voxel(pts)
    pts = voxel_downsample(pts, voxel)
    n1 = len(pts)
    pts = remove_outliers(pts, outlier_k, outlier_std)
    pts, shift = normalise(pts)
    info = {"input_points": n0, "after_downsample": n1, "after_outliers": len(pts),
            "voxel": voxel, "shift": shift.tolist()}
    return pts, info
