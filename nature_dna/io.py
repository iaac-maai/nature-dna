"""Load point clouds (or meshes, sampled to points) from common formats.

Supported: .ply (ascii / binary, points or mesh), .obj, .xyz / .txt / .csv / .pts, .pcd (ascii).
Only numpy is required, so this also runs inside Rhino 8's Python 3.
"""
from __future__ import annotations

import os
import numpy as np

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def load(path: str, n_samples: int = 200_000, up_axis: str = "z") -> np.ndarray:
    """Return an (N, 3) float array of points.

    If the file is a mesh, its surface is sampled with `n_samples` points so that
    photogrammetry meshes (e.g. from Sketchfab) behave like scans.
    `up_axis="y"` rotates Y-up files (common for Sketchfab / glTF exports) to Z-up.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".ply":
        verts, faces = _read_ply(path)
    elif ext == ".obj":
        verts, faces = _read_obj(path)
    elif ext == ".pcd":
        verts, faces = _read_pcd(path), None
    elif ext in (".xyz", ".txt", ".csv", ".pts", ".asc"):
        verts, faces = _read_text(path), None
    else:
        raise ValueError(f"Unsupported format '{ext}'. Convert to .ply in CloudCompare first.")

    pts = sample_mesh(verts, faces, n_samples) if faces is not None and len(faces) else verts
    pts = pts[np.isfinite(pts).all(axis=1)]
    if up_axis.lower() == "y":
        pts = pts[:, [0, 2, 1]] * np.array([1.0, -1.0, 1.0])
    return pts.astype(np.float64)


def sample_mesh(verts: np.ndarray, faces: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Area-weighted uniform sampling of a triangle mesh surface."""
    rng = np.random.default_rng(seed)
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if area.sum() <= 0:
        return verts
    idx = rng.choice(len(faces), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])


# ---------------------------------------------------------------- readers
def _triangulate(polys):
    tris = []
    for p in polys:
        for i in range(1, len(p) - 1):
            tris.append((p[0], p[i], p[i + 1]))
    return np.array(tris, dtype=np.int64) if tris else None


def _read_ply(path):
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError("Not a PLY file")
        fmt, elements = None, []
        while True:
            line = f.readline().decode("ascii", "ignore").strip()
            if line.startswith("format"):
                fmt = line.split()[1]
            elif line.startswith("element"):
                _, name, count = line.split()
                elements.append({"name": name, "count": int(count), "props": []})
            elif line.startswith("property"):
                parts = line.split()
                if parts[1] == "list":
                    elements[-1]["props"].append(("list", parts[2], parts[3], parts[4]))
                else:
                    elements[-1]["props"].append((parts[2], parts[1]))
            elif line == "end_header":
                break
        body = f.read()

    verts, faces = None, None
    if fmt == "ascii":
        lines = body.decode("ascii", "ignore").split("\n")
        pos = 0
        for el in elements:
            rows = lines[pos:pos + el["count"]]
            pos += el["count"]
            if el["name"] == "vertex":
                names = [p[0] for p in el["props"]]
                arr = np.array([r.split()[:len(names)] for r in rows], dtype=np.float64)
                verts = arr[:, [names.index("x"), names.index("y"), names.index("z")]]
            elif el["name"] == "face":
                faces = _triangulate([list(map(int, r.split()[1:])) for r in rows if r.strip()])
        return verts, faces

    endian = "<" if fmt == "binary_little_endian" else ">"
    offset = 0
    for el in elements:
        has_list = any(p[0] == "list" for p in el["props"])
        if not has_list:
            dt = np.dtype([(p[0], endian + _PLY_TYPES[p[1]]) for p in el["props"]])
            data = np.frombuffer(body, dtype=dt, count=el["count"], offset=offset)
            offset += dt.itemsize * el["count"]
            if el["name"] == "vertex":
                verts = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)
        else:  # faces: slow path, but only for meshes
            polys = []
            for _ in range(el["count"]):
                row = []
                for p in el["props"]:
                    if p[0] == "list":
                        cdt = np.dtype(endian + _PLY_TYPES[p[1]])
                        n = int(np.frombuffer(body, cdt, 1, offset)[0]); offset += cdt.itemsize
                        idt = np.dtype(endian + _PLY_TYPES[p[2]])
                        row = np.frombuffer(body, idt, n, offset).tolist(); offset += idt.itemsize * n
                    else:
                        offset += np.dtype(_PLY_TYPES[p[1]]).itemsize
                polys.append(row)
            if el["name"] == "face":
                faces = _triangulate(polys)
    return verts, faces


def _read_obj(path):
    verts, polys = [], []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                verts.append(line.split()[1:4])
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
                polys.append([i - 1 if i > 0 else len(verts) + i for i in idx])
    return np.array(verts, dtype=np.float64), _triangulate(polys)


def _read_text(path):
    with open(path, "r", errors="ignore") as f:
        sample = f.readline()
    delim = "," if "," in sample else (";" if ";" in sample else None)
    skip = 0 if _is_number(sample.replace(",", " ").split()[0]) else 1
    return np.loadtxt(path, delimiter=delim, skiprows=skip, usecols=(0, 1, 2))


def _read_pcd(path):
    with open(path, "r", errors="ignore") as f:
        lines = f.readlines()
    for i, l in enumerate(lines):
        if l.startswith("DATA"):
            if "ascii" not in l:
                raise ValueError("Only ascii .pcd supported; save as .ply in CloudCompare.")
            return np.array([r.split()[:3] for r in lines[i + 1:] if r.strip()], dtype=np.float64)
    raise ValueError("Bad PCD file")


def _is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def save_ply(path: str, pts: np.ndarray):
    """Write an ascii point cloud (handy for checking results in Rhino/CloudCompare)."""
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\n"
                "property float x\nproperty float y\nproperty float z\nend_header\n")
        np.savetxt(f, pts, fmt="%.5f")
