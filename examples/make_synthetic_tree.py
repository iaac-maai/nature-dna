"""Create a fake 'scanned' tree with KNOWN branching rules, to test that the tool
recovers them. Writes examples/synthetic_tree.ply (+ ground truth json).

    python examples/make_synthetic_tree.py
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nature_dna.generate import _rotate, _perp  # noqa: E402
from nature_dna.io import save_ply  # noqa: E402

TRUTH = {"angle_deg": 45.0, "length_ratio": 0.55, "radius_ratio": 0.6, "laterals": 3,
         "generations": 3, "divergence_deg": 137.5}


def build(seed=1):
    rng = np.random.default_rng(seed)
    cyl = []

    def grow(p, d, L, r, g, az):
        q = p + d * L
        cyl.append((p, q, r, r * 0.7))
        if g >= TRUTH["generations"]:
            return
        for i in range(TRUTH["laterals"]):
            t = 0.35 + 0.2 * i + rng.normal(0, 0.03)
            az += TRUTH["divergence_deg"]
            side = _rotate(_perp(d), d, np.radians(az))
            ang = np.radians(TRUTH["angle_deg"] + rng.normal(0, 4))
            c = _rotate(d, np.cross(d, side), ang)
            grow(p + d * L * t, c, L * TRUTH["length_ratio"] * rng.uniform(0.9, 1.1),
                 r * (1 - 0.3 * t) * TRUTH["radius_ratio"], g + 1, az)

    grow(np.zeros(3), np.array([0, 0, 1.0]), 6.0, 0.25, 0, 0)

    pts = []
    for a, b, r0, r1 in cyl:
        L = np.linalg.norm(b - a)
        n = int(9000 * L * (r0 + 0.05))
        d = (b - a) / L
        u = _perp(d); v = np.cross(d, u)
        t = rng.random(n)
        th = rng.random(n) * 2 * np.pi
        r = (r0 + (r1 - r0) * t)[:, None]
        pts.append(a + t[:, None] * (b - a) + r * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v))
    pts = np.vstack(pts)
    pts += rng.normal(0, 0.008, pts.shape)              # scanner noise
    pts = np.vstack([pts, rng.uniform(pts.min(0), pts.max(0), (300, 3))])  # flying outliers
    return pts


if __name__ == "__main__":
    pts = build()
    here = os.path.dirname(__file__)
    save_ply(os.path.join(here, "synthetic_tree.ply"), pts)
    with open(os.path.join(here, "synthetic_tree_truth.json"), "w") as f:
        json.dump(TRUTH, f, indent=2)
    print(f"{len(pts):,} points written")
