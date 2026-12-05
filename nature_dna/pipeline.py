"""One call from file to DNA: load -> clean -> skeleton -> branches -> DNA."""
from __future__ import annotations

import json
import time
import numpy as np

from . import io, preprocess, skeleton, features


def run(path=None, points=None, up_axis="z", voxel=None, voxel_divisions=250, k=10,
        slice_factor=2.5, prune_factor=4.0, outlier_std=2.0, n_samples=200_000):
    """Return a result dict with cleaned points, skeleton, branches and DNA."""
    t0 = time.time()
    raw = io.load(path, n_samples, up_axis) if points is None else np.asarray(points, float)
    if voxel is None or voxel <= 0:
        voxel = preprocess.auto_voxel(raw, voxel_divisions)
    clean, info = preprocess.preprocess(raw, voxel, outlier_std=outlier_std)
    sk = skeleton.extract_skeleton(clean, k=k, slice_factor=slice_factor, prune_factor=prune_factor)
    br = features.measure(sk, features.decompose(sk))
    d = features.dna(sk, br, clean)
    d["preprocess"] = {k_: (round(v, 5) if isinstance(v, float) else v) for k_, v in info.items()}
    d["runtime_s"] = round(time.time() - t0, 2)
    return {"raw": raw, "clean": clean, "skeleton": sk, "branches": br, "dna": d}


def skeleton_json(res):
    """Geometry export for Grasshopper: lines with radius and generation."""
    sk, br = res["skeleton"], res["branches"]
    gen_of_node = np.zeros(len(sk.pos), int)
    for b in br:
        for n in b["nodes"][1:]:
            gen_of_node[n] = b["generation"]
    edges = sk.edges()
    return {
        "nodes": np.round(sk.pos, 5).tolist(),
        "radius": np.round(sk.radius, 5).tolist(),
        "edges": edges.tolist(),
        "edge_generation": gen_of_node[edges[:, 1]].tolist(),
        "branches": [{"id": b["id"], "generation": b["generation"], "parent": b["parent"],
                      "nodes": b["nodes"], "length": round(b["length"], 4),
                      "angle": None if b["angle"] is None else round(b["angle"], 2)} for b in br],
    }


def save(res, folder):
    import os
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "dna.json"), "w") as f:
        json.dump(res["dna"], f, indent=2)
    with open(os.path.join(folder, "skeleton.json"), "w") as f:
        json.dump(skeleton_json(res), f)
    io.save_ply(os.path.join(folder, "clean.ply"), res["clean"])
