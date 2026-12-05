#! python3
# r: numpy, scipy, matplotlib
"""
Nature DNA | Extract   (Rhino 8 / Grasshopper  ->  Script component, Python 3)

Paste this into a Grasshopper "Script" component (Rhino 8), set the language to Python 3,
and create these inputs / outputs (right-click the component, + / -):

INPUTS                       type hint
  path        str          point cloud / mesh file (.ply .obj .xyz .txt .csv .pcd)
  up_axis     str          "z" (default) or "y" (Sketchfab / glTF exports)
  voxel       float        voxel size in file units, 0 = automatic
  slice_size  float        slice width (x point spacing), default 2.5
  prune       float        shortest twig kept (x slice width), default 4
  run         bool         toggle to compute

OUTPUTS
  cloud       cleaned points (Point3d)
  lines       skeleton as lines (one per graph edge)
  radius      radius at the end of every line
  generation  branch generation of every line (0 = trunk)
  branches    one polyline per branch
  dna         the extracted rules as JSON text  -> plug into NatureDNA_Generate
  report      readable summary
"""
import os
import sys
import json
import Rhino.Geometry as rg

# If your .gh file is NOT saved inside <repo>/grasshopper/, paste the repo folder here:
REPO_PATH = r""

# ---- find the repository (this file lives in <repo>/grasshopper/)
_here = None
try:
    _here = os.path.dirname(ghenv.Component.OnPingDocument().FilePath)  # noqa: F821
except Exception:
    pass
for cand in [REPO_PATH, os.path.join(_here or "", ".."), _here or ""]:
    if cand and os.path.isdir(os.path.join(cand, "nature_dna")) and cand not in sys.path:
        sys.path.insert(0, os.path.abspath(cand))

import nature_dna  # noqa: E402
from nature_dna import pipeline  # noqa: E402

_cache = globals().setdefault("_nature_dna_cache", {})

cloud = lines = radius = generation = branches = dna = report = None

if run and path:  # noqa: F821
    key = (path, up_axis or "z", voxel or 0, slice_size or 2.5, prune or 4.0)  # noqa: F821
    if key not in _cache:
        _cache.clear()
        _cache[key] = pipeline.run(path, up_axis=(up_axis or "z"), voxel=(voxel or 0),
                                   slice_factor=(slice_size or 2.5), prune_factor=(prune or 4.0))
    res = _cache[key]
    sk = res["skeleton"]
    sj = pipeline.skeleton_json(res)

    cloud = [rg.Point3d(*p) for p in res["clean"]]
    P = [rg.Point3d(*p) for p in sk.pos]
    lines = [rg.Line(P[a], P[b]) for a, b in sj["edges"]]
    radius = [sj["radius"][b] for _, b in sj["edges"]]
    generation = sj["edge_generation"]
    branches = [rg.PolylineCurve([P[n] for n in b["nodes"]]) for b in res["branches"] if len(b["nodes"]) > 1]
    dna = json.dumps(res["dna"], indent=2)

    r = res["dna"]["rules"]
    def fmt(s):
        return "-" if not s else "{:.2f} ± {:.2f}".format(s["mean"], s["std"])
    report = "\n".join([
        "Nature DNA v" + nature_dna.__version__,
        "points: {:,} -> {:,}".format(len(res["raw"]), len(res["clean"])),
        "branches: {}   generations: {}".format(res["dna"]["skeleton"]["branches"],
                                                 res["dna"]["skeleton"]["max_generation"] + 1),
        "branch angle (deg): " + fmt(r["branch_angle_deg"]),
        "length ratio:       " + fmt(r["length_ratio"]),
        "radius ratio:       " + fmt(r["radius_ratio"]),
        "taper / generation: {}".format(r["taper_per_generation"]),
        "divergence (deg):   " + fmt(r["divergence_deg"]),
        "branching object:   {}".format(res["dna"]["is_branching"]),
        "runtime: {} s".format(res["dna"]["runtime_s"]),
    ])
