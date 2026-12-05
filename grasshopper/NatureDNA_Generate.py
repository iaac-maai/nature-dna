#! python3
# r: numpy, scipy
"""
Nature DNA | Generate   (Rhino 8 / Grasshopper  ->  Script component, Python 3)

Grows a new structure from the rules extracted by NatureDNA_Extract.

INPUTS                       type hint
  dna           str        JSON from NatureDNA_Extract (or read from a saved dna.json)
  plane         Plane      where to place the structure (default World XY)
  height        float      height of the main column/trunk (model units), default 6
  generations   int        branching levels to grow, default 3
  seed          int        random seed -> design variants
  angle_scale   float      x natural branch angle (default 1)
  length_scale  float      x natural length ratio (default 1)
  variation     float      0 = regular, 1 = natural, >1 = wilder (default 1)
  upward        float      0..1 bending towards the sky (default 0.15)
  pipes         bool       also build pipe breps (slower)

OUTPUTS
  lines         centre lines of all members
  r0, r1        start / end radius of every line
  generation    generation of every line
  tips          end points of the youngest branches  -> e.g. Delaunay mesh / Patch = canopy
  junctions     branching points (structural nodes)
  mounts        panel mounting points on the youngest branches -> NatureDNA_Climate
  geometry      pipe breps (if pipes = True)
  info          parameters used
"""
import os
import sys
import json
import Rhino.Geometry as rg

# If your .gh file is NOT saved inside <repo>/grasshopper/, paste the repo folder here:
REPO_PATH = r""

_here = None
try:
    _here = os.path.dirname(ghenv.Component.OnPingDocument().FilePath)  # noqa: F821
except Exception:
    pass
for cand in [REPO_PATH, os.path.join(_here or "", ".."), _here or ""]:
    if cand and os.path.isdir(os.path.join(cand, "nature_dna")) and cand not in sys.path:
        sys.path.insert(0, os.path.abspath(cand))

from nature_dna.generate import generate  # noqa: E402
from nature_dna.climate import panel_points  # noqa: E402

lines = r0 = r1 = generation = tips = junctions = mounts = geometry = info = None

if dna:  # noqa: F821
    d = json.loads(dna) if isinstance(dna, str) else dna  # noqa: F821
    pl = plane if plane else rg.Plane.WorldXY  # noqa: F821
    xf = rg.Transform.PlaneToPlane(rg.Plane.WorldXY, pl)

    res = generate(d,
                   height=height or 6.0,               # noqa: F821
                   generations=int(generations or 3),  # noqa: F821
                   seed=int(seed or 0),                # noqa: F821
                   angle_scale=angle_scale or 1.0,     # noqa: F821
                   length_scale=length_scale or 1.0,   # noqa: F821
                   variation=1.0 if variation is None else variation,  # noqa: F821
                   upward=0.15 if upward is None else upward)          # noqa: F821

    def pt(p):
        q = rg.Point3d(float(p[0]), float(p[1]), float(p[2]))
        q.Transform(xf)
        return q

    lines = [rg.Line(pt(a), pt(b)) for a, b, _, _, _ in res["segments"]]
    r0 = [s[2] for s in res["segments"]]
    r1 = [s[3] for s in res["segments"]]
    generation = [s[4] for s in res["segments"]]
    tips = [pt(p) for p in res["tips"]]
    junctions = [pt(p) for p in res["junctions"]]
    mounts = [pt(p) for p in panel_points(res)]
    info = json.dumps(res["params"], indent=2)

    if pipes:  # noqa: F821
        geometry = []
        for ln, a, b in zip(lines, r0, r1):
            crv = rg.LineCurve(ln)
            brep = rg.Brep.CreatePipe(crv, [0.0, 1.0], [a, b], True,
                                      rg.PipeCapMode.Round, True, 0.001, 0.01)
            if brep:
                geometry.extend(brep)
