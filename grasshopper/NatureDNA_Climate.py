#! python3
# r "pip: numpy"
# r "pip: scipy"
"""
Nature DNA | Climate   (Rhino 8 / Grasshopper  ->  Script component, Python 3)

Kinetic 'leaf' panels on the branch tips that react to sun, rain and humidity,
plus a performance check (shade, rain cover, sky view) against a static canopy.

INPUTS                       type hint
  mounts        Point3d    panel positions (NatureDNA_Generate -> mounts, or any points)
  epw           str        path to an .epw weather file (optional)
  hoy           int        hour of year 0..8759 (animate this slider for the video)
  sun           Vector3d   OPTIONAL override, e.g. Ladybug sun vector (direction is auto-fixed)
  temp          float      OPTIONAL override °C
  ghi           float      OPTIONAL override global horizontal radiation W/m²
  rain          float      OPTIONAL override mm/h
  rh            float      OPTIONAL override relative humidity %
  wind_dir      float      OPTIONAL override, degrees the wind comes FROM (0 = north)
  wind_speed    float      OPTIONAL override m/s
  panel_size    float      panel radius when fully closed (default 0.55)
  t_shade       float      temperature above which shade is wanted (default 24)
  evaluate      bool       compute shade / rain-cover numbers (slower)

OUTPUTS
  panels        hexagon meshes, one per mount (simple discs)
  petals        pine-cone petal meshes: 6 petals per mount that open flat (big) or fold up (small)
  normals       panel normals (to drive real actuators / animation)
  mode          SHADE / RAIN / ADMIT / OPEN
  state         readable climate + weights
  shade         fraction of ground under the canopy in shadow (responsive)
  rain_cover    fraction sheltered from the (wind-driven) rain
  sky_view      fraction of ground that sees the sky straight up
  fitness       0..1 how well the canopy gives what the weather asks for
  static_fitness same score for fixed horizontal panels (baseline)
  ground        ground points in shadow / shelter (to preview)
"""
import os
import sys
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

import numpy as np  # noqa: E402
from nature_dna import climate  # noqa: E402
import importlib  # noqa: E402
importlib.reload(climate)  # picks up edits to climate.py without restarting Rhino

_cache = globals().setdefault("_nature_dna_epw", {})

panels = petals = normals = mode = state = shade = rain_cover = sky_view = fitness = static_fitness = ground = None

if mounts:  # noqa: F821
    P = np.array([[p.X, p.Y, p.Z] for p in mounts])  # noqa: F821

    # ---- 1. sense: climate state from EPW, then manual / Ladybug overrides
    s = {"sun": np.array([0, 0, 1.0]), "altitude": 60.0, "ghi": 0.0, "temp": 20.0, "rh": 60.0,
         "rain": 0.0, "wind_dir": 0.0, "wind_speed": 0.0, "label": "manual"}
    if epw:  # noqa: F821
        if epw not in _cache:  # noqa: F821
            _cache.clear()
            _cache[epw] = climate.read_epw(epw)  # noqa: F821
        s = climate.epw_state(_cache[epw], int(hoy or 0))  # noqa: F821
    if sun is not None:  # noqa: F821
        v = np.array([sun.X, sun.Y, sun.Z], float)  # noqa: F821
        v = v / np.linalg.norm(v)
        if v[2] < 0:            # Ladybug vectors point from the sun to the ground
            v = -v
        s["sun"], s["altitude"] = v, float(np.degrees(np.arcsin(v[2])))
    for name, val in [("temp", temp), ("ghi", ghi), ("rain", rain), ("rh", rh),  # noqa: F821
                      ("wind_dir", wind_dir), ("wind_speed", wind_speed)]:  # noqa: F821
        if val is not None:
            s[name] = float(val)

    # ---- 2. respond
    params = {}
    if panel_size:  # noqa: F821
        params["panel_size"] = panel_size  # noqa: F821
    if t_shade:  # noqa: F821
        params["t_shade"] = t_shade  # noqa: F821
    pan = climate.respond(P, s, params=params)

    panels = []
    for hexa in climate.hexagons(pan):
        m = rg.Mesh()
        c = hexa.mean(0)
        m.Vertices.Add(float(c[0]), float(c[1]), float(c[2]))
        for q in hexa:
            m.Vertices.Add(float(q[0]), float(q[1]), float(q[2]))
        for k in range(6):
            m.Faces.AddFace(0, 1 + k, 1 + (k + 1) % 6)
        m.Normals.ComputeNormals()
        panels.append(m)
    petals = []
    for outline in climate.petals(pan, panel_size=params.get("panel_size", climate.DEFAULTS["panel_size"])):
        m = rg.Mesh()
        for q in outline:
            m.Vertices.Add(float(q[0]), float(q[1]), float(q[2]))
        for k in range(1, len(outline) - 1):
            m.Faces.AddFace(0, k, k + 1)
        m.Normals.ComputeNormals()
        petals.append(m)
    normals = [rg.Vector3d(*map(float, n)) for n in pan["normals"]]
    mode = pan["mode"]
    w = pan["weights"]
    state = ("{}  {:.0f}°C  sun {:.0f} W/m² (alt {:.0f}°)  rain {:.1f} mm/h  RH {:.0f}%  wind {:.1f} m/s\n"
             "weights: shade {:.2f}  rain {:.2f}  admit {:.2f}  open {:.2f}").format(
        s["label"], s["temp"], s["ghi"], s["altitude"], s["rain"], s["rh"], s["wind_speed"],
        w["shade"], w["rain"], w["admit"], w["open"])

    # ---- 3. evaluate
    if evaluate:  # noqa: F821
        grid = climate.ground_grid(P)
        m_r = climate.evaluate(pan, s, grid)
        m_s = climate.evaluate(climate.static_panels(P, params), s, grid)
        shade, rain_cover, sky_view = m_r["shade"], m_r["rain_cover"], m_r["sky_view"]
        fitness = climate.fitness(w, m_r)
        static_fitness = climate.fitness(w, m_s)
        if s["rain"] > 0.05:
            hit = climate.blocked(grid, -climate.rain_direction(s["wind_dir"], s["wind_speed"]), pan)
        elif s["altitude"] > 0:
            hit = climate.blocked(grid, s["sun"], pan)
        else:
            hit = np.zeros(len(grid), bool)
        ground = [rg.Point3d(*map(float, g)) for g in grid[hit]]
