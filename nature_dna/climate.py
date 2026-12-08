"""Climate-responsive layer: kinetic 'leaf' panels at the branch tips.

The structure stays fixed; the panels at its tips sense the climate and move, like leaves:

  SHADE   hot + sunny      panels turn to face the sun (largest shadow, heliotropism)
  ADMIT   cold + sunny     panels turn edge-on to the sun and shrink (let winter sun in)
  RAIN    raining          panels face into the (wind-driven) rain, grow to close the gaps
                           (hygromorphic, like a pine cone) and tilt outwards to drain
  OPEN    night / mild     panels flatten and shrink (ventilation, sky view)

The states are blended continuously, so the canopy moves smoothly hour by hour.
Climate comes from an EPW weather file (or from Ladybug in Grasshopper), so 'sensing'
is simulated. Real sensors / actuators are outside the scope of this tool.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay

UP = np.array([0.0, 0.0, 1.0])


# ======================================================================== sun & weather
def day_of_year(month, day):
    cum = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    return cum[int(month) - 1] + int(day)


def sun_vector(lat, lon, tz, month, day, hour):
    """Unit vector pointing TO the sun (x = east, y = north, z = up) and altitude in degrees.
    NOAA approximation; `hour` is local standard time (decimal), `tz` hours from UTC."""
    doy = day_of_year(month, day)
    g = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    tst = hour * 60 + eqt + 4 * lon - 60 * tz
    ha = np.radians(tst / 4 - 180)
    la = np.radians(lat)
    cz = np.clip(np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha), -1, 1)
    zen = np.arccos(cz)
    az = np.arctan2(np.sin(ha), np.cos(ha) * np.sin(la) - np.tan(decl) * np.cos(la)) + np.pi
    v = np.array([np.sin(az) * np.sin(zen), np.cos(az) * np.sin(zen), np.cos(zen)])
    return v, float(90 - np.degrees(zen))


def read_epw(path):
    """Minimal EPW reader -> dict with location and hourly arrays (8760)."""
    with open(path, "r", errors="ignore") as f:
        lines = f.read().splitlines()
    loc = lines[0].split(",")
    out = {"city": loc[1], "lat": float(loc[6]), "lon": float(loc[7]), "tz": float(loc[8])}
    rows = [l.split(",") for l in lines[8:] if l.count(",") > 30]
    col = lambda i: np.array([float(r[i]) for r in rows])  # noqa: E731
    out.update(month=col(1).astype(int), day=col(2).astype(int), hour=col(3).astype(int),
               temp=col(6), rh=col(8), ghi=col(13), dni=col(14), dhi=col(15),
               wind_dir=col(20), wind_speed=col(21))
    rain = col(33) if len(rows[0]) > 33 else np.zeros(len(rows))
    rain[(rain >= 999) | (rain < 0)] = 0.0
    out["rain"] = rain
    out["rain_data_missing"] = bool(rain.sum() == 0)
    return out


def epw_state(epw, hoy):
    """Climate 'sensor reading' for hour-of-year `hoy` (0..8759)."""
    i = int(hoy) % len(epw["temp"])
    v, alt = sun_vector(epw["lat"], epw["lon"], epw["tz"], epw["month"][i], epw["day"][i],
                        epw["hour"][i] - 0.5)
    rain = float(epw["rain"][i])
    if epw.get("rain_data_missing") and epw["rh"][i] >= 97:
        rain = 0.5                                  # proxy when the file has no rain data
    return {"sun": v, "altitude": alt, "ghi": float(epw["ghi"][i]), "temp": float(epw["temp"][i]),
            "rh": float(epw["rh"][i]), "rain": rain, "wind_dir": float(epw["wind_dir"][i]),
            "wind_speed": float(epw["wind_speed"][i]),
            "label": f"{epw['day'][i]:02d}/{epw['month'][i]:02d} {epw['hour'][i] - 1:02d}:30"}


def rain_direction(wind_dir_deg, wind_speed, fall_speed=6.0):
    """Unit vector the rain travels along. EPW wind direction = where the wind comes FROM
    (0 = north, 90 = east)."""
    a = np.radians(wind_dir_deg)
    to = -np.array([np.sin(a), np.cos(a), 0.0])     # blowing towards
    d = to * wind_speed / fall_speed + np.array([0, 0, -1.0])
    return d / np.linalg.norm(d)


# ======================================================================== panel behaviour
def _smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _clamp_tilt(n, max_tilt_deg):
    """Keep a panel normal within max_tilt of vertical (mechanical limit of the hinge)."""
    n = n / np.linalg.norm(n)
    ang = np.arccos(np.clip(n @ UP, -1, 1))
    lim = np.radians(max_tilt_deg)
    if ang <= lim:
        return n
    h = n - (n @ UP) * UP
    h = h / (np.linalg.norm(h) + 1e-12)
    return np.cos(lim) * UP + np.sin(lim) * h


DEFAULTS = dict(
    panel_size=0.45,      # panel 'radius' when fully closed (model units)
    min_scale=0.45,       # size when fully open, as a fraction of panel_size
    max_tilt=75.0,        # hinge limit (deg from horizontal)
    t_shade=24.0,         # above this temperature (°C) the canopy wants shade
    t_admit=14.0,         # below this, it wants the sun in
    ghi_min=150.0,        # W/m² of sun needed to react
    rain_full=1.0,        # mm/h at which the rain response is complete
    drain_tilt=15.0,      # outward tilt in rain so water runs off
)


def weights(state, p=DEFAULTS):
    """How strongly each behaviour is active (0..1)."""
    sunny = _smooth(state["ghi"], p["ghi_min"] * 0.5, p["ghi_min"] * 2) * (state["altitude"] > 0)
    hot = _smooth(state["temp"], p["t_shade"] - 4, p["t_shade"] + 2)
    cold = 1 - _smooth(state["temp"], p["t_admit"] - 2, p["t_admit"] + 4)
    rain = _smooth(state["rain"], 0.05, p["rain_full"])
    w = {"rain": float(rain), "shade": float(sunny * hot * (1 - rain)),
         "admit": float(sunny * cold * (1 - rain))}
    w["open"] = float(max(0.0, 1 - w["rain"] - w["shade"] - w["admit"]))
    return w


def respond(tips, state, centre=None, params=None):
    """Panel normals and sizes for one climate state.
    Returns dict(centres, normals, radii, mode, weights)."""
    p = dict(DEFAULTS, **(params or {}))
    tips = np.asarray(tips, float)
    centre = np.mean(tips, 0) if centre is None else np.asarray(centre, float)
    w = weights(state, p)
    sun = np.asarray(state["sun"], float)
    edge_on = UP - (UP @ sun) * sun                   # contains the sun ray -> minimal shadow
    edge_on = edge_on / (np.linalg.norm(edge_on) + 1e-12)
    rain_face = -rain_direction(state["wind_dir"], state["wind_speed"])

    normals = []
    for t in tips:
        out = t - centre
        out[2] = 0
        out = out / (np.linalg.norm(out) + 1e-12)
        drain = np.cos(np.radians(p["drain_tilt"])) * rain_face + np.sin(np.radians(p["drain_tilt"])) * out
        n = w["open"] * UP + w["shade"] * sun + w["admit"] * edge_on + w["rain"] * drain
        if np.linalg.norm(n) < 1e-6:
            n = UP.copy()
        if n[2] < 0:
            n = -n
        normals.append(_clamp_tilt(n, p["max_tilt"]))
    closed = w["rain"] + w["shade"]                   # 1 = fully grown, 0 = fully open
    scale = p["min_scale"] + (1 - p["min_scale"]) * min(1.0, closed)
    mode = max(w, key=w.get).upper()
    return {"centres": tips, "normals": np.array(normals),
            "radii": np.full(len(tips), p["panel_size"] * scale), "mode": mode, "weights": w}


def static_panels(tips, params=None, scale=1.0):
    """Baseline: same panels, fixed horizontal, fully grown (a conventional canopy)."""
    p = dict(DEFAULTS, **(params or {}))
    tips = np.asarray(tips, float)
    return {"centres": tips, "normals": np.tile(UP, (len(tips), 1)),
            "radii": np.full(len(tips), p["panel_size"] * scale), "mode": "STATIC", "weights": {}}


def hexagons(panels):
    """Hexagon outline (6 corner points) for every panel, for drawing / meshing."""
    out = []
    for c, n, r in zip(panels["centres"], panels["normals"], panels["radii"]):
        u = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.99 else np.cross(n, [1.0, 0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        a = np.radians(np.arange(6) * 60)
        out.append(c + r * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v))
    return np.array(out)


# ======================================================================== performance
def ground_grid(tips, spacing=None, margin=0.0):
    """Points on the ground under the canopy (inside the outline of the tips, seen from above)."""
    xy = np.asarray(tips, float)[:, :2]
    mn, mx = xy.min(0) - margin, xy.max(0) + margin
    spacing = spacing or max(mx - mn) / 50
    gx, gy = np.meshgrid(np.arange(mn[0], mx[0], spacing), np.arange(mn[1], mx[1], spacing))
    g = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    if len(xy) >= 3:
        try:
            g = g[Delaunay(xy).find_simplex(g[:, :2]) >= 0]
        except Exception:
            pass
    return g


def blocked(points, direction, panels, hex_factor=0.909):
    """For every ground point: is the ray towards `direction` blocked by any panel?
    Panels are treated as discs of equal area to the hexagon (radius x 0.909)."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    C, N, R = panels["centres"], panels["normals"], panels["radii"] * hex_factor
    denom = N @ d                                        # (P,)
    ok = np.abs(denom) > 1e-6
    C, N, R, denom = C[ok], N[ok], R[ok], denom[ok]
    t = ((C[None, :, :] - points[:, None, :]) * N[None, :, :]).sum(-1) / denom[None, :]
    hit = points[:, None, :] + t[..., None] * d
    inside = np.linalg.norm(hit - C[None, :, :], axis=-1) < R[None, :]
    return ((t > 0) & inside).any(1)


def evaluate(panels, state, grid):
    """Shade (sun blocked) and rain cover (rain blocked) as fractions of the ground grid."""
    res = {"shade": None, "rain_cover": None, "sky_view": None}
    if state["altitude"] > 0:
        res["shade"] = float(blocked(grid, state["sun"], panels).mean())
    res["rain_cover"] = float(blocked(grid, -rain_direction(state["wind_dir"], state["wind_speed"]), panels).mean())
    res["sky_view"] = float(1 - blocked(grid, UP, panels).mean())
    return res


def fitness(weights_, m):
    """How well the canopy does what the climate asks for, 0..1.
    shade asked -> shade; rain asked -> rain cover; sun wanted -> no shade; mild -> openness."""
    parts = []
    if weights_["shade"] > 0 and m["shade"] is not None:
        parts.append((weights_["shade"], m["shade"]))
    if weights_["admit"] > 0 and m["shade"] is not None:
        parts.append((weights_["admit"], 1 - m["shade"]))
    if weights_["rain"] > 0:
        parts.append((weights_["rain"], m["rain_cover"]))
    if weights_["open"] > 0:
        parts.append((weights_["open"], m["sky_view"]))
    tot = sum(w for w, _ in parts)
    return sum(w * v for w, v in parts) / tot if tot else None


def simulate(tips, states, params=None, grid=None):
    """Run a sequence of climate states, comparing responsive and static panels.
    Returns a list of per-hour dicts (state, mode, responsive metrics, static metrics)."""
    grid = ground_grid(tips) if grid is None else grid
    fixed = static_panels(tips, params)
    rows = []
    for s in states:
        pan = respond(tips, s, params=params)
        r, st = evaluate(pan, s, grid), evaluate(fixed, s, grid)
        r["fitness"], st["fitness"] = fitness(pan["weights"], r), fitness(pan["weights"], st)
        rows.append({"label": s.get("label", ""), "state": s, "mode": pan["mode"], "weights": pan["weights"],
                     "panels": pan, "responsive": r, "static": st})
    return rows


def summary(rows):
    """Average fitness and protection over the hours where each need occurs."""
    def avg(key, sub, need=None):
        v = [r[sub][key] for r in rows if r[sub][key] is not None and (need is None or r["weights"][need] > 0.5)]
        return round(float(np.mean(v)), 3) if v else None
    out = {}
    for sub in ("responsive", "static"):
        out[sub] = {"fitness": avg("fitness", sub),
                    "shade_when_hot": avg("shade", sub, "shade"),
                    "rain_cover_when_raining": avg("rain_cover", sub, "rain"),
                    "sky_view_when_mild": avg("sky_view", sub, "open")}
    return out


def demo_day(lat=48.85, lon=2.35, tz=1, month=7, day=15, rain_hours=(15, 18), wind=(250, 5.0), step=0.5):
    """A SYNTHETIC summer day for demos when no EPW file is at hand:
    clear, hot morning and midday, a rain shower in the afternoon, mild evening."""
    states = []
    for h in np.arange(5, 22, step):
        v, alt = sun_vector(lat, lon, tz, month, day, h)
        clear = 950 * max(0.0, v[2]) ** 1.15
        raining = rain_hours[0] <= h < rain_hours[1]
        temp = 19 + 12 * np.sin(np.pi * (h - 6) / 16) - (6 if h >= rain_hours[0] else 0)
        states.append({"sun": v, "altitude": alt, "ghi": clear * (0.15 if raining else 1.0),
                       "temp": float(temp), "rh": 92.0 if raining else float(70 - 1.5 * (temp - 19)),
                       "rain": 3.0 if raining else 0.0, "wind_dir": wind[0],
                       "wind_speed": wind[1] if raining else 1.5,
                       "label": f"{int(h):02d}:{int((h % 1) * 60):02d}"})
    return states


def panel_points(structure, min_generation=None, every=1, offset=(0.0, 0.0, 0.0)):
    """Where to mount panels on a generated structure: the end of every segment of the
    youngest branches (dense, leaf-like). `structure` is the dict returned by generate()."""
    segs = structure["segments"]
    gmax = max(s[4] for s in segs)
    mg = gmax - 1 if min_generation is None else min_generation
    pts = [np.asarray(s[1], float) for s in segs if s[4] >= mg]
    pts = np.array(pts[::every]) + np.asarray(offset)
    # remove near-duplicates
    out = []
    for p in pts:
        if all(np.linalg.norm(p - q) > 1e-6 for q in out):
            out.append(p)
    return np.array(out)


def pavilion(dna, n_columns=3, spacing=6.0, height=3.5, generations=3, seed=0, **kw):
    """Several columns grown from the same DNA (different seeds) -> one canopy."""
    from .generate import generate
    cols = []
    for i in range(n_columns):
        g = generate(dna, height=height, generations=generations, seed=seed + i, **kw)
        dx = np.array([(i - (n_columns - 1) / 2) * spacing, 0, 0])
        g["segments"] = [(np.asarray(a) + dx, np.asarray(b) + dx, r0, r1, gg) for a, b, r0, r1, gg in g["segments"]]
        g["tips"] = [np.asarray(t) + dx for t in g["tips"]]
        cols.append(g)
    merged = {"segments": sum((c["segments"] for c in cols), []), "tips": sum((c["tips"] for c in cols), [])}
    return merged


def petals(panels, n=6, max_fold=75.0, min_scale=None, panel_size=None, width=1.35):
    """Pine-cone petal geometry for every panel.

    Each panel becomes `n` petals radiating from its centre (like the scales of a cone).
    The panel's 'size' in the climate rules is read as how far the petals are OPEN:
      fully open  -> petals lie flat in the panel plane and overlap (big footprint)
      closed      -> petals fold up towards the panel normal by up to `max_fold` degrees
                     (small footprint, air and sky pass between them)
    The panel normal still sets the tilt (towards the sun, into the rain).
    Returns a list of petal outlines: one (k, 3) array of points per petal.
    """
    p = dict(DEFAULTS)
    min_scale = p["min_scale"] if min_scale is None else min_scale
    size = float(np.max(panels["radii"])) if panel_size is None else panel_size
    out = []
    for c, nrm, r in zip(panels["centres"], panels["normals"], panels["radii"]):
        nrm = nrm / np.linalg.norm(nrm)
        u = np.cross(nrm, [0, 0, 1.0]) if abs(nrm[2]) < 0.99 else np.cross(nrm, [1.0, 0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(nrm, u)
        openness = np.clip((r / size - min_scale) / (1 - min_scale + 1e-9), 0, 1)
        fold = np.radians((1 - openness) * max_fold)
        L = size                                        # petal length = full panel radius
        w = 2 * L * np.sin(np.pi / n) * width            # wide enough to overlap when open
        prof = np.array([[0, 0], [0.25, 0.32], [0.65, 0.5], [0.92, 0.25], [1.0, 0],
                         [0.92, -0.25], [0.65, -0.5], [0.25, -0.32]])
        for k in range(n):
            a = 2 * np.pi * k / n
            e = np.cos(a) * u + np.sin(a) * v
            s = np.cross(nrm, e)
            e2 = np.cos(fold) * e + np.sin(fold) * nrm   # petal lifts towards the normal
            out.append(np.array([c + x * L * e2 + y * w * s for x, y in prof]))
    return out
