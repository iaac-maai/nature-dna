"""Grow a new architectural branching structure from an extracted Nature DNA.

The generator does not copy the scanned geometry: it re-uses the *rules* (angles,
length and radius ratios, number and position of laterals, divergence) and lets the
designer re-scale, exaggerate or limit them.
"""
from __future__ import annotations

import numpy as np


def _rule(dna, gen, key, field="mean", fallback=None):
    """Per-generation value if it exists, otherwise the global rule, otherwise fallback."""
    gens = dna.get("generations", [])
    need = 1 if gen == 0 else 2          # the trunk is a single branch by definition
    if gen < len(gens) and gens[gen].get(key) and gens[gen][key].get("n", 0) >= need:
        return gens[gen][key][field]
    g = dna["rules"].get(key)
    if isinstance(g, dict) and g:
        return g[field]
    return fallback


def _rotate(v, axis, ang):
    """Rodrigues rotation of v around unit axis by ang (radians)."""
    axis = axis / np.linalg.norm(axis)
    return v * np.cos(ang) + np.cross(axis, v) * np.sin(ang) + axis * (axis @ v) * (1 - np.cos(ang))


def _perp(d):
    p = np.cross(d, [0, 0, 1.0]) if abs(d[2]) < 0.95 else np.cross(d, [1.0, 0, 0])
    return p / np.linalg.norm(p)


def generate(dna, height=6.0, generations=3, seed=0, angle_scale=1.0, length_scale=1.0,
             variation=1.0, upward=0.15, steps=4, max_branches=4000, base_radius=None,
             divergence=None, laterals_scale=1.0, min_z=0.5):
    """Return {'segments': [(p0, p1, r0, r1, gen)], 'tips': [...], 'junctions': [...]}.

    height        target height of the main axis (model units, e.g. metres)
    generations   how many branching levels to grow (designer choice, not limited by the scan)
    angle_scale   multiply the natural branch angles (>1 = wider canopy)
    length_scale  multiply the natural length ratios (>1 = longer arms)
    variation     0 = perfectly regular, 1 = natural variance, >1 = wilder
    upward        0..1 tendency of branches to bend towards the sky (gravitropism)
    min_z         branches are not allowed to grow below this height (clearance)
    """
    rng = np.random.default_rng(seed)
    rules = dna["rules"]
    trunk_len = height
    scale = height / max(rules.get("trunk_length") or height, 1e-9)
    r0 = base_radius if base_radius else max((rules.get("trunk_radius") or height * 0.03) * scale, 1e-3)
    taper = rules.get("taper_per_generation") or 0.7
    measured_div = (rules.get("divergence_deg") or {}).get("mean")
    div = divergence if divergence is not None else (measured_div or 137.5)

    segments, tips, tip_dirs, tip_gen, junctions = [], [], [], [], []
    count = [0]

    def grow(start, direction, length, radius, gen, azimuth0):
        count[0] += 1
        if count[0] > max_branches:
            return
        # tip radius of this branch
        r_end = radius * (taper if gen < generations else 0.4)
        # polyline with gentle gravitropism
        pts = [start]
        d = direction.copy()
        for s in range(steps):
            d = d + upward * np.array([0, 0, 1.0]) * (1 if gen > 0 else 0)
            d = d / np.linalg.norm(d)
            if pts[-1][2] + d[2] * length / steps < min_z:      # never grow into the ground
                d[2] = max(d[2], 0.0)
                d = d / (np.linalg.norm(d) + 1e-12)
            pts.append(pts[-1] + d * length / steps)
        for s in range(steps):
            ra = radius + (r_end - radius) * s / steps
            rb = radius + (r_end - radius) * (s + 1) / steps
            segments.append((pts[s], pts[s + 1], ra, rb, gen))
        tips.append(pts[-1]); tip_dirs.append(d.copy()); tip_gen.append(gen)
        if gen >= generations:
            return

        # how many laterals and where
        mean_n = (_rule(dna, gen, "laterals_per_branch", fallback=2.0) or 2.0) * laterals_scale
        n_lat = max(1 if gen < generations else 0, int(round(mean_n + rng.normal(0, 0.5 * variation))))
        t_mu = _rule(dna, gen + 1, "attach_t", fallback=0.6) or 0.6
        t_sd = (_rule(dna, gen + 1, "attach_t", "std", fallback=0.2) or 0.2) * variation
        ts = np.sort(np.clip(rng.normal(t_mu, t_sd + 1e-6, n_lat), 0.15, 0.98))
        # if there is no continuation of the axis, the last lateral sits at the tip
        ang_mu = _rule(dna, gen + 1, "angle_deg", fallback=40.0)
        ang_sd = _rule(dna, gen + 1, "angle_deg", "std", fallback=10.0)
        lr_mu = _rule(dna, gen + 1, "length_ratio", fallback=0.6)
        lr_sd = _rule(dna, gen + 1, "length_ratio", "std", fallback=0.1)
        rr = _rule(dna, gen + 1, "radius_ratio", fallback=taper) or taper

        az = azimuth0
        poly = np.array(pts)
        cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
        for t in ts:
            az += div
            # attach point and local axis
            s = np.interp(t * cum[-1], cum, np.arange(len(poly)))
            i = min(int(s), len(poly) - 2)
            p = poly[i] + (poly[i + 1] - poly[i]) * (s - i)
            axis = (poly[i + 1] - poly[i]); axis /= np.linalg.norm(axis)
            ang = np.radians(np.clip((ang_mu + rng.normal(0, ang_sd * variation)) * angle_scale, 5, 120))
            side = _rotate(_perp(axis), axis, np.radians(az))
            child = _rotate(axis, np.cross(axis, side), ang)
            child_len = length * max(0.05, (lr_mu + rng.normal(0, lr_sd * variation)) * length_scale)
            r_here = radius + (r_end - radius) * t
            junctions.append(p)
            grow(p, child, child_len, max(r_here * min(rr, 1.0), 1e-3), gen + 1, az)

    grow(np.zeros(3), np.array([0, 0, 1.0]), trunk_len, r0, 0, rng.uniform(0, 360))
    return {"segments": segments, "tips": tips, "tip_dirs": tip_dirs, "tip_generation": tip_gen,
            "junctions": junctions,
            "params": {"height": height, "generations": generations, "seed": seed,
                       "angle_scale": angle_scale, "length_scale": length_scale,
                       "variation": variation, "upward": upward, "divergence": div,
                       "taper": taper, "base_radius": r0}}
