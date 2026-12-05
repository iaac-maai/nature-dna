"""Turn a skeleton into branches and measure the 'DNA' of the natural form.

Branch hierarchy (Gravelius ordering): from the base, the main axis always continues
into the child with the most material above it; every other child starts a new branch
one generation higher. Generation 0 = trunk / stem.
"""
from __future__ import annotations

import numpy as np


def decompose(sk):
    """Split the skeleton into branches. Returns a list of dicts."""
    ch = sk.children
    pos = sk.pos
    order = []
    stack = [sk.root]
    while stack:
        n = stack.pop(); order.append(n); stack.extend(ch[n])
    sub = np.zeros(len(pos))     # longest path from node to a tip ("reach")
    for n in reversed(order):
        for c in ch[n]:
            sub[n] = max(sub[n], sub[c] + np.linalg.norm(pos[c] - pos[n]))

    branches = []
    todo = [(sk.root, 0, -1, None)]      # (first node, generation, parent branch, attach node)
    while todo:
        start, gen, pb, attach = todo.pop()
        nodes = ([attach] if attach is not None else []) + [start]
        cur = start
        bid = len(branches)
        laterals = []
        while ch[cur]:
            kids = _choose_main(cur, nodes, ch, sub, pos)
            for side in kids[1:]:
                laterals.append((side, gen + 1, bid, cur))
            cur = kids[0]
            nodes.append(cur)
        branches.append({"id": bid, "generation": gen, "parent": pb, "nodes": nodes})
        todo.extend(laterals)
    return branches


def _ahead(c, ch, sub, pos, steps=4):
    """Follow the heaviest path a few nodes ahead (to read a stable direction)."""
    for _ in range(steps):
        if not ch[c]:
            break
        c = max(ch[c], key=lambda x: sub[x])
    return pos[c]


def _choose_main(cur, nodes, ch, sub, pos, min_share=0.15):
    """Order children so the continuation of the axis comes first.
    The axis continues into the best-aligned child among the 'big' ones
    (reach >= min_share of the longest), like a trunk continuing straight up."""
    kids = ch[cur]
    if len(kids) == 1:
        return kids
    size = {c: sub[c] + np.linalg.norm(pos[c] - pos[cur]) for c in kids}
    big = max(size.values())
    back = pos[nodes[max(0, len(nodes) - 5)]]
    incoming = _unit(pos[cur] - back) if np.linalg.norm(pos[cur] - back) > 0 else np.array([0, 0, 1.0])
    def score(c):
        if size[c] < min_share * big:
            return -2 + size[c] / big
        return _unit(_ahead(c, ch, sub, pos) - pos[cur]) @ incoming
    return sorted(kids, key=score, reverse=True)


def _polylen(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _direction_from_start(p, window):
    """Average direction of the first `window` length of a polyline."""
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    j = int(np.searchsorted(cum, window))
    j = min(max(j, 1), len(p) - 1)
    return _unit(p[j] - p[0])


def _direction_skip(p, skip, window):
    """Direction of a polyline between distance `skip` and `skip + window` from its start.
    Skipping the first part avoids the bias where a branch emerges from a thick parent."""
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if cum[-1] <= skip + 1e-9:
        skip = 0.0
    i = int(np.searchsorted(cum, skip))
    j = int(np.searchsorted(cum, skip + window))
    i = min(i, len(p) - 2); j = min(max(j, i + 1), len(p) - 1)
    return _unit(p[j] - p[i])


def _direction_at(p, idx, half):
    a, b = max(idx - half, 0), min(idx + half, len(p) - 1)
    if a == b:
        a, b = max(b - 1, 0), b
    return _unit(p[b] - p[a])


def measure(sk, branches):
    """Fill every branch with geometric measurements."""
    pos, rad = sk.pos, sk.radius
    byid = {b["id"]: b for b in branches}
    for b in branches:
        if b["parent"] >= 0:
            b["_skip"] = 1.5 * float(rad[b["nodes"][0]])   # leave the parent's surface first
        p = pos[b["nodes"]]
        b["length"] = _polylen(p)
        r = rad[b["nodes"][1:]] if len(b["nodes"]) > 2 else rad[b["nodes"]]
        n = max(1, len(r) // 5)
        b["r_start"] = float(np.median(r[:n + 1]))
        b["r_end"] = float(np.median(r[-n - 1:]))
        b["chord_straightness"] = float(np.linalg.norm(p[-1] - p[0]) / b["length"]) if b["length"] else 1.0
        b["direction"] = _direction_skip(p, skip=b.get("_skip", 0.0),
                                         window=min(0.4 * b["length"], 6 * sk.slice_width)).tolist()
        b["laterals"] = []

    for b in branches:
        if b["parent"] < 0:
            b.update(angle=None, attach_t=None, length_ratio=None, radius_ratio=None)
            continue
        par = byid[b["parent"]]
        par["laterals"].append(b["id"])
        pp = pos[par["nodes"]]
        k = par["nodes"].index(b["nodes"][0])
        pdir = _direction_at(pp, k, 3)
        cdir = np.array(b["direction"])
        b["angle"] = float(np.degrees(np.arccos(np.clip(pdir @ cdir, -1, 1))))
        cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pp, axis=0), axis=1))]
        b["attach_t"] = float(cum[k] / cum[-1]) if cum[-1] > 0 else 0.0
        b["length_ratio"] = b["length"] / par["length"] if par["length"] else None
        r_par = rad[par["nodes"][k]]
        b["radius_ratio"] = b["r_start"] / r_par if r_par > 0 else None
        # azimuth of the child around the parent axis (for phyllotaxis / divergence)
        ref = np.cross(pdir, [0, 0, 1.0]) if abs(pdir[2]) < 0.95 else np.cross(pdir, [1.0, 0, 0])
        ref = _unit(ref)
        proj = _unit(cdir - (cdir @ pdir) * pdir)
        b["azimuth"] = float(np.degrees(np.arctan2(np.cross(ref, proj) @ pdir, ref @ proj)) % 360)
    return branches


def _stats(vals):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return None
    return {"mean": round(float(v.mean()), 4), "std": round(float(v.std()), 4),
            "min": round(float(v.min()), 4), "max": round(float(v.max()), 4), "n": int(len(v))}


def shape_descriptors(pts):
    """Generic descriptors that work for ANY natural object (cone, shell, rock, coral...)."""
    c = pts - pts.mean(0)
    ev = np.sort(np.linalg.eigvalsh(np.cov(c.T)))[::-1]
    l1, l2, l3 = np.sqrt(np.maximum(ev, 1e-12))
    ext = pts.max(0) - pts.min(0)
    return {
        "height": round(float(ext[2]), 4),
        "spread_x": round(float(ext[0]), 4),
        "spread_y": round(float(ext[1]), 4),
        "linearity": round(float((l1 - l2) / l1), 3),     # 1 = stick-like
        "planarity": round(float((l2 - l3) / l1), 3),     # 1 = sheet-like
        "sphericity": round(float(l3 / l1), 3),           # 1 = ball-like
        "aspect_ratio": round(float(ext[2] / max(ext[0], ext[1], 1e-9)), 3),
    }


def dna(sk, branches, pts):
    """Summarise everything into the 'Nature DNA' dictionary used by the generator."""
    maxg = max(b["generation"] for b in branches)
    gens = []
    for g in range(maxg + 1):
        bs = [b for b in branches if b["generation"] == g]
        gens.append({
            "generation": g,
            "count": len(bs),
            "length": _stats([b["length"] for b in bs]),
            "angle_deg": _stats([b["angle"] for b in bs]),
            "length_ratio": _stats([b["length_ratio"] for b in bs]),
            "radius_ratio": _stats([b["radius_ratio"] for b in bs]),
            "attach_t": _stats([b["attach_t"] for b in bs]),
            "laterals_per_branch": _stats([len(b["laterals"]) for b in bs]),
            "r_start": _stats([b["r_start"] for b in bs]),
            "straightness": _stats([b["chord_straightness"] for b in bs]),
        })

    # radius law  r_g = r_0 * taper^g  (fit in log space over generations)
    taper = None
    rs = [(g["generation"], g["r_start"]["mean"]) for g in gens if g["r_start"] and g["r_start"]["mean"] > 0]
    if len(rs) >= 2:
        gg, rr = np.array(rs).T
        taper = round(float(np.exp(np.polyfit(gg, np.log(rr), 1)[0])), 3)

    # divergence angle between consecutive laterals on the same parent
    byid = {b["id"]: b for b in branches}
    div = []
    for b in branches:
        lat = sorted((byid[i] for i in b["laterals"]), key=lambda x: x["attach_t"])
        for a, c in zip(lat, lat[1:]):
            d = (c["azimuth"] - a["azimuth"]) % 360
            div.append(min(d, 360 - d))

    lateral = [b for b in branches if b["generation"] > 0]
    # Heuristic quality check: a hollow or solid object (shell, cone, rock) gives a very
    # fragmented skeleton, i.e. far more side-branch length than main-axis length.
    frag = sum(b["length"] for b in lateral) / max(branches[0]["length"], 1e-9)
    is_branching = len(lateral) >= 3 and frag < 20
    warnings = []
    if len(lateral) < 3:
        warnings.append("Fewer than 3 side branches found: use the shape descriptors, not the branching rules.")
    if frag >= 20:
        warnings.append("Skeleton is very fragmented: the object is probably a surface or solid rather "
                        "than a branching structure, so the branching rules are unreliable.")
    return {
        "tool": "Nature DNA",
        "version": "0.1",
        "object": shape_descriptors(pts),
        "is_branching": is_branching,
        "warnings": warnings,
        "skeleton": {"nodes": int(len(sk.pos)), "branches": len(branches), "max_generation": int(maxg),
                     "slice_width": round(float(sk.slice_width), 5)},
        "rules": {
            "branch_angle_deg": _stats([b["angle"] for b in lateral]),
            "length_ratio": _stats([b["length_ratio"] for b in lateral]),
            "radius_ratio": _stats([b["radius_ratio"] for b in lateral]),
            "taper_per_generation": taper,
            "divergence_deg": _stats(div),
            "laterals_per_branch": _stats([len(b["laterals"]) for b in branches if b["generation"] < maxg]),
            "first_branch_t": _stats([min((byid[i]["attach_t"] for i in b["laterals"]), default=None)
                                      for b in branches if b["laterals"]]),
            "trunk_length": round(float(branches[0]["length"]), 4),
            "trunk_radius": round(float(branches[0]["r_start"]), 4),
        },
        "generations": gens,
    }
