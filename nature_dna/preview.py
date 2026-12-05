"""Matplotlib previews of each pipeline stage (for documentation and slides)."""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GEN_COLORS = ["#5b3a1e", "#4f7a28", "#8db33a", "#c8b23a", "#d9822b", "#b5473a", "#7a4fa3"]


def _setup(ax, pts, title):
    ax.set_title(title, fontsize=11, color="#333")
    ax.set_axis_off()
    mn, mx = pts.min(0), pts.max(0)
    c, r = (mn + mx) / 2, (mx - mn).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.view_init(elev=12, azim=-60)


def _subsample(p, n=25000, seed=0):
    if len(p) <= n:
        return p
    return p[np.random.default_rng(seed).choice(len(p), n, replace=False)]


def pipeline_figure(res, gen=None, path="preview.png"):
    sk, br = res["skeleton"], res["branches"]
    panels = 4 if gen else 3
    fig = plt.figure(figsize=(4.2 * panels, 5.2), dpi=130)
    clean = res["clean"]
    raw = res["raw"] - res["raw"].min(0) * [0, 0, 1]

    ax = fig.add_subplot(1, panels, 1, projection="3d")
    p = _subsample(raw)
    ax.scatter(*p.T, s=0.3, c="#888", alpha=0.5, linewidths=0)
    _setup(ax, p, f"01 Input\n{len(res['raw']):,} pts")

    ax = fig.add_subplot(1, panels, 2, projection="3d")
    ax.scatter(*clean.T, s=0.6, c=clean[:, 2], cmap="viridis", alpha=0.7, linewidths=0)
    _setup(ax, clean, f"02 Cleaned + downsampled\n{len(clean):,} pts")

    ax = fig.add_subplot(1, panels, 3, projection="3d")
    for b in br:
        q = sk.pos[b["nodes"]]
        ax.plot(*q.T, color=GEN_COLORS[min(b["generation"], 6)],
                lw=max(0.6, 3.2 - 0.8 * b["generation"]))
    _setup(ax, clean, f"03 Skeleton graph\n{len(br)} branches, {res['dna']['skeleton']['max_generation'] + 1} generations")

    if gen:
        ax = fig.add_subplot(1, panels, 4, projection="3d")
        segs = gen["segments"]
        rmax = max(s[2] for s in segs)
        for a, b, r0, r1, g in segs:
            ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color=GEN_COLORS[min(g, 6)],
                    lw=0.5 + 4 * r0 / rmax, solid_capstyle="round")
        allp = np.array([s[0] for s in segs] + [s[1] for s in segs])
        _setup(ax, allp, f"04 Generated structure\n{len(gen['tips'])} tips")

    plt.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def generation_chart(dna, path="dna_chart.png"):
    gens = [g for g in dna["generations"] if g["generation"] > 0 and g["angle_deg"]]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), dpi=130)
    x = [g["generation"] for g in gens]
    for ax, key, lab in zip(axs, ["angle_deg", "length_ratio", "radius_ratio"],
                            ["Branch angle (°)", "Length ratio child/parent", "Radius ratio child/parent"]):
        m = [g[key]["mean"] if g[key] else np.nan for g in gens]
        s = [g[key]["std"] if g[key] else 0 for g in gens]
        ax.bar(x, m, yerr=s, color="#8db33a", edgecolor="#4f7a28", capsize=4)
        ax.set_title(lab, fontsize=10); ax.set_xlabel("generation"); ax.set_xticks(x)
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); fig.savefig(path, facecolor="white"); plt.close(fig)
    return path
