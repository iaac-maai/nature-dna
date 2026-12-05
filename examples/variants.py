"""Grow several design variants from one extracted DNA (image for slides).

    python examples/variants.py results/synthetic/dna.json
"""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nature_dna.generate import generate  # noqa: E402
from nature_dna.preview import GEN_COLORS  # noqa: E402

dna = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/synthetic/dna.json"))
settings = [
    ("Natural rules", dict(seed=0)),
    ("Wider angles x1.4", dict(seed=0, angle_scale=1.4)),
    ("Regular (variation 0)", dict(seed=0, variation=0.0)),
    ("Canopy: upward 0.4, longer arms", dict(seed=3, upward=0.4, length_scale=1.3)),
]
fig = plt.figure(figsize=(16, 5), dpi=130)
for i, (title, kw) in enumerate(settings):
    g = generate(dna, height=4.0, generations=3, **kw)
    ax = fig.add_subplot(1, 4, i + 1, projection="3d")
    rmax = max(s[2] for s in g["segments"])
    for a, b, r0, r1, gen in g["segments"]:
        ax.plot(*np.array([a, b]).T, color=GEN_COLORS[min(gen, 6)], lw=0.5 + 4 * r0 / rmax)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_zlim(0, 6); ax.set_axis_off()
    ax.view_init(elev=12, azim=-60)
    ax.set_title(title, fontsize=11)
plt.tight_layout()
out = os.path.join(os.path.dirname(sys.argv[1]) if len(sys.argv) > 1 else "results/synthetic", "variants.png")
plt.savefig(out, facecolor="white")
print(out)
