"""Climate-responsive canopy demo: one day, sun + afternoon rain shower.

    python examples/climate_demo.py [dna.json] [weather.epw month day]

Without an EPW file it uses a SYNTHETIC hot summer day in Paris with a 15:00-18:00 shower.
Writes to results/climate/: day.mp4 (for the video), keyframes.png and day_chart.png (for slides),
summary.json (numbers).
"""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
from nature_dna import pipeline, climate  # noqa: E402

OUT = os.path.join(ROOT, "results", "climate")
MODE_COL = {"SHADE": "#e0892b", "RAIN": "#3b7dd8", "ADMIT": "#e8c547", "OPEN": "#8db33a", "STATIC": "#999"}


def load_dna():
    if len(sys.argv) > 1 and sys.argv[1].endswith(".json"):
        return json.load(open(sys.argv[1]))
    import make_synthetic_tree as synth
    return pipeline.run(points=synth.build(1))["dna"]


def load_states():
    if len(sys.argv) > 4 and sys.argv[2].endswith(".epw"):
        epw = climate.read_epw(sys.argv[2])
        m, d = int(sys.argv[3]), int(sys.argv[4])
        idx = [i for i in range(len(epw["month"])) if epw["month"][i] == m and epw["day"][i] == d]
        return [climate.epw_state(epw, i) for i in idx if 5 <= epw["hour"][i] <= 21], f"{epw['city']} {d:02d}/{m:02d}"
    return climate.demo_day(step=0.25), "Synthetic hot summer day, Paris (shower 15:00-18:00)"


def draw(ax, struct, pan, state, grid, metric, title=None, rain_seed=0):
    ax.cla()
    segs = [(np.asarray(a), np.asarray(b)) for a, b, *_ in struct["segments"]]
    widths = [0.4 + 3.5 * s[2] / max(x[2] for x in struct["segments"]) for s in struct["segments"]]
    ax.add_collection3d(Line3DCollection(segs, colors="#6b4a2b", linewidths=widths))
    hexes = climate.hexagons(pan)
    ax.add_collection3d(Poly3DCollection(hexes, facecolors=MODE_COL.get(pan["mode"], "#999"),
                                         edgecolors="#ffffff", linewidths=0.2, alpha=0.85))
    # ground: shadow / rain-sheltered points
    if state["rain"] > 0.05:
        cov = climate.blocked(grid, -climate.rain_direction(state["wind_dir"], state["wind_speed"]), pan)
        ax.scatter(*grid[cov].T, s=5, c="#3b7dd8", alpha=0.6, linewidths=0)
        rng = np.random.default_rng(rain_seed)
        d = climate.rain_direction(state["wind_dir"], state["wind_speed"])
        p0 = rng.uniform([-11, -7, 0.5], [11, 7, 8], (160, 3))
        ax.add_collection3d(Line3DCollection([(p, p + 0.8 * d) for p in p0], colors="#5b8fd9", linewidths=0.6, alpha=0.6))
    elif state["altitude"] > 0:
        sh = climate.blocked(grid, state["sun"], pan)
        ax.scatter(*grid[sh].T, s=5, c="#333", alpha=0.55, linewidths=0)
        c = np.array([8, -5, 6.0])
        ax.plot(*np.array([c, c + 3 * state["sun"]]).T, color="#f2b705", lw=3)
        ax.scatter(*(c + 3 * state["sun"]), s=180, c="#f2b705")
    ax.set_xlim(-11, 11); ax.set_ylim(-7, 7); ax.set_zlim(0, 8)
    ax.set_box_aspect((22, 14, 8), zoom=1.35); ax.set_axis_off(); ax.view_init(elev=20, azim=-60)
    if title:
        ax.text2D(0.02, 0.95, title, transform=ax.transAxes, fontsize=10, color="#333")
    shade = "-" if metric["shade"] is None else f"{metric['shade'] * 100:.0f}%"
    ax.text2D(0.02, 0.02, f"{pan['mode']}   shade {shade}   rain cover {metric['rain_cover'] * 100:.0f}%   "
                          f"sky {metric['sky_view'] * 100:.0f}%", transform=ax.transAxes, fontsize=10,
              color=MODE_COL.get(pan["mode"], "#333"), weight="bold")


def main():
    os.makedirs(OUT, exist_ok=True)
    dna = load_dna()
    states, title = load_states()
    struct = climate.pavilion(dna, n_columns=3, spacing=6, height=3.5, angle_scale=1.4,
                              length_scale=1.6, upward=0.1, seed=1)
    tips = climate.panel_points(struct)
    grid = climate.ground_grid(tips, spacing=0.35)
    params = {"panel_size": 0.55}
    rows = climate.simulate(tips, states, params=params, grid=grid)
    summ = climate.summary(rows)
    summ["scenario"] = title
    summ["panels"] = int(len(tips))
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print(json.dumps(summ, indent=2))

    # ---------------- day chart
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(12, 3.6), dpi=130)
    for i, r in enumerate(rows):
        ax.axvspan(i - 0.5, i + 0.5, color=MODE_COL[r["mode"]], alpha=0.18, lw=0)
    fr = [r["responsive"]["fitness"] for r in rows]
    fs = [r["static"]["fitness"] for r in rows]
    ax.plot(x, fr, color="#2f5d1e", lw=2.4, label=f"responsive canopy (avg {summ['responsive']['fitness']:.2f})")
    ax.plot(x, fs, color="#888", lw=2, ls="--", label=f"static canopy (avg {summ['static']['fitness']:.2f})")
    tick = list(range(0, len(rows), max(1, len(rows) // 12)))
    ax.set_xticks(tick); ax.set_xticklabels([rows[i]["label"] for i in tick])
    ax.set_ylim(0, 1); ax.set_ylabel("climate fitness (0-1)")
    ax.set_title("How well the canopy gives what the weather asks for  ·  background = active mode "
                 "(orange shade, blue rain, green open, yellow admit sun)", fontsize=10)
    ax.legend(loc="lower left", frameon=False); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); fig.savefig(os.path.join(OUT, "day_chart.png"), facecolor="white"); plt.close(fig)

    # ---------------- keyframes for slides
    want = ["07:00", "10:00", "16:00", "19:30"]
    pick = [next(i for i, r in enumerate(rows) if r["label"] == w) for w in want if any(r["label"] == w for r in rows)]
    fig = plt.figure(figsize=(6 * len(pick), 4.6), dpi=130)
    for k, i in enumerate(pick):
        ax = fig.add_subplot(1, len(pick), k + 1, projection="3d")
        s = rows[i]["state"]
        draw(ax, struct, rows[i]["panels"], s, grid, rows[i]["responsive"],
             title=f"{rows[i]['label']}  {s['temp']:.0f}°C  sun {s['ghi']:.0f} W/m²  rain {s['rain']:.1f} mm/h", rain_seed=i)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0); fig.savefig(os.path.join(OUT, "keyframes.png"), facecolor="white"); plt.close(fig)

    # ---------------- animation (panels lag a little, like real actuators)
    import imageio.v2 as imageio
    writer = imageio.get_writer(os.path.join(OUT, "day.mp4"), fps=8, codec="libx264", quality=8,
                                macro_block_size=1, ffmpeg_params=["-preset", "veryfast"])
    fig = plt.figure(figsize=(11, 6.2), dpi=110)
    prev = None
    for i, r in enumerate(rows):
        pan = dict(r["panels"])
        if prev is not None:
            n = 0.5 * prev["normals"] + 0.5 * pan["normals"]
            pan["normals"] = n / np.linalg.norm(n, axis=1, keepdims=True)
            pan["radii"] = 0.5 * prev["radii"] + 0.5 * pan["radii"]
        prev = pan
        metric = climate.evaluate(pan, r["state"], grid)
        fig.clf()
        ax = fig.add_axes([0, 0, 1, 0.93], projection="3d")
        s = r["state"]
        draw(ax, struct, pan, s, grid, metric, rain_seed=i)
        fig.suptitle(f"Nature DNA · climate-responsive canopy     {r['label']}   {s['temp']:.0f}°C   "
                     f"sun {s['ghi']:.0f} W/m²   rain {s['rain']:.1f} mm/h   RH {s['rh']:.0f}%", fontsize=11)
        fig.canvas.draw()
        writer.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    writer.close(); plt.close(fig)
    print("written to", OUT)


if __name__ == "__main__":
    main()
