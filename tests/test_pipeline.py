"""Run with:  python -m pytest tests   (or simply  python tests/test_pipeline.py)"""
import os
import sys
import json
import tempfile
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "examples"))

from nature_dna import pipeline, io, generate  # noqa: E402
import make_synthetic_tree as synth  # noqa: E402


def test_recovers_known_rules():
    """The tool must recover the rules of a tree whose rules we know."""
    pts = synth.build(seed=1)
    d = pipeline.run(points=pts)["dna"]
    r = d["rules"]
    t = synth.TRUTH
    assert abs(r["branch_angle_deg"]["mean"] - t["angle_deg"]) < 8
    assert abs(r["length_ratio"]["mean"] - t["length_ratio"]) < 0.12
    assert abs(r["divergence_deg"]["mean"] - t["divergence_deg"]) < 25
    assert d["skeleton"]["max_generation"] in (3, 4)
    assert abs(r["trunk_length"] - 6.0) < 1.0


def test_generator_counts():
    pts = synth.build(seed=2)
    d = pipeline.run(points=pts)["dna"]
    g = generate(d, height=5, generations=2, seed=0)
    assert len(g["segments"]) > 0 and len(g["tips"]) > 2
    zmax = max(max(s[0][2], s[1][2]) for s in g["segments"])
    assert zmax > 4


def test_readers_roundtrip():
    pts = np.random.default_rng(0).random((500, 3))
    with tempfile.TemporaryDirectory() as tmp:
        # ascii ply
        p = os.path.join(tmp, "a.ply"); io.save_ply(p, pts)
        assert np.allclose(io.load(p), pts, atol=1e-4)
        # binary ply with extra colour fields
        p = os.path.join(tmp, "b.ply")
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        arr = np.zeros(len(pts), dt); arr["x"], arr["y"], arr["z"] = pts.T
        with open(p, "wb") as f:
            f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\n"
                     "property float x\nproperty float y\nproperty float z\n"
                     "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
            f.write(arr.tobytes())
        assert np.allclose(io.load(p), pts, atol=1e-5)
        # xyz text with header
        p = os.path.join(tmp, "c.csv")
        np.savetxt(p, pts, delimiter=",", header="x,y,z", comments="")
        assert np.allclose(io.load(p), pts)
        # obj mesh (sampled) + y-up conversion
        p = os.path.join(tmp, "d.obj")
        with open(p, "w") as f:
            f.write("v 0 0 0\nv 1 0 0\nv 0 5 0\nf 1 2 3\n")
        s = io.load(p, n_samples=1000, up_axis="y")
        assert s.shape == (1000, 3) and s[:, 2].max() > 4.5


def test_sun_position_paris_july():
    from nature_dna import climate
    v, alt = climate.sun_vector(48.85, 2.35, 1, 7, 15, 13.8)   # ~solar noon (CET)
    assert 60 < alt < 63 and v[1] < -0.4                        # high, due south
    v, alt = climate.sun_vector(48.85, 2.35, 1, 7, 15, 7.0)
    assert v[0] > 0.5                                            # morning sun in the east


def test_climate_responses():
    from nature_dna import climate
    tips = np.random.default_rng(0).uniform([-3, -3, 3], [3, 3, 4], (60, 3))
    sun, _ = climate.sun_vector(48.85, 2.35, 1, 7, 15, 9.0)
    hot = {"sun": sun, "altitude": 35, "ghi": 700, "temp": 30, "rh": 40, "rain": 0, "wind_dir": 0, "wind_speed": 1}
    p = climate.respond(tips, hot)
    assert p["mode"] == "SHADE" and np.mean(p["normals"] @ sun) > 0.9
    wet = dict(hot, ghi=80, rain=3, rh=95, wind_dir=270, wind_speed=5)
    p = climate.respond(tips, wet)
    assert p["mode"] == "RAIN" and p["radii"].max() >= climate.DEFAULTS["panel_size"] - 1e-9
    assert np.mean(p["normals"][:, 0]) < -0.2                     # face west, into the wind
    night = dict(hot, altitude=-10, ghi=0, temp=18)
    assert climate.respond(tips, night)["mode"] == "OPEN"
    grid = climate.ground_grid(tips)
    rows = climate.simulate(tips, climate.demo_day(step=1.0), grid=grid)
    s = climate.summary(rows)
    assert s["responsive"]["fitness"] > s["static"]["fitness"]


def test_epw_reader():
    from nature_dna import climate
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "x.epw")
        with open(p, "w") as f:
            f.write("LOCATION,Paris,-,FRA,src,071560,48.73,2.40,1.0,92.0\n" + "HDR\n" * 7)
            for h in range(1, 25):
                row = [2026, 7, 15, h, 60, "x", 25, 15, 55, 101000, 0, 0, 0, 500 if 7 < h < 20 else 0,
                       0, 0, 0, 0, 0, 0, 250, 3, 0, 0, 0, 0, 9, 999999999, 0, 0, 0, 0, 0.2, 2 if h == 16 else 0, 1]
                f.write(",".join(map(str, row)) + "\n")
        epw = climate.read_epw(p)
        assert epw["lat"] == 48.73 and len(epw["temp"]) == 24
        assert climate.epw_state(epw, 15)["rain"] == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok ", name)
