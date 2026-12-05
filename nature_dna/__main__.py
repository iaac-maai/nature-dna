"""Command line:  python -m nature_dna scan.ply --up y --out results/oak"""
import argparse
import json
import os

from . import pipeline, preview
from .generate import generate as grow_structure


def main():
    ap = argparse.ArgumentParser(description="Nature DNA: point cloud -> branching rules -> new structure")
    ap.add_argument("path", help=".ply / .obj / .xyz / .txt / .csv / .pcd")
    ap.add_argument("--out", default="results")
    ap.add_argument("--up", default="z", choices=["z", "y"], help="up axis of the file (Sketchfab is often y)")
    ap.add_argument("--voxel", type=float, default=0, help="voxel size in file units (0 = auto)")
    ap.add_argument("--slice", type=float, default=2.5, help="slice width as multiple of point spacing")
    ap.add_argument("--prune", type=float, default=4.0, help="min twig length as multiple of slice width")
    ap.add_argument("--height", type=float, default=6.0, help="height of generated structure")
    ap.add_argument("--generations", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    res = pipeline.run(a.path, up_axis=a.up, voxel=a.voxel, slice_factor=a.slice, prune_factor=a.prune)
    pipeline.save(res, a.out)
    g = grow_structure(res["dna"], height=a.height, generations=a.generations, seed=a.seed)
    with open(os.path.join(a.out, "generated.json"), "w") as f:
        json.dump({"segments": [[list(map(float, s[0])), list(map(float, s[1])), s[2], s[3], s[4]]
                                for s in g["segments"]], "params": g["params"]}, f)
    preview.pipeline_figure(res, g, os.path.join(a.out, "preview.png"))
    preview.generation_chart(res["dna"], os.path.join(a.out, "dna_chart.png"))
    r = res["dna"]["rules"]
    print(json.dumps({"branches": res["dna"]["skeleton"]["branches"],
                      "max_generation": res["dna"]["skeleton"]["max_generation"],
                      "branch_angle": r["branch_angle_deg"], "length_ratio": r["length_ratio"],
                      "taper": r["taper_per_generation"], "runtime_s": res["dna"]["runtime_s"]}, indent=2))
    print(f"Saved to {a.out}/")


if __name__ == "__main__":
    main()
