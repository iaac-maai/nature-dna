# Nature DNA

**From a scanned natural form to a parametric architectural structure.**

Nature DNA reads a 3D scan (point cloud or photogrammetry mesh) of a natural branching
element: a tree, a shrub, a coral, a root system. It extracts the *rules* of its geometry
(the "DNA": branch angles, length and radius ratios, number and spacing of side branches,
divergence angle). Then it uses those rules to grow new structures in Rhino and Grasshopper
(columns, canopies, pavilion supports) that the designer can rescale, exaggerate or regularise.

The tool copies the logic of the form rather than its exact shape. A **climate-responsive layer**
adds kinetic "leaf" panels to the branch tips. They sense sun, rain and humidity and change
form to protect the space below.

![pipeline](docs/preview.png)

---

## 1. Objectives

* Use real 3D data from nature as a design input, rather than an image used for inspiration.
* Make the translation **measurable**: every design rule comes from a number taken from the scan.
* Keep the designer in control: the extracted rules become sliders in Grasshopper.
* Work with **any** freely downloadable scan, at any scale (2 cm twig or 20 m tree).

## 2. System architecture

```
 scan file (.ply .obj .xyz .csv .pcd)
        │
        ▼
 ┌───────────────────── nature_dna (Python, numpy + scipy) ─────────────────────┐
 │ io.py          load points / sample meshes / Y-up → Z-up                      │
 │ preprocess.py  voxel downsample · statistical outlier removal · normalise     │
 │ skeleton.py    kNN graph → geodesic distance → level-set slices → tree graph  │
 │                → prune twigs → smooth → radius per node                       │
 │ features.py    branch hierarchy (generations) · angles · ratios · taper       │
 │                → dna.json                                                     │
 │ generate.py    grow a new structure from dna.json + designer parameters       │
 │ climate.py     sun position · EPW reader · kinetic panel rules · shade /       │
 │                rain-cover / sky-view evaluation · responsive vs static         │
 └───────────────────────────────────────────────────────────────────────────────┘
        │                              │                           │
        ▼                              ▼                           ▼
 NatureDNA_Extract             NatureDNA_Generate           NatureDNA_Climate
 (cloud, skeleton, dna)        (lines, radii, mounts)       (panels, mode, shade %, rain %)
        │                              │                           ▲
        └──────── Rhino 8 viewport ────┘        EPW file / Ladybug sun vector / sliders
```

The Grasshopper components are Rhino 8 **Python 3 Script components** that import the
`nature_dna` package directly. You don't need to compile a plugin or run a server.

## 3. Install

1. **Rhino 8** (the Python 3 Script component is needed).
2. Clone this repo: `git clone <repo-url>`.
3. In Grasshopper, place three **Script** components (Python 3), paste the code from
   `grasshopper/NatureDNA_Extract.py`, `NatureDNA_Generate.py` and `NatureDNA_Climate.py`, and add the
   inputs and outputs listed in sections 5 and 5b (also at the top of each script). Save the definition as `grasshopper/NatureDNA.gh`.
   The first run installs `numpy`, `scipy` and `matplotlib` automatically (the `# r:` line
   at the top of each script).
4. Save your `.gh` file inside `<repo>/grasshopper/`, or paste the repo folder path into
   `REPO_PATH` at the top of both scripts.

For the command line (optional): `pip install -r requirements.txt`.

## 4. Getting a scan

Any point cloud or mesh of a natural object works. Good free sources:

| Source | What | Licence |
|---|---|---|
| Zenodo 5076045: *TLS of 74 trees, Russell Square, London* | leaf-off London plane trees, .ply, already separated from ground | acknowledge authors |
| Zenodo 8412120: *Urban trees, Milton Keynes (Treegraph)* | individual trees, .ply | CC BY-NC (cite paper) |
| Sketchfab, filter *Downloadable* + "tree scan" / "branch" / "coral" | photogrammetry meshes (.obj/.glb → export .obj) | check each model, usually CC BY |
| Your phone (Polycam, Scaniverse, RealityScan) | a branch, a shrub, a root | yours |

Tips:
* **Leaf-off** (winter) scans work much better: leaves hide the branches.
* Sketchfab and glTF files are usually **Y-up**: set `up_axis = "y"`.
* Cut away the ground and neighbouring objects first (CloudCompare → *Segment*, or Rhino).
* Very large files (>5 M points): downsample in CloudCompare first to speed things up.

## 5. Grasshopper usage

**NatureDNA_Extract** (`grasshopper/NatureDNA_Extract.py`)

| input | meaning | default |
|---|---|---|
| `path` | scan file | |
| `up_axis` | `z` or `y` | `z` |
| `voxel` | downsampling size in file units, 0 = auto (object diagonal / 250) | 0 |
| `slice_size` | skeleton slice width × point spacing. Higher = smoother, fewer branches | 2.5 |
| `prune` | shortest twig kept × slice width. Higher = cleaner skeleton | 4 |
| `run` | toggle | |

Outputs: `cloud`, `lines` (skeleton), `radius`, `generation`, `branches`, `dna` (JSON text), `report`.

**NatureDNA_Generate** (`grasshopper/NatureDNA_Generate.py`)

| input | meaning | default |
|---|---|---|
| `dna` | from Extract (or text of a saved `dna.json`) | |
| `plane` | location | World XY |
| `height` | height of main column | 6 |
| `generations` | branching levels to grow | 3 |
| `seed` | variant | 0 |
| `angle_scale` | × natural branch angle | 1 |
| `length_scale` | × natural length ratio | 1 |
| `variation` | 0 regular, 1 natural, >1 wild | 1 |
| `upward` | bend towards sky, 0–1 | 0.15 |
| `pipes` | build pipe breps | False |

Outputs: `lines`, `r0`, `r1`, `generation`, `tips`, `junctions`, `geometry`, `info`.

Typical downstream use:
* **Canopy:** `tips` → *Delaunay Mesh* or *Patch* → panelise.
* **Structure:** `lines` + `r0` → Karamba3D (circular hollow sections) → deflection and utilisation.
* **Array:** several `plane`s with different `seed`s give a forest of columns, all from the same DNA.

## 5b. Climate-responsive canopy

The structure stays fixed, as a real building's does. The panels on the youngest branches move
like leaves. Each behaviour is a weight from 0 to 1, and the weights are blended, so the
canopy changes smoothly:

| mode | when | panel behaviour | nature reference |
|---|---|---|---|
| **SHADE** | sun > 150 W/m² and hot (> `t_shade`, 24 °C) | face the sun (largest shadow), grow | leaves tracking the sun (heliotropism) |
| **RAIN** | rain > 0.05 mm/h | face into the wind-driven rain, grow to close the gaps, tilt 15° outwards to drain | pine cone scales closing with moisture (hygromorphism) |
| **ADMIT** | sunny and cold (< 14 °C) | turn edge-on to the sun, shrink (let winter sun in) | deciduous canopy |
| **OPEN** | night, overcast or mild | flatten and shrink (ventilation, sky view) | |

Panel tilt is limited by a hinge angle (`max_tilt`, 75°).

**Sensing** is simulated: the climate comes from an EPW weather file (`hoy` slider = hour of
year), from Ladybug (sun vector), or from manual sliders for testing.

**Evaluation:** rays are cast from a ground grid under the canopy towards the sun (shade),
against the rain direction (rain cover) and straight up (sky view). The **climate fitness** score
(0–1) weights each metric by what the weather is asking for at that hour. It is compared with
the same panels fixed horizontal at full size (a conventional static canopy).

Result for the demo pavilion (3 columns, 332 panels, synthetic hot Paris summer day with a
15:00–18:00 shower), from `examples/climate_demo.py`:

| | responsive | static |
|---|---|---|
| climate fitness (day average) | **0.62** | 0.48 |
| shade when hot | 53 % | 51 % |
| rain cover when raining | 61 % | 56 % |
| sky view when mild | **72 %** | 41 % |

So the responsive canopy protects at least as well as the static one when protection is needed,
and stays far more open when it isn't.

![climate](docs/climate_keyframes.png)
![day](docs/climate_day_chart.png)

```bash
python examples/climate_demo.py                          # synthetic day
python examples/climate_demo.py results/x/dna.json FRA_Paris.epw 7 15   # real weather, 15 July
```

EPW files are free from climate.onebuilding.org.

## 6. Command line (for testing without Rhino)

```bash
python -m nature_dna path/to/scan.ply --up z --out results/mytree --height 6 --generations 3
python examples/variants.py results/mytree/dna.json
```

This writes `dna.json`, `skeleton.json`, `clean.ply`, `generated.json`, `preview.png`, `dna_chart.png` and `variants.png`.

## 7. The extracted DNA

`dna.json` contains:

* `object`: size and generic shape descriptors (linearity, planarity, sphericity, aspect ratio).
  These work for any object, branching or not.
* `rules`: branch angle, length ratio, radius ratio, taper per generation (r_g = r_0·taper^g),
  divergence angle between consecutive side branches, side branches per branch,
  position of the first branch, trunk length and radius.
* `generations`: the same statistics per generation (mean, std, min, max, n).
* `warnings`: reliability messages.

## 8. Method

1. **Pre-processing:** voxel-grid downsampling (centroid per voxel), then statistical outlier
   removal (mean k-NN distance > μ + 2σ is dropped), then translation so the base sits at z = 0.
2. **Graph:** symmetric k-nearest-neighbour graph (k = 10). Edges longer than 3× the typical
   spacing are removed so that close but separate branches are not glued together. Small gaps
   are bridged to the main component.
3. **Skeleton (geodesic level sets):** Dijkstra distance from the base; the cloud is cut into
   slices of equal geodesic distance. Every connected piece of a slice becomes a node, and it
   is linked to the node it touches most in the slice below. Short twigs are pruned and chains
   are smoothed. The radius is the median distance of the node's points to the local axis.
4. **Hierarchy:** at each fork the axis continues into the child that is best aligned with the
   incoming direction (ignoring tiny twigs). The other children start new branches one
   generation higher (generation 0 = trunk).
5. **Measurement:** the branch direction is measured after it leaves the parent's surface,
   which avoids a bias at thick junctions. Angles are taken against the parent's local direction.
   The azimuth is measured around the parent axis to get the divergence (phyllotaxis).
6. **Generation:** recursive growth using the per-generation statistics (mean ± std × `variation`),
   with the designer's scale factors and a gravitropism term (`upward`).

## 9. Validation

`examples/make_synthetic_tree.py` builds a fake scan of a tree with **known** rules
(45° branches, length ratio 0.55, divergence 137.5°, 3 side branches per branch, 3 generations),
with scanner noise and flying outliers. `tests/test_pipeline.py` checks that the tool recovers them.

| rule | truth | measured (seed 1) | range over 6 seeds |
|---|---|---|---|
| branch angle | 45° | 49° | 47–51° |
| length ratio | 0.55 | 0.53 | 0.44–0.53 |
| divergence | 137.5° | 139° | 103–139° |
| trunk length | 6.0 | 6.2 | 6.1–7.4 |

```bash
python tests/test_pipeline.py
```

## 10. Limits

* **Branching forms only** for the rules. Solid or shell objects (pine cone, shell, rock) give
  a fragmented skeleton: the tool warns, and only the shape descriptors are meaningful.
* **Leaves and occlusion:** foliage, wind and one-sided scans hide branches and push the
  estimated radius too low.
* **Thin twigs:** branches thinner than about 2 voxels disappear. The finest generation is
  under-counted (24 of 27 in the synthetic test).
* **Branch angles are slightly overestimated** (about +4°) near thick junctions.
* **Generation numbers can shift** when a fork is nearly symmetric, because it is ambiguous
  which side is the "main axis". This is a known problem in tree modelling too.
* **The generator is statistical:** it reproduces the rules, not the exact tree, and does not
  avoid collisions between branches.
* **No structural or environmental optimisation inside the tool.** Evaluation is done
  downstream (Karamba3D, Ladybug).
* Single-tree input: the ground and neighbouring trees must be removed beforehand.
* **Climate layer:** sensing is simulated from weather data, with no real sensors or actuators.
  Panels are rigid hexagons with an idealised hinge; collisions between panels are not checked.
  Shade and rain are geometric ray tests (no diffuse light, splashing or wind loads). Many EPW
  files have no rain data, so the tool then uses RH ≥ 97 % as a rain proxy. Thermal comfort and
  daylight are not simulated (use Ladybug/Honeybee).

## 11. Future work

Real hygromorphic material model (bilayer curvature vs RH), Ladybug UTCI comfort evaluation,
fluid module (termite mound: ventilation channels + CFD), collision avoidance, and
learning rules from several trees of one species.

## Repository

```
nature_dna/        Python package (io, preprocess, skeleton, features, generate, preview, pipeline)
grasshopper/       Rhino 8 Script component code (save NatureDNA.gh here)
examples/          synthetic test scan, design variants script
tests/             automated checks
docs/              images for the presentation / README
```
