# DATASCAPE — Universal Data-Driven Generative Art Engine

DATASCAPE transforms ordinary datasets into original, museum-grade digital artwork.
It is a **strictly algorithmic and procedural** generative art studio: every line,
curve, and particle is computed from pure mathematics — no diffusion models, no
prompt-based AI, no external image-generation services.

> **"Data is the source. Mathematics is the language. Algorithms are the artists.
> The output is art."**

## How it works

1. **Ingest** — Load CSV, Excel, JSON, or TXT datasets (`core/data_loader.py`).
2. **Extract** — Compute statistical, structural, and rhythmic features
   (mean, volatility, entropy, periodicity, correlation, sparsity, …)
   and normalize them into a standardized `DataSignature`
   (`core/feature_extractor.py`, `core/normalizer.py`).
   Original row / token positions are preserved through extraction so every
   derived value can be traced back to its source (see **Data Traceability** below).
3. **Map** — Translate data features into visual parameters (density, turbulence,
   line width, opacity, symmetry, colour palette) via a rule-based
   `ArtisticMapper` (`core/artistic_mapper.py`).
4. **Generate** — Render artwork deterministically with procedural algorithms
   (`generators/`): flow fields, strange attractors, Mandelbrot/Julia fractals,
   geometric harmonographs, particle systems, Voronoi mosaics, landscapes,
   and algorithmic portraits.
5. **Export** — Save high-resolution PNGs with embedded generation metadata
   (`rendering/export.py`), with optional procedural textures
   (`rendering/texture_engine.py`).

A fixed dataset + configuration + random seed always reproduces the same
artwork.

## Project structure

```
DATASCAPE/
├── app.py                 # Streamlit application entrypoint
├── requirements.txt       # Python dependencies
├── README.md              # This file
│
├── core/                  # Data processing & mapping
│   ├── data_loader.py     # CSV / Excel / JSON / TXT ingestion
│   ├── data_signature.py  # Normalized data representation
│   ├── feature_extractor.py
│   ├── normalizer.py      # Robust [0,1] scaling & resampling
│   └── artistic_mapper.py # Data -> visual parameter mapping
│
├── generators/            # Procedural art algorithms
│   ├── base_generator.py  # Abstract base interface
│   ├── flow_field.py      # Vector field streamlines
│   ├── strange_attractor.py
│   ├── fractal_art.py     # Mandelbrot / Julia sets
│   ├── geometric_art.py   # Harmonograph / spirograph rosettes
│   ├── particle_art.py    # Data-driven particle swarm
│   ├── voronoi_art.py     # Crystalline geometric mosaics
│   ├── landscape_generator.py
│   └── portrait_generator.py
│
├── rendering/             # Canvas, colour & export
│   ├── canvas.py          # Normalized-coordinate drawing engine
│   ├── color_palette.py   # Curated + data-driven palettes
│   ├── texture_engine.py  # Perlin & marble procedural textures
│   └── export.py          # High-res PNG + metadata
│
├── ui/                    # Streamlit interface
│   ├── home.py            # Landing / exhibition page
│   ├── studio.py          # Art studio workspace
│   └── gallery.py         # Saved artwork archive
│
├── assets/samples/        # Curated sample datasets
├── outputs/               # Generated artwork
└── tests/                 # Unit tests (pytest)
```

## Technology stack

- Python 3.12+
- NumPy, Pandas — numerical calculations & data processing
- Pillow — procedural image creation & manipulation
- SciPy — scientific algorithms (Voronoi, Delaunay)
- Matplotlib, Shapely, OpenCV — available for future extensions
- Streamlit — user interface
- pytest — testing

## Installation

```bash
# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Running the app

```bash
streamlit run app.py
```

The app opens three sections:

- **Home / Exhibition** — project introduction and curated showcase
- **Art Studio** — upload a dataset, choose an algorithm, customize parameters,
  generate artwork, and export at high resolution
- **Gallery** — browse previously saved artworks with full provenance

## Generating artwork programmatically

```python
from pathlib import Path
from core.data_loader import DataLoader
from core.feature_extractor import FeatureExtractor
from core.artistic_mapper import ArtisticMapper
from generators.flow_field import FlowFieldGenerator

# 1. Load data
loaded = DataLoader.load("assets/samples/market_volatility.csv")

# 2. Extract signature
signature = FeatureExtractor.extract(loaded)

# 3. Map to visual parameters
params = ArtisticMapper.map_to_visuals(signature, palette_choice="obsidian_gold", seed=42)

# 4. Generate artwork
canvas = FlowFieldGenerator().generate(signature, params, width=1200, height=1200)
canvas.save("outputs/my_artwork.png")
```

## Key design principles

- **No AI image generation.** All artwork is produced by deterministic mathematical
  algorithms implemented in Python.
- **Deterministic reproduction.** The same data, settings, and seed yield identical
  pixels every time.
- **Resolution-independent.** The canvas and generators operate in normalized
  `[0, 1]` coordinate space, so artwork scales to any resolution (4K, 8K) without
  breaking geometry.
- **Modular.** Data loading, feature extraction, mapping, generation, and rendering
  are cleanly separated so new data sources or art algorithms can be added without
  rewriting the system.

## Running tests

```bash
pytest tests/
```

## Data Traceability

Phase 1 (Traceable Data Foundation) preserves source positions throughout the
pipeline so no derived value loses its link to the original data:

* **`DataNormalizer.resample_series(..., return_positions=True)`** returns a
  `position_map` mapping each resampled output index back to the index it was
  drawn from in the input array.
* **`DataSignature.source_positions`** maps each derived series (e.g.
  `primary_series`, `secondary_series`) to a list of original source row / token
  positions, one per output element.
* **`DataSignature.segment_refs`** holds human-readable source-segment references
  (column name, word positions, page number, …).
* **`DataSignature.missing_positions`** records original rows that were missing or
  invalid and filled during cleaning, so they are never silently dropped.
* **`DataSignature.filter_log`** logs transformations/filters applied during
  extraction.
* **`DataSignature.traceability_report()`** returns a full debugging/inspection
  report of all traceability fields.

This works for CSV/Excel/JSON tabular data (row positions), text data (word/token
character positions), and JSON hierarchies (numeric-leaf encounter order), and it
survives category-aware extraction in `core/category_extractor.py`.

## Phase 2 — Unified Generator Configuration and Output Contract

DATASCAPE now exposes a shared interface between its data processing, artistic
mapping and generators, laying the groundwork for the 3D Art DNA feature
(2D artwork → 3D conversion → Art DNA inspection).

### `GeneratorConfig` (`core/generator_config.py`)

Every generator can now be driven by a single configuration object instead of
scattered arguments. It holds:

* Generator type/name, canvas width & height, random seed
* Colour palette and rendering settings (palette choice, texture grain,
  vignette strength)
* Generator-specific parameters (`custom_settings`)
* Data and feature-mapping settings (`data_category`, `feature_mapping`)
* Segment processing settings (`segment_processing`, for future 3D work)

Sensible defaults are provided for every field, and values are validated
(raises `ValueError` on invalid input). The same seed + configuration + data
signature always reproduces the same artwork.

```python
from core.generator_config import GeneratorConfig
from generators.flow_field import FlowFieldGenerator

config = GeneratorConfig(
    generator_type="flow_field",
    width=1200,
    height=1200,
    seed=42,
    palette="obsidian_gold",
)
```

### `GeneratorOutput` (`core/generator_config.py`)

Generators produce a standard output structure:

1. **colour image** — always present (PIL RGB image).
2. **height map** — `None` in Phase 2 (no current generator produces a
   meaningful full-canvas elevation map; never fabricated).
3. **segment ID map** — `None` in Phase 2 (no current generator assigns
   meaningful per-pixel segment ownership; never fabricated).
4. **generation metadata** — always present (generator name/type, seed,
   dimensions, palette, data source, config hash, timestamp, outputs present).

```python
from core.generator_config import GeneratorConfig, canvas_to_output

config = GeneratorConfig(seed=7, width=300, height=300)
output = generator.generate_with_config(config, signature)
output.validate()  # checks dimension consistency
```

### Generator integration

`generators/base_generator.py` now offers `generate_with_config(config,
signature)`, a single-config entry point that wraps the existing
`generate(signature, params, width, height)` — so legacy behaviour and all
existing visual output are preserved unchanged. Every generator inherits it,
so no generator had to be rewritten.

### Height map / segment ID map status

Phase 3 populates the optional outputs where a generator can compute them
meaningfully — nothing is faked or copied from image brightness:

| Generator | height_map | segment_id_map | Basis |
|-----------|-----------|----------------|-------|
| Landscape | Present | None | Layered mountain ridge elevation field (data-driven) |
| Portrait | Present | None | Topographic face-sculpture depth field (data-driven) |
| Voronoi | None | Present | Voronoi cell ownership (nearest seed point) |
| Network | None | Present | Node territory ownership (nearest node) |
| All others | None | None | Not applicable |

`height_map` is a 2D float array of shape `(height, width)` with values in
`[0.0, 1.0]` representing per-pixel elevation. `segment_id_map` is a 2D int
array of shape `(height, width)` assigning each pixel to a segment/owner id.
Both are `None` for generators that cannot produce them meaningfully — they
are never fabricated.

Check which outputs are present before using them:

```python
output = generator.generate_with_config(config, signature)
if output.outputs_present["height_map"]:
    # output.height_map is a (height, width) float array
if output.outputs_present["segment_id_map"]:
    # output.segment_id_map is a (height, width) int array

output.validate()  # checks dimension consistency of all present maps
```

Per the Phase 2/3 constraints, no fake or placeholder height maps or segment
ID maps are produced. Unsupported outputs remain intentionally `None`.

## Phase 4 — Art DNA Recipe System

DATASCAPE can now record an **Art DNA Recipe** alongside each artwork: a JSON
sidecar that explains *why* the artwork looks the way it does, by listing every
data-to-visual mapping decision made during generation.

### What a recipe records

Each recipe entry captures one mapping decision made by `ArtisticMapper`:

| Field | Meaning |
|-------|---------|
| source feature | e.g. `"volatility"`, `"entropy"`, `"periodicity"`, `"category"` |
| actual value | the real value read from the `DataSignature` |
| mapping rule | the formula / heuristic applied (e.g. `"clip(volatility * 0.75 + variance * 0.5, 0.05, 0.95)"`) |
| target parameter | e.g. `"turbulence"`, `"density"`, `"palette"` |
| resulting value | the value actually used for rendering |
| source segment | human-readable segment reference where available |
| source positions | original row/token positions traced back to source data |

### Example recipe JSON

```json
{
  "recipe_id": "a1b2c3d4",
  "generator_type": "flow_field",
  "generator_name": "Vector Flow Field",
  "seed": 42,
  "canvas_width": 1200,
  "canvas_height": 1200,
  "entries": [
    {
      "source_feature": "volatility",
      "actual_value": 0.73,
      "mapping_rule": "clip(volatility * 0.75 + variance * 0.5, 0.05, 0.95)",
      "target_parameter": "turbulence",
      "resulting_value": 0.68,
      "source_segment": "Close column",
      "source_positions": [0, 1, 2, ...]
    }
  ],
  "config_hash": "7f8a9c2d",
  "outputs_present": {
    "colour_image": true,
    "height_map": false,
    "segment_id_map": false,
    "metadata": true
  }
}
```

### How recipes are produced

Decisions are captured **as they are made** inside `ArtisticMapper.map_to_visuals()`
via an optional `RecipeCollector` — never reconstructed or approximated after
generation. `BaseArtGenerator.generate_with_config()` builds a collector,
wires it through parameter translation, and attaches the resulting
`ArtDNARecipe` to `GeneratorOutput.metadata.recipe`.

```python
from core.generator_config import GeneratorConfig
from core.art_dna_recipe import save_recipe
from generators.flow_field import FlowFieldGenerator

config = GeneratorConfig(seed=42, width=1200, height=1200)
output = generator.generate_with_config(config, signature)

recipe = output.metadata.recipe
if recipe is not None:
    save_recipe(recipe, "outputs/my_artwork.recipe.json")
```

The recipe is a **standalone JSON sidecar file**, saved independently of the PNG
(e.g. next to the gallery image). It is not embedded in PNG chunks and does not
change the PNG format.

### Recipe ID and reproducibility

`recipe_id` is a deterministic SHA-256-derived hash binding the
`GeneratorConfig`, seed, and all mapping decisions. The same config + seed +
data signature always produces the same `recipe_id` and identical entries, so a
recipe is a faithful, reproducible record of the mapping decisions behind an
artwork.

### Extensibility

`ArtDNARecipe.generator_specific` is a free-form dict reserved for future
per-generator decisions (e.g. Voronoi seed placement, network node layout)
without requiring a redesign of the recipe model.

### What is NOT included in Phase 4

The Gallery / Studio recipe inspector and interactive source-data highlighting
are **not implemented in Phase 4**. Those UI features are planned for a later
phase. Phase 4 covers the recipe engine, deterministic IDs, JSON serialization,
saving/loading, and pipeline integration only.

## Phase 5 — NumPy Relief Shading

DATASCAPE can now apply **relief shading** to artwork that has a height map,
giving it a realistic 3D depth appearance through lighting, surface normals,
highlights and shadows. The shaded result is a new image — the original
artwork, height map and segment ID map are never modified.

### How it works

For each pixel the shading engine (pure NumPy):

1. Computes the surface slope (gradient) from the height map.
2. Derives a unit surface normal — which way the surface faces at that pixel.
3. Compares each normal to a configurable light direction to produce diffuse
   lighting (Lambertian) and an optional specular highlight (Blinn-Phong).
4. Adds a constant ambient light so shadows are never pure black.
5. Multiplies the original artwork's colours by the per-pixel shading factor.

The output is a new PIL RGB image of the same size as the source, with uint8
pixels in `[0, 255]`.

### Usage

```python
from core.generator_config import GeneratorConfig
from generators.landscape_generator import LandscapeGenerator
from rendering.relief_shading import apply_relief_shading, ReliefShadingConfig

config = GeneratorConfig(
    generator_type="landscape",
    generator_name="Landscape",
    width=1200,
    height=1200,
    seed=42,
)
output = LandscapeGenerator().generate_with_config(config, signature)

# Shade using the generator's genuine height map.
shaded = apply_relief_shading(
    output.colour_image,
    output.height_map,
    config=ReliefShadingConfig(
        light_direction=(1.0, -1.0, 1.0),  # light from upper-left
        intensity=1.0,
        ambient=0.3,
        shading_strength=1.0,
    ),
)
shaded.save("outputs/my_artwork_shaded.png")
```

### Behaviour guarantees

* **Original preserved:** `apply_relief_shading` returns a new image; the
  input colour image and height map are never mutated.
* **Missing height map:** generators without a height map (Voronoi, Network,
  and all abstract generators) yield a uniformly lit copy of the original —
  no crash, no fabricated shading.
* **Invalid height maps:** NaN, infinity, non-2-D or wrongly-shaped height
  maps are sanitized or resized safely rather than raising.
* **Flat height maps:** produce a valid, uniformly lit result.
* **Deterministic:** same inputs and configuration always produce identical
  output — no random numbers are used.
* **Segment IDs untouched:** Voronoi and Network segment ID maps keep their
  dimensions and values; shading never corrupts segment ownership.
* **No new dependencies:** shading uses NumPy only, already a project
  dependency.
* **No 3D mesh export:** Phase 5 is purely 2D relief shading. PyVista 3D
  meshes, GLB/STL export and interactive viewing are planned for a later
  phase.

## Phase 6 — PyVista 3D Scenes and Mesh Generation

DATASCAPE can now convert existing height maps into real 3D meshes using
PyVista, producing a deterministic 3D scene representation of generated
artwork. This is purely a mesh-generation step: there is no interactive
viewer, no GLB/STL export, and no website changes in this phase.

### How it works

A height map (a 2D grid of elevation values from Landscape or Portrait) becomes
a 3D surface:

* Each pixel becomes a point in 3D space. `x` and `y` come from the pixel's
  column and row; `z` comes from its elevation.
* PyVista connects those points into a continuous surface mesh, so higher
  elevations rise up and flat areas stay level.
* The artwork's RGB colours are copied onto the matching mesh vertices, so the
  surface carries the original artwork.
* Segment IDs (Voronoi cells, Network node territories) are also copied onto
  vertices where available, linking mesh regions back to their original owners.

### Coordinate system

* `x`, `y` span the canvas in pixel units (columns and rows).
* `z` spans `[0, z_scale × min(width, height)]`, so depth is proportional to
  the shorter canvas side — noticeable but never excessively exaggerated.
* Default `z_scale = 0.25`; configurable through `MeshConfig`.

### Usage

```python
from core.generator_config import GeneratorConfig
from generators.landscape_generator import LandscapeGenerator
from rendering.mesh_generator import build_3d_scene, MeshConfig

config = GeneratorConfig(
    generator_type="landscape",
    generator_name="Landscape",
    width=1200,
    height=1200,
    seed=42,
)
output = LandscapeGenerator().generate_with_config(config, signature)

# Build the 3D scene (headless — no viewer window).
scene = build_3d_scene(
    output,
    config=MeshConfig(resolution=256, max_resolution=512, z_scale=0.25),
)

mesh = scene["mesh"]  # a pyvista.PolyData, or None if no height map
if scene["mesh_present"]:
    print("mesh points:", scene["n_points"])
    print("bounds:", scene["bounds"])
```

### Behaviour guarantees

* **Optional dependency:** PyVista and VTK are not required for normal 2D
  DATASCAPE operation. Install them only when you need 3D meshes (see
  **Installation** below). Without them, `build_mesh_from_height_map` and
  `build_3d_scene` return `None` safely and all 2D functionality is unchanged.
* **Original preserved:** mesh generation never modifies the original colour
  image, height map, segment ID map, or Art DNA recipe.
* **Missing height map:** generators without one (Voronoi, Network, abstract
  generators) yield `mesh = None` — no crash, no fabricated geometry.
* **Invalid height maps:** NaN / infinity values are sanitized into a valid
  flat mesh rather than crashing.
* **Flat height maps:** produce a valid zero-relief mesh.
* **Deterministic:** same inputs and config always produce identical mesh
  points — no random numbers are used.
* **Resolution capped:** downsampling keeps meshes within `max_resolution`
  (default 512 per axis; default target 256 per axis) to bound memory usage.
* **Headless:** no Plotter, no rendering window, no browser — suitable for CI
  and for future browser-based components.

### Installation (3D support only)

PyVista and VTK are large optional dependencies (~100+ MB for VTK) and are not
part of the default installation.

```bash
# Inside the project virtual environment:
pip install -r requirements-3d.txt
```

This installs `pyvista==0.49.3` and `vtk==9.7.3`, tested on Python 3.12 /
Windows 11. Headless mode is used automatically (`pyvista.OFF_SCREEN`), so no
display or OpenGL viewer is required to build meshes.

### What is NOT included in Phase 6

Interactive website 3D viewing, browser-based rotation/inspection, GLB/STL
export, gallery or studio redesign, and unrelated generator changes belong to
later phases.

## License

Internal project — no external AI models or services are used.
