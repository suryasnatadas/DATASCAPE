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

## License

Internal project — no external AI models or services are used.
