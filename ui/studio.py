"""
DATASCAPE - Art Studio Interactive Workspace

Enables real-time data ingestion through six clearly-named input categories,
each offering only the formats it supports. Category-aware extraction preserves
the identity of each data type, and category-aware generators produce visually
distinct artwork per category.

Supports multi-variation generation, artwork export, and an extraction
preview/review step that clearly separates structured-data from visual features.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import io
import json
import time

import streamlit as st
import numpy as np

from core.data_loader import DataLoader, LoadedData
from core.data_signature import DataSignature
from core.feature_extractor import FeatureExtractor
from core.category_extractor import extract_with_category
from core.category_registry import (
    list_categories,
    get_category,
    CATEGORY_ORDER,
    InputCategory,
)
from core.artistic_mapper import ArtisticMapper, VisualParameters
from core.upload_config import DEFAULT_CONFIG
from rendering.color_palette import PaletteManager

# Import all generators (base + new category-aware ones)
from generators.flow_field import FlowFieldGenerator
from generators.voronoi_art import VoronoiMosaicGenerator
from generators.strange_attractor import StrangeAttractorGenerator
from generators.landscape_generator import LandscapeGenerator
from generators.portrait_generator import PortraitGenerator
from generators.fractal_art import FractalArtGenerator
from generators.geometric_art import GeometricArtGenerator
from generators.particle_art import ParticleArtGenerator
from generators.reaction_diffusion import ReactionDiffusionGenerator
from generators.typography_generator import TypographyGenerator
from generators.network_generator import NetworkGenerator


# ---------------------------------------------------------------------------
# Generator registry: name -> generator class, tagged by compatible categories
# ---------------------------------------------------------------------------

GENERATOR_REGISTRY: Dict[str, Tuple[Any, List[str]]] = {
    "Vector Flow Field (Abstract)": (FlowFieldGenerator, ["abstract", "flow_field"]),
    "Voronoi Geometric Mosaic (Abstract)": (VoronoiMosaicGenerator, ["abstract", "voronoi"]),
    "Strange Mathematical Attractor (Abstract)": (StrangeAttractorGenerator, ["abstract"]),
    "Mathematical Fractal (Abstract)": (FractalArtGenerator, ["abstract"]),
    "Geometric Harmonograph (Abstract)": (GeometricArtGenerator, ["abstract", "geometric"]),
    "Particle System (Abstract)": (ParticleArtGenerator, ["abstract", "particle"]),
    "Reaction-Diffusion (Abstract)": (ReactionDiffusionGenerator, ["abstract", "reaction_diffusion"]),
    "Atmospheric Procedural Landscape (Landscape)": (LandscapeGenerator, ["landscape"]),
    "Algorithmic Geometric Portrait (Portrait)": (PortraitGenerator, ["portrait"]),
    "Expressive Typography (Text)": (TypographyGenerator, ["typography"]),
    "Network Relationship Landscape (Network)": (NetworkGenerator, ["network"]),
}

# Friendly label for each input category, used in UI headings.
CATEGORY_LABELS: Dict[str, str] = {
    "graphs_numerical": "Graphs & Numerical Data",
    "financial_market": "Financial & Market Data",
    "weather_environmental": "Weather & Environmental Data",
    "text_conversations": "Text & Conversations",
    "images_documents": "Images & Documents",
    "networks_relationships": "Networks & Relationships",
}

SAMPLE_DIR = Path("assets/samples")


# ---------------------------------------------------------------------------
# Helper: filter generators appropriate for a given category
# ---------------------------------------------------------------------------

def _generators_for_category(category_key: str) -> List[Tuple[str, Any]]:
    """Return generator options (name, class) whose tags intersect the category's families."""
    try:
        category = get_category(category_key)
    except KeyError:
        category = None

    families = set(category.generator_categories) if category else {"abstract"}
    options: List[Tuple[str, Any]] = []
    for name, (gen_class, tags) in GENERATOR_REGISTRY.items():
        if set(tags) & families:
            options.append((name, gen_class))
    # Always include at least the abstract generators as fallback
    if not options:
        options = [(name, gc) for name, (gc, tags) in GENERATOR_REGISTRY.items() if "abstract" in tags]
    return options


# ---------------------------------------------------------------------------
# Studio page
# ---------------------------------------------------------------------------

def render_studio_page():
    """Renders the DATASCAPE art studio workspace with category-based upload."""
    st.markdown('<div class="brand-title">Art Studio</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-subtitle">Procedural Synthesis Workspace</div>', unsafe_allow_html=True)

    # ------------------------------------------------------------------ 1. Choose input category
    st.markdown("### 1. Choose Input Category")
    st.caption(
        "Each category accepts only the formats it can meaningfully process. "
        "This preserves the identity of your data — a financial dataset is "
        "extracted differently from a weather or text dataset."
    )

    categories = list_categories()
    category_keys = [c.key for c in categories]
    category_labels = [c.label for c in categories]

    selected_idx = st.session_state.get("studio_category_index", 0)
    selected_idx = st.selectbox(
        "Input category",
        options=range(len(categories)),
        format_func=lambda i: category_labels[i],
        index=selected_idx,
        key="studio_category_select",
    )
    st.session_state["studio_category_index"] = selected_idx
    selected_category = categories[selected_idx]
    st.session_state["studio_category_key"] = selected_category.key

    st.markdown(f'<div class="mono-text">{selected_category.description}</div>', unsafe_allow_html=True)

    # ------------------------------------------------------------------ 2. Ingest within chosen category
    st.markdown("### 2. Ingest Dataset")
    col_up, col_preset = st.columns([1.3, 1.0])

    accepted = selected_category.supported_formats
    accept_label = ", ".join(f.upper() for f in accepted)

    loaded_data: Optional[LoadedData] = None

    with col_up:
        uploaded_file = st.file_uploader(
            f"Upload {selected_category.label}",
            type=accepted,
            help=(
                f"This category accepts: {accept_label}. "
                f"Only formats relevant to this data type are offered."
            ),
        )

        size_mb = DEFAULT_CONFIG.max_file_size_mb
        st.caption(
            f"Per-file upload limit: **{size_mb} MB**. "
            f"Large images are downscaled; multi-page PDFs capped at "
            f"{DEFAULT_CONFIG.max_pdf_pages} pages."
        )

    with col_preset:
        st.write("Or choose a curated preset:")
        preset_choice = st.selectbox(
            "Preset datasets",
            options=["None (Use Uploaded)"] + _preset_options_for_category(selected_category.key),
            index=0 if uploaded_file is not None else 1,
            key="studio_preset_select",
        )

    # Ingestion logic
    if uploaded_file is not None:
        file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
        if file_size_mb > DEFAULT_CONFIG.max_file_size_mb:
            st.error(
                f"File **{uploaded_file.name}** is {file_size_mb:.1f} MB, which "
                f"exceeds the {DEFAULT_CONFIG.max_file_size_mb} MB per-file limit."
            )
        else:
            try:
                uploaded_file.seek(0)
                loaded_data = DataLoader.load(uploaded_file, filename=uploaded_file.name)
                st.success(
                    f"Loaded uploaded file: **{uploaded_file.name}** "
                    f"({loaded_data.format.upper()})"
                )
                st.session_state["active_loaded_data"] = loaded_data
                st.session_state["active_category"] = selected_category.key
            except Exception as e:
                st.error(f"Error loading file: {e}")
    elif preset_choice != "None (Use Uploaded)":
        path = _preset_path_for_name(preset_choice)
        if path and path.exists():
            loaded_data = DataLoader.load(path)
            st.info(f"Loaded preset: **{path.name}**")
            st.session_state["active_loaded_data"] = loaded_data
            st.session_state["active_category"] = selected_category.key

    if loaded_data is None:
        st.warning(
            "Please upload a file or choose a preset dataset to begin. "
            "Select a category first, then upload a file in a supported format."
        )
        if "active_signature" in st.session_state:
            del st.session_state["active_signature"]
        return

    loaded_data: LoadedData = st.session_state["active_loaded_data"]
    category_key = st.session_state.get("active_category", selected_category.key)

    # ------------------------------------------------------------------ 3. Extract (category-aware)
    st.markdown("### 3. Extract Data Signature")

    signature = extract_with_category(
        loaded_data,
        category_key=category_key,
        target_sample_size=512,
    )
    st.session_state["active_signature"] = signature
    st.session_state["active_extraction_result"] = loaded_data.extraction_result

    # Extraction preview & review
    _render_extraction_review(loaded_data, signature, category_key)

    # Gate generation behind explicit confirmation
    confirmed = st.session_state.get("extraction_confirmed", True)
    if not confirmed:
        st.info(
            "Review the extracted information above, then click **Confirm & Generate "
            "Artwork** to proceed."
        )
        return

    # ------------------------------------------------------------------ 4. Signature inspector
    st.markdown(
        f"""
        <div class="studio-card">
            <span class="mono-text" style="color: #c5a059; font-weight: 600;">DATA SIGNATURE EXTRACTED:</span>
            <div style="margin-top: 0.6rem;">
                <span class="metric-badge">Category: <span>{category_key.replace('_', ' ').title()}</span></span>
                <span class="metric-badge">Type: <span>{signature.data_type}</span></span>
                <span class="metric-badge">Mean: <span>{signature.mean:.3f}</span></span>
                <span class="metric-badge">Volatility: <span>{signature.volatility:.3f}</span></span>
                <span class="metric-badge">Entropy: <span>{signature.entropy:.3f}</span></span>
                <span class="metric-badge">Periodicity: <span>{signature.periodicity:.3f}</span></span>
                <span class="metric-badge">Dimensions: <span>{signature.row_count} × {signature.col_count}</span></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------ 5. Configure artistic engine
    st.markdown("### 4. Configure Artistic Engine")

    category_options = _generators_for_category(category_key)
    default_algo = category_options[0][0] if category_options else None

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.4, 1.1, 1.0])

    with ctrl_col1:
        algo_names = [name for name, _ in category_options]
        selected_algo_name = st.selectbox(
            "Artistic Algorithm",
            options=algo_names,
            index=0,
            help="Algorithms appropriate for the selected input category are shown.",
        )
        generator_class = dict(category_options)[selected_algo_name]

    with ctrl_col2:
        palette_options = ["auto", "data_procedural"] + PaletteManager.list_names()
        selected_palette = st.selectbox(
            "Harmonic Color Palette",
            options=palette_options,
            index=0,
            help=(
                "'auto' chooses a category-appropriate palette; "
                "'data_procedural' synthesizes a palette directly from data frequencies."
            ),
        )

    with ctrl_col3:
        seed_col, mutate_col = st.columns([1.5, 1.0])
        with seed_col:
            seed_val = st.number_input(
                "Random Seed",
                value=int(st.session_state.get("studio_seed", 42)),
                step=1,
            )
        with mutate_col:
            st.write("&nbsp;")
            if st.button("🎲 Mutate"):
                seed_val = int(np.random.randint(1, 999999))
                st.session_state["studio_seed"] = seed_val
                st.rerun()

    # Fine-tuning sliders
    default_params = ArtisticMapper.map_to_visuals(
        signature, palette_choice=selected_palette, seed=seed_val
    )

    with st.expander("Fine-Tune Procedural Dynamics (Optional Overrides)", expanded=False):
        c_sl1, c_sl2, c_sl3, c_sl4 = st.columns(4)
        with c_sl1:
            density_override = st.slider(
                "Element Density", 200, 6000, int(default_params.density), step=100
            )
            turbulence_override = st.slider(
                "Turbulence & Curl", 0.0, 1.0, float(default_params.turbulence), step=0.05
            )
        with c_sl2:
            line_w_override = st.slider(
                "Stroke Width", 0.5, 8.0, float(default_params.line_width), step=0.25
            )
            alpha_override = st.slider(
                "Stroke Opacity", 0.02, 0.9, float(default_params.alpha), step=0.02
            )
        with c_sl3:
            symmetry_override = st.select_slider(
                "Symmetry Folds", options=[1, 2, 4, 6, 8], value=default_params.symmetry_folds
            )
            complexity_override = st.slider(
                "Complexity", 0.1, 1.0, float(default_params.complexity), step=0.05
            )
        with c_sl4:
            grain_override = st.slider(
                "Paper Grain Texture", 0.0, 0.12, float(default_params.texture_grain), step=0.01
            )
            vignette_override = st.slider(
                "Vignette Depth", 0.0, 0.8, float(default_params.vignette_strength), step=0.05
            )

    overrides = {
        "density": density_override,
        "turbulence": turbulence_override,
        "line_width": line_w_override,
        "alpha": alpha_override,
        "symmetry_folds": symmetry_override,
        "complexity": complexity_override,
        "texture_grain": grain_override,
        "vignette_strength": vignette_override,
    }
    final_params = ArtisticMapper.map_to_visuals(
        signature,
        palette_choice=selected_palette,
        seed=seed_val,
        overrides=overrides,
    )

    # ------------------------------------------------------------------ 6. Generate artwork
    st.markdown("<hr>", unsafe_allow_html=True)
    action_col1, action_col2, _ = st.columns([1.5, 1.5, 2.5])

    with action_col1:
        generate_clicked = st.button("✨ Generate Artwork", type="primary", use_container_width=True)
    with action_col2:
        variations_clicked = st.button("🔀 Generate 4 Variations", use_container_width=True)

    # State storage for current canvas
    if generate_clicked or "current_canvas" not in st.session_state:
        with st.spinner("Computing procedural geometry and rendering artwork..."):
            generator = generator_class()
            canvas = generator.generate(signature, final_params, width=1200, height=1200)
            st.session_state["current_canvas"] = canvas
            st.session_state["current_algo"] = selected_algo_name
            st.session_state["current_params"] = final_params
            st.session_state["current_category"] = category_key

    # ------------------------------------------------------------------ 7. Display main artwork
    if "current_canvas" in st.session_state and not variations_clicked:
        canvas = st.session_state["current_canvas"]
        img = canvas.get_rgb_image()

        st.markdown('<div class="artwork-frame">', unsafe_allow_html=True)
        st.image(img, use_container_width=True)
        st.markdown(
            f"**{st.session_state['current_algo']}** · "
            f"Category: {category_key.replace('_', ' ').title()} · "
            f"Palette: {final_params.palette.name} · Seed: {final_params.seed}"
        )
        st.markdown('</div>', unsafe_allow_html=True)

        # Download, High-Res Export and Save buttons
        st.markdown("<br>", unsafe_allow_html=True)
        b_col1, b_col2, b_col3 = st.columns([1.5, 1.5, 1.5])
        with b_col1:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            st.download_button(
                label="⬇️ Quick Download (1200px)",
                data=buf.getvalue(),
                file_name=f"datascape_{int(time.time())}.png",
                mime="image/png",
                use_container_width=True,
            )
        with b_col2:
            target_res = st.selectbox(
                "Export Resolution",
                options=["Standard (1200px)", "QHD (2560px)", "Print 4K (3840px)"],
                index=0,
                label_visibility="collapsed",
            )
            res_key_map = {
                "Standard (1200px)": "standard",
                "QHD (2560px)": "qhd",
                "Print 4K (3840px)": "4k",
            }
            if st.button("🖼️ Render & Export High-Res", use_container_width=True):
                with st.spinner(f"Rendering fine art at {target_res}..."):
                    from rendering.export import ArtworkExporter

                    res_key = res_key_map[target_res]
                    gen_instance = generator_class()
                    high_canvas = ArtworkExporter.render_at_resolution(
                        gen_instance, signature, final_params, resolution_key=res_key
                    )

                    export_dir = Path("outputs/exports")
                    export_dir.mkdir(parents=True, exist_ok=True)
                    out_path = export_dir / f"datascape_{res_key}_{int(time.time())}.png"
                    ArtworkExporter.export_png(
                        high_canvas,
                        str(out_path),
                        st.session_state["current_algo"],
                        signature,
                        final_params,
                    )
                    st.success(
                        f"Rendered {high_canvas.width}×{high_canvas.height}px artwork! "
                        f"Saved to `{out_path}`."
                    )
        with b_col3:
            if st.button("💾 Save to Gallery", use_container_width=True):
                gallery_dir = Path("outputs/gallery")
                gallery_dir.mkdir(parents=True, exist_ok=True)
                timestamp = int(time.time())
                img_path = gallery_dir / f"artwork_{timestamp}.png"
                meta_path = gallery_dir / f"artwork_{timestamp}.json"

                img.save(img_path)
                metadata = {
                    "timestamp": timestamp,
                    "algorithm": st.session_state["current_algo"],
                    "category": category_key,
                    "dataset": signature.source_name,
                    "seed": final_params.seed,
                    "palette": final_params.palette.name,
                    "metrics": signature.summary(),
                }
                with open(meta_path, "w") as f:
                    json.dump(metadata, f, indent=2)
                st.success("Artwork saved to local Gallery!")

    # ------------------------------------------------------------------ 8. Multi-variations mode
    if variations_clicked:
        st.markdown("### 4 Procedural Variations (Different Seeds & Mutated Dynamics)")
        var_cols = st.columns(2)
        generator = generator_class()

        seeds = [seed_val + i * 137 for i in range(4)]
        for idx, s in enumerate(seeds):
            var_params = ArtisticMapper.map_to_visuals(
                signature,
                palette_choice=selected_palette,
                seed=s,
                overrides=overrides,
            )
            var_canvas = generator.generate(signature, var_params, width=800, height=800)
            var_img = var_canvas.get_rgb_image()

            with var_cols[idx % 2]:
                st.markdown('<div class="artwork-frame">', unsafe_allow_html=True)
                st.image(var_img, use_container_width=True)
                st.caption(f"Variation {idx + 1} · Seed: {s}")
                buf_v = io.BytesIO()
                var_img.save(buf_v, format="PNG")
                st.download_button(
                    label=f"Download Variation {idx + 1}",
                    data=buf_v.getvalue(),
                    file_name=f"datascape_var_{idx+1}_{s}.png",
                    mime="image/png",
                    key=f"dl_var_{idx}",
                )
                st.markdown('</div>', unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Preset helpers
# ---------------------------------------------------------------------------

_PRESET_MAP = {
    "Market Volatility (CSV)": SAMPLE_DIR / "market_volatility.csv",
    "Climate Temperatures (Excel)": SAMPLE_DIR / "climate_temperatures.xlsx",
    "Sensor Weather Station (JSON)": SAMPLE_DIR / "sensor_weather.json",
    "Literature & Poetic Text (TXT)": SAMPLE_DIR / "literature_excerpt.txt",
}


def _preset_options_for_category(category_key: str) -> List[str]:
    """Return preset names relevant to the category (all presets shown, filtered by format)."""
    category = get_category(category_key)
    accepted = set(category.supported_formats)
    options = []
    for name, path in _PRESET_MAP.items():
        ext = path.suffix.lstrip(".").lower()
        if ext in accepted:
            options.append(name)
    return options


def _preset_path_for_name(name: str) -> Optional[Path]:
    return _PRESET_MAP.get(name)


# ---------------------------------------------------------------------------
# Extraction review (unchanged logic, category-aware)
# ---------------------------------------------------------------------------

def _render_extraction_review(
    loaded_data: LoadedData, signature: DataSignature, category_key: Optional[str]
) -> None:
    """
    Render the extraction preview & review panel.

    Clearly distinguishes structured-data extraction from visual-feature
    extraction, shows warnings/insufficiency, and lets the user confirm or
    fall back to a default signature.
    """
    result = loaded_data.extraction_result
    fmt = loaded_data.format.lower()

    st.markdown("### Extraction Preview & Review")
    st.caption(
        "Review what was extracted from your file before generating artwork. "
        "Structured-data extraction (text/tables/numbers) is shown separately "
        "from visual-feature extraction (colour, brightness, edges, texture)."
    )

    # Sufficiency banner
    suff = loaded_data.metadata.get("sufficiency", "unknown")
    warnings = loaded_data.metadata.get("warnings", []) or []
    errors = loaded_data.metadata.get("errors", []) or []

    if suff == "sufficient":
        st.success(
            f"Extraction status: **{suff.upper()}** — enough information to drive artwork generation."
        )
    elif suff == "partial":
        st.warning(
            f"Extraction status: **{suff.upper()}** — limited information; artwork will use broad metrics."
        )
    else:
        st.error(f"Extraction status: **{suff.upper()}** — insufficient information.")

    for w in warnings:
        st.warning(w)
    for e in errors:
        st.error(e)

    # Two-column preview: structured vs visual
    col_struc, col_vis = st.columns(2)

    # ---- Structured-data bucket ----
    with col_struc:
        st.markdown("#### 📄 Structured-Data Extraction")
        if fmt in {"png", "jpg", "jpeg"}:
            sd = (result.structured_data if result else {}) or {}
            ocr_text = sd.get("ocr_text", "") or ""
            ocr_numbers = sd.get("ocr_numbers", []) or []
            st.write(f"OCR available: **{sd.get('ocr_available', False)}**")
            st.write(f"OCR characters: **{len(ocr_text)}**")
            st.write(f"Numbers detected: **{len(ocr_numbers)}**")
            if ocr_numbers:
                st.write(f"Number sample: `{ocr_numbers[:10]}`")
            st.write(f"Tables detected: **{len(sd.get('tables', []) or [])}**")
            st.write(f"Charts detected: **{len(sd.get('charts', []) or [])}**")
            if ocr_text.strip():
                with st.expander("OCR text preview", expanded=False):
                    st.text(ocr_text[:1500])
            if not sd.get("ocr_available"):
                st.info(
                    "OCR is unavailable (tesseract binary not installed). "
                    "Install tesseract-ocr to extract text/numbers from images."
                )
        elif fmt == "pdf":
            sd = loaded_data.metadata.get("structured_data", {}) or {}
            st.write(f"Pages with text: **{sd.get('pages_with_text', 0)}**")
            st.write(f"Pages with tables: **{sd.get('pages_with_tables', 0)}**")
            st.write(f"Numbers detected: **{sd.get('number_count', 0)}**")
            st.write(f"Tables extracted: **{sd.get('table_count', 0)}**")
            if sd.get("numbers_sample"):
                st.write(f"Number sample: `{sd['numbers_sample'][:10]}`")
            if sd.get("full_text_preview"):
                with st.expander("Text preview", expanded=False):
                    st.text(sd["full_text_preview"][:1500])
            if not sd.get("ocr_available"):
                st.info(
                    "OCR is unavailable (tesseract binary not installed). "
                    "Scanned/image-only PDF pages will not yield text."
                )
        else:
            st.info("Structured-data extraction not applicable to this format.")

    # ---- Visual-feature bucket ----
    with col_vis:
        st.markdown("#### 🎨 Visual-Feature Extraction")
        if fmt in {"png", "jpg", "jpeg"}:
            vf = loaded_data.metadata.get("visual_features", {}) or {}
            st.write(f"Brightness: **{vf.get('brightness', 0):.3f}**")
            st.write(f"Contrast (std): **{vf.get('contrast_std', 0):.3f}**")
            st.write(f"Edge density: **{vf.get('edge_density', 0):.3f}**")
            st.write(f"Texture roughness: **{vf.get('texture_roughness', 0):.3f}**")
            st.write(f"Colour entropy: **{vf.get('colour_entropy', 0):.3f}**")
            st.write(f"Information fraction: **{vf.get('information_fraction', 0):.3f}**")
            dom = vf.get("dominant_colours", []) or []
            if dom:
                st.write("Dominant colours:")
                for c in dom[:5]:
                    rgb = c.get("rgb", [0, 0, 0])
                    st.write(
                        f"• rgb({rgb[0]},{rgb[1]},{rgb[2]}) — {c.get('fraction', 0):.1%}"
                    )
            st.write(f"Size: **{loaded_data.metadata.get('width')} × {loaded_data.metadata.get('height')}**")
        elif fmt == "pdf":
            vf = loaded_data.metadata.get("visual_features", {}) or {}
            st.write(f"Pages processed: **{loaded_data.metadata.get('pages_processed', 0)}**")
            st.write(f"Pages with content: **{vf.get('pages_with_content', 0)}**")
            st.write(f"Brightness: **{vf.get('brightness', 0):.3f}**")
            st.write(f"Edge density: **{vf.get('edge_density', 0):.3f}**")
            st.write(f"Colour entropy: **{vf.get('colour_entropy', 0):.3f}**")
            st.write(f"Information fraction: **{vf.get('information_fraction', 0):.3f}**")
            thumbnails = getattr(result, "page_thumbnails", []) if result else []
            if thumbnails:
                st.write("Page thumbnails:")
                st.image(thumbnails, width=120)
        else:
            st.info("Visual-feature extraction not applicable to this format.")

    # ---- Confirmation controls ----
    st.markdown("#### Confirm Extraction")
    c1, c2, c3 = st.columns([1.4, 1.4, 2])

    with c1:
        if st.button("✅ Confirm & Generate Artwork", use_container_width=True):
            st.session_state["extraction_confirmed"] = True
            st.rerun()
    with c2:
        if st.button("↩️ Use Default Signature", use_container_width=True):
            from core.feature_extractor import FeatureExtractor as _FE

            default_sig = _FE._create_default_signature(loaded_data.source_name)
            default_sig.category = category_key
            st.session_state["active_signature"] = default_sig
            st.session_state["extraction_confirmed"] = True
            st.info("Using default harmonic signature (extraction results disregarded).")
            st.rerun()
    with c3:
        st.caption(
            "If extraction is insufficient, upload a higher-contrast image or a "
            "PDF with selectable text/tables. Confirming uses the extracted "
            "signature for artwork generation."
        )
