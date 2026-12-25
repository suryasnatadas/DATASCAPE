"""
DATASCAPE - Local Gallery & Exhibition Archive
Browse, inspect, and export previously generated computational artworks with full provenance.
"""

from pathlib import Path
import json
import streamlit as st
from PIL import Image


def render_gallery_page():
    """Renders the gallery of saved DATASCAPE artworks."""
    st.markdown('<div class="brand-title">Gallery Archive</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-subtitle">Saved Computational Artworks & Provenance</div>', unsafe_allow_html=True)

    gallery_dir = Path("outputs/gallery")
    gallery_dir.mkdir(parents=True, exist_ok=True)

    # Also check base outputs/ directory for existing creations
    outputs_dir = Path("outputs")
    image_files = sorted(list(gallery_dir.glob("*.png")) + list(outputs_dir.glob("*.png")), key=lambda p: p.stat().st_mtime, reverse=True)

    # De-duplicate by name
    seen = set()
    unique_files = []
    for f in image_files:
        if f.name not in seen:
            seen.add(f.name)
            unique_files.append(f)

    if not unique_files:
        st.info("No artworks saved to gallery yet. Create and save pieces from the Art Studio!")
        return

    st.write(f"Total Artworks in Archive: **{len(unique_files)}**")

    # Display 2-column or 3-column masonry grid
    cols = st.columns(3)

    for idx, img_path in enumerate(unique_files):
        meta_path = img_path.with_suffix(".json")
        meta = {}
        if meta_path.exists():
            try:
                with open(meta_path, "r") as f:
                    meta = json.load(f)
            except Exception:
                meta = {}

        col = cols[idx % 3]
        with col:
            st.markdown('<div class="artwork-frame">', unsafe_allow_html=True)
            img = Image.open(img_path)
            st.image(img, use_container_width=True)

            title = meta.get("algorithm", img_path.stem.replace("_", " ").title())
            st.markdown(f"**{title}**")

            dataset_name = meta.get("dataset", "Unknown Dataset")
            palette_name = meta.get("palette", "Curated")
            st.markdown(f'<div class="mono-text">Dataset: {dataset_name}</div>', unsafe_allow_html=True)
            st.caption(f"Palette: {palette_name} · Size: {img.size[0]}×{img.size[1]}px")

            with open(img_path, "rb") as file_bytes:
                st.download_button(
                    label="⬇️ Download",
                    data=file_bytes.read(),
                    file_name=img_path.name,
                    mime="image/png",
                    key=f"dl_gal_{idx}"
                )
            st.markdown('</div>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
