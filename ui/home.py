"""
DATASCAPE - Studio Landing & Curated Exhibition
Presents the project vision, algorithmic philosophy, and showcase gallery.
"""

from pathlib import Path
import streamlit as st


def render_home_page():
    """Renders the DATASCAPE studio entrance and exhibition."""
    st.markdown('<div class="brand-title">DATASCAPE</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-subtitle">Universal Data-Driven Generative Art Engine</div>', unsafe_allow_html=True)

    st.markdown(
        """
        > **"Data is the source. Mathematics is the language. Algorithms are the artists. The output is art."**
        """
    )

    st.markdown(
        """
        DATASCAPE transforms ordinary datasets into original, museum-grade digital artwork.
        Unlike conventional data visualizations that merely plot numbers, DATASCAPE extracts deep
        statistical, structural, and rhythmic characteristics from your data and translates them
        into mathematical directives for computational art generation.

        **Strictly Algorithmic & Procedural:**
        Zero diffusion models. Zero prompt-based AI. Zero external image APIs. Every line, curve,
        and luminous particle is computed from scratch using pure mathematics and Python geometry.
        """
    )

    col_btn1, col_btn2, _ = st.columns([1.2, 1.2, 3])
    with col_btn1:
        if st.button("Enter Art Studio", type="primary", use_container_width=True):
            st.session_state["nav_section"] = "Art Studio"
            st.rerun()
    with col_btn2:
        if st.button("Browse Gallery", use_container_width=True):
            st.session_state["nav_section"] = "Gallery"
            st.rerun()

    st.markdown("<hr>", unsafe_allow_html=True)
    st.subheader("Curated Algorithmic Exhibition")
    st.caption("A single dataset can yield radically different visual interpretations across different procedural engines.")

    # Display showcase pieces from outputs/
    showcase_items = [
        {
            "title": "Vortex of Volatility",
            "algorithm": "Vector Flow Field",
            "source": "market_volatility.csv",
            "path": Path("outputs/market_flow_field.png"),
            "palette": "Obsidian Gold"
        },
        {
            "title": "Bioluminescent Nautilus",
            "algorithm": "Voronoi Geometric Mosaic",
            "source": "sensor_weather.json",
            "path": Path("outputs/weather_voronoi_mosaic.png"),
            "palette": "Bioluminescence"
        },
        {
            "title": "Synthetic Caustic Silk",
            "algorithm": "Strange Mathematical Attractor",
            "source": "literature_excerpt.txt",
            "path": Path("outputs/literature_strange_attractor.png"),
            "palette": "Cyberpunk Neon"
        },
        {
            "title": "Polar Solitude",
            "algorithm": "Atmospheric Procedural Landscape",
            "source": "climate_temperatures.xlsx",
            "path": Path("outputs/climate_landscape.png"),
            "palette": "Nordic Aurora"
        },
        {
            "title": "Topographic Mind",
            "algorithm": "Algorithmic Geometric Portrait",
            "source": "market_volatility.csv",
            "path": Path("outputs/market_portrait.png"),
            "palette": "Obsidian Gold"
        }
    ]

    cols = st.columns(3)
    for idx, item in enumerate(showcase_items):
        col = cols[idx % 3]
        with col:
            st.markdown(f'<div class="artwork-frame">', unsafe_allow_html=True)
            if item["path"].exists():
                st.image(str(item["path"]), use_container_width=True)
            else:
                st.info(f"Artwork file {item['path'].name} not found.")
            st.markdown(f"**{item['title']}**")
            st.markdown(f'<div class="mono-text">{item["algorithm"]} · {item["palette"]}</div>', unsafe_allow_html=True)
            st.caption(f"Source: {item['source']}")
            st.markdown('</div>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
