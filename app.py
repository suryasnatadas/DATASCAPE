"""
DATASCAPE - Universal Data-Driven Generative Art Engine
Main Application Entrypoint
"""

import streamlit as st

# Configure wide layout, dark theme, and studio page title
st.set_page_config(
    page_title="DATASCAPE — Generative Art Studio",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

from ui.styles import apply_studio_styling
from ui.home import render_home_page
from ui.studio import render_studio_page
from ui.gallery import render_gallery_page
from ui.inspector import render_inspector_page


def main():
    # Apply modern digital art studio dark CSS
    apply_studio_styling()

    # Sidebar Navigation
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 1rem 0; text-align: left;">
                <div style="font-size: 1.5rem; font-weight: 700; letter-spacing: 0.12em; color: #f8fafc;">DATASCAPE</div>
                <div style="font-size: 0.75rem; letter-spacing: 0.2em; text-transform: uppercase; color: #c5a059;">Algorithmic Art Studio</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        nav_options = ["Home / Exhibition", "Art Studio", "Art DNA Inspector", "Gallery"]
        current_nav = st.session_state.get("nav_section", "Home / Exhibition")
        if current_nav not in nav_options:
            current_nav = "Home / Exhibition"

        selected_page = st.radio(
            "Navigation",
            options=nav_options,
            index=nav_options.index(current_nav),
            label_visibility="collapsed"
        )
        st.session_state["nav_section"] = selected_page

        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="mono-text" style="font-size: 0.75rem; color: #64748b; line-height: 1.6;">
                <strong>CORE PHILOSOPHY:</strong><br>
                • 100% Procedural & Math-driven<br>
                • Zero Generative AI / Diffusion<br>
                • Deterministic Reproduction<br>
                • Resolution-Independent<br><br>
                <em>"Data is the source. Mathematics is the language. Algorithms are the artists."</em>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Route to selected page
    if selected_page == "Home / Exhibition":
        render_home_page()
    elif selected_page == "Art Studio":
        render_studio_page()
    elif selected_page == "Art DNA Inspector":
        render_inspector_page()
    elif selected_page == "Gallery":
        render_gallery_page()


if __name__ == "__main__":
    main()
