"""
DATASCAPE - Digital Art Studio Dark Aesthetic & Typography
Bespoke CSS that creates a gallery-grade, dark-mode computational art studio experience.
"""

STUDIO_CSS = """
<style>
/* 1. Global Reset & Dark Studio Canvas */
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=JetBrains+Mono:wght@300;400;500&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    background-color: #090a0d !important;
    color: #e2e8f0 !important;
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* Background gradient for studio atmosphere */
[data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at 50% 0%, #151820 0%, #090a0d 65%) !important;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: #0d0f14 !important;
    border-right: 1px solid #1a1e27 !important;
}

/* Remove default padding overhead */
.block-container {
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1400px !important;
}

/* 2. Studio Typography */
h1, h2, h3, h4, h5, h6 {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em !important;
    color: #f8fafc !important;
}

.mono-text {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.85rem !important;
    letter-spacing: -0.01em !important;
    color: #94a3b8 !important;
}

/* 3. DATASCAPE Branding Elements */
.brand-title {
    font-size: 2.8rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    background: linear-gradient(135deg, #ffffff 20%, #94a3b8 60%, #e2e8f0 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}

.brand-subtitle {
    font-size: 0.95rem;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: #c5a059; /* Imperial bronze gold accent */
    margin-bottom: 1.5rem;
    font-weight: 500;
}

.studio-card {
    background: #111319;
    border: 1px solid #1e232e;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
}

.metric-badge {
    display: inline-block;
    background: #161922;
    border: 1px solid #232938;
    border-radius: 6px;
    padding: 0.4rem 0.8rem;
    margin: 0.25rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: #cbd5e1;
}

.metric-badge span {
    color: #c5a059;
    font-weight: 600;
}

/* 4. Artwork Display Frame */
.artwork-frame {
    background: #0d0f14;
    border: 1px solid #222733;
    border-radius: 14px;
    padding: 1.2rem;
    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.65), 0 0 1px rgba(255, 255, 255, 0.1);
    text-align: center;
    transition: transform 0.25s ease, border-color 0.25s ease;
}

.artwork-frame:hover {
    border-color: #3b4252;
}

/* 5. Minimalist Buttons & Controls */
div.stButton > button {
    background: #161a24 !important;
    color: #f1f5f9 !important;
    border: 1px solid #2b3242 !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    letter-spacing: 0.05em !important;
    padding: 0.6rem 1.4rem !important;
    transition: all 0.2s ease !important;
}

div.stButton > button:hover {
    background: #202636 !important;
    border-color: #c5a059 !important;
    color: #ffffff !important;
    box-shadow: 0 0 15px rgba(197, 160, 89, 0.2) !important;
}

/* Primary generate button */
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #c5a059 0%, #9a7833 100%) !important;
    color: #0b0c0e !important;
    border: none !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em !important;
    box-shadow: 0 4px 20px rgba(197, 160, 89, 0.3) !important;
}

div.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #d8b26a 0%, #ad883c 100%) !important;
    box-shadow: 0 6px 25px rgba(197, 160, 89, 0.5) !important;
}

/* Inputs, Selectboxes & Sliders */
[data-baseweb="select"] {
    background-color: #12151d !important;
    border-color: #232938 !important;
}

div[data-testid="stFileUploader"] {
    background: #10131a;
    border: 1px dashed #283042;
    border-radius: 12px;
    padding: 1.5rem;
}

div[data-testid="stFileUploader"]:hover {
    border-color: #c5a059;
}

/* Custom horizontal rule */
hr {
    border-color: #1a1e27 !important;
    margin: 2rem 0 !important;
}
</style>
"""


def apply_studio_styling():
    """Injects custom CSS into the Streamlit session."""
    import streamlit as st
    st.markdown(STUDIO_CSS, unsafe_allow_html=True)
