"""
Unit tests for ColorPalette and PaletteManager
"""

import pytest
from rendering.color_palette import ColorPalette, PaletteManager


def test_palette_sampling():
    pal = PaletteManager.get("obsidian_gold")
    assert pal.name == "obsidian_gold"

    # Sample at boundaries and middle
    c0 = pal.sample_gradient(0.0)
    c_mid = pal.sample_gradient(0.5)
    c1 = pal.sample_gradient(1.0)

    for c in (c0, c_mid, c1):
        assert len(c) == 3
        for channel in c:
            assert 0 <= channel <= 255

    # Check RGBA sampling
    rgba = pal.sample_rgba(0.5, alpha=0.5)
    assert len(rgba) == 4
    assert rgba[3] == 128


def test_data_driven_palette():
    pal = PaletteManager.create_data_driven_palette(
        mean=0.35,
        variance=0.25,
        volatility=0.8,
        correlation=0.45
    )
    assert len(pal.colors) == 5
    for c in pal.colors:
        assert len(c) == 3
        for val in c:
            assert 0 <= val <= 255


def test_list_palettes():
    names = PaletteManager.list_names()
    assert "obsidian_gold" in names
    assert "bioluminescence" in names
    assert "cyberpunk_neon" in names
    assert len(names) >= 6
