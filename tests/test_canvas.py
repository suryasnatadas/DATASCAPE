"""
Unit tests for Canvas Engine
"""

from pathlib import Path
import numpy as np
import pytest
from rendering.canvas import Canvas


def test_canvas_drawing_and_pixel_conversion():
    canvas = Canvas(width=400, height=400, background=(10, 10, 10))

    # Test normalized coordinate conversion
    px = canvas.to_pixel((0.5, 0.5))
    assert px == (200.0, 200.0)

    # Test drawing commands
    canvas.draw_line((0.1, 0.1), (0.9, 0.9), color=(255, 200, 50), width=2.0)
    canvas.draw_circle((0.5, 0.5), radius=0.2, color=(50, 150, 255, 128), fill=True)
    canvas.draw_path([(0.2, 0.3), (0.4, 0.7), (0.8, 0.5)], color=(200, 50, 100), width=1.5)
    canvas.draw_polygon([(0.3, 0.3), (0.5, 0.2), (0.4, 0.6)], fill_color=(100, 255, 100, 80))

    img = canvas.get_rgb_image()
    assert img.size == (400, 400)


def test_canvas_layer_blending():
    base = Canvas(width=200, height=200, background=(0, 0, 0))
    layer = Canvas(width=200, height=200, background=(0, 0, 0))

    layer.draw_circle((0.5, 0.5), radius=0.3, color=(255, 100, 50, 255), fill=True)
    base.blend_layer(layer, mode="additive")

    img = base.get_rgb_image()
    arr = np.array(img)
    # Center pixel should have positive red channel
    assert arr[100, 100, 0] > 100


def test_canvas_post_processing():
    canvas = Canvas(width=200, height=200, background=(50, 50, 50))
    canvas.draw_circle((0.5, 0.5), radius=0.4, color=(200, 200, 200), fill=True)

    # Apply paper grain and vignette
    canvas.apply_paper_grain(intensity=0.05, seed=123)
    canvas.apply_vignette(strength=0.3)

    img = canvas.get_rgb_image()
    assert img.size == (200, 200)
