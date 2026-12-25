"""
Unit tests for DATASCAPE procedural texture engine.
"""

import numpy as np
import pytest

from rendering.texture_engine import perlin_noise, marble_texture, apply_texture
from rendering.canvas import Canvas


def test_perlin_noise_bounds_and_shape():
    noise = perlin_noise(128, 128, scale=40.0, octaves=4, seed=42)
    assert noise.shape == (128, 128)
    assert np.all(noise >= 0.0)
    assert np.all(noise <= 1.0)


def test_perlin_noise_deterministic():
    a = perlin_noise(64, 64, scale=40.0, seed=42)
    b = perlin_noise(64, 64, scale=40.0, seed=42)
    c = perlin_noise(64, 64, scale=40.0, seed=99)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_marble_texture_bounds():
    m = marble_texture(128, 128, frequency=6.0, seed=7)
    assert m.shape == (128, 128)
    assert np.all(m >= 0.0)
    assert np.all(m <= 1.0)


def test_apply_texture_resize():
    small = perlin_noise(32, 32, seed=42)
    resized = apply_texture(small, 128, 128, intensity=0.5)
    assert resized.shape == (128, 128)
    assert np.all(resized >= 0.0)
    assert np.all(resized <= 0.5)  # capped by intensity


def test_canvas_apply_perlin_texture():
    canvas = Canvas(width=100, height=100, background=(20, 20, 30))
    canvas.draw_circle((0.5, 0.5), radius=0.4, color=(100, 150, 200), fill=True)
    before = np.array(canvas.get_rgb_image()).copy()
    canvas.apply_perlin_texture(intensity=0.15, seed=42)
    after = np.array(canvas.get_rgb_image())
    # Texture should change the pixels
    assert not np.array_equal(before, after)
    assert after.shape == (100, 100, 3)


def test_canvas_apply_marble_texture():
    canvas = Canvas(width=100, height=100, background=(20, 20, 30))
    canvas.draw_circle((0.5, 0.5), radius=0.4, color=(100, 150, 200), fill=True)
    canvas.apply_marble_texture(intensity=0.1, seed=7)
    img = canvas.get_rgb_image()
    assert img.size == (100, 100)
