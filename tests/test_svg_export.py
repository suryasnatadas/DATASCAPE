"""
Unit tests for DATASCAPE SVG export on Canvas.
"""

import tempfile
import xml.etree.ElementTree as ET

from rendering.canvas import Canvas


def test_svg_export_basic():
    canvas = Canvas(width=400, height=400, background=(10, 10, 10))
    canvas.enable_vector_recording(True)
    canvas.draw_line((0.1, 0.1), (0.9, 0.9), color=(255, 100, 50), width=2.0)
    canvas.draw_path(
        [(0.2, 0.3), (0.5, 0.7), (0.8, 0.5)], color=(100, 200, 100), width=1.5
    )
    canvas.draw_circle((0.5, 0.5), radius=0.2, color=(50, 150, 255, 128), fill=True)
    canvas.draw_polygon(
        [(0.3, 0.3), (0.5, 0.2), (0.4, 0.6)],
        fill_color=(200, 100, 200, 80),
        outline_color=(255, 255, 255),
        outline_width=1.0,
    )

    with tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as f:
        out_path = f.name

    try:
        result = canvas.export_svg(out_path)
        assert result == out_path

        with open(out_path, "r", encoding="utf-8") as f:
            content = f.read()

        assert "<svg" in content
        assert "</svg>" in content
        assert 'width="400"' in content and 'height="400"' in content
        assert "<line" in content
        assert "<path" in content
        assert "<circle" in content
        assert "<polygon" in content

        # Verify it parses as valid XML
        ET.parse(out_path)
    finally:
        import os

        os.unlink(out_path)


def test_svg_recording_disabled_by_default():
    canvas = Canvas(width=200, height=200, background=(10, 10, 10))
    canvas.draw_line((0.1, 0.1), (0.9, 0.9), color=(255, 100, 50), width=2.0)
    # No commands recorded unless recording is enabled
    assert canvas.svg_commands == []
    assert canvas.record_vector is False
