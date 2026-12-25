"""
DATASCAPE - High-Performance Normalized Canvas Engine
Provides resolution-independent drawing in [0.0, 1.0] coordinate space,
multi-layer alpha compositing, blending modes, and procedural paper grain shaders.
"""

from pathlib import Path
from typing import Tuple, List, Optional, Union, Dict, Any
import math
import numpy as np
from PIL import Image, ImageDraw

from rendering.texture_engine import perlin_noise, marble_texture

RGB = Tuple[int, int, int]
RGBA = Tuple[int, int, int, int]
Point2D = Tuple[float, float]


def _rgba_to_svg(color: Union[RGB, RGBA]) -> str:
    """Convert an RGB/RGBA tuple to an SVG fill/stroke colour string."""
    if len(color) == 4:
        r, g, b, a = color
        return f"rgba({r},{g},{b},{a / 255.0:.3f})"
    r, g, b = color
    return f"rgb({r},{g},{b})"


class Canvas:
    """
    Resolution-independent parametric rendering canvas.
    All drawing commands accept coordinates normalized to [0.0, 1.0].
    """

    def __init__(self, width: int = 1200, height: int = 1200, background: RGB = (14, 15, 18)):
        self.width = width
        self.height = height
        self.background_rgb = background

        # Primary drawing image (RGBA)
        self.image = Image.new("RGBA", (width, height), (*background, 255))
        self.draw = ImageDraw.Draw(self.image, "RGBA")

        # Optional vector-command recording for SVG export.
        # Disabled by default to avoid overhead on generators that issue
        # thousands of draw calls (e.g. strange attractors render via a
        # density grid rather than individual paths).
        self.record_vector: bool = False
        self.svg_commands: List[Dict[str, Any]] = []

    def to_pixel(self, pt: Point2D) -> Tuple[float, float]:
        """Convert normalized (u, v) in [0, 1] to pixel coordinates."""
        u, v = pt
        return (u * self.width, v * self.height)

    def draw_line(
        self,
        p1: Point2D,
        p2: Point2D,
        color: Union[RGB, RGBA],
        width: float = 1.0
    ):
        """Draw an anti-aliased line between two normalized points."""
        x1, y1 = self.to_pixel(p1)
        x2, y2 = self.to_pixel(p2)

        rgba = color if len(color) == 4 else (*color, 255)
        # Scale line width by resolution (base 1000px)
        scaled_w = max(1, int(round(width * (self.width / 1000.0))))

        self.draw.line([(x1, y1), (x2, y2)], fill=rgba, width=scaled_w)

        if self.record_vector:
            self.svg_commands.append(
                {
                    "kind": "line",
                    "points": [(x1, y1), (x2, y2)],
                    "color": rgba,
                    "width": scaled_w,
                }
            )

    def draw_path(
        self,
        points: List[Point2D],
        color: Union[RGB, RGBA],
        width: float = 1.0
    ):
        """Draw continuous polyline through normalized points."""
        if len(points) < 2:
            return
        px_points = [self.to_pixel(pt) for pt in points]
        rgba = color if len(color) == 4 else (*color, 255)
        scaled_w = max(1, int(round(width * (self.width / 1000.0))))
        self.draw.line(px_points, fill=rgba, width=scaled_w, joint="curve")

        if self.record_vector:
            self.svg_commands.append(
                {
                    "kind": "path",
                    "points": px_points,
                    "color": rgba,
                    "width": scaled_w,
                }
            )

    def draw_circle(
        self,
        center: Point2D,
        radius: float,
        color: Union[RGB, RGBA],
        fill: bool = True,
        outline_width: float = 1.0
    ):
        """Draw circle where radius is in normalized canvas units."""
        cx, cy = self.to_pixel(center)
        rx = radius * self.width
        ry = radius * self.height
        bbox = [cx - rx, cy - ry, cx + rx, cy + ry]

        rgba = color if len(color) == 4 else (*color, 255)
        if fill:
            self.draw.ellipse(bbox, fill=rgba)
        else:
            scaled_w = max(1, int(round(outline_width * (self.width / 1000.0))))
            self.draw.ellipse(bbox, outline=rgba, width=scaled_w)

        if self.record_vector:
            self.svg_commands.append(
                {
                    "kind": "circle",
                    "center": (cx, cy),
                    "radius": rx,
                    "color": rgba,
                    "fill": fill,
                    "width": max(
                        1, int(round(outline_width * (self.width / 1000.0)))
                    ),
                }
            )

    def draw_polygon(
        self,
        vertices: List[Point2D],
        fill_color: Optional[Union[RGB, RGBA]] = None,
        outline_color: Optional[Union[RGB, RGBA]] = None,
        outline_width: float = 1.0
    ):
        """Draw polygon from normalized vertices."""
        if len(vertices) < 3:
            return
        px_verts = [self.to_pixel(v) for v in vertices]
        fill_rgba = (*fill_color, 255) if fill_color and len(fill_color) == 3 else fill_color
        out_rgba = (*outline_color, 255) if outline_color and len(outline_color) == 3 else outline_color
        scaled_w = max(1, int(round(outline_width * (self.width / 1000.0))))

        self.draw.polygon(px_verts, fill=fill_rgba, outline=out_rgba, width=scaled_w)

        if self.record_vector:
            self.svg_commands.append(
                {
                    "kind": "polygon",
                    "points": px_verts,
                    "fill_color": fill_rgba,
                    "outline_color": out_rgba,
                    "width": scaled_w,
                }
            )

    def blend_layer(
        self,
        overlay_canvas: "Canvas",
        mode: str = "normal",
        opacity: float = 1.0
    ):
        """
        Blend another Canvas onto this one using custom blending modes:
        'normal', 'additive', 'multiply', 'screen'.
        """
        if overlay_canvas.width != self.width or overlay_canvas.height != self.height:
            raise ValueError("Canvas dimensions must match for blending")

        if mode == "normal":
            if opacity < 1.0:
                # Modulate overlay alpha
                over_img = overlay_canvas.image.copy()
                r, g, b, a = over_img.split()
                a = a.point(lambda p: int(p * opacity))
                over_img.putalpha(a)
                self.image.alpha_composite(over_img)
            else:
                self.image.alpha_composite(overlay_canvas.image)
            return

        # Array-based blending for advanced optical modes
        base_arr = np.array(self.image, dtype=np.float32) / 255.0
        over_arr = np.array(overlay_canvas.image, dtype=np.float32) / 255.0

        base_rgb = base_arr[..., :3]
        over_rgb = over_arr[..., :3]
        over_alpha = (over_arr[..., 3:4] * opacity)

        if mode == "additive" or mode == "screen":
            # Additive glow
            blended_rgb = np.clip(base_rgb + over_rgb * over_alpha, 0.0, 1.0)
        elif mode == "multiply":
            # Ink absorption
            blended_rgb = base_rgb * (1.0 - over_alpha) + (base_rgb * over_rgb) * over_alpha
        else:
            blended_rgb = base_rgb * (1.0 - over_alpha) + over_rgb * over_alpha

        blended_arr = np.dstack([blended_rgb, base_arr[..., 3:4]])
        blended_uint8 = (blended_arr * 255.0).astype(np.uint8)
        self.image = Image.fromarray(blended_uint8, "RGBA")
        self.draw = ImageDraw.Draw(self.image, "RGBA")

    def apply_paper_grain(self, intensity: float = 0.04, seed: int = 42):
        """
        Adds authentic micro-texture paper grain.
        Transforms clean sterile digital pixels into an organic tactile print substrate.
        """
        if intensity <= 0.0:
            return

        rng = np.random.default_rng(seed)
        # Generate fine Gaussian grain
        grain = rng.normal(loc=0.0, scale=intensity * 255.0, size=(self.height, self.width, 1))

        arr = np.array(self.image, dtype=np.float32)
        # Apply grain to RGB channels only
        arr[..., :3] = np.clip(arr[..., :3] + grain, 0.0, 255.0)

        self.image = Image.fromarray(arr.astype(np.uint8), "RGBA")
        self.draw = ImageDraw.Draw(self.image, "RGBA")

    def apply_vignette(self, strength: float = 0.35):
        """Subtly darkens edges to focus attention toward the composition center."""
        if strength <= 0.0:
            return

        y = np.linspace(-1.0, 1.0, self.height)
        x = np.linspace(-1.0, 1.0, self.width)
        xx, yy = np.meshgrid(x, y)
        # Radial distance from center
        radius = np.sqrt(xx ** 2 + yy ** 2)
        vignette_mask = 1.0 - np.clip((radius - 0.4) / 0.8, 0.0, 1.0) * strength
        vignette_mask = np.dstack([vignette_mask] * 3 + [np.ones_like(vignette_mask)])

        arr = np.array(self.image, dtype=np.float32)
        arr[..., :3] = arr[..., :3] * vignette_mask[..., :3]

        self.image = Image.fromarray(arr.astype(np.uint8), "RGBA")
        self.draw = ImageDraw.Draw(self.image, "RGBA")

    def apply_perlin_texture(
        self,
        intensity: float = 0.1,
        scale: float = 50.0,
        octaves: int = 4,
        seed: int = 42,
    ):
        """
        Layer Perlin-style noise over the canvas to add organic grain and
        surface variation. Operates on the RGB channels.
        """
        if intensity <= 0.0:
            return

        noise = perlin_noise(
            self.width, self.height,
            scale=scale, octaves=octaves, seed=seed,
        )
        self._blend_luminance(noise, intensity)

    def apply_marble_texture(
        self,
        intensity: float = 0.1,
        frequency: float = 4.0,
        seed: int = 42,
    ):
        """
        Layer a flowing marble texture over the canvas, adding organic stone-like
        bands. Operates on the RGB channels.
        """
        if intensity <= 0.0:
            return

        marble = marble_texture(
            self.width, self.height,
            frequency=frequency, seed=seed,
        )
        self._blend_luminance(marble, intensity)

    def _blend_luminance(self, texture: np.ndarray, intensity: float):
        """Blend a [0,1] luminance texture onto the canvas RGB channels."""
        texture_resized = np.asarray(texture, dtype=np.float32)
        if texture_resized.shape != (self.height, self.width):
            texture_resized = np.array(
                Image.fromarray((texture_resized * 255).astype(np.uint8))
                .resize((self.width, self.height), Image.BILINEAR),
                dtype=np.float32,
            ) / 255.0

        arr = np.array(self.image, dtype=np.float32)
        # Texture lightens (screen-like) the image: add luminance proportionally
        blend = texture_resized[..., np.newaxis] * intensity
        arr[..., :3] = np.clip(arr[..., :3] * (1.0 + blend), 0.0, 255.0)

        self.image = Image.fromarray(arr.astype(np.uint8), "RGBA")
        self.draw = ImageDraw.Draw(self.image, "RGBA")

    def get_rgb_image(self) -> Image.Image:
        """Return PIL RGB image (flattening transparent alpha against background)."""
        background = Image.new("RGB", (self.width, self.height), self.background_rgb)
        background.paste(self.image, mask=self.image.split()[3])
        return background

    def save(self, filepath: str, quality: int = 95):
        """Save image to disk in high quality."""
        rgb_img = self.get_rgb_image()
        rgb_img.save(filepath, quality=quality)

    def enable_vector_recording(self, enabled: bool = True):
        """Turn vector-command recording on or off for SVG export."""
        self.record_vector = enabled
        if enabled:
            self.svg_commands = []

    def export_svg(self, filepath: str) -> str:
        """
        Export the recorded vector commands as an SVG file.

        Only drawing commands issued while `record_vector` was enabled are
        included. Generators that render via density grids (e.g. strange
        attractors) will produce little or no vector output unless they
        explicitly record commands.

        Returns the output file path.
        """
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        lines: List[str] = []
        lines.append(f'<svg width="{self.width}" height="{self.height}"')
        lines.append(' xmlns="http://www.w3.org/2000/svg"')
        lines.append(
            f' viewBox="0 0 {self.width} {self.height}">'
        )
        lines.append(
            f'<rect width="{self.width}" height="{self.height}" '
            f'fill="rgb({self.background_rgb[0]},{self.background_rgb[1]},'
            f'{self.background_rgb[2]})" />'
        )

        for cmd in self.svg_commands:
            if cmd["kind"] == "line":
                color_svg = _rgba_to_svg(cmd["color"])
                (x1, y1), (x2, y2) = cmd["points"]
                lines.append(
                    f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                    f'stroke="{color_svg}" stroke-width="{cmd["width"]:.2f}" '
                    f'stroke-linecap="round" />'
                )
            elif cmd["kind"] == "path":
                color_svg = _rgba_to_svg(cmd["color"])
                pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in cmd["points"])
                lines.append(
                    f'<path d="M {pts}" fill="none" stroke="{color_svg}" '
                    f'stroke-width="{cmd["width"]:.2f}" stroke-linecap="round" '
                    f'stroke-linejoin="round" />'
                )
            elif cmd["kind"] == "circle":
                color_svg = _rgba_to_svg(cmd["color"])
                cx, cy = cmd["center"]
                r = cmd["radius"]
                if cmd["fill"]:
                    lines.append(
                        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" '
                        f'fill="{color_svg}" />'
                    )
                else:
                    lines.append(
                        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" '
                        f'fill="none" stroke="{color_svg}" '
                        f'stroke-width="{cmd["width"]:.2f}" />'
                    )
            elif cmd["kind"] == "polygon":
                pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in cmd["points"])
                fill_svg = (
                    _rgba_to_svg(cmd["fill_color"])
                    if cmd["fill_color"] is not None
                    else "none"
                )
                stroke_svg = (
                    _rgba_to_svg(cmd["outline_color"])
                    if cmd["outline_color"] is not None
                    else "none"
                )
                lines.append(
                    f'<polygon points="{pts}" fill="{fill_svg}" '
                    f'stroke="{stroke_svg}" stroke-width="{cmd["width"]:.2f}" />'
                )

        lines.append("</svg>")

        path.write_text("\n".join(lines), encoding="utf-8")
        return str(path)
