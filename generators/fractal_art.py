"""
DATASCAPE - Fractal Art Engine
Renders Mandelbrot and Julia set fractals parameterized by dataset signatures.
Pure mathematical computation — every pixel is derived from iterating
z = z^2 + c on the complex plane. No AI image models are involved.
"""

from typing import Literal
import numpy as np
from PIL import Image, ImageDraw

from core.data_signature import DataSignature
from core.artistic_mapper import VisualParameters
from rendering.canvas import Canvas
from .base_generator import BaseArtGenerator


class FractalArtGenerator(BaseArtGenerator):
    """
    Generates Mandelbrot and Julia set fractal artwork.

    The Mandelbrot set iterates z = z^2 + c for each point c on the complex
    plane, colouring pixels by how quickly the iteration escapes (diverges).
    The Julia set uses a fixed complex parameter c and iterates from each
    starting point z, producing related but distinct fractal structures.

    Data signature mapping:
      - mean      -> centre offset / zoom region of the complex plane
      - volatility -> iteration depth (detail level)
      - entropy   -> colour-cycle offset along the palette
      - skewness  -> Julia parameter shift (for Julia mode)
    """

    @property
    def name(self) -> str:
        return "Mathematical Fractal"

    @property
    def category(self) -> str:
        return "abstract"

    @property
    def description(self) -> str:
        return "Mandelbrot and Julia set fractals computed by iterating z = z^2 + c on the complex plane."

    def generate(
        self,
        signature: DataSignature,
        params: VisualParameters,
        width: int = 1200,
        height: int = 1200,
        fractal_type: Literal["mandelbrot", "julia"] = "mandelbrot",
    ) -> Canvas:
        rng = np.random.default_rng(params.seed)
        canvas = Canvas(width=width, height=height, background=params.palette.background)

        # --- 1. Derive fractal parameters from the data signature -----------
        # Iteration depth: more volatility -> more iterations -> finer detail
        max_iter = int(np.clip(60 + signature.volatility * 200, 40, 500))

        # Complex plane region, centred by data mean
        mean = float(np.clip(signature.mean, 0.0, 1.0))
        # Zoom level driven by volatility (higher volatility = deeper zoom)
        zoom = 1.0 + signature.volatility * 3.0
        # Pan offset across the complex plane driven by mean
        pan_x = (mean - 0.5) * 1.5
        pan_y = (mean - 0.5) * 1.0

        x_min, x_max = -2.0 / zoom + pan_x, 2.0 / zoom + pan_x
        y_min, y_max = -1.5 / zoom + pan_y, 1.5 / zoom + pan_y

        # Colour offset along the palette driven by entropy
        colour_offset = signature.entropy

        # Julia fixed parameter, shifted by skewness
        julia_cx = -0.7 + signature.skewness * 0.6
        julia_cy = 0.27015 + signature.skewness * 0.4

        # --- 2. Build the complex grid --------------------------------------
        re = np.linspace(x_min, x_max, width)
        im = np.linspace(y_min, y_max, height)
        # C has shape (height, width)
        C = re[np.newaxis, :] + 1j * im[:, np.newaxis]

        if fractal_type == "julia":
            Z = C.copy()  # each pixel is a starting point z0
            c = julia_cx + 1j * julia_cy  # fixed parameter
        else:
            Z = np.zeros_like(C)  # z0 = 0 for Mandelbrot
            c = C  # c varies per pixel

        # --- 3. Iterate z = z^2 + c, tracking escape iteration --------------
        escape_iter = np.zeros(C.shape, dtype=np.int32)
        mask = np.ones(C.shape, dtype=bool)  # points not yet escaped

        c_is_scalar = np.isscalar(c)
        for i in range(max_iter):
            if c_is_scalar:
                Z[mask] = Z[mask] ** 2 + c
            else:
                Z[mask] = Z[mask] ** 2 + c[mask]
            # Points that just escaped this iteration
            escaped = mask & (np.abs(Z) > 2.0)
            escape_iter[escaped] = i
            mask[escaped] = False

        # Points that never escaped are "inside" the set
        inside = mask

        # --- 4. Normalize escape counts to [0, 1] for colour sampling -------
        norm = np.zeros(C.shape, dtype=np.float32)
        max_escaped = int(np.max(escape_iter)) if np.any(~inside) else 1
        if max_escaped > 0:
            norm[~inside] = escape_iter[~inside] / float(max_escaped)
        # Inside points get a fixed value so they render as the darkest band
        norm[inside] = 0.0

        # --- 5. Colourise using the palette gradient ------------------------
        # Shift the sampled position by the data-driven colour offset
        t = np.clip(norm + colour_offset, 0.0, 1.0)

        # Vectorized palette sampling: build a LUT then index
        lut_size = 512
        lut_t = np.linspace(0.0, 1.0, lut_size)
        lut_rgb = np.array(
            [params.palette.sample_gradient(float(v)) for v in lut_t],
            dtype=np.uint8,
        )
        lut_indices = np.clip((t * (lut_size - 1)).astype(np.int32), 0, lut_size - 1)
        rgb = lut_rgb[lut_indices]

        # Build RGBA array
        alpha_channel = np.where(inside, 0, int(round(np.clip(params.alpha, 0.0, 1.0) * 255))).astype(np.uint8)
        rgba = np.dstack([rgb, alpha_channel])

        canvas.image = Image.fromarray(rgba, "RGBA")
        canvas.draw = ImageDraw.Draw(canvas.image, "RGBA")

        # --- 6. Finishing touches -------------------------------------------
        canvas.apply_paper_grain(intensity=params.texture_grain, seed=params.seed)
        canvas.apply_vignette(strength=params.vignette_strength)

        return canvas


def generate_mandelbrot(
    signature: DataSignature,
    params: VisualParameters,
    width: int = 1200,
    height: int = 1200,
) -> Canvas:
    """Convenience function: render a Mandelbrot fractal."""
    gen = FractalArtGenerator()
    return gen.generate(signature, params, width=width, height=height, fractal_type="mandelbrot")


def generate_julia(
    signature: DataSignature,
    params: VisualParameters,
    width: int = 1200,
    height: int = 1200,
) -> Canvas:
    """Convenience function: render a Julia set fractal."""
    gen = FractalArtGenerator()
    return gen.generate(signature, params, width=width, height=height, fractal_type="julia")
