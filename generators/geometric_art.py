"""
DATASCAPE - Geometric Art Engine
Renders parametric harmonograph / spirograph patterns: intricate rosettes and
guilloché compositions derived from the superposition of rotating vectors.
Pure mathematical computation — no AI image models.
"""

import numpy as np

from core.data_signature import DataSignature
from core.artistic_mapper import VisualParameters
from rendering.canvas import Canvas
from .base_generator import BaseArtGenerator


class GeometricArtGenerator(BaseArtGenerator):
    """
    Generates harmonograph-style geometric artwork.

    A harmonograph is a mechanical device that uses pendulums to draw
    intricate curves. Mathematically, each point (x, y) is the sum of two
    perpendicular damped harmonic oscillations:

        x(t) = A1 * sin(f1*t + p1) * e^(-d1*t) + A2 * sin(f2*t + p2) * e^(-d2*t)
        y(t) = B1 * sin(g1*t + q1) * e^(-e1*t) + B2 * sin(g2*t + q2) * e^(-e2*t)

    Varying the frequencies, phases, amplitudes and damping produces rosettes,
    spirographs, ellipses and chaotic looping figures.

    Data signature mapping:
      - volatility  -> frequency complexity (more oscillators / richer curves)
      - entropy     -> colour cycling rate along the palette
      - periodicity -> damping (higher periodicity = longer sustained curves)
      - skewness    -> phase asymmetry between x and y axes
      - mean        -> overall rotation / scale of the figure
    """

    @property
    def name(self) -> str:
        return "Geometric Harmonograph"

    @property
    def category(self) -> str:
        return "abstract"

    @property
    def description(self) -> str:
        return "Intricate rosette and spirograph patterns from damped harmonic oscillation superposition."

    def generate(
        self,
        signature: DataSignature,
        params: VisualParameters,
        width: int = 1200,
        height: int = 1200,
    ) -> Canvas:
        rng = np.random.default_rng(params.seed)
        canvas = Canvas(width=width, height=height, background=params.palette.background)

        # --- 1. Derive harmonic parameters from the data signature -----------
        mean = float(np.clip(signature.mean, 0.0, 1.0))
        volatility = float(np.clip(signature.volatility, 0.0, 1.0))
        entropy = float(np.clip(signature.entropy, 0.0, 1.0))
        periodicity = float(np.clip(signature.periodicity, 0.0, 1.0))
        skewness = float(np.clip(signature.skewness, -1.0, 1.0))

        # Base oscillation frequencies (integers give closed, symmetric curves)
        base_freqs = [1.0, 2.0, 3.0, 5.0, 8.0]
        n_oscillators = int(np.clip(2 + volatility * 3, 2, 5))

        # Frequencies jittered by data volatility for organic variation
        freqs_x = [base_freqs[i] + rng.uniform(-0.25, 0.25) for i in range(n_oscillators)]
        freqs_y = [base_freqs[i] + rng.uniform(-0.25, 0.25) for i in range(n_oscillators)]

        # Damping: higher periodicity -> slower decay -> longer, more sustained lines
        decay = 0.15 + (1.0 - periodicity) * 0.85
        decays_x = [decay * rng.uniform(0.5, 1.5) for _ in range(n_oscillators)]
        decays_y = [decay * rng.uniform(0.5, 1.5) for _ in range(n_oscillators)]

        # Amplitudes — keep figure within canvas
        amplitude = 0.42
        amps_x = [amplitude / n_oscillators] * n_oscillators
        amps_y = [amplitude / n_oscillators] * n_oscillators

        # Phases driven by skewness for x/y asymmetry
        phases_x = [i * np.pi / n_oscillators + skewness * 0.5 for i in range(n_oscillators)]
        phases_y = [i * np.pi / n_oscillators - skewness * 0.5 for i in range(n_oscillators)]

        # --- 2. Sample the parametric curve ----------------------------------
        # Total duration long enough for damped oscillations to settle
        duration = 4.0 * np.pi * max(freqs_x + freqs_y)
        n_points = int(np.clip(params.density, 400, 4000))
        t = np.linspace(0.0, duration, n_points)

        x = np.zeros(n_points)
        y = np.zeros(n_points)
        for i in range(n_oscillators):
            x += amps_x[i] * np.sin(freqs_x[i] * t + phases_x[i]) * np.exp(-decays_x[i] * t)
            y += amps_y[i] * np.sin(freqs_y[i] * t + phases_y[i]) * np.exp(-decays_y[i] * t)

        # Normalize to [0, 1] canvas space with a margin
        cx, cy = 0.5 + (mean - 0.5) * 0.1, 0.5 + (mean - 0.5) * 0.1
        x_min, x_max = float(np.min(x)), float(np.max(x))
        y_min, y_max = float(np.min(y)), float(np.max(y))
        x_range = max(x_max - x_min, 1e-4)
        y_range = max(y_max - y_min, 1e-4)

        xn = cx + (x - x_min) / x_range * 0.8
        yn = cy + (y - y_min) / y_range * 0.8

        # --- 3. Render the curve as layered, colour-cycled strokes -----------
        colour_offset = entropy
        segment_len = max(2, n_points // 120)  # draw in ~120 segments for colour variation

        for start in range(0, n_points - 1, segment_len):
            end = min(start + segment_len, n_points - 1)
            pts = list(zip(xn[start:end + 1], yn[start:end + 1]))
            if len(pts) < 2:
                continue

            # Colour cycles along the curve position + data entropy
            t_col = (start / float(n_points) * 0.7 + colour_offset * 0.3) % 1.0
            stroke = params.palette.sample_rgba(t_col, alpha=params.alpha * 0.9)
            width_px = params.line_width * (0.6 + 0.4 * np.sin(start / float(n_points) * np.pi * 4))

            canvas.draw_path(pts, color=stroke, width=width_px)

        # --- 4. Finishing touches --------------------------------------------
        canvas.apply_paper_grain(intensity=params.texture_grain, seed=params.seed)
        canvas.apply_vignette(strength=params.vignette_strength)

        return canvas


def generate_geometric(
    signature: DataSignature,
    params: VisualParameters,
    width: int = 1200,
    height: int = 1200,
) -> Canvas:
    """Convenience function: render a geometric harmonograph pattern."""
    gen = GeometricArtGenerator()
    return gen.generate(signature, params, width=width, height=height)
