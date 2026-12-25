"""
DATASCAPE - Reaction-Diffusion Engine
Renders Gray-Scott reaction-diffusion patterns: organic cellular textures of
spots, stripes, and labyrinths emerging from two reacting chemical species.
Pure mathematical simulation — no AI image models.

The Gray-Scott model simulates two chemical species U and V that diffuse and
react:

    ∂U/∂t = D_u * ∇²U  - U*V² + F*(1 - U)
    ∂V/∂t = D_v * ∇²V  + U*V² - (F + k)*V

U is fed at rate F, V is consumed/killed at rate k. When U and V collide,
V catalyzes its own production from U (the reaction term U*V²), producing
self-organising spots, stripes, or maze-like structures depending on the
feed/kill balance.

Data signature mapping:
  - mean      -> feed rate F (controls how much U is replenished)
  - volatility -> kill rate k (controls how fast V dies off)
  - entropy   -> pattern complexity / simulation duration
  - periodicity -> diffusion balance between U and V
  - skewness   -> initial-condition asymmetry
"""

from typing import Tuple
import numpy as np
from PIL import Image, ImageDraw

from core.data_signature import DataSignature
from core.artistic_mapper import VisualParameters
from rendering.canvas import Canvas
from .base_generator import BaseArtGenerator


class ReactionDiffusionGenerator(BaseArtGenerator):
    """
    Generates Gray-Scott reaction-diffusion artwork.

    The simulation runs on a 2D grid. Each iteration applies the Laplacian
    (diffusion via a 5-point stencil) and the reaction kinetics, then clamps
    values to [0, 1]. The final U field is colourised through the palette.
    """

    @property
    def name(self) -> str:
        return "Reaction-Diffusion"

    @property
    def category(self) -> str:
        return "abstract"

    @property
    def description(self) -> str:
        return "Organic cellular patterns of spots, stripes, and labyrinths from the Gray-Scott reaction-diffusion system."

    def generate(
        self,
        signature: DataSignature,
        params: VisualParameters,
        width: int = 1200,
        height: int = 1200,
    ) -> Canvas:
        rng = np.random.default_rng(params.seed)
        canvas = Canvas(width=width, height=height, background=params.palette.background)

        # --- 1. Derive reaction-diffusion parameters from the data signature --
        mean = float(np.clip(signature.mean, 0.0, 1.0))
        volatility = float(np.clip(signature.volatility, 0.0, 1.0))
        entropy = float(np.clip(signature.entropy, 0.0, 1.0))
        periodicity = float(np.clip(signature.periodicity, 0.0, 1.0))
        skewness = float(np.clip(signature.skewness, -1.0, 1.0))

        # Feed rate F: typical Gray-Scott range ~0.01 - 0.06
        # Higher mean -> more U replenishment -> more sustained patterns
        feed = 0.02 + mean * 0.04

        # Kill rate k: typical range ~0.04 - 0.07
        # Higher volatility -> faster V decay -> sparser, sharper structures
        kill = 0.05 + volatility * 0.03

        # Diffusion coefficients
        # D_u typically slightly higher than D_v for pattern formation
        du = 0.16 + periodicity * 0.08
        dv = 0.08 + periodicity * 0.04

        # Simulation length driven by entropy (richer data -> more iterations)
        n_steps = int(np.clip(2000 + entropy * 6000, 1000, 8000))

        # --- 2. Initialise the U and V fields --------------------------------
        # Simulation grid (smaller than output canvas for speed, then scaled up)
        grid_w = min(width, 400)
        grid_h = min(height, 400)

        U = np.ones((grid_h, grid_w), dtype=np.float64)
        V = np.zeros((grid_h, grid_w), dtype=np.float64)

        # Seed a central perturbation with asymmetry from skewness
        cx, cy = grid_w // 2, grid_h // 2
        r = min(grid_w, grid_h) // 6
        yy, xx = np.ogrid[:grid_h, :grid_w]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        mask = dist < r

        # Base perturbation
        U[mask] = 0.5
        V[mask] = 0.25

        # Add noise for asymmetry / seed variation
        noise = rng.normal(0, 0.05, size=(grid_h, grid_w))
        U += noise * skewness * 0.3
        V += noise * abs(skewness) * 0.2
        U = np.clip(U, 0.0, 1.0)
        V = np.clip(V, 0.0, 1.0)

        # --- 3. Time-step loop: diffusion + reaction -------------------------
        dt = 1.0

        # Precompute Laplacian weight coefficients
        inv_dx2 = 1.0  # unit grid spacing

        for _ in range(n_steps):
            # 5-point stencil Laplacian (neighbour average - centre)
            lap_U = (
                np.roll(U, 1, axis=0) + np.roll(U, -1, axis=0)
                + np.roll(U, 1, axis=1) + np.roll(U, -1, axis=1)
                - 4.0 * U
            ) * inv_dx2
            lap_V = (
                np.roll(V, 1, axis=0) + np.roll(V, -1, axis=0)
                + np.roll(V, 1, axis=1) + np.roll(V, -1, axis=1)
                - 4.0 * V
            ) * inv_dx2

            # Reaction term: U * V^2
            uv2 = U * V * V

            # Update equations (Euler forward step)
            U_new = U + dt * (du * lap_U - uv2 + feed * (1.0 - U))
            V_new = V + dt * (dv * lap_V + uv2 - (feed + kill) * V)

            U = np.clip(U_new, 0.0, 1.0)
            V = np.clip(V_new, 0.0, 1.0)

        # --- 4. Colourise the final V field (the "product" species) ----------
        # V highlights the reaction fronts -> spots/stripes/labyrinths
        field = V

        # Normalise to [0, 1] for palette sampling
        f_min, f_max = float(np.min(field)), float(np.max(field))
        if f_max > f_min:
            norm = (field - f_min) / (f_max - f_min)
        else:
            norm = np.zeros_like(field)

        # Apply the data-driven colour offset from entropy
        colour_offset = entropy
        t = np.clip(norm + colour_offset * 0.3, 0.0, 1.0)

        # Build a colour lookup table from the palette
        lut_size = 512
        lut_t = np.linspace(0.0, 1.0, lut_size)
        lut_rgb = np.array(
            [params.palette.sample_gradient(float(v)) for v in lut_t],
            dtype=np.uint8,
        )
        lut_indices = np.clip((t * (lut_size - 1)).astype(np.int32), 0, lut_size - 1)
        rgb = lut_rgb[lut_indices]

        # Build RGBA array
        alpha_channel = np.full((grid_h, grid_w), 255, dtype=np.uint8)
        rgba = np.dstack([rgb, alpha_channel])

        # Scale the simulation grid up to the requested canvas size
        sim_img = Image.fromarray(rgba, "RGBA")
        sim_img = sim_img.resize((width, height), Image.BILINEAR)

        canvas.image = sim_img
        canvas.draw = ImageDraw.Draw(canvas.image, "RGBA")

        # --- 5. Finishing touches --------------------------------------------
        canvas.apply_paper_grain(intensity=params.texture_grain, seed=params.seed)
        canvas.apply_vignette(strength=params.vignette_strength)

        return canvas


def generate_reaction_diffusion(
    signature: DataSignature,
    params: VisualParameters,
    width: int = 1200,
    height: int = 1200,
) -> Canvas:
    """Convenience function: render a Gray-Scott reaction-diffusion pattern."""
    gen = ReactionDiffusionGenerator()
    return gen.generate(signature, params, width=width, height=height)
