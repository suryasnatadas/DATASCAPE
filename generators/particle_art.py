"""
DATASCAPE - Particle Art Engine
Renders a data-driven particle system: particles move under attraction,
repulsion and noise forces derived from the dataset, leaving luminous trails.
Pure mathematical simulation — no AI image models.
"""

from typing import Tuple
import numpy as np
from PIL import Image, ImageDraw

from core.data_signature import DataSignature
from core.artistic_mapper import VisualParameters
from rendering.canvas import Canvas
from .base_generator import BaseArtGenerator


class ParticleArtGenerator(BaseArtGenerator):
    """
    Generates particle-system artwork.

    A swarm of particles starts across the canvas and moves each frame under
    three forces:

      1. Attraction toward focal points derived from the data mean / clusters
      2. Repulsion between nearby particles (prevents clumping into one spot)
      3. Turbulent noise (driven by data volatility) that swirls the flow

    Each particle leaves a semi-transparent trail, so overlapping paths build
    up density and colour where particles linger — producing organic, nebulous
    compositions.

    Data signature mapping:
      - volatility  -> turbulence strength (how much the flow swirls)
      - entropy     -> particle count (richer data = denser swarm)
      - mean        -> focal attraction center
      - periodicity -> orbital vs. linear motion tendency
      - skewness    -> directional bias of particle movement
    """

    @property
    def name(self) -> str:
        return "Particle System"

    @property
    def category(self) -> str:
        return "abstract"

    @property
    def description(self) -> str:
        return "Data-driven particle swarm with attraction, repulsion and turbulence forces drawing luminous trails."

    def generate(
        self,
        signature: DataSignature,
        params: VisualParameters,
        width: int = 1200,
        height: int = 1200,
    ) -> Canvas:
        rng = np.random.default_rng(params.seed)
        canvas = Canvas(width=width, height=height, background=params.palette.background)

        # --- 1. Derive simulation parameters from the data signature ---------
        volatility = float(np.clip(signature.volatility, 0.0, 1.0))
        entropy = float(np.clip(signature.entropy, 0.0, 1.0))
        mean = float(np.clip(signature.mean, 0.0, 1.0))
        periodicity = float(np.clip(signature.periodicity, 0.0, 1.0))
        skewness = float(np.clip(signature.skewness, -1.0, 1.0))

        # Particle count driven by entropy (information richness -> density)
        n_particles = int(np.clip(params.density, 200, 1200))

        # Simulation length (frames)
        n_frames = int(np.clip(80 + periodicity * 120, 60, 200))

        # Forces
        turbulence = volatility * 0.02          # noise step size
        attraction_strength = 0.005 + mean * 0.01
        repulsion_radius = 0.08
        repulsion_strength = 0.015

        # Focal points: particles are attracted to these
        n_foci = int(np.clip(1 + periodicity * 3, 1, 4))
        foci = []
        for i in range(n_foci):
            angle = (i / float(n_foci)) * 2 * np.pi + skewness * np.pi
            radius = 0.25 + mean * 0.2
            fx = 0.5 + radius * np.cos(angle)
            fy = 0.5 + radius * np.sin(angle)
            foci.append((float(np.clip(fx, 0.1, 0.9)), float(np.clip(fy, 0.1, 0.9))))

        # --- 2. Initialize particles -----------------------------------------
        # Positions spread across canvas with slight clustering near foci
        pos = np.zeros((n_particles, 2), dtype=np.float64)
        for i in range(n_particles):
            if rng.random() < 0.4:
                # Cluster near a random focal point
                fx, fy = foci[int(rng.integers(0, n_foci))]
                pos[i] = [fx + rng.normal(0, 0.08), fy + rng.normal(0, 0.08)]
            else:
                pos[i] = [rng.uniform(0.02, 0.98), rng.uniform(0.02, 0.98)]
        pos = np.clip(pos, 0.0, 1.0)

        vel = np.zeros((n_particles, 2), dtype=np.float64)
        # Initial velocities with a slight directional bias from skewness
        angles = rng.uniform(0, 2 * np.pi, n_particles)
        speeds = rng.uniform(0.001, 0.005, n_particles)
        vel[:, 0] = np.cos(angles) * speeds + skewness * 0.001
        vel[:, 1] = np.sin(angles) * speeds

        # --- 3. Simulate and draw trails -------------------------------------
        # Colour cycles along the palette as the simulation progresses
        colour_offset = entropy
        alpha = params.alpha * 0.6  # trails are semi-transparent

        for frame in range(n_frames):
            frame_t = frame / float(max(n_frames - 1, 1))

            # --- forces ---
            accel = np.zeros_like(pos)

            # Attraction toward focal points
            for fx, fy in foci:
                diff = np.array([fx, fy]) - pos
                dist = np.linalg.norm(diff, axis=1, keepdims=True)
                dist = np.maximum(dist, 1e-4)
                falloff = 1.0 / (dist * 3.0 + 1.0)  # shape (n, 1)
                accel += (diff / dist) * attraction_strength * falloff

            # Repulsion between nearby particles (grid-free O(n^2) is fine for
            # the particle counts used here; keep it simple and readable)
            diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]  # (n, n, 2)
            dist = np.linalg.norm(diff, axis=2)
            np.fill_diagonal(dist, 1e-4)  # avoid self-repulsion
            repel_mask = dist < repulsion_radius
            if np.any(repel_mask):
                safe_dist = np.maximum(dist, 1e-4)
                repel_dir = diff / safe_dist[..., np.newaxis]
                repel_force = repel_dir * repel_mask[..., np.newaxis] * repulsion_strength
                accel += np.sum(repel_force, axis=1)

            # Turbulent noise (swirl) driven by volatility
            noise = rng.normal(0, 1, size=pos.shape)
            vortex_x = np.sin(pos[:, 1] * 10 + frame_t * np.pi)
            vortex_y = np.cos(pos[:, 0] * 10 + frame_t * np.pi)
            noise[:, 0] += vortex_x
            noise[:, 1] += vortex_y
            accel += noise * turbulence

            # --- integrate ---
            vel += accel
            # Damping so particles don't accelerate forever
            vel *= 0.85
            # Speed cap
            speed = np.linalg.norm(vel, axis=1, keepdims=True)
            speed = np.maximum(speed, 1e-4)
            vel = np.clip(vel / speed, -1, 1) * np.minimum(speed, 0.02)
            pos += vel
            pos = np.clip(pos, 0.0, 1.0)

            # --- draw this frame's positions as a trail layer ---
            # Sample colour from palette based on frame progress + entropy
            t_col = (frame_t * 0.6 + colour_offset * 0.4) % 1.0
            stroke = params.palette.sample_rgba(t_col, alpha=alpha)

            # Draw short segments from previous to current position for motion
            # We draw each particle as a small circle trail dot instead (cheap
            # and builds up density visually where particles linger).
            for i in range(n_particles):
                x, y = float(pos[i, 0]), float(pos[i, 1])
                # Vary dot size slightly per particle
                dot_r = rng.uniform(0.0005, 0.002)
                canvas.draw_circle((x, y), radius=dot_r, color=stroke, fill=True)

        # --- 4. Finishing touches --------------------------------------------
        canvas.apply_paper_grain(intensity=params.texture_grain, seed=params.seed)
        canvas.apply_vignette(strength=params.vignette_strength)

        return canvas


def generate_particle_system(
    signature: DataSignature,
    params: VisualParameters,
    width: int = 1200,
    height: int = 1200,
) -> Canvas:
    """Convenience function: render a data-driven particle system."""
    gen = ParticleArtGenerator()
    return gen.generate(signature, params, width=width, height=height)
