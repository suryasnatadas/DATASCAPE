"""
DATASCAPE - Algorithmic Portrait Generator
Constructs procedural geometric facial topologies and topographic contour portraits
purely through mathematical coordinates and anatomical spline equations.
"""

from typing import List, Tuple, Optional
import numpy as np

from core.data_signature import DataSignature
from core.artistic_mapper import VisualParameters
from core.generator_config import GeneratorConfig, GeneratorOutput, canvas_to_output, config_to_visual_parameters
from rendering.canvas import Canvas
from .base_generator import BaseArtGenerator


class PortraitGenerator(BaseArtGenerator):
    """Generates procedural mathematical portraits sculpted by data signatures."""

    @property
    def name(self) -> str:
        return "Algorithmic Geometric Portrait"

    @property
    def category(self) -> str:
        return "portrait"

    @property
    def description(self) -> str:
        return "Procedural facial geometry, topographic contour scans, and architectural facets driven by data proportions."

    def generate(
        self,
        signature: DataSignature,
        params: VisualParameters,
        width: int = 1200,
        height: int = 1200
    ) -> Canvas:
        rng = np.random.default_rng(params.seed)
        canvas = Canvas(width=width, height=height, background=params.palette.background)

        # 1. Proportional parameters shaped by data
        cx, cy = 0.5, 0.48
        # Face width and height modulated by data metrics
        face_w = float(np.clip(0.24 + signature.std * 0.12, 0.20, 0.32))
        face_h = float(np.clip(0.32 + signature.mean * 0.10, 0.28, 0.40))
        jaw_taper = float(np.clip(0.55 + signature.variance * 0.8, 0.45, 0.85))
        brow_y = cy - face_h * 0.22
        eye_y = cy - face_h * 0.10
        nose_y = cy + face_h * 0.12
        mouth_y = cy + face_h * 0.28
        chin_y = cy + face_h * 0.50

        eye_spacing = float(np.clip(face_w * 0.45 + signature.skewness * 0.04, face_w * 0.35, face_w * 0.55))

        series = signature.primary_series
        series_len = len(series)

        # 2. Celestial / Radiance Halo behind head
        halo_radius = face_h * 0.85
        num_halo_rings = int(3 + signature.periodicity * 5)
        for r_step in range(num_halo_rings, 0, -1):
            r = halo_radius * (0.8 + r_step * 0.15)
            h_col = params.palette.sample_rgba(0.2 + r_step * 0.15, alpha=0.08)
            canvas.draw_circle((cx, cy), radius=r, color=h_col, fill=False, outline_width=1.5)

        # 3. Topographic Facial Contour Scanlines (Iso-curve slicing)
        # Renders the face as a 3D topographic sculpture using data-warped horizontal scanlines
        num_scanlines = int(np.clip(params.density // 18, 50, 160))
        y_scanlines = np.linspace(cy - face_h * 0.55, chin_y + 0.08, num_scanlines)

        for line_idx, y in enumerate(y_scanlines):
            # Calculate horizontal facial span at altitude y
            rel_y = (y - cy) / face_h  # -0.55 (top of skull) to +0.50 (chin)

            if rel_y < -0.2:
                # Cranial dome (semi-ellipse)
                norm_h = (-rel_y - 0.2) / 0.35
                span = face_w * np.sqrt(max(0.01, 1.0 - norm_h ** 2))
            elif rel_y < 0.1:
                # Cheeks and temple width
                span = face_w
            else:
                # Jawline tapering down to chin
                t_jaw = (rel_y - 0.1) / 0.40
                span = face_w * (1.0 - t_jaw * (1.0 - jaw_taper))

            if span <= 0.01:
                continue

            # Build continuous curved scanline across this horizontal slice
            slice_res = 80
            xs = np.linspace(cx - span, cx + span, slice_res)
            curve_pts: List[Tuple[float, float]] = []

            for x in xs:
                # Normalized distance from center axis [-1, 1]
                u = (x - cx) / span
                # Curvature displacement: face bulges forward toward center axis
                z_depth = np.sqrt(max(0.0, 1.0 - u ** 2))

                # Feature sculpting:
                # Brow bump
                if abs(y - brow_y) < 0.025:
                    z_depth += 0.25 * (1.0 - abs(u) * 1.5) if abs(u) < 0.6 else 0
                # Nose ridge protrusion
                if abs(y - nose_y) < 0.06 and abs(u) < 0.25:
                    z_depth += 0.45 * (1.0 - abs(u) / 0.25)
                # Mouth protrusion
                if abs(y - mouth_y) < 0.035 and abs(u) < 0.35:
                    z_depth += 0.20 * (1.0 - abs(u) / 0.35)

                # Data-driven turbulence perturbation
                s_idx = int(abs(u) * (series_len - 1))
                data_perturbation = (series[s_idx] - 0.5) * 0.02 * params.turbulence

                # Final y coordinate for this vertex
                curved_y = y - z_depth * 0.028 + data_perturbation
                curve_pts.append((float(x), float(curved_y)))

            # Sample color according to slice depth and palette
            t_col = (line_idx / float(num_scanlines) * 0.7 + signature.mean * 0.3) % 1.0
            line_rgba = params.palette.sample_rgba(t_col, alpha=params.alpha * 1.5)
            canvas.draw_path(curve_pts, color=line_rgba, width=params.line_width * 0.8)

        # 4. Anatomical Landmark Geometry (Eyes, Nose, Lips, Jaw Silhouette)
        accent_col = (*params.palette.accent, 220) if len(params.palette.accent) == 3 else params.palette.accent
        eye_col = params.palette.sample_rgba(0.9, alpha=0.9)

        # Left & Right Eyes (Almond Arcs)
        eye_w = face_w * 0.22
        eye_h = face_h * 0.045
        for eye_side in (-1, 1):
            ex_center = cx + eye_side * eye_spacing
            # Upper eye lid arc
            arc_u = [
                (ex_center - eye_w, eye_y),
                (ex_center, eye_y - eye_h),
                (ex_center + eye_w, eye_y)
            ]
            # Lower eye lid arc
            arc_d = [
                (ex_center - eye_w, eye_y),
                (ex_center, eye_y + eye_h * 0.6),
                (ex_center + eye_w, eye_y)
            ]
            canvas.draw_path(arc_u, color=eye_col, width=params.line_width * 1.2)
            canvas.draw_path(arc_d, color=eye_col, width=params.line_width * 0.8)
            # Iris
            canvas.draw_circle((ex_center, eye_y), radius=eye_h * 0.6, color=accent_col, fill=True)

        # Brow Ridges
        brow_w = face_w * 0.26
        for brow_side in (-1, 1):
            bx_center = cx + brow_side * eye_spacing
            brow_pts = [
                (bx_center - brow_w * 0.9, brow_y + 0.005),
                (bx_center, brow_y - 0.012),
                (bx_center + brow_w * 0.9, brow_y - 0.002)
            ]
            canvas.draw_path(brow_pts, color=eye_col, width=params.line_width * 1.1)

        # Nose Bridge & Nostril Wings
        nose_pts = [
            (cx, brow_y),
            (cx - 0.006 * signature.skewness, eye_y),
            (cx - 0.012, nose_y),
            (cx, nose_y + 0.008),
            (cx + 0.012, nose_y)
        ]
        canvas.draw_path(nose_pts, color=accent_col, width=params.line_width * 1.0)

        # Mouth & Lips (Cupid's Bow)
        lip_w = face_w * 0.28
        upper_lip = [
            (cx - lip_w, mouth_y),
            (cx - lip_w * 0.35, mouth_y - 0.008),
            (cx, mouth_y - 0.003),
            (cx + lip_w * 0.35, mouth_y - 0.008),
            (cx + lip_w, mouth_y)
        ]
        lower_lip = [
            (cx - lip_w, mouth_y),
            (cx, mouth_y + 0.015),
            (cx + lip_w, mouth_y)
        ]
        canvas.draw_path(upper_lip, color=eye_col, width=params.line_width * 1.1)
        canvas.draw_path(lower_lip, color=eye_col, width=params.line_width * 0.9)

        # 5. Ethereal Particle Field radiating around silhouette
        num_aura_particles = int(120 + signature.entropy * 280)
        for _ in range(num_aura_particles):
            ang = rng.uniform(0, 2 * np.pi)
            dist = rng.uniform(face_w * 1.1, face_w * 1.8)
            px = cx + dist * np.cos(ang)
            py = cy + dist * np.sin(ang) * 1.2
            p_col = params.palette.sample_rgba(rng.uniform(0.1, 0.9), alpha=rng.uniform(0.15, 0.6))
            canvas.draw_circle((px, py), radius=rng.uniform(0.001, 0.0035), color=p_col, fill=True)

        # 6. Micro-Texture & Vignette
        canvas.apply_paper_grain(intensity=params.texture_grain, seed=params.seed)
        canvas.apply_vignette(strength=params.vignette_strength)

        return canvas

    # ------------------------------------------------------------------ height map
    def compute_height_map(
        self,
        signature: DataSignature,
        params: VisualParameters,
        width: int,
        height: int,
    ) -> np.ndarray:
        """
        Compute a genuine per-pixel depth field from the portrait's own
        topographic geometry.

        The height map is built by evaluating the same face-sculpture math that
        ``generate`` uses to draw its topographic scanlines (cranial dome,
        jaw taper, brow/nose/mouth protrusions), sampled over a regular pixel
        grid. It is NOT derived from image brightness: two pixels with
        identical colour but at different face positions can have different
        depth values.

        Returns
        -------
        np.ndarray
            Float32 array of shape ``(height, width)`` with values in
            ``[0.0, 1.0]``. 0.0 = background (outside the face); higher values
            = greater forward protrusion (e.g. nose ridge, brow, chin).
        """
        rng = np.random.default_rng(params.seed)
        series = signature.primary_series
        series_len = len(series)

        cx, cy = 0.5, 0.48
        face_w = float(np.clip(0.24 + signature.std * 0.12, 0.20, 0.32))
        face_h = float(np.clip(0.32 + signature.mean * 0.10, 0.28, 0.40))
        jaw_taper = float(np.clip(0.55 + signature.variance * 0.8, 0.45, 0.85))
        brow_y = cy - face_h * 0.22
        eye_y = cy - face_h * 0.10
        nose_y = cy + face_h * 0.12
        mouth_y = cy + face_h * 0.28
        chin_y = cy + face_h * 0.50

        height_map = np.zeros((height, width), dtype=np.float32)

        # Sample every pixel of the canvas.
        ys = np.linspace(cy - face_h * 0.55, chin_y + 0.08, height)
        xs = np.linspace(cx - face_w, cx + face_w, width)

        for j, y in enumerate(ys):
            rel_y = (y - cy) / face_h  # -0.55 (top of skull) to +0.50 (chin)

            if rel_y < -0.2:
                # Cranial dome (semi-ellipse)
                norm_h = (-rel_y - 0.2) / 0.35
                span = face_w * np.sqrt(max(0.01, 1.0 - norm_h ** 2))
            elif rel_y < 0.1:
                # Cheeks and temple width
                span = face_w
            else:
                # Jawline tapering down to chin
                t_jaw = (rel_y - 0.1) / 0.40
                span = face_w * (1.0 - t_jaw * (1.0 - jaw_taper))

            if span <= 0.01:
                continue

            for i, x in enumerate(xs):
                # Outside the horizontal facial span -> background, height 0.
                u = (x - cx) / span
                if abs(u) > 1.0:
                    continue

                # Face bulges forward toward center axis.
                z_depth = np.sqrt(max(0.0, 1.0 - u ** 2))

                # Feature sculpting: same protrusion bumps used in generate().
                if abs(y - brow_y) < 0.025:
                    z_depth += 0.25 * (1.0 - abs(u) * 1.5) if abs(u) < 0.6 else 0
                if abs(y - nose_y) < 0.06 and abs(u) < 0.25:
                    z_depth += 0.45 * (1.0 - abs(u) / 0.25)
                if abs(y - mouth_y) < 0.035 and abs(u) < 0.35:
                    z_depth += 0.20 * (1.0 - abs(u) / 0.35)

                # Data-driven turbulence perturbation (same source as generate()).
                s_idx = int(abs(u) * (series_len - 1))
                data_perturbation = (series[s_idx] - 0.5) * 0.02 * params.turbulence

                z = z_depth + data_perturbation

                # Normalise protrusion into [0, 1]. Max theoretical z is ~1.65;
                # clamp keeps values bounded without flattening relative depth.
                height_map[j, i] = float(np.clip(z / 1.65, 0.0, 1.0))

        return height_map

    def generate_with_config(
        self,
        config: GeneratorConfig,
        signature: DataSignature,
        height_map: Optional[np.ndarray] = None,
        segment_id_map: Optional[np.ndarray] = None,
    ) -> GeneratorOutput:
        """
        Generate a portrait with a genuine, data-driven height map.

        The height map is computed from the face-sculpture depth field (see
        :meth:`compute_height_map`), not from image brightness.
        """
        if height_map is None:
            height_map = self.compute_height_map(
                signature,
                config_to_visual_parameters(config, signature),
                config.width,
                config.height,
            )

        params = config_to_visual_parameters(config, signature)
        canvas = self.generate(
            signature,
            params,
            width=config.width,
            height=config.height,
        )
        return canvas_to_output(
            canvas,
            config=config,
            signature=signature,
            height_map=height_map,
            segment_id_map=None,
        )
