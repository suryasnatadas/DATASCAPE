"""
DATASCAPE - Network & Relationship Generator

Transforms node/edge relationship data into intricate network landscapes:
interconnected organic structures, spatial compositions, and connectivity-driven
compositions. Pure mathematical graph layout — no AI image models.

Data signature mapping:
  - correlation_matrix (adjacency) -> node positions and edge connections
  - primary_series (node degree) -> node size and prominence
  - category_weights (top nodes) -> focal node highlighting
  - volatility -> edge turbulence / curvature
  - periodicity -> lattice vs. organic layout tendency
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np

from core.data_signature import DataSignature
from core.artistic_mapper import VisualParameters
from rendering.canvas import Canvas
from .base_generator import BaseArtGenerator


class NetworkGenerator(BaseArtGenerator):
    """
    Generates network landscape artwork from relationship data.

    Nodes are laid out using a force-inspired organic placement (deterministic,
    seed-driven) and edges are drawn as flowing curves whose thickness and
    opacity reflect connection strength. High-degree nodes become focal points;
    clusters emerge naturally from the adjacency structure.
    """

    @property
    def name(self) -> str:
        return "Network Relationship Landscape"

    @property
    def category(self) -> str:
        return "network"

    @property
    def description(self) -> str:
        return "Interconnected network landscapes and connectivity structures from relationship data."

    def generate(
        self,
        signature: DataSignature,
        params: VisualParameters,
        width: int = 1200,
        height: int = 1200,
    ) -> Canvas:
        rng = np.random.default_rng(params.seed)
        canvas = Canvas(width=width, height=height, background=params.palette.background)

        matrix = signature.correlation_matrix
        primary = signature.primary_series
        category_weights = signature.category_weights or {}

        # ------------------------------------------------------------------ 1. Determine nodes
        if matrix is not None:
            n_nodes = matrix.shape[0]
            adjacency = matrix
        else:
            # No explicit matrix: synthesize a small network from the primary series
            n_nodes = int(np.clip(params.density // 100, 8, 40))
            adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float64)
            for i in range(n_nodes):
                for j in range(i + 1, n_nodes):
                    if rng.random() < 0.15:
                        adjacency[i, j] = adjacency[j, i] = rng.uniform(0.2, 1.0)

        if primary is None or len(primary) < n_nodes:
            primary = np.linspace(0.0, 1.0, n_nodes)

        # Normalize degree signal for node sizing
        degree_signal = np.clip(primary[:n_nodes], 0.0, 1.0)

        # ------------------------------------------------------------------ 2. Node positions (organic layout)
        # Deterministic spiral + jitter placement so connected nodes tend to cluster
        positions: List[Tuple[float, float]] = []
        spiral_turns = 1.5 + signature.periodicity * 3.0
        for i in range(n_nodes):
            t = i / float(max(n_nodes - 1, 1))
            r = 0.12 + 0.42 * np.sqrt(t)
            angle = t * spiral_turns * 2.0 * np.pi + signature.mean * np.pi
            x = 0.5 + r * np.cos(angle)
            y = 0.5 + r * np.sin(angle)
            # Jitter toward organic, non-lattice structure
            jitter = 0.03 + signature.volatility * 0.05
            x += rng.normal(0, jitter)
            y += rng.normal(0, jitter)
            positions.append((float(np.clip(x, 0.03, 0.97)), float(np.clip(y, 0.03, 0.97))))

        # ------------------------------------------------------------------ 3. Draw edges (flowing curved connections)
        edge_turbulence = float(np.clip(signature.volatility, 0.0, 1.0))
        max_edges = int(np.clip(params.density // 20, 20, 400))

        edge_list: List[Tuple[int, int, float]] = []
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                strength = float(adjacency[i, j]) if adjacency is not None else 0.0
                if strength > 0.05:
                    edge_list.append((i, j, strength))

        # Sort by strength, keep strongest edges to avoid visual clutter
        edge_list.sort(key=lambda e: e[2], reverse=True)
        edge_list = edge_list[:max_edges]

        for i, j, strength in edge_list:
            x1, y1 = positions[i]
            x2, y2 = positions[j]

            # Curved edge: control point offset perpendicular to the edge
            mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            dx, dy = x2 - x1, y2 - y1
            length = float(np.hypot(dx, dy)) + 1e-6
            nx, ny = -dy / length, dx / length  # perpendicular unit

            # Curve height driven by strength and turbulence
            curve_h = strength * 0.12 * (0.5 + edge_turbulence)
            cx = mx + nx * curve_h * rng.uniform(0.5, 1.5)
            cy = my + ny * curve_h * rng.uniform(0.5, 1.5)
            cx = float(np.clip(cx, 0.0, 1.0))
            cy = float(np.clip(cy, 0.0, 1.0))

            # Quadratic bezier approximated as a polyline
            curve_pts: List[Tuple[float, float]] = []
            for k in range(12):
                tt = k / 11.0
                # Quadratic bezier: (1-t)^2*P0 + 2(1-t)t*P1 + t^2*P2
                ox = (1 - tt) ** 2 * x1 + 2 * (1 - tt) * tt * cx + tt ** 2 * x2
                oy = (1 - tt) ** 2 * y1 + 2 * (1 - tt) * tt * cy + tt ** 2 * y2
                curve_pts.append((float(ox), float(oy)))

            edge_alpha = float(np.clip(0.15 + strength * 0.5, 0.05, 0.6))
            edge_col = params.palette.sample_rgba(strength, alpha=edge_alpha)
            edge_width = float(np.clip(0.5 + strength * params.line_width * 1.5, 0.3, 4.0))
            canvas.draw_path(curve_pts, color=edge_col, width=edge_width)

        # ------------------------------------------------------------------ 4. Draw nodes
        top_nodes = list(category_weights.items())[:10]
        top_node_names = {name for name, _ in top_nodes}

        node_labels = list(category_weights.keys())
        for i in range(n_nodes):
            x, y = positions[i]
            degree = float(degree_signal[i])
            node_size = float(np.clip(0.006 + degree * 0.014, 0.006, 0.02))

            # Focal nodes (high weight) drawn larger and brighter
            is_focal = False
            if i < len(node_labels) and node_labels[i] in top_node_names:
                is_focal = True
                node_size *= 1.6

            # Color by degree position along palette
            t_col = (degree * 0.7 + signature.mean * 0.3) % 1.0
            node_col = params.palette.sample_rgba(t_col, alpha=0.9)

            # Draw node with a subtle halo for focal nodes
            if is_focal:
                halo_col = params.palette.sample_rgba(t_col, alpha=0.25)
                canvas.draw_circle((x, y), radius=node_size * 2.2, color=halo_col, fill=True)

            canvas.draw_circle((x, y), radius=node_size, color=node_col, fill=True)

            # Thin outline for definition
            outline_col = params.palette.sample_rgba(t_col, alpha=0.5)
            canvas.draw_circle((x, y), radius=node_size, color=outline_col, fill=False, outline_width=1.0)

        # ------------------------------------------------------------------ 5. Focal node connector web
        if len(top_nodes) >= 2:
            focal_positions = []
            for name, _ in top_nodes:
                if name in node_labels:
                    idx = node_labels.index(name)
                    if idx < len(positions):
                        focal_positions.append(positions[idx])

            for a in range(len(focal_positions)):
                for b in range(a + 1, len(focal_positions)):
                    if rng.random() < 0.4:
                        col = params.palette.sample_rgba(0.8, alpha=params.alpha * 0.6)
                        canvas.draw_line(focal_positions[a], focal_positions[b], color=col, width=0.6)

        # ------------------------------------------------------------------ 6. Finishing
        canvas.apply_paper_grain(intensity=params.texture_grain, seed=params.seed)
        canvas.apply_vignette(strength=params.vignette_strength)

        return canvas
