"""
DATASCAPE - Art DNA Inspector
=============================

Explains how the input data influenced a generated artwork, using the existing
ArtDNARecipe system (Phase 4). The inspector reads a recipe -- supplied directly
or attached to a :class:`~core.generator_config.GeneratorOutput` -- and displays:

* Recipe ID and generator configuration
* Random seed used to generate the artwork
* Source features and their values
* Mapping rules applied (source feature/value, mapping rule, target artistic
  parameter, resulting value)
* Available source segment references where traceability exists

Design goals
------------
* Reuses the existing ArtDNARecipe and GeneratorOutput structures -- no
  competing recipe or metadata system is created.
* Never invents mappings or values; clearly distinguishes unavailable
  information from actual recorded decisions.
* Handles missing or incomplete recipes gracefully.
* Consistent with DATASCAPE's dark, minimal, sophisticated art-studio design
  (reuses the studio-card / mono-text / metric-badge CSS classes).
* Pure data-extraction functions are testable without Streamlit or a browser.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.art_dna_recipe import ArtDNARecipe
from core.generator_config import GeneratorOutput


# ---------------------------------------------------------------------------
# Pure data extraction (testable without Streamlit)
# ---------------------------------------------------------------------------

def gather_recipe_data(
    recipe: Optional[ArtDNARecipe] = None,
    output: Optional[GeneratorOutput] = None,
) -> Dict[str, Any]:
    """Gather all inspector display data from a recipe and/or GeneratorOutput.

    Never raises. When no usable recipe is found, returns a dict with
    ``available`` False and an ``unavailable_note`` explaining why.

    Parameters
    ----------
    recipe:
        An :class:`ArtDNARecipe` to inspect. Takes precedence over ``output``.
    output:
        A :class:`GeneratorOutput` whose ``metadata.recipe`` is inspected when
        no explicit recipe is supplied.

    Returns
    -------
    dict
        Keys: ``available``, ``unavailable_note``, ``recipe_id``,
        ``generator_type``, ``generator_name``, ``seed``, ``canvas_width``,
        ``canvas_height``, ``config_hash``, ``created_at``, ``entries`` (list
        of mapping-entry dicts), ``signature_summary``, ``segment_refs``,
        ``source_positions``, ``outputs_present``, ``generator_specific``.
    """
    data: Dict[str, Any] = {
        "available": False,
        "unavailable_note": None,
        "recipe_id": None,
        "generator_type": None,
        "generator_name": None,
        "seed": None,
        "canvas_width": None,
        "canvas_height": None,
        "config_hash": None,
        "created_at": None,
        "entries": [],
        "signature_summary": {},
        "segment_refs": {},
        "source_positions": {},
        "outputs_present": {},
        "generator_specific": {},
    }

    # Resolve the recipe: explicit recipe wins, then output.metadata.recipe.
    resolved: Optional[ArtDNARecipe] = recipe
    if resolved is None and output is not None:
        metadata = getattr(output, "metadata", None)
        resolved = getattr(metadata, "recipe", None) if metadata else None

    if resolved is None:
        data["unavailable_note"] = (
            "No Art DNA recipe is available for this artwork. "
            "Generate the artwork using ``generate_with_config`` so a recipe "
            "is attached to the output, or supply a recipe directly."
        )
        return data

    if not isinstance(resolved, ArtDNARecipe):
        data["unavailable_note"] = (
            "Supplied recipe is not a valid ArtDNARecipe instance."
        )
        return data

    data["available"] = True
    data["recipe_id"] = resolved.recipe_id
    data["generator_type"] = resolved.generator_type
    data["generator_name"] = resolved.generator_name
    data["seed"] = resolved.seed
    data["canvas_width"] = resolved.canvas_width
    data["canvas_height"] = resolved.canvas_height
    data["config_hash"] = resolved.config_hash or None
    data["created_at"] = resolved.created_at

    summary = dict(resolved.signature_summary or {})
    data["signature_summary"] = summary
    data["segment_refs"] = dict(summary.get("segment_refs") or {})
    data["source_positions"] = dict(summary.get("source_positions") or {})
    data["outputs_present"] = dict(resolved.outputs_present or {})
    data["generator_specific"] = dict(resolved.generator_specific or {})

    entries: List[Dict[str, Any]] = []
    for entry in resolved.entries or []:
        entries.append(
            {
                "source_feature": entry.source_feature,
                "actual_value": entry.actual_value,
                "mapping_rule": entry.mapping_rule,
                "target_parameter": entry.target_parameter,
                "resulting_value": entry.resulting_value,
                "source_segment": entry.source_segment,
                "source_positions": list(entry.source_positions or []),
            }
        )
    data["entries"] = entries

    return data


def format_value(value: Any) -> str:
    """Format a recorded value for display, never inventing a substitute."""
    if value is None:
        return "<em>not recorded</em>"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


# ---------------------------------------------------------------------------
# Streamlit rendering
# ---------------------------------------------------------------------------

def render_recipe_inspector(
    recipe: Optional[ArtDNARecipe] = None,
    output: Optional[GeneratorOutput] = None,
) -> None:
    """Render the Art DNA inspector inside a Streamlit page.

    Parameters
    ----------
    recipe:
        An :class:`ArtDNARecipe` to inspect. Takes precedence over ``output``.
    output:
        A :class:`GeneratorOutput` whose attached recipe is inspected when no
        explicit recipe is supplied.
    """
    import streamlit as st

    data = gather_recipe_data(recipe=recipe, output=output)
    _render_inspector_sections(st, data)


def _render_inspector_sections(st: Any, data: Dict[str, Any]) -> None:
    """Render all inspector sections from gathered data."""
    st.markdown(
        '<div class="brand-title">Art DNA Inspector</div>', unsafe_allow_html=True
    )
    st.markdown(
        '<div class="brand-subtitle">How the input data influenced this artwork</div>',
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------ unavailable recipe
    if not data["available"]:
        st.markdown('<div class="studio-card">', unsafe_allow_html=True)
        st.info(data["unavailable_note"] or "No recipe data to inspect.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    # ------------------------------------------------------------------ recipe header
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    st.markdown("#### Recipe Identity")

    meta_cols = st.columns(4)
    with meta_cols[0]:
        st.markdown(
            f'<div class="mono-text">Recipe ID: <span style="color:#c5a059;">'
            f'{data["recipe_id"]}</span></div>',
            unsafe_allow_html=True,
        )
    with meta_cols[1]:
        st.markdown(
            f'<div class="mono-text">Seed: <span style="color:#c5a059;">'
            f'{data["seed"]}</span></div>',
            unsafe_allow_html=True,
        )
    with meta_cols[2]:
        st.markdown(
            f'<div class="mono-text">Generator: <span style="color:#c5a059;">'
            f'{data["generator_name"]}</span></div>',
            unsafe_allow_html=True,
        )
    with meta_cols[3]:
        st.markdown(
            f'<div class="mono-text">Type: <span style="color:#c5a059;">'
            f'{data["generator_type"]}</span></div>',
            unsafe_allow_html=True,
        )

    meta_cols2 = st.columns(4)
    with meta_cols2[0]:
        st.markdown(
            f'<div class="mono-text">Canvas: <span style="color:#c5a059;">'
            f'{data["canvas_width"]} × {data["canvas_height"]}</span></div>',
            unsafe_allow_html=True,
        )
    with meta_cols2[1]:
        st.markdown(
            f'<div class="mono-text">Config hash: <span style="color:#c5a059;">'
            f'{data["config_hash"] or "—"}</span></div>',
            unsafe_allow_html=True,
        )
    with meta_cols2[2]:
        created = data["created_at"] or "—"
        st.markdown(
            f'<div class="mono-text">Created: <span style="color:#c5a059;">'
            f'{created}</span></div>',
            unsafe_allow_html=True,
        )
    with meta_cols2[3]:
        outputs = data["outputs_present"]
        present = sum(1 for v in outputs.values() if v)
        total = len(outputs) if outputs else 0
        st.markdown(
            f'<div class="mono-text">Outputs: <span style="color:#c5a059;">'
            f'{present}/{total}</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown('</div>', unsafe_allow_html=True)

    # ------------------------------------------------------------------ source features & values
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    st.markdown("#### Source Features & Values")
    st.caption(
        "The actual values read from the input data signature that drove the "
        "artwork. Each row is one source feature bound during generation."
    )

    entries = data["entries"]
    if entries:
        header = (
            "| Source Feature | Actual Value | Source Segment |\n"
            "| --- | --- | --- |\n"
        )
        rows = []
        for e in entries:
            rows.append(
                f"| {e['source_feature']} | {format_value(e['actual_value'])} | "
                f"{e['source_segment'] or '—'} |"
            )
        st.markdown(header + "\n".join(rows), unsafe_allow_html=False)
    else:
        st.info("No mapping entries recorded in this recipe.")

    st.markdown('</div>', unsafe_allow_html=True)

    # ------------------------------------------------------------------ mapping rules
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    st.markdown("#### Mapping Rules Applied")
    st.caption(
        "Each mapping rule translates a source feature/value into a target "
        "artistic parameter with a resulting value. These are the decisions "
        "recorded by the Art DNA recipe system as they were made."
    )

    if entries:
        header = (
            "| Source Feature / Value | Mapping Rule | Target Parameter | Resulting Value |\n"
            "| --- | --- | --- | --- |\n"
        )
        rows = []
        for e in entries:
            rows.append(
                f"| {e['source_feature']} = {format_value(e['actual_value'])} | "
                f"{e['mapping_rule']} | {e['target_parameter']} | "
                f"{format_value(e['resulting_value'])} |"
            )
        st.markdown(header + "\n".join(rows), unsafe_allow_html=False)
    else:
        st.info("No mapping rules recorded in this recipe.")

    st.markdown('</div>', unsafe_allow_html=True)

    # ------------------------------------------------------------------ traceability / segment refs
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    st.markdown("#### Source Segment References (Traceability)")
    st.caption(
        "Region-level and row-level references tracing each derived series back "
        "to the original source data. Only references actually recorded in the "
        "recipe are shown; nothing is invented."
    )

    segment_refs = data["segment_refs"]
    source_positions = data["source_positions"]

    if segment_refs or source_positions:
        if segment_refs:
            st.markdown("**Region-level references:**")
            for series_name, ref in segment_refs.items():
                st.markdown(
                    f'<div class="mono-text">• {series_name}: {ref}</div>',
                    unsafe_allow_html=True,
                )
        if source_positions:
            st.markdown("**Row-level references:**")
            for series_name, positions in source_positions.items():
                pos_list = ", ".join(str(p) for p in (positions or []))
                st.markdown(
                    f'<div class="mono-text">• {series_name}: '
                    f'rows [{pos_list}]</div>',
                    unsafe_allow_html=True,
                )
    else:
        st.info(
            "No source segment references recorded in this recipe. "
            "Traceability is unavailable for this artwork."
        )

    # Per-entry source positions (fine-grained traceability)
    entries_with_positions = [
        e for e in entries if e["source_positions"]
    ]
    if entries_with_positions:
        st.markdown("**Per-entry source positions:**")
        for e in entries_with_positions:
            pos_list = ", ".join(str(p) for p in e["source_positions"])
            st.markdown(
                f'<div class="mono-text">• {e["target_parameter"]}: '
                f'{e["source_feature"]} → positions [{pos_list}]</div>',
                unsafe_allow_html=True,
            )

    st.markdown('</div>', unsafe_allow_html=True)

    # ------------------------------------------------------------------ generator-specific
    if data["generator_specific"]:
        st.markdown('<div class="studio-card">', unsafe_allow_html=True)
        st.markdown("#### Generator-Specific Decisions")
        st.caption("Additional per-generator decisions recorded alongside the recipe.")
        for key, value in data["generator_specific"].items():
            st.markdown(
                f'<div class="mono-text">• {key}: {format_value(value)}</div>',
                unsafe_allow_html=True,
            )
        st.markdown('</div>', unsafe_allow_html=True)


def render_inspector_page(
    recipe: Optional[ArtDNARecipe] = None,
    output: Optional[GeneratorOutput] = None,
) -> None:
    """Render the full Art DNA Inspector page for the Streamlit app.

    Thin wrapper around :func:`render_recipe_inspector` suitable for use as a
    navigation page in ``app.py``.
    """
    render_recipe_inspector(recipe=recipe, output=output)
