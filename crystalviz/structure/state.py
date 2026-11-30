"""Structure snapshots and rollback."""

import json

import bpy

from ..blender.collections import _remove_object
from .atoms import _make_atom_objects, _update_growth_selection
from .bonds import _bond_objects
from .connectivity import _pairs_from_records
from .polyhedra.build import _build_polyhedra_objects
from .tables import _bump_structure_revision, _structure_atoms
from .unit_cell import _apply_unit_cell_settings


def _invalidate_structure_cache():
    """Drop the parsed tables and the coordination search built from them."""
    from .polyhedra.search import _clear_polyhedron_cache
    from .tables import _clear_structure_cache

    _clear_structure_cache()
    _clear_polyhedron_cache()


def _snapshot_structure_state(root, pair_settings=None):
    """Capture the data custom-properties (plus per-site polyhedron centers)
    that fill/grow mutate, so a mid-rebuild failure can be rolled back
    atomically.  Atoms/bonds are fully derived from ``cgn_instances``; the
    polyhedron centers are read back from each face object's ``cgn_poly_map``.

    ``pair_settings`` (the connectivity pairs used to build the current bonds)
    is copied so a rollback can reproduce the exact pre-operation bond set even
    when the user toggled the pairs in the meantime.
    """
    keys = [
        "cgn_instances",
        "cgn_atom_count",
        "cgn_initial_count",
        "cgn_selected_indices",
        "cgn_growth_shells",
        "cgn_fill_mode",
        "cgn_cell_atoms",
        "cgn_fill_repeats",
        "cgn_bond_settings_signature",
    ]
    props = {key: root.get(key) for key in keys}
    pair_records = [
        {
            "element_a": str(item.element_a),
            "element_b": str(item.element_b),
            "enabled": bool(item.enabled),
            "min_distance": float(item.min_distance),
            "max_distance": float(item.max_distance),
        }
        for item in (pair_settings or ())
    ]
    centers_by_style = {}
    for obj in root.objects:
        if obj.get("cgn_role") != "polyhedron":
            continue
        element = str(obj.get("cgn_poly_element", "")).upper()
        site = str(obj.get("cgn_poly_site_label", "") or "")
        try:
            poly_map = json.loads(obj.get("cgn_poly_map", "{}"))
        except (TypeError, ValueError):
            continue
        indices = {int(key) for key in poly_map}
        style_key = (element, site)
        centers_by_style.setdefault(style_key, set()).update(indices)
    return {
        "props": props,
        "pairs": pair_records,
        "polyhedra": {key: sorted(value) for key, value in centers_by_style.items()},
    }


def _rollback_structure_state(root, snapshot, scene, pair_settings):
    """Restore a structure to a captured pre-operation state after a failed
    fill/grow.  Restores the stored ``cgn_*`` props, drops every generated
    display object, and rebuilds atoms/bonds/polyhedra/unit-cell from the
    restored instances so the viewport and stored data stay consistent.
    """
    props = snapshot["props"]
    for key, value in props.items():
        if value is None:
            if key in root:
                del root[key]
        else:
            root[key] = value
    # The instances were restored directly (bypassing _set_instances), so bump
    # the revision to force the parsed-tables cache to be rebuilt.
    _bump_structure_revision(root)
    # Rebuild bonds with the pairs that produced the captured bond signature so
    # the rollback is faithful even if the user toggled pairs in the meantime.
    rollback_pairs = _pairs_from_records(snapshot.get("pairs")) or pair_settings
    for obj in list(root.all_objects):
        role = obj.get("cgn_role")
        if role in {
            "atoms",
            "bonds",
            "growth_selection",
            "polyhedron",
            "polyhedron_prototype",
        }:
            _remove_object(obj)
    for child in list(root.children):
        if child.get("cgn_role") == "polyhedron_prototypes" and not child.all_objects:
            bpy.data.collections.remove(child)
    try:
        atoms = _structure_atoms(root)
    except (ValueError, TypeError):
        return
    try:
        selected = json.loads(props.get("cgn_selected_indices", "[]"))
    except (TypeError, ValueError):
        selected = []
    _make_atom_objects(root, atoms)
    _update_growth_selection(root, atoms, selected)
    _bond_objects(root, atoms, rollback_pairs)
    _apply_unit_cell_settings(scene)
    poly_centers = []
    for centers in snapshot["polyhedra"].values():
        poly_centers.extend(centers)
    if poly_centers:
        _build_polyhedra_objects(root, atoms, poly_centers, scene)
