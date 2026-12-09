"""Non-covalent interaction objects: the drawn graph -> dash-stroke adapter.

``_bond_objects`` rebuilds the four interaction dash objects at the end of
every bond build (a call-time import, so ``bonds`` stays free of this module),
by feeding the drawn segments and the aromatic rings to the pure core
(``interactions.py``) and instancing one Geometry-Nodes dashed cylinder object
per enabled kind -- exactly the haptic/delocalised dash pattern:

  * one object per kind, ``cgn_role == _INTERACTION_ROLE`` and a
    ``cgn_interaction_type`` of HBOND / PI_STACK / CH_PI / SHORT_CONTACT;
  * the stored ``cgn_interactions`` JSON entries carry the raw line endpoints
    (``[first, second, element_a, element_b]``) so the dash graph resamples
    each edge into the dash run at render time;
  * colour / radius / dash sliders only rewrite the modifier inputs
    (``_update_interaction_style``), mirroring ``_update_haptic_bond_style``.

The interaction strokes are display-only: they never enter the bond spatial
cache (``_BOND_SPATIAL_CACHE`` is read by ``_bond_objects`` for the growth
union graph and must never see a dash edge).
"""

import json
import math

import bpy

from ..backends import _chemistry
from ..blender.collections import _active_root, _remove_object
from ..blender.modifiers import _add_geometry_nodes_modifier, _set_modifier_input
from ..blender.objects import _link_structure_object
from ..constants import (
    _DEFAULT_VDW_RADIUS,
    _DISPLAY_SCALE,
    _INTERACTION_CH_PI_COLOR,
    _INTERACTION_CH_PI_MAX,
    _INTERACTION_DASH_GAP,
    _INTERACTION_DASH_LENGTH,
    _INTERACTION_HBOND_ANGLE_MIN,
    _INTERACTION_HBOND_COLOR,
    _INTERACTION_HBOND_H_MAX,
    _INTERACTION_PI_COLOR,
    _INTERACTION_PI_STACK_ANGLE_MAX,
    _INTERACTION_PI_STACK_MAX,
    _INTERACTION_PI_STACK_MIN,
    _INTERACTION_RADIUS_DEFAULT,
    _INTERACTION_ROLE,
    _INTERACTION_SHORT_COLOR,
    _INTERACTION_SHORT_CONTACT_OVERLAP,
    _MAX_INTERACTION_ATOMS,
    _display_point,
)
from ..debounce import _debounce
from ..interactions import _ch_pi, _h_bonds, _pi_stacks, _short_contacts
from ..materials import _make_material
from ..nodes import _make_interactions_node_group
from .bonds import _rebuild_bonds
from .chemdraw import _chemdraw_bond_orders, _chemdraw_graph
from .connectivity import _bond_point_key

# Drawn in this fixed order: hydrogen bonds, then pi-stacking, C-H...pi, and
# finally the generic short contacts.  ``_INTERACTION_ENABLED`` maps each kind
# to its scene-toggle property name.
_INTERACTION_KINDS = ("HBOND", "PI_STACK", "CH_PI", "SHORT_CONTACT")
_INTERACTION_ENABLED = {
    "HBOND": "cgn_interactions_hbonds",
    "PI_STACK": "cgn_interactions_pi_stack",
    "CH_PI": "cgn_interactions_ch_pi",
    "SHORT_CONTACT": "cgn_interactions_short_contacts",
}
_INTERACTION_COLOR_PROP = {
    "HBOND": "cgn_interaction_hbond_color",
    "PI_STACK": "cgn_interaction_pi_stack_color",
    "CH_PI": "cgn_interaction_ch_pi_color",
    "SHORT_CONTACT": "cgn_interaction_short_contact_color",
}
_INTERACTION_COLOR_DEFAULT = {
    "HBOND": _INTERACTION_HBOND_COLOR,
    "PI_STACK": _INTERACTION_PI_COLOR,
    "CH_PI": _INTERACTION_CH_PI_COLOR,
    "SHORT_CONTACT": _INTERACTION_SHORT_COLOR,
}


def _ring_element(elements, nodes):
    """Most frequent element of a ring, ties preferring a non-carbon then symbol.

    Mirrors ``chemdraw._classify_aromatic_rings`` so a stored pi-stack entry
    carries the same "ring element" a torus would; it is metadata only (the
    dash material is per-kind, not per-element).
    """
    symbols = [elements[node] for node in nodes]
    return min(
        set(symbols),
        key=lambda element: (-symbols.count(element), element != "C", element),
    )


def _interaction_color(scene, kind):
    """RGBA of one interaction kind from its scene colour property.

    The property read is a ``bpy_prop_array``, not a Python ``tuple``, so like
    ``_haptic_bond_material`` the value is coerced with ``tuple(...)`` rather
    than type-checked -- an ``isinstance`` guard would always fall back to the
    default and the colour slider could never repaint the dashes.
    """
    default = _INTERACTION_COLOR_DEFAULT[kind]
    try:
        value = getattr(scene, _INTERACTION_COLOR_PROP[kind])
    except AttributeError:
        return default
    try:
        converted = tuple(float(channel) for channel in value)
    except (TypeError, ValueError):
        return default
    if len(converted) != 4:
        return default
    return converted


def _interaction_material(scene, kind):
    """The dash material of one interaction kind (its own per-kind colour)."""
    return _make_material(f"CGN_Interaction_{kind}_Mat", _interaction_color(scene, kind))


def _interaction_displayed_radius(base_radius, scene):
    """Displayed bevel radius of a dash for *scene*, base times the user scale."""
    scale = getattr(scene, "cgn_interaction_radius", _INTERACTION_RADIUS_DEFAULT)
    return float(base_radius) * float(scale)


def _interaction_dash_length(scene):
    """Display units of one dash stroke, from the Angstrom slider."""
    return (
        float(getattr(scene, "cgn_interaction_dash_length", _INTERACTION_DASH_LENGTH))
        * _DISPLAY_SCALE
    )


def _interaction_dash_gap(scene):
    """Display units of the dash gap, from the Angstrom slider."""
    return float(getattr(scene, "cgn_interaction_dash_gap", _INTERACTION_DASH_GAP)) * _DISPLAY_SCALE


def _interaction_edge_geometry(entries):
    """Mesh edges for the stored interaction lines, in display space.

    Each stored entry is ``(first, second, element_a, element_b)``; the mesh
    carries one raw line per entry and the interactions Geometry-Nodes graph
    resamples it into the dash run at render time.  A degenerate zero-length
    line (an exactly-coincident endpoint pair) is dropped, like the haptic and
    delocalised dash builders.
    """
    vertices = []
    edges = []
    for first, second, _element_a, _element_b in entries:
        if all(
            math.isclose(float(a), float(b), abs_tol=1e-9)
            for a, b in zip(first, second, strict=False)
        ):
            continue
        start = len(vertices)
        vertices.extend((_display_point(first), _display_point(second)))
        edges.append((start, start + 1))
    return vertices, edges


def _new_interaction_object(root, kind, entries, base_radius, scene):
    """Create (or refresh) the dash object of one interaction kind."""
    vertices, edges = _interaction_edge_geometry(entries)
    if not edges:
        return None
    radius = _interaction_displayed_radius(base_radius, scene)
    obj_name = f"CGN_Interaction_{kind}"
    mesh = bpy.data.meshes.new(f"{obj_name}_Edges")
    mesh.from_pydata(vertices, edges, [])
    mesh.update()
    obj = bpy.data.objects.new(obj_name, mesh)
    obj["cgn_role"] = _INTERACTION_ROLE
    obj["cgn_interaction_type"] = kind
    obj["cgn_interactions"] = json.dumps(entries)
    obj["cgn_interaction_base_radius"] = base_radius
    obj["cgn_base_radius"] = radius
    _link_structure_object(root, obj)
    material = _interaction_material(scene, kind)
    _add_geometry_nodes_modifier(
        obj,
        _make_interactions_node_group(),
        radius,
        material,
        dash_length=_interaction_dash_length(scene),
        dash_gap=_interaction_dash_gap(scene),
    )
    return obj


def _detect_interaction_entries(scene, atoms, segments, enabled):
    """Run the enabled pure detectors over the drawn segments.

    Returns ``{kind: [stored entries]}``.  ``segments`` is the full drawn
    cart-space bond set; ``atoms`` is the materialized atom list, used only to
    carry the vdW/covalent radii and disorder component onto the drawn point
    keys.  Detection is strictly "on drawn segments": an atom in *atoms* that
    no segment endpoint touches is invisible to every pass.
    """
    if not segments or not atoms:
        return {}
    atom_by_key = {}
    covalent_radii = {}
    for atom in atoms:
        key = _bond_point_key(atom["cart"])
        atom_by_key.setdefault(key, atom)
        covalent_radii.setdefault(key, float(atom.get("covalent_radius") or 0.0))
    elements, edges, lengths, points = _chemdraw_graph(segments, covalent_radii)
    if len(points) > _MAX_INTERACTION_ATOMS:
        return {}
    core_atoms = {}
    for key, point in points.items():
        atom = atom_by_key.get(key) or {}
        core_atoms[key] = {
            "element": elements[key],
            "cart": point,
            "vdw_radius": float(atom.get("vdw_radius") or _DEFAULT_VDW_RADIUS),
            "component": int(atom.get("component", 0) or 0),
        }
    orders = _chemdraw_bond_orders(segments, covalent_radii)
    rings = None
    if not {"PI_STACK", "CH_PI"}.isdisjoint(enabled):
        rings = [
            (ring.nodes, ring.edges)
            for ring in _chemistry().aromatic_rings(
                elements, edges, orders, detail=True, lengths=lengths
            )
        ]
    bonded_pairs = {frozenset(pair) for pair in edges}
    results = {}
    if "HBOND" in enabled:
        h_bonds = _h_bonds(
            core_atoms,
            bonded_pairs,
            h_max=float(getattr(scene, "cgn_interaction_hbond_h_max", _INTERACTION_HBOND_H_MAX)),
            angle_min=float(
                getattr(scene, "cgn_interaction_hbond_angle_min", _INTERACTION_HBOND_ANGLE_MIN)
            ),
        )
        results["HBOND"] = [
            [points[hydrogen], points[acceptor], elements[donor], elements[acceptor]]
            for donor, hydrogen, acceptor, _distance in h_bonds
        ]
    if "PI_STACK" in enabled and rings:
        stacks = _pi_stacks(
            core_atoms,
            rings,
            bonded_pairs,
            low=float(getattr(scene, "cgn_interaction_pi_stack_min", _INTERACTION_PI_STACK_MIN)),
            high=float(getattr(scene, "cgn_interaction_pi_stack_max", _INTERACTION_PI_STACK_MAX)),
            angle_max=float(
                getattr(
                    scene, "cgn_interaction_pi_stack_angle_max", _INTERACTION_PI_STACK_ANGLE_MAX
                )
            ),
        )
        results["PI_STACK"] = [
            [
                centroid_a,
                centroid_b,
                _ring_element(elements, nodes_a),
                _ring_element(elements, nodes_b),
            ]
            for nodes_a, nodes_b, centroid_a, centroid_b, _distance, _angle in stacks
        ]
    if "CH_PI" in enabled and rings:
        contacts = _ch_pi(
            core_atoms,
            rings,
            bonded_pairs,
            max_distance=float(getattr(scene, "cgn_interaction_ch_pi_max", _INTERACTION_CH_PI_MAX)),
        )
        results["CH_PI"] = [
            [points[hydrogen], centroid, elements[carbon], _ring_element(elements, nodes)]
            for carbon, hydrogen, nodes, centroid, _distance in contacts
        ]
    if "SHORT_CONTACT" in enabled:
        shorts = _short_contacts(
            core_atoms,
            bonded_pairs,
            overlap=float(
                getattr(
                    scene,
                    "cgn_interaction_short_contact_overlap",
                    _INTERACTION_SHORT_CONTACT_OVERLAP,
                )
            ),
            max_atoms=_MAX_INTERACTION_ATOMS,
        )
        results["SHORT_CONTACT"] = [
            [points[first], points[second], elements[first], elements[second]]
            for first, second, _distance, _overlap in shorts
        ]
    return {kind: entries for kind, entries in results.items() if entries}


def _rebuild_interactions(scene, root, atoms, segments):
    """Remove and redraw the interaction dash objects for one structure.

    Called at the end of ``_bond_objects`` with the just-drawn ``segments``;
    gated on the master ``cgn_show_interactions`` toggle and the per-kind
    toggles.  Always removes the previous set first, so a disabled master or a
    detection that returns nothing still leaves the scene clean.
    """
    if root is None:
        return
    for obj in list(root.all_objects):
        if obj.get("cgn_role") == _INTERACTION_ROLE:
            _remove_object(obj)
    if scene is None or not getattr(scene, "cgn_show_interactions", False):
        return
    enabled = {
        kind
        for kind in _INTERACTION_KINDS
        if bool(getattr(scene, _INTERACTION_ENABLED[kind], True))
    }
    if not enabled:
        return
    entries_by_kind = _detect_interaction_entries(scene, atoms, segments, enabled)
    base_radius = 0.3 * _DEFAULT_VDW_RADIUS * _DISPLAY_SCALE
    for kind in _INTERACTION_KINDS:
        entries = entries_by_kind.get(kind)
        if entries:
            _new_interaction_object(root, kind, entries, base_radius, scene)


def _update_interactions(scene, context):
    """Toggle / threshold change: full rebuild (bonds then the interaction hook)."""
    _debounce("interactions", lambda: _rebuild_bonds(scene))


def _update_interaction_style(scene, context):
    """Colour / radius / dash change: refresh modifier inputs, never the mesh.

    The dash graph resamples the stored edges at render time, so every style
    knob rewrites only the Geometry-Nodes modifier inputs, mirroring
    ``_update_haptic_bond_style`` / ``_update_delocalised_dash_style``.
    """
    root = _active_root(scene)
    if root is None:
        return
    dash_length = _interaction_dash_length(scene)
    dash_gap = _interaction_dash_gap(scene)
    for obj in root.objects:
        if obj.get("cgn_role") != _INTERACTION_ROLE:
            continue
        kind = str(obj.get("cgn_interaction_type", ""))
        radius = _interaction_displayed_radius(
            float(obj.get("cgn_interaction_base_radius", 0.0)),
            scene,
        )
        obj["cgn_base_radius"] = radius
        material = _interaction_material(scene, kind)
        for modifier in obj.modifiers:
            if modifier.type == "NODES" and modifier.node_group is not None:
                _set_modifier_input(modifier, modifier.node_group, "Radius", radius)
                _set_modifier_input(modifier, modifier.node_group, "Material", material)
                _set_modifier_input(modifier, modifier.node_group, "Dash Length", dash_length)
                _set_modifier_input(modifier, modifier.node_group, "Dash Gap", dash_gap)
        obj.update_tag(refresh={"OBJECT", "DATA"})
    if context.view_layer is not None:
        context.view_layer.update()
