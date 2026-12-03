"""Atom objects, radii, hydrogen visibility and selection highlights."""

import json
import traceback

import bpy

from ..blender.collections import _active_root, _remove_object
from ..blender.modifiers import _add_geometry_nodes_modifier, _set_modifier_input
from ..blender.objects import _link_structure_object
from ..constants import (
    _BALL_ATOM_VDW_FACTOR,
    _DEFAULT_VDW_RADIUS,
    _DISPLAY_SCALE,
    _LEGACY_NODE_GROUP_ELLIPSOIDS,
    _NODE_GROUP_ATOMS,
    _NODE_GROUP_ELLIPSOIDS,
    _display_point,
)
from ..debounce import _debounce
from ..materials import _make_material, _make_ortep_materials
from ..nodes import _make_node_group
from ..ortep import (
    _ORTEP_VIEW_SIGNATURES,
    _add_ellipsoid_attributes,
    _ellipsoid_probability_factor,
    _make_ellipsoid_node_group,
    _sync_ortep_view_timer,
)
from .model import _atom_radius, _atom_style, _current_model, _show_hydrogens


def _apply_hydrogen_visibility(root, visible):
    """Show or hide every hydrogen atom object and its bond objects."""
    if root is None:
        return
    for obj in root.objects:
        role = obj.get("cgn_role")
        if role == "atoms":
            is_hydrogen = str(obj.get("cgn_element", "")).upper() == "H"
        elif role == "bonds":
            is_hydrogen = "H" in str(obj.get("cgn_pair", "")).upper().split("|")
        else:
            continue
        if is_hydrogen:
            obj.hide_viewport = not visible
            obj.hide_render = not visible


def _update_show_hydrogens(scene, context):
    _apply_hydrogen_visibility(_active_root(scene), scene.cgn_show_hydrogens)


def _update_hydrogen_scale(scene, context):
    if _current_model(scene) != "ELLIPSOID":
        return
    _debounce("hydrogen_scale", lambda: _apply_hydrogen_scale(scene))


def _apply_hydrogen_scale(scene):
    """Resize the ellipsoid-mode hydrogen spheres without rebuilding atoms.

    In ORTEP (ELLIPSOID) the hydrogen atoms are plain spheres produced by the
    atom node group, so only that modifier's ``Radius`` input has to change.
    Non-hydrogen atoms use per-point ``cgn_scale`` attributes and are
    unaffected by the hydrogen scale.
    """
    root = _active_root(scene)
    if root is None or _current_model(scene) != "ELLIPSOID":
        return
    scale = float(scene.cgn_hydrogen_scale)
    for obj in root.objects:
        if obj.get("cgn_role") != "atoms" or str(obj.get("cgn_element", "")).upper() != "H":
            continue
        radius = (
            float(obj.get("cgn_vdw_radius", _DEFAULT_VDW_RADIUS))
            * _BALL_ATOM_VDW_FACTOR
            * scale
            * _DISPLAY_SCALE
        )
        updated = False
        for modifier in obj.modifiers:
            if (
                modifier.type == "NODES"
                and modifier.node_group is not None
                and modifier.node_group.name == _NODE_GROUP_ATOMS
            ):
                _set_modifier_input(modifier, modifier.node_group, "Radius", radius)
                updated = True
        if updated:
            obj.update_tag(refresh={"OBJECT", "DATA"})


def _update_wire_sticks_radius(scene, context):
    if scene.cgn_model != "WIRE_STICKS":
        return
    root = _active_root(scene)
    if root is None:
        return
    radius = float(scene.cgn_wire_sticks_radius) * _DISPLAY_SCALE
    for obj in root.objects:
        if obj.get("cgn_role") not in {"atoms", "bonds"}:
            continue
        for modifier in obj.modifiers:
            if modifier.type == "NODES" and modifier.node_group is not None:
                _set_modifier_input(modifier, modifier.node_group, "Radius", radius)
                obj.update_tag(refresh={"OBJECT", "DATA"})
    if context.view_layer is not None:
        context.view_layer.update()


def _update_ellipsoid_probability(scene, context):
    """Rescale existing ellipsoids without rebuilding geometry."""
    from ..ui.props import _update_model

    root = _active_root(scene)
    if root is None or _current_model(scene) != "ELLIPSOID":
        return
    if any(
        modifier.type == "NODES"
        and modifier.node_group is not None
        and modifier.node_group.name == _LEGACY_NODE_GROUP_ELLIPSOIDS
        for obj in root.objects
        if obj.get("cgn_role") == "atoms"
        for modifier in obj.modifiers
    ):
        _update_model(scene, context)
        return
    factor = _ellipsoid_probability_factor(scene.cgn_ellipsoid_probability)
    for obj in root.objects:
        if obj.get("cgn_role") != "atoms":
            continue
        is_hydrogen = str(obj.get("cgn_element", "")).upper() == "H"
        atom_factor = 1.0 if is_hydrogen else factor
        updated = False
        for modifier in obj.modifiers:
            if (
                modifier.type == "NODES"
                and modifier.node_group is not None
                and modifier.node_group.name == _NODE_GROUP_ELLIPSOIDS
            ):
                try:
                    _set_modifier_input(
                        modifier,
                        modifier.node_group,
                        "Probability Scale",
                        atom_factor,
                    )
                    updated = True
                except Exception:
                    traceback.print_exc()
        if updated:
            obj.update_tag(refresh={"OBJECT", "DATA"})
    # A failed depsgraph refresh must not break the rebuild.
    try:
        context.view_layer.update()
    except Exception:  # nosec B110
        pass


def _make_atom_objects(root, atoms):
    by_element = {}
    for atom in atoms:
        element = str(atom.get("element", "X")).upper()
        by_element.setdefault(element, []).append(atom)

    model = _current_model()
    ellipsoids = model == "ELLIPSOID"
    scene = getattr(bpy.context, "scene", None)
    if scene is not None:
        _ORTEP_VIEW_SIGNATURES.pop(scene.as_pointer(), None)
    if ellipsoids:
        node_group = _make_ellipsoid_node_group()
        hydrogen_node_group = _make_node_group(_NODE_GROUP_ATOMS, is_bond_group=False)
        scene = getattr(bpy.context, "scene", None)
        inner_material, ellipse_material = _make_ortep_materials(scene)
        probability = _ellipsoid_probability_factor(
            getattr(scene, "cgn_ellipsoid_probability", 50.0)
        )
    else:
        node_group = _make_node_group(_NODE_GROUP_ATOMS, is_bond_group=False)
        hydrogen_node_group = node_group
        probability = None
        inner_material = None
        ellipse_material = None
    for element, element_atoms in sorted(by_element.items()):
        scene = bpy.context.scene
        style = _atom_style(scene, element)
        size_scale = scene.cgn_hydrogen_scale if element == "H" and model == "ELLIPSOID" else 1.0
        is_ortep_ellipsoid = ellipsoids and element != "H"
        mesh = bpy.data.meshes.new(f"CGN_Atoms_{element}_Points")
        mesh.from_pydata(
            [_display_point(atom["cart"]) for atom in element_atoms],
            [],
            [],
        )
        if is_ortep_ellipsoid:
            _add_ellipsoid_attributes(mesh, element_atoms)
        mesh.update()
        obj = bpy.data.objects.new(f"CGN_Atoms_{element}", mesh)
        obj["cgn_role"] = "atoms"
        obj["cgn_element"] = element
        obj["cgn_vdw_radius"] = float(element_atoms[0].get("vdw_radius", _DEFAULT_VDW_RADIUS))
        _link_structure_object(root, obj)
        if element == "H" and not _show_hydrogens():
            obj.hide_viewport = True
            obj.hide_render = True
        material = _make_material(f"CGN_Mat_{element}", style.color, style.roughness)
        if is_ortep_ellipsoid:
            _add_geometry_nodes_modifier(
                obj,
                node_group,
                material=material,
                probability=1.0 if element == "H" else probability,
                inner_material=inner_material,
                ellipse_material=ellipse_material,
            )
        else:
            if ellipsoids:
                node_group_for_atom = hydrogen_node_group
                radius = obj["cgn_vdw_radius"] * _BALL_ATOM_VDW_FACTOR * size_scale * _DISPLAY_SCALE
            elif model == "BALL_STICK":
                node_group_for_atom = node_group
                radius = obj["cgn_vdw_radius"] * style.size * _DISPLAY_SCALE
            else:
                node_group_for_atom = node_group
                radius = _atom_radius(obj["cgn_vdw_radius"], model)
                radius *= size_scale
            _add_geometry_nodes_modifier(obj, node_group_for_atom, radius, material)
    _sync_ortep_view_timer(scene)


def _rebuild_atom_objects(root, atoms):
    for obj in list(root.objects):
        if obj.get("cgn_role") == "atoms":
            _remove_object(obj)
    _make_atom_objects(root, atoms)


def _update_growth_selection(root, atoms, indices):
    """Persist the selected-atom indices and refresh the highlight object.

    Used at modal boundaries and after structural operations, where persistence
    is the point.  The highlight mesh itself is reused in place via
    ``_set_growth_selection_mesh`` so repeated updates do not rebuild the
    object/material/modifier graph.
    """
    root["cgn_selected_indices"] = json.dumps(sorted(set(indices)))
    _set_growth_selection_mesh(root, atoms, indices)


def _refresh_growth_selection(root, atoms, indices):
    """Refresh only the on-screen highlight, without touching persisted state.

    The selection modal already keeps the live set in memory during the drag,
    so re-serializing ``cgn_selected_indices`` on every click/box release is
    wasted work; the value is only read back at a modal boundary.
    """
    _set_growth_selection_mesh(root, atoms, indices)


def _set_growth_selection_mesh(root, atoms, indices):
    """Update the highlight point object for the selected atoms.

    Reuses the existing ``growth_selection`` object (and its mesh, material and
    Geometry-Nodes modifier) when present, only rewriting the mesh vertices;
    it is created once and removed when nothing is selected.
    """
    selected_atoms = [atoms[index] for index in sorted(set(indices)) if 0 <= index < len(atoms)]
    obj = next(
        (o for o in root.objects if o.get("cgn_role") == "growth_selection"),
        None,
    )
    if not selected_atoms:
        if obj is not None:
            _remove_object(obj)
        return
    if obj is None:
        mesh = bpy.data.meshes.new("CGN_GrowthSelection_Points")
        obj = bpy.data.objects.new("CGN_GrowthSelection", mesh)
        obj["cgn_role"] = "growth_selection"
        _link_structure_object(root, obj)
        material = _make_material("CGN_GrowthSelection_Material", (1.0, 0.48, 0.02, 1.0))
        _add_geometry_nodes_modifier(
            obj,
            _make_node_group(_NODE_GROUP_ATOMS, is_bond_group=False),
            0.9 * _DISPLAY_SCALE,
            material,
        )
    # ``from_pydata`` on a mesh that already has vertices cannot resize it
    # (the co buffer length is fixed), so drop the old geometry first and
    # rewrite in place.  The object, material and Geometry-Nodes modifier are
    # still reused --- only the mesh data is rewritten, not the object graph.
    obj.data.clear_geometry()
    obj.data.from_pydata([_display_point(atom["cart"]) for atom in selected_atoms], [], [])
    obj.data.update()
