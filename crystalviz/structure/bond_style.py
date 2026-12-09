"""Property-driven bond style updates."""

from ..blender.collections import _active_root
from ..blender.modifiers import _set_modifier_input
from ..debounce import _debounce
from ..materials import _make_material
from .bonds import (
    _rebuild_bonds,
    _update_delocalised_dash_style,
    _update_haptic_bond_style,
)


def _update_bond_style(scene, context):
    _debounce("bond_style", lambda: _rebuild_bonds(scene))


def _update_haptic_bonds(scene, context):
    """Show/hide the dotted metal->ring-centroid haptic bonds.

    Haptic bonds are computed from the metal-bonding rings of the full drawn
    graph, so toggling them rebuilds the bond objects (debounced like the
    other ChemDraw toggles).
    """
    _debounce("haptic_bonds", lambda: _rebuild_bonds(scene))


def _update_hide_polyhedron_bonds(scene, context):
    """Hide/show the centre→ligand bonds by rebuilding the bond objects.

    Bonds are baked per element pair, so the spoke mask is applied while they
    are built; toggling therefore rebuilds them (debounced like the other bond
    style changes).
    """
    _debounce("polyhedron_bonds", lambda: _rebuild_bonds(scene))


def _update_bond_radius_scale(scene, context):
    if scene.cgn_model in {"WIRE_STICKS", "SPACE_FILLING"}:
        return
    root = _active_root(scene)
    if root is None:
        return
    bonds = [
        obj
        for obj in root.objects
        if obj.get("cgn_role") == "bonds"
        and not obj.get("cgn_aromatic_torus")
        and not obj.get("cgn_haptic_bond")
        and not obj.get("cgn_delocalised_dash")
        and int(obj.get("cgn_bond_order", 1)) == 1
    ]
    if any("cgn_base_radius" not in obj for obj in bonds):
        _rebuild_bonds(scene)
        root = _active_root(scene)
        bonds = [
            obj
            for obj in root.objects
            if obj.get("cgn_role") == "bonds"
            and not obj.get("cgn_aromatic_torus")
            and not obj.get("cgn_haptic_bond")
            and not obj.get("cgn_delocalised_dash")
            and int(obj.get("cgn_bond_order", 1)) == 1
        ]
    for obj in bonds:
        radius = float(obj["cgn_base_radius"]) * scene.cgn_bond_radius_scale
        for modifier in obj.modifiers:
            if modifier.type == "NODES" and modifier.node_group is not None:
                _set_modifier_input(modifier, modifier.node_group, "Radius", radius)
                obj.update_tag(refresh={"OBJECT", "DATA"})
    # The haptic dots reuse the order-1 bond radius (see
    # ``_haptic_displayed_radius``), so the general scale resizes them too.
    if any(obj.get("cgn_role") == "bonds" and obj.get("cgn_haptic_bond") for obj in root.objects):
        _update_haptic_bond_style(scene, context)
    if context.view_layer is not None:
        context.view_layer.update()


def _update_multiple_bond_radius_scale(scene, context):
    root = _active_root(scene)
    if root is None:
        return
    bonds = [
        obj
        for obj in root.objects
        if obj.get("cgn_role") == "bonds" and int(obj.get("cgn_bond_order", 1)) > 1
    ]
    if any("cgn_base_radius" not in obj for obj in bonds):
        _rebuild_bonds(scene)
        root = _active_root(scene)
        bonds = [
            obj
            for obj in root.objects
            if obj.get("cgn_role") == "bonds" and int(obj.get("cgn_bond_order", 1)) > 1
        ]
    for obj in bonds:
        radius = float(obj["cgn_base_radius"]) * scene.cgn_multiple_bond_radius_scale
        for modifier in obj.modifiers:
            if modifier.type == "NODES" and modifier.node_group is not None:
                _set_modifier_input(modifier, modifier.node_group, "Radius", radius)
                obj.update_tag(refresh={"OBJECT", "DATA"})
    # The delocalised 1.5 dash strokes are drawn at the multiple-bond radius
    # (see ``_delocalised_displayed_radius``), so the Multiple Bond Radius
    # slider resizes them with the solid double strokes they pair with.
    if any(
        obj.get("cgn_role") == "bonds" and obj.get("cgn_delocalised_dash") for obj in root.objects
    ):
        _update_delocalised_dash_style(scene, context)
    if context.view_layer is not None:
        context.view_layer.update()


def _update_bond_color(scene, context):
    if scene.cgn_bond_style != "SINGLE_COLOR":
        return
    root = _active_root(scene)
    if root is None:
        return
    for obj in root.objects:
        if (
            obj.get("cgn_role") != "bonds"
            or obj.get("cgn_bond_element")
            or obj.get("cgn_aromatic_torus")
            or obj.get("cgn_haptic_bond")
            or obj.get("cgn_delocalised_dash")
        ):
            continue
        pair_name = str(obj.get("cgn_pair", "")).replace("|", "_")
        if not pair_name:
            continue
        material = _make_material(f"CGN_Bond_Mat_{pair_name}", scene.cgn_bond_color)
        for modifier in obj.modifiers:
            if modifier.type == "NODES" and modifier.node_group is not None:
                _set_modifier_input(modifier, modifier.node_group, "Material", material)
                obj.update_tag(refresh={"OBJECT", "DATA"})
    # The haptic dots share the scene bond colour in single-colour style
    # (see ``_haptic_bond_material``), so a colour edit recolours them too.
    if any(obj.get("cgn_role") == "bonds" and obj.get("cgn_haptic_bond") for obj in root.objects):
        _update_haptic_bond_style(scene, context)
    # The delocalised 1.5 dashes share the scene bond colour in single-colour
    # style too (see ``_delocalised_dash_material``).
    if any(
        obj.get("cgn_role") == "bonds" and obj.get("cgn_delocalised_dash") for obj in root.objects
    ):
        _update_delocalised_dash_style(scene, context)
    if context.view_layer is not None:
        context.view_layer.update()
