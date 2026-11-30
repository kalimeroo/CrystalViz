"""The scene's current rendering model and its atom radii and styles."""

import math

import bpy

from ..constants import (
    _BALL_ATOM_VDW_FACTOR,
    _DEFAULT_COLOR,
    _DISPLAY_SCALE,
    _ELEMENT_COLORS,
    _MODEL_ITEMS,
    _SPACE_FILLING_ATOM_VDW_FACTOR,
    _WIRE_RADIUS_DEFAULT,
)


def _current_model(scene=None):
    """Return the active rendering model name."""
    if scene is None:
        scene = getattr(bpy.context, "scene", None)
    model = getattr(scene, "cgn_model", "BALL_STICK") if scene else "BALL_STICK"
    if model not in {item[0] for item in _MODEL_ITEMS}:
        model = "BALL_STICK"
    return model


def _atom_radius(vdw_radius, model=None):
    """Display-space atom radius for the active model."""
    if model is None:
        model = _current_model()
    if model == "WIRE_STICKS":
        scene = getattr(bpy.context, "scene", None)
        wire_radius = getattr(scene, "cgn_wire_sticks_radius", _WIRE_RADIUS_DEFAULT)
        return float(wire_radius) * _DISPLAY_SCALE
    if model == "SPACE_FILLING":
        factor = _SPACE_FILLING_ATOM_VDW_FACTOR
    else:
        factor = _BALL_ATOM_VDW_FACTOR
    return float(vdw_radius) * factor * _DISPLAY_SCALE


def _atom_style(scene, element):
    if int(scene.get("cgn_atom_style_version", 0)) < 1:
        for existing in scene.cgn_atom_styles:
            if math.isclose(existing.roughness, 0.35, abs_tol=1e-6):
                existing.roughness = 0.25
        scene["cgn_atom_style_version"] = 1
    for style in scene.cgn_atom_styles:
        if style.element == element:
            return style
    color = _ELEMENT_COLORS.get(element, _DEFAULT_COLOR)
    material = bpy.data.materials.get(f"CGN_Mat_{element}")
    if material is not None:
        color = tuple(material.diffuse_color)
    style = scene.cgn_atom_styles.add()
    style.element = element
    style.color = color
    style.roughness = 0.25
    return style


def _existing_atom_style(scene, element):
    """Read-only style lookup, safe to call from panel ``draw``.

    Mutating scene data during redraw (the legacy migration and style creation
    in ``_atom_style``) is not allowed, so panels must never call that helper.
    Styles are created by the import/bond-rebuild paths instead; elements with
    no style yet are drawn as a hint until the next structural operation.
    """
    for style in scene.cgn_atom_styles:
        if style.element == element:
            return style
    return None


def _show_hydrogens():
    scene = getattr(bpy.context, "scene", None)
    if scene is None:
        return True
    return bool(getattr(scene, "cgn_show_hydrogens", True))


def _hide_polyhedron_bonds(scene=None):
    """True when centre→ligand bonds must not be drawn (Polyhedra panel)."""
    if scene is None:
        scene = getattr(bpy.context, "scene", None)
    if scene is None:
        return False
    return bool(getattr(scene, "cgn_hide_polyhedron_bonds", False))
