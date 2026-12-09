"""Unit-cell edges, faces and markers."""

import json
import math

import bpy
from mathutils import Vector

from ..blender.collections import _active_root, _remove_object
from ..blender.modifiers import _set_modifier_input
from ..blender.objects import _link_structure_object
from ..constants import _CIF_CELL_VALUE_RE, _DISPLAY_SCALE, _MAX_FILL_REPEATS, _display_point
from ..materials import _make_unit_cell_edge_material, _make_unit_cell_face_material
from ..nodes import _make_unit_cell_node_group
from ..style import _unit_cell_values


def _cell_corner(cell_matrix, fx, fy, fz):
    return tuple(
        fx * cell_matrix[axis] + fy * cell_matrix[3 + axis] + fz * cell_matrix[6 + axis]
        for axis in range(3)
    )


def _cell_column(cell_matrix, offset):
    """One orthogonalised cell vector (a, b or c at *offset* 0/3/6) as a Vector."""
    return Vector(tuple(cell_matrix[offset + axis] for axis in range(3)))


def _clear_unit_cell(root):
    for obj in list(root.objects):
        if obj.get("cgn_role") not in {
            "unit_cell",
            "unit_cell_edge",
            "unit_cell_face",
            "unit_cell_marker",
        }:
            continue
        _remove_object(obj)


def _stored_cell_matrix(root):
    raw = root.get("cgn_cell_matrix", "")
    if not raw:
        return None
    try:
        matrix = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(matrix, (list, tuple)) or len(matrix) != 9:
        return None
    return matrix


def _show_unit_cell(root, cell_matrix, settings=None, repeats=(1, 1, 1)):
    """Draw one or more unit cells as a single Geometry-Nodes object.

    Faces, beveled edges and corner markers all live in one mesh; the
    single GN modifier rebuilds the edges and markers from the mesh, so the
    panel can still adjust face/edge color, transparency and thickness.
    """
    _clear_unit_cell(root)
    _face, _alpha, _edge, thickness = _unit_cell_values(settings)
    edge_corners = [
        (index, index ^ (1 << bit))
        for index in range(8)
        for bit in range(3)
        if index < (index ^ (1 << bit))
    ]
    face_corners = (
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    )
    # Deduplicate grid corners so markers instance once per unique corner.
    corner_index = {}
    corner_positions = []

    def corner(i, j, k, tx, ty, tz):
        key = (i + tx, j + ty, k + tz)
        if key in corner_index:
            return corner_index[key]
        position = _display_point(_cell_corner(cell_matrix, i + tx, j + ty, k + tz))
        index = len(corner_positions)
        corner_index[key] = index
        corner_positions.append(position)
        return index

    edges = []
    faces = []
    for tx in range(repeats[0]):
        for ty in range(repeats[1]):
            for tz in range(repeats[2]):
                base_indices = [
                    corner(i, j, k, tx, ty, tz)
                    for i in range(2)
                    for j in range(2)
                    for k in range(2)
                ]
                # base_indices order matches the original 0..7 corner order:
                # i outer, j middle, k inner -> index = i*4 + j*2 + k
                for first, second in edge_corners:
                    edges.append((base_indices[first], base_indices[second]))
                for face in face_corners:
                    faces.append(tuple(base_indices[index] for index in face))

    mesh = bpy.data.meshes.new("CGN_UnitCell")
    mesh.from_pydata(corner_positions, edges, faces)
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = False

    node_group = _make_unit_cell_node_group()
    obj = bpy.data.objects.new("CGN_UnitCell", mesh)
    obj["cgn_role"] = "unit_cell"
    # Remember the inputs this mesh was built from, so the refresh guard can
    # compare the actual matrix/grid instead of guessing from the vertex count.
    obj["cgn_unit_cell_matrix"] = json.dumps([float(value) for value in cell_matrix])
    obj["cgn_unit_cell_repeats"] = json.dumps([int(value) for value in repeats])
    _link_structure_object(root, obj)

    modifier = obj.modifiers.new("Geometry Nodes", "NODES")
    modifier.node_group = node_group
    face_material = _make_unit_cell_face_material(settings)
    edge_material = _make_unit_cell_edge_material(settings)
    _set_modifier_input(modifier, node_group, "Face Material", face_material)
    _set_modifier_input(modifier, node_group, "Edge Material", edge_material)
    _set_modifier_input(modifier, node_group, "Edge Thickness", thickness * _DISPLAY_SCALE)
    _set_modifier_input(modifier, node_group, "Marker Radius", thickness * _DISPLAY_SCALE)
    obj.update_tag(refresh={"OBJECT", "DATA"})


def _update_unit_cell_objects(obj, cell_matrix, repeats, settings):
    _face, _alpha, _edge, thickness = _unit_cell_values(settings)
    node_group = _make_unit_cell_node_group()
    if obj.modifiers and obj.modifiers[0].type == "NODES":
        modifier = obj.modifiers[0]
    else:
        modifier = obj.modifiers.new("Geometry Nodes", "NODES")
        modifier.node_group = node_group
    modifier.node_group = node_group
    face_material = _make_unit_cell_face_material(settings)
    edge_material = _make_unit_cell_edge_material(settings)
    _set_modifier_input(modifier, node_group, "Face Material", face_material)
    _set_modifier_input(modifier, node_group, "Edge Material", edge_material)
    _set_modifier_input(modifier, node_group, "Edge Thickness", thickness * _DISPLAY_SCALE)
    _set_modifier_input(modifier, node_group, "Marker Radius", thickness * _DISPLAY_SCALE)
    obj.update_tag(refresh={"OBJECT", "DATA"})


def _unit_cell_signature(obj):
    """Inputs the current box mesh was built from, or ``None`` if unknown.

    Boxes created before this property existed (or manually edited meshes)
    return ``None`` so the caller rebuilds them once from the real settings.
    """
    if obj is None:
        return None
    try:
        matrix = json.loads(obj.get("cgn_unit_cell_matrix", ""))
        repeats = json.loads(obj.get("cgn_unit_cell_repeats", ""))
    except (TypeError, ValueError):
        return None
    if not isinstance(matrix, (list, tuple)) or len(matrix) != 9:
        return None
    if not isinstance(repeats, (list, tuple)) or len(repeats) != 3:
        return None
    return (
        [float(value) for value in matrix],
        [int(value) for value in repeats],
    )


def _apply_unit_cell_settings(scene):
    """Show, hide, or restyle the active structure's unit-cell box."""
    root = _active_root(scene)
    if root is None:
        return
    settings = getattr(scene, "cgn_unit_cell_settings", None)
    if settings is not None and not settings.show_unit_cell:
        _clear_unit_cell(root)
        return
    cell_matrix = _stored_cell_matrix(root)
    if not cell_matrix:
        _clear_unit_cell(root)
        return
    try:
        repeats = tuple(
            max(1, min(_MAX_FILL_REPEATS, int(value)))
            for value in json.loads(root.get("cgn_cell_pack_repeats", "[1, 1, 1]"))
        )
    except (TypeError, ValueError):
        repeats = (1, 1, 1)
    if len(repeats) != 3:
        repeats = (1, 1, 1)
    obj = next((o for o in root.objects if o.get("cgn_role") == "unit_cell"), None)
    # Legacy objects from older builds: remove them and rebuild as one.
    legacy = [
        o
        for o in root.objects
        if o.get("cgn_role") in {"unit_cell_edge", "unit_cell_face", "unit_cell_marker"}
    ]
    if legacy:
        _clear_unit_cell(root)
        obj = None
    signature = (
        [float(value) for value in cell_matrix],
        [int(value) for value in repeats],
    )
    if obj is None or _unit_cell_signature(obj) != signature:
        _show_unit_cell(root, cell_matrix, settings, repeats)
        return
    _update_unit_cell_objects(obj, cell_matrix, repeats, settings)


# --------------------------------------------------------------------------
# Render quality: sphere/bond resolution presets.
# --------------------------------------------------------------------------


def _format_cell_parameter(value, cif_value="", angle=False):
    """Keep CIF standard uncertainties visible and avoid trailing angle zeros."""
    token = str(cif_value or "").strip()
    if token not in {"", ".", "?"} and _CIF_CELL_VALUE_RE.fullmatch(token):
        if angle and "(" not in token:
            numeric = float(token)
            if numeric.is_integer():
                return str(int(numeric))
        return token
    numeric = float(value)
    if angle and math.isclose(numeric, round(numeric), abs_tol=1e-9):
        return str(int(round(numeric)))
    return f"{numeric:.3f}" if angle else f"{numeric:.4f}"
