"""Object creation, linking and parenting under the structure root."""

import json

import bpy
from mathutils import Matrix

from ..constants import _STRUCTURE_ROOT_NAME, _STRUCTURE_ROOT_ROLE, _display_point


def _ensure_shade_smooth(node_group):
    """Add a Set Shade Smooth node to an atom node group if it is missing."""
    for node in node_group.nodes:
        if node.bl_idname == "GeometryNodeSetShadeSmooth":
            return
    instance = next(
        (node for node in node_group.nodes if node.bl_idname == "GeometryNodeInstanceOnPoints"),
        None,
    )
    if instance is None:
        return
    link = next(
        (
            link
            for link in node_group.links
            if link.to_node == instance and link.to_socket.name == "Instance"
        ),
        None,
    )
    if link is None:
        return
    try:
        smooth = node_group.nodes.new("GeometryNodeSetShadeSmooth")
    except RuntimeError:
        return
    smooth.location = (0, -150)
    source_socket = link.from_socket
    node_group.links.remove(link)
    node_group.links.new(source_socket, smooth.inputs["Geometry"])
    node_group.links.new(smooth.outputs["Geometry"], instance.inputs["Instance"])


def _structure_root_object(root):
    """The Empty carrying the structure's display transform, or ``None``."""
    if root is None:
        return None
    for obj in root.objects:
        if obj.get("cgn_role") == _STRUCTURE_ROOT_ROLE:
            return obj
    return None


def _structure_world_matrix(root):
    """World matrix applied to every displayed point, or ``None``.

    ``None`` means the structure has no root Empty yet, so its display points
    are already in world space (the behaviour before the Empty existed).
    """
    empty = _structure_root_object(root)
    if empty is None:
        return None
    return empty.matrix_world.copy()


def _ensure_structure_root_object(root):
    """Return the root Empty, creating it and adopting the existing objects.

    Objects created before the Empty existed (a structure imported by an older
    build) keep their current world position: the parent inverse absorbs the
    Empty's transform, which is the identity for a freshly created one.
    """
    empty = _structure_root_object(root)
    if empty is None:
        empty = bpy.data.objects.new(_STRUCTURE_ROOT_NAME, None)
        empty["cgn_role"] = _STRUCTURE_ROOT_ROLE
        empty.empty_display_type = "PLAIN_AXES"
        empty.empty_display_size = 1.0
        empty.rotation_mode = "XYZ"
        root.objects.link(empty)
    parent_inverse = empty.matrix_world.inverted()
    for obj in root.objects:
        if obj is empty or obj.parent is not None:
            continue
        obj.parent = empty
        obj.matrix_parent_inverse = parent_inverse
    return empty


def _structure_origin_offset_display(root):
    """Display-space re-homing vector from the stored COG offset, or ``None``.

    ``cgn_origin_offset`` holds the structure-frame centre of gravity of the
    displayed atoms in Ångström (the mean of the atom cart positions).  Every
    displayed object is re-homed by ``-offset`` through its location, so the
    controller Empty's pivot (the gizmo) sits on the centre of gravity while
    the mesh coordinates stay in the untouched crystallographic frame.
    Returns ``None`` when no offset is stored (or it is malformed), meaning
    objects keep their unshifted placement.
    """
    if root is None:
        return None
    raw = root.get("cgn_origin_offset")
    if not raw:
        return None
    try:
        offset = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(offset, (list, tuple)) or len(offset) != 3:
        return None
    return _display_point(offset)


def _apply_origin_offset(root):
    """Re-home every displayed object by the stored COG offset.

    Applies ``location = -offset`` to each object already displayed (the
    rebuild path already homes newly linked objects through
    ``_link_structure_object``).  With no offset stored every location is
    cleared back to zero — that is what Reset Transform relies on to undo
    the centring.
    """
    empty = _structure_root_object(root)
    if empty is None:
        return
    offset = _structure_origin_offset_display(root)
    for obj in root.objects:
        if obj is empty or not obj.get("cgn_role"):
            continue
        if offset is not None:
            obj.location = tuple(-float(value) for value in offset)
        else:
            obj.location = (0.0, 0.0, 0.0)


def _link_structure_object(root, obj):
    """Link a structure object into *root* and hang it on the root Empty.

    The identity parent inverse keeps the object's mesh coordinates in the
    structure's own frame, so the object follows the Empty's transform and a
    rebuild (Fill/Grow/Delete recreate objects, never the Empty) keeps the
    placement the user gave the structure.  The COG offset rides the object
    location (``-offset``), so the gizmo pivot can be parked on the centre of
    gravity without ever touching the crystallographic coordinates.
    """
    empty = _ensure_structure_root_object(root)
    root.objects.link(obj)
    obj.parent = empty
    obj.matrix_parent_inverse = Matrix.Identity(4)
    offset = _structure_origin_offset_display(root)
    if offset is not None:
        obj.location = tuple(-float(value) for value in offset)
    return obj
