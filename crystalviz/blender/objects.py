"""Object creation, linking and parenting under the structure root."""

import bpy
from mathutils import Matrix

from ..constants import _STRUCTURE_ROOT_NAME, _STRUCTURE_ROOT_ROLE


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


def _link_structure_object(root, obj):
    """Link a structure object into *root* and hang it on the root Empty.

    The identity parent inverse keeps the object's mesh coordinates in the
    structure's own frame, so the object follows the Empty's transform and a
    rebuild (Fill/Grow/Delete recreate objects, never the Empty) keeps the
    placement the user gave the structure.
    """
    empty = _ensure_structure_root_object(root)
    root.objects.link(obj)
    obj.parent = empty
    obj.matrix_parent_inverse = Matrix.Identity(4)
    return obj
