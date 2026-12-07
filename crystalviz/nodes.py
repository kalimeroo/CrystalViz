"""Geometry-Nodes group builders for the atom, bond, cell and polyhedra models."""

import bpy

from .blender.objects import _ensure_shade_smooth
from .constants import (
    _DEFAULT_BOND_RADIUS,
    _DISPLAY_SCALE,
    _NODE_GROUP_POLYHEDRA,
    _UNIT_CELL_EDGE_THICKNESS,
)


def _socket_identifier(node_group, name, in_out="INPUT"):
    for item in node_group.interface.items_tree:
        if item.item_type == "SOCKET" and item.in_out == in_out and item.name == name:
            return item.identifier
    raise RuntimeError(f"Geometry Nodes socket '{name}' was not created.")


def _make_node_group(name, is_bond_group):
    from .ui.props import _apply_quality_settings

    node_group = bpy.data.node_groups.get(name)
    if node_group is not None:
        if not is_bond_group:
            _ensure_shade_smooth(node_group)
        if is_bond_group:
            _ensure_fill_caps_socket(node_group)
        # Re-apply the scene's quality preset instead of hardcoding the
        # defaults: this helper is called on every rebuild (import, model
        # change, grow, selection highlight), and it must never silently
        # override LOW/HIGH/CUSTOM values chosen by the user.
        _apply_quality_settings(getattr(bpy.context, "scene", None))
        return node_group

    node_group = bpy.data.node_groups.new(name, "GeometryNodeTree")
    geometry_in = node_group.interface.new_socket(
        name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"
    )
    radius_in = node_group.interface.new_socket(
        name="Radius", in_out="INPUT", socket_type="NodeSocketFloat"
    )
    radius_in.default_value = _DEFAULT_BOND_RADIUS if is_bond_group else 0.5 * _DISPLAY_SCALE
    material_in = node_group.interface.new_socket(
        name="Material", in_out="INPUT", socket_type="NodeSocketMaterial"
    )
    fill_caps_in = None
    if is_bond_group:
        fill_caps_in = node_group.interface.new_socket(
            name="Fill Caps", in_out="INPUT", socket_type="NodeSocketBool"
        )
        fill_caps_in.default_value = False
    geometry_out = node_group.interface.new_socket(
        name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
    )

    nodes = node_group.nodes
    links = node_group.links
    group_in = nodes.new("NodeGroupInput")
    group_out = nodes.new("NodeGroupOutput")
    group_in.location = (-600, 0)
    group_out.location = (500, 0)
    if is_bond_group:
        mesh_to_curve = nodes.new("GeometryNodeMeshToCurve")
        profile = nodes.new("GeometryNodeCurvePrimitiveCircle")
        curve_to_mesh = nodes.new("GeometryNodeCurveToMesh")
        set_material = nodes.new("GeometryNodeSetMaterial")
        mesh_to_curve.location = (-350, 100)
        profile.location = (-350, -150)
        curve_to_mesh.location = (-100, 100)
        set_material.location = (150, 100)
        profile.inputs["Resolution"].default_value = 12
        links.new(group_in.outputs[geometry_in.identifier], mesh_to_curve.inputs["Mesh"])
        links.new(mesh_to_curve.outputs["Curve"], curve_to_mesh.inputs["Curve"])
        links.new(profile.outputs["Curve"], curve_to_mesh.inputs["Profile Curve"])
        links.new(group_in.outputs[radius_in.identifier], profile.inputs["Radius"])
        links.new(group_in.outputs[fill_caps_in.identifier], curve_to_mesh.inputs["Fill Caps"])
        links.new(curve_to_mesh.outputs["Mesh"], set_material.inputs["Geometry"])
        links.new(group_in.outputs[material_in.identifier], set_material.inputs["Material"])
        links.new(set_material.outputs["Geometry"], group_out.inputs[geometry_out.identifier])
    else:
        ico = nodes.new("GeometryNodeMeshIcoSphere")
        set_material = nodes.new("GeometryNodeSetMaterial")
        smooth = nodes.new("GeometryNodeSetShadeSmooth")
        instance = nodes.new("GeometryNodeInstanceOnPoints")
        ico.location = (-350, -150)
        set_material.location = (-100, -150)
        smooth.location = (0, -150)
        instance.location = (150, 100)
        ico.inputs["Subdivisions"].default_value = 3
        links.new(group_in.outputs[geometry_in.identifier], instance.inputs["Points"])
        links.new(group_in.outputs[radius_in.identifier], ico.inputs["Radius"])
        links.new(ico.outputs["Mesh"], set_material.inputs["Geometry"])
        links.new(group_in.outputs[material_in.identifier], set_material.inputs["Material"])
        links.new(set_material.outputs["Geometry"], smooth.inputs["Geometry"])
        links.new(smooth.outputs["Geometry"], instance.inputs["Instance"])
        links.new(instance.outputs["Instances"], group_out.inputs[geometry_out.identifier])
    _apply_quality_settings(getattr(bpy.context, "scene", None))
    return node_group


def _ensure_fill_caps_socket(node_group):
    """Add the Fill Caps interface input to an older bond group in place.

    A bond group saved in a previous add-on version (or an older .blend)
    predates the Fill Caps input; the haptic modifier sets it per object, so
    a missing socket is added with its default (False -- normal bonds and the
    delocalised dashes stay open tubes) and wired to the Curve to Mesh node
    exactly like a fresh build.  Nodes in an existing group are shared by
    every bond object, so the socket and link are created once.
    """
    for item in node_group.interface.items_tree:
        if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name == "Fill Caps":
            return
    fill_caps_in = node_group.interface.new_socket(
        name="Fill Caps", in_out="INPUT", socket_type="NodeSocketBool"
    )
    fill_caps_in.default_value = False
    group_in = next(
        (node for node in node_group.nodes if node.bl_idname == "NodeGroupInput"),
        None,
    )
    curve_to_mesh = next(
        (node for node in node_group.nodes if node.bl_idname == "GeometryNodeCurveToMesh"),
        None,
    )
    if group_in is not None and curve_to_mesh is not None and "Fill Caps" in curve_to_mesh.inputs:
        node_group.links.new(
            group_in.outputs[fill_caps_in.identifier],
            curve_to_mesh.inputs["Fill Caps"],
        )


def _make_unit_cell_node_group():
    from .ui.props import _apply_quality_settings

    node_group = bpy.data.node_groups.get("CGN_GN_UnitCell")
    if node_group is not None:
        return node_group
    node_group = bpy.data.node_groups.new("CGN_GN_UnitCell", "GeometryNodeTree")
    geometry_in = node_group.interface.new_socket(
        name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"
    )
    face_material_in = node_group.interface.new_socket(
        name="Face Material", in_out="INPUT", socket_type="NodeSocketMaterial"
    )
    edge_material_in = node_group.interface.new_socket(
        name="Edge Material", in_out="INPUT", socket_type="NodeSocketMaterial"
    )
    edge_thickness_in = node_group.interface.new_socket(
        name="Edge Thickness", in_out="INPUT", socket_type="NodeSocketFloat"
    )
    edge_thickness_in.default_value = _UNIT_CELL_EDGE_THICKNESS * _DISPLAY_SCALE
    marker_radius_in = node_group.interface.new_socket(
        name="Marker Radius", in_out="INPUT", socket_type="NodeSocketFloat"
    )
    marker_radius_in.default_value = _UNIT_CELL_EDGE_THICKNESS * _DISPLAY_SCALE
    geometry_out = node_group.interface.new_socket(
        name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
    )

    nodes = node_group.nodes
    links = node_group.links
    group_in = nodes.new("NodeGroupInput")
    group_out = nodes.new("NodeGroupOutput")
    group_in.location = (-900, 0)
    group_out.location = (900, 0)

    # Branch 1: faces (transparent)
    set_face_mat = nodes.new("GeometryNodeSetMaterial")
    set_face_mat.location = (-300, 200)
    links.new(group_in.outputs[geometry_in.identifier], set_face_mat.inputs["Geometry"])
    links.new(group_in.outputs[face_material_in.identifier], set_face_mat.inputs["Material"])

    # Branch 2: beveled edges
    mesh_to_curve = nodes.new("GeometryNodeMeshToCurve")
    profile = nodes.new("GeometryNodeCurvePrimitiveCircle")
    curve_to_mesh = nodes.new("GeometryNodeCurveToMesh")
    set_edge_mat = nodes.new("GeometryNodeSetMaterial")
    mesh_to_curve.location = (-400, -100)
    profile.location = (-400, -250)
    curve_to_mesh.location = (-150, -100)
    set_edge_mat.location = (100, -100)
    profile.inputs["Resolution"].default_value = 8
    links.new(group_in.outputs[geometry_in.identifier], mesh_to_curve.inputs["Mesh"])
    links.new(mesh_to_curve.outputs["Curve"], curve_to_mesh.inputs["Curve"])
    links.new(profile.outputs["Curve"], curve_to_mesh.inputs["Profile Curve"])
    links.new(group_in.outputs[edge_thickness_in.identifier], profile.inputs["Radius"])
    links.new(curve_to_mesh.outputs["Mesh"], set_edge_mat.inputs["Geometry"])
    links.new(group_in.outputs[edge_material_in.identifier], set_edge_mat.inputs["Material"])

    # Branch 3: corner markers (icospheres on vertices)
    ico = nodes.new("GeometryNodeMeshIcoSphere")
    ico_mat = nodes.new("GeometryNodeSetMaterial")
    smooth = nodes.new("GeometryNodeSetShadeSmooth")
    instance = nodes.new("GeometryNodeInstanceOnPoints")
    realize = nodes.new("GeometryNodeRealizeInstances")
    ico.location = (-400, -400)
    ico_mat.location = (-250, -400)
    smooth.location = (-100, -400)
    instance.location = (150, -300)
    realize.location = (350, -300)
    ico.inputs["Subdivisions"].default_value = 3
    links.new(group_in.outputs[marker_radius_in.identifier], ico.inputs["Radius"])
    links.new(ico.outputs["Mesh"], ico_mat.inputs["Geometry"])
    links.new(group_in.outputs[edge_material_in.identifier], ico_mat.inputs["Material"])
    links.new(ico_mat.outputs["Geometry"], smooth.inputs["Geometry"])
    links.new(smooth.outputs["Geometry"], instance.inputs["Instance"])
    links.new(group_in.outputs[geometry_in.identifier], instance.inputs["Points"])
    links.new(instance.outputs["Instances"], realize.inputs["Geometry"])

    # Join
    join = nodes.new("GeometryNodeJoinGeometry")
    join.location = (700, 0)
    links.new(set_face_mat.outputs["Geometry"], join.inputs["Geometry"])
    links.new(set_edge_mat.outputs["Geometry"], join.inputs["Geometry"])
    links.new(realize.outputs["Geometry"], join.inputs["Geometry"])
    links.new(join.outputs["Geometry"], group_out.inputs[geometry_out.identifier])
    _apply_quality_settings(getattr(bpy.context, "scene", None))
    return node_group


def _make_polyhedra_node_group():
    """Shared Geometry Nodes graph: instance one site prototype on its images.

    A polyhedron is a single canonical mesh (faces + edge tubes, two material
    slots) instanced once per image of the crystallographic site.  The points
    scaffold fed into this group holds one vertex per image, so growing a site
    only appends a point instead of duplicating the whole polyhedron geometry.

    Instances are realized at the end of the graph: that keeps the object
    editable (Apply converts it to an ordinary mesh) and lets every exporter
    see the faces without special-casing instances.  The memory/file-size win
    remains — the prototype is stored once per site and the scaffold is one
    point per image.
    """
    node_group = bpy.data.node_groups.get(_NODE_GROUP_POLYHEDRA)
    if node_group is not None:
        return node_group

    node_group = bpy.data.node_groups.new(_NODE_GROUP_POLYHEDRA, "GeometryNodeTree")
    geometry_in = node_group.interface.new_socket(
        name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"
    )
    node_group.interface.new_socket(
        name="Prototype", in_out="INPUT", socket_type="NodeSocketObject"
    )
    geometry_out = node_group.interface.new_socket(
        name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
    )

    nodes = node_group.nodes
    links = node_group.links
    group_in = nodes.new("NodeGroupInput")
    group_out = nodes.new("NodeGroupOutput")
    info = nodes.new("GeometryNodeObjectInfo")
    instance = nodes.new("GeometryNodeInstanceOnPoints")
    realize = nodes.new("GeometryNodeRealizeInstances")
    group_in.location = (-600, 0)
    info.location = (-350, -150)
    instance.location = (0, 100)
    realize.location = (300, 0)
    group_out.location = (550, 0)

    info.transform_space = "ORIGINAL"
    links.new(group_in.outputs[geometry_in.identifier], instance.inputs["Points"])
    links.new(group_in.outputs["Prototype"], info.inputs["Object"])
    links.new(info.outputs["Geometry"], instance.inputs["Instance"])
    links.new(instance.outputs["Instances"], realize.inputs["Geometry"])
    links.new(realize.outputs["Geometry"], group_out.inputs[geometry_out.identifier])
    return node_group
