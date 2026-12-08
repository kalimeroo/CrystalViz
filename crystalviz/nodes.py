"""Geometry-Nodes group builders for the atom, bond, cell and polyhedra models."""

import bpy

from .blender.objects import _ensure_shade_smooth
from .constants import (
    _DEFAULT_BOND_RADIUS,
    _DISPLAY_SCALE,
    _HAPTIC_DASH_GAP,
    _HAPTIC_DASH_LENGTH,
    _NODE_GROUP_HAPTIC,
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


def _ensure_haptic_shade_smooth(node_group):
    """Add a Set Shade Smooth node to the haptic dash group if it is missing.

    Graphs built before the dash cylinders were shade-smoothed leave every
    fragment as a flat-shaded prism; the node is spliced between Realize
    Instances and Set Material, exactly where the fresh builder puts it, so a
    scene saved by an earlier build picks up the round dots without a rebuild.
    """
    if any(node.bl_idname == "GeometryNodeSetShadeSmooth" for node in node_group.nodes):
        return
    realize = next(
        (node for node in node_group.nodes if node.bl_idname == "GeometryNodeRealizeInstances"),
        None,
    )
    set_material = next(
        (node for node in node_group.nodes if node.bl_idname == "GeometryNodeSetMaterial"),
        None,
    )
    if realize is None or set_material is None:
        return
    link = next(
        (
            link
            for link in node_group.links
            if link.from_node == realize and link.to_node == set_material
        ),
        None,
    )
    if link is None:
        return
    try:
        smooth = node_group.nodes.new("GeometryNodeSetShadeSmooth")
    except RuntimeError:
        return
    smooth.location = (300, 100)
    source_socket = link.from_socket
    node_group.links.remove(link)
    node_group.links.new(source_socket, smooth.inputs["Geometry"])
    node_group.links.new(smooth.outputs["Geometry"], set_material.inputs["Geometry"])


def _make_haptic_node_group():
    """Geometry-Nodes graph that dashes the dotted haptic bonds.

    Each mesh edge of the haptic object is one metal->ring-centroid line; the
    graph resamples it to a length-based dotted run, instances a capped
    cylinder at every sample (``fill_type`` NGON bakes the caps into the
    primitive, so no per-object Fill Caps plumbing is needed), aligns each
    cylinder with the curve tangent and shade-smooths the fragments so every
    dot reads as a round tube rather than a faceted prism.  ``Dash Length`` /
    ``Dash Gap`` are live modifier inputs in display units, so the dot pattern
    can be retuned without rebuilding the mesh (``_update_haptic_bond_style``
    just rewrites the inputs).
    """
    from .ui.props import _apply_quality_settings

    node_group = bpy.data.node_groups.get(_NODE_GROUP_HAPTIC)
    if node_group is not None:
        # Splice in the shade-smooth node when the group predates it (a scene
        # saved by an earlier build), exactly like ``_ensure_shade_smooth``
        # retrofits the atom groups.
        _ensure_haptic_shade_smooth(node_group)
        # Re-apply the scene's quality preset exactly like the other groups:
        # the cylinder's vertex count follows the bond resolution.
        _apply_quality_settings(getattr(bpy.context, "scene", None))
        return node_group

    node_group = bpy.data.node_groups.new(_NODE_GROUP_HAPTIC, "GeometryNodeTree")
    geometry_in = node_group.interface.new_socket(
        name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"
    )
    radius_in = node_group.interface.new_socket(
        name="Radius", in_out="INPUT", socket_type="NodeSocketFloat"
    )
    radius_in.default_value = _DEFAULT_BOND_RADIUS
    material_in = node_group.interface.new_socket(
        name="Material", in_out="INPUT", socket_type="NodeSocketMaterial"
    )
    dash_length_in = node_group.interface.new_socket(
        name="Dash Length", in_out="INPUT", socket_type="NodeSocketFloat"
    )
    dash_length_in.default_value = _HAPTIC_DASH_LENGTH * _DISPLAY_SCALE
    dash_gap_in = node_group.interface.new_socket(
        name="Dash Gap", in_out="INPUT", socket_type="NodeSocketFloat"
    )
    dash_gap_in.default_value = _HAPTIC_DASH_GAP * _DISPLAY_SCALE
    geometry_out = node_group.interface.new_socket(
        name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
    )

    nodes = node_group.nodes
    links = node_group.links
    group_in = nodes.new("NodeGroupInput")
    group_out = nodes.new("NodeGroupOutput")
    mesh_to_curve = nodes.new("GeometryNodeMeshToCurve")
    dash_step = nodes.new("ShaderNodeMath")
    dash_step.operation = "ADD"
    resample = nodes.new("GeometryNodeResampleCurve")
    resample.inputs["Mode"].default_value = "Length"
    tangent = nodes.new("GeometryNodeInputTangent")
    # Align Rotation to Vector: the newer node.  The old Align Euler to Vector
    # (FunctionNodeAlignEulerToVector) is deprecated in Blender 5.3, and its
    # input Euler no longer composes with the rotation sockets this graph uses.
    align = nodes.new("FunctionNodeAlignRotationToVector")
    align.axis = "Z"
    cylinder = nodes.new("GeometryNodeMeshCylinder")
    cylinder.fill_type = "NGON"
    cylinder.inputs["Vertices"].default_value = 12
    instance = nodes.new("GeometryNodeInstanceOnPoints")
    realize = nodes.new("GeometryNodeRealizeInstances")
    smooth = nodes.new("GeometryNodeSetShadeSmooth")
    set_material = nodes.new("GeometryNodeSetMaterial")

    group_in.location = (-1000, 0)
    mesh_to_curve.location = (-800, 150)
    dash_step.location = (-450, -250)
    resample.location = (-600, 150)
    tangent.location = (-450, 350)
    align.location = (-250, 350)
    cylinder.location = (-350, -150)
    instance.location = (0, 100)
    realize.location = (220, 100)
    smooth.location = (300, 100)
    set_material.location = (420, 100)
    group_out.location = (620, 100)

    links.new(group_in.outputs[geometry_in.identifier], mesh_to_curve.inputs["Mesh"])
    links.new(mesh_to_curve.outputs["Curve"], resample.inputs["Curve"])
    links.new(group_in.outputs[dash_length_in.identifier], dash_step.inputs[0])
    links.new(group_in.outputs[dash_gap_in.identifier], dash_step.inputs[1])
    links.new(dash_step.outputs[0], resample.inputs["Length"])
    links.new(tangent.outputs["Tangent"], align.inputs["Vector"])
    links.new(align.outputs["Rotation"], instance.inputs["Rotation"])
    links.new(resample.outputs["Curve"], instance.inputs["Points"])
    links.new(group_in.outputs[radius_in.identifier], cylinder.inputs["Radius"])
    links.new(group_in.outputs[dash_length_in.identifier], cylinder.inputs["Depth"])
    links.new(cylinder.outputs["Mesh"], instance.inputs["Instance"])
    links.new(instance.outputs["Instances"], realize.inputs["Geometry"])
    links.new(realize.outputs["Geometry"], smooth.inputs["Geometry"])
    links.new(smooth.outputs["Geometry"], set_material.inputs["Geometry"])
    links.new(group_in.outputs[material_in.identifier], set_material.inputs["Material"])
    links.new(set_material.outputs["Geometry"], group_out.inputs[geometry_out.identifier])
    _apply_quality_settings(getattr(bpy.context, "scene", None))
    return node_group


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
