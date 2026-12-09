"""Geometry-Nodes group builders for the atom, bond, cell and polyhedra models."""

import math

import bpy

from .blender.objects import _ensure_shade_smooth
from .constants import (
    _CHEMDRAW_DASH_GAP,
    _CHEMDRAW_DASH_LENGTH,
    _DEFAULT_BOND_RADIUS,
    _DISPLAY_SCALE,
    _HAPTIC_DASH_GAP,
    _HAPTIC_DASH_LENGTH,
    _HAPTIC_SHADE_SMOOTH_ANGLE,
    _INTERACTION_DASH_GAP,
    _INTERACTION_DASH_LENGTH,
    _NODE_GROUP_DELOCALISED_DASH,
    _NODE_GROUP_HAPTIC,
    _NODE_GROUP_INTERACTIONS,
    _NODE_GROUP_POLYHEDRA,
    _NODE_GROUP_SMOOTH_BY_ANGLE,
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
    predates the Fill Caps input; normal bond modifiers set it per object, so
    a missing socket is added with its default (False -- plain bond tubes stay
    open at the caps) and wired to the Curve to Mesh node exactly like a fresh
    build.  The haptic-dot and delocalised-dash groups are unaffected: their
    NGON-capped cylinders bake the caps into the primitive, so those fragments
    never read this socket.  Nodes in an existing group are shared by every
    bond object, so the socket and link are created once.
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


def _make_smooth_by_angle_node_group():
    """Replica of the bundled "Smooth by Angle" Essentials asset node group.

    Blender ships Auto Smooth "by angle" as an asset *node group* (Edges to
    Face Groups is not involved): there is no native ``bpy.types`` class for
    it, and the Essentials library is not loadable headless.  This builds the
    official graph node for node -- an Edge Angle thresholded by a
    Less-Equal Compare, an EDGE-domain Set Shade Smooth whose selection keeps
    every edge the mesh already marks smooth unless Ignore Sharpness is set,
    and a FACE-domain Set Shade Smooth behind it that smooths everything the
    edge pass did not make sharp -- so the haptic dash cylinders get the same
    crisp-rim, round-tube shading the user adds by hand, deterministically and
    on every supported Blender.  The group is shared by all haptic dash graphs
    (one data block, like every other CGN group).
    """
    node_group = bpy.data.node_groups.get(_NODE_GROUP_SMOOTH_BY_ANGLE)
    if node_group is not None:
        return node_group

    node_group = bpy.data.node_groups.new(_NODE_GROUP_SMOOTH_BY_ANGLE, "GeometryNodeTree")
    mesh_in = node_group.interface.new_socket(
        name="Mesh", in_out="INPUT", socket_type="NodeSocketGeometry"
    )
    angle_in = node_group.interface.new_socket(
        name="Angle", in_out="INPUT", socket_type="NodeSocketFloat"
    )
    angle_in.default_value = math.radians(_HAPTIC_SHADE_SMOOTH_ANGLE)
    ignore_in = node_group.interface.new_socket(
        name="Ignore Sharpness", in_out="INPUT", socket_type="NodeSocketBool"
    )
    ignore_in.default_value = False
    mesh_out = node_group.interface.new_socket(
        name="Mesh", in_out="OUTPUT", socket_type="NodeSocketGeometry"
    )

    nodes = node_group.nodes
    links = node_group.links
    group_in = nodes.new("NodeGroupInput")
    group_out = nodes.new("NodeGroupOutput")
    is_edge_smooth = nodes.new("GeometryNodeInputEdgeSmooth")
    is_shade_smooth = nodes.new("GeometryNodeInputShadeSmooth")
    edge_angle = nodes.new("GeometryNodeInputMeshEdgeAngle")
    compare = nodes.new("FunctionNodeCompare")
    compare.operation = "LESS_EQUAL"
    compare.data_type = "FLOAT"
    compare.mode = "ELEMENT"
    set_edges = nodes.new("GeometryNodeSetShadeSmooth")
    set_edges.domain = "EDGE"
    set_faces = nodes.new("GeometryNodeSetShadeSmooth")
    set_faces.domain = "FACE"
    select_edges = nodes.new("FunctionNodeBooleanMath")
    select_edges.operation = "OR"
    shade_any = nodes.new("FunctionNodeBooleanMath")
    shade_any.operation = "OR"
    keep_smooth = nodes.new("FunctionNodeBooleanMath")
    keep_smooth.operation = "AND"

    group_in.location = (-900, 0)
    group_out.location = (400, 100)
    is_edge_smooth.location = (-650, 250)
    is_shade_smooth.location = (-650, 450)
    edge_angle.location = (-650, 50)
    compare.location = (-400, 50)
    set_edges.location = (-150, 100)
    set_faces.location = (150, 100)
    select_edges.location = (-200, 250)
    shade_any.location = (-450, 450)
    keep_smooth.location = (-200, 50)

    links.new(is_edge_smooth.outputs["Smooth"], select_edges.inputs[0])
    links.new(group_in.outputs[ignore_in.identifier], select_edges.inputs[1])
    links.new(select_edges.outputs[0], set_edges.inputs["Selection"])
    links.new(edge_angle.outputs["Unsigned Angle"], compare.inputs["A"])
    links.new(group_in.outputs[angle_in.identifier], compare.inputs["B"])
    links.new(is_shade_smooth.outputs["Smooth"], shade_any.inputs[0])
    links.new(group_in.outputs[ignore_in.identifier], shade_any.inputs[1])
    links.new(compare.outputs[0], keep_smooth.inputs[0])
    links.new(shade_any.outputs[0], keep_smooth.inputs[1])
    links.new(keep_smooth.outputs[0], set_edges.inputs["Shade Smooth"])
    links.new(group_in.outputs[mesh_in.identifier], set_edges.inputs["Geometry"])
    links.new(set_edges.outputs["Geometry"], set_faces.inputs["Geometry"])
    links.new(set_faces.outputs["Geometry"], group_out.inputs[mesh_out.identifier])
    return node_group


def _ensure_haptic_shade_smooth(node_group):
    """Upgrade the haptic dash group's shading to the Smooth by Angle node.

    A graph built by an earlier build splices a plain Set Shade Smooth (or
    nothing at all) between Realize Instances and Set Material; both are
    replaced by the dedicated Smooth by Angle group replica, wired exactly
    where the fresh builder puts it and preset to the 89-degree threshold, so
    a scene saved by an older build picks up the round dots without a rebuild.
    """
    smooth_group = _make_smooth_by_angle_node_group()
    if any(
        node.bl_idname == "GeometryNodeGroup" and node.node_tree == smooth_group
        for node in node_group.nodes
    ):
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
    try:
        smooth = node_group.nodes.new("GeometryNodeGroup")
    except RuntimeError:
        return
    smooth.node_tree = smooth_group
    smooth.inputs["Angle"].default_value = math.radians(_HAPTIC_SHADE_SMOOTH_ANGLE)
    smooth.inputs["Ignore Sharpness"].default_value = True
    smooth.location = (300, 100)
    source_socket = realize.outputs["Geometry"]
    # Drop the old shading chain (a direct link, or the Set Shade Smooth the
    # previous build left between Realize and Set Material) and splice the
    # group node in its place.
    for link in list(node_group.links):
        if link.to_node.bl_idname == "GeometryNodeSetShadeSmooth":
            node_group.links.remove(link)
        elif link.from_node is realize and link.to_node is set_material:
            node_group.links.remove(link)
    for stale in [
        node for node in node_group.nodes if node.bl_idname == "GeometryNodeSetShadeSmooth"
    ]:
        node_group.nodes.remove(stale)
    node_group.links.new(source_socket, smooth.inputs["Mesh"])
    node_group.links.new(smooth.outputs["Mesh"], set_material.inputs["Geometry"])


def _make_haptic_node_group():
    """Geometry-Nodes graph that dashes the dotted haptic bonds.

    Each mesh edge of the haptic object is one metal->ring-centroid line; the
    graph resamples it to a length-based dotted run, instances a capped
    cylinder at every sample (``fill_type`` NGON bakes the caps into the
    primitive, so no per-object Fill Caps plumbing is needed), aligns each
    cylinder with the curve tangent and runs the realized fragments through
    the Smooth by Angle replica at an 89-degree threshold with Ignore
    Sharpness on, so every dot reads as a round tube with a crisp cap rim
    rather than a faceted prism.  ``Dash Length`` / ``Dash Gap`` are live
    modifier inputs in display units, so the dot pattern can be retuned
    without rebuilding the mesh (``_update_haptic_bond_style`` just rewrites
    the inputs).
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
    smooth = nodes.new("GeometryNodeGroup")
    smooth.node_tree = _make_smooth_by_angle_node_group()
    smooth.inputs["Angle"].default_value = math.radians(_HAPTIC_SHADE_SMOOTH_ANGLE)
    smooth.inputs["Ignore Sharpness"].default_value = True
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
    links.new(realize.outputs["Geometry"], smooth.inputs["Mesh"])
    links.new(smooth.outputs["Mesh"], set_material.inputs["Geometry"])
    links.new(group_in.outputs[material_in.identifier], set_material.inputs["Material"])
    links.new(set_material.outputs["Geometry"], group_out.inputs[geometry_out.identifier])
    _apply_quality_settings(getattr(bpy.context, "scene", None))
    return node_group


def _make_delocalised_dash_node_group():
    """Geometry-Nodes graph that dashes the delocalised 1.5 inside strokes.

    Each mesh edge of the delocalised-dash object is one inside-offset line of
    a resonance oxo bond; the graph is the haptic dash graph with the ChemDraw
    dash pattern: it resamples every edge to a length-based run, instances a
    capped cylinder at every sample (``fill_type`` NGON bakes the caps into
    the primitive), aligns each cylinder with the curve tangent and runs the
    realised fragments through the shared Smooth by Angle replica at an
    89-degree threshold with Ignore Sharpness on, so the dashes read as the
    dense fine hatch of a hand-drawn ChemDraw 1.5 bond.  ``Dash Length`` /
    ``Dash Gap`` are live modifier inputs in display units defaulting to
    ``_CHEMDRAW_DASH_*``; ``_update_delocalised_dash_style`` rewrites the
    inputs (there are no dedicated scene sliders yet).
    """
    from .ui.props import _apply_quality_settings

    node_group = bpy.data.node_groups.get(_NODE_GROUP_DELOCALISED_DASH)
    if node_group is not None:
        # Re-apply the scene's quality preset exactly like the other groups:
        # the cylinder's vertex count follows the bond resolution.
        _apply_quality_settings(getattr(bpy.context, "scene", None))
        return node_group

    node_group = bpy.data.node_groups.new(_NODE_GROUP_DELOCALISED_DASH, "GeometryNodeTree")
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
    dash_length_in.default_value = _CHEMDRAW_DASH_LENGTH * _DISPLAY_SCALE
    dash_gap_in = node_group.interface.new_socket(
        name="Dash Gap", in_out="INPUT", socket_type="NodeSocketFloat"
    )
    dash_gap_in.default_value = _CHEMDRAW_DASH_GAP * _DISPLAY_SCALE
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
    # (FunctionNodeAlignEulerToVector) is deprecated in Blender 5.3.
    align = nodes.new("FunctionNodeAlignRotationToVector")
    align.axis = "Z"
    cylinder = nodes.new("GeometryNodeMeshCylinder")
    cylinder.fill_type = "NGON"
    cylinder.inputs["Vertices"].default_value = 12
    instance = nodes.new("GeometryNodeInstanceOnPoints")
    realize = nodes.new("GeometryNodeRealizeInstances")
    smooth = nodes.new("GeometryNodeGroup")
    smooth.node_tree = _make_smooth_by_angle_node_group()
    smooth.inputs["Angle"].default_value = math.radians(_HAPTIC_SHADE_SMOOTH_ANGLE)
    smooth.inputs["Ignore Sharpness"].default_value = True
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
    links.new(realize.outputs["Geometry"], smooth.inputs["Mesh"])
    links.new(smooth.outputs["Mesh"], set_material.inputs["Geometry"])
    links.new(group_in.outputs[material_in.identifier], set_material.inputs["Material"])
    links.new(set_material.outputs["Geometry"], group_out.inputs[geometry_out.identifier])
    _apply_quality_settings(getattr(bpy.context, "scene", None))
    return node_group


def _make_interactions_node_group():
    """Geometry-Nodes graph that dashes the non-covalent interaction strokes.

    Each mesh edge of an interaction object is one stored contact line
    (D-H...A, ring-centroid pair, H...ring-centroid, or vdW short contact);
    the graph is the delocalised-dash graph retuned to the interaction dash
    pattern: it resamples every edge to a length-based run, instances a capped
    cylinder at every sample (``fill_type`` NGON bakes the caps into the
    primitive), aligns each cylinder with the curve tangent and runs the
    realised fragments through the shared Smooth by Angle replica at an
    89-degree threshold with Ignore Sharpness on, so the dashes read as the
    thin broken strokes of an interaction diagram.  ``Dash Length`` /
    ``Dash Gap`` are live modifier inputs in display units defaulting to
    ``_INTERACTION_DASH_*``; ``_update_interaction_style`` rewrites the inputs.
    """
    from .ui.props import _apply_quality_settings

    node_group = bpy.data.node_groups.get(_NODE_GROUP_INTERACTIONS)
    if node_group is not None:
        # Re-apply the scene's quality preset exactly like the other groups:
        # the cylinder's vertex count follows the bond resolution.
        _apply_quality_settings(getattr(bpy.context, "scene", None))
        return node_group

    node_group = bpy.data.node_groups.new(_NODE_GROUP_INTERACTIONS, "GeometryNodeTree")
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
    dash_length_in.default_value = _INTERACTION_DASH_LENGTH * _DISPLAY_SCALE
    dash_gap_in = node_group.interface.new_socket(
        name="Dash Gap", in_out="INPUT", socket_type="NodeSocketFloat"
    )
    dash_gap_in.default_value = _INTERACTION_DASH_GAP * _DISPLAY_SCALE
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
    # (FunctionNodeAlignEulerToVector) is deprecated in Blender 5.3.
    align = nodes.new("FunctionNodeAlignRotationToVector")
    align.axis = "Z"
    cylinder = nodes.new("GeometryNodeMeshCylinder")
    cylinder.fill_type = "NGON"
    cylinder.inputs["Vertices"].default_value = 12
    instance = nodes.new("GeometryNodeInstanceOnPoints")
    realize = nodes.new("GeometryNodeRealizeInstances")
    smooth = nodes.new("GeometryNodeGroup")
    smooth.node_tree = _make_smooth_by_angle_node_group()
    smooth.inputs["Angle"].default_value = math.radians(_HAPTIC_SHADE_SMOOTH_ANGLE)
    smooth.inputs["Ignore Sharpness"].default_value = True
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
    links.new(realize.outputs["Geometry"], smooth.inputs["Mesh"])
    links.new(smooth.outputs["Mesh"], set_material.inputs["Geometry"])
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
