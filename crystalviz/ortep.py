"""ORTEP ellipsoid template, mesh attributes and the camera-following timer."""

import math

import bpy
import numpy as np
from mathutils import Vector

from .blender.collections import _active_root
from .constants import (
    _DEFAULT_VDW_RADIUS,
    _DISPLAY_SCALE,
    _ELLIPSOID_CHI2_50,
    _NODE_GROUP_ELLIPSOIDS,
    _ORTEP_ELLIPSE_THICKNESS,
    _ORTEP_TEMPLATE_OBJECT,
)
from .debounce import _debounce
from .materials import _principled_shader
from .structure.model import _atom_radius, _current_model

_ORTEP_VIEW_SIGNATURES = {}


def _update_ortep_materials(scene, context):
    for name, color, roughness in (
        (
            "CGN_ORTEP_Inner_Faces",
            scene.cgn_ortep_inner_color,
            scene.cgn_ortep_inner_roughness,
        ),
        (
            "CGN_ORTEP_Ellipse_Lines",
            scene.cgn_ortep_ellipse_color,
            scene.cgn_ortep_ellipse_roughness,
        ),
    ):
        material = bpy.data.materials.get(name)
        if material is None:
            continue
        material.diffuse_color = color
        shader = _principled_shader(material)
        if shader is not None:
            shader.inputs["Base Color"].default_value = color
            shader.inputs["Roughness"].default_value = roughness


def _update_ortep_ellipse_thickness(scene, context):
    _debounce(
        "ortep_ellipse_thickness",
        lambda: _apply_ortep_ellipse_thickness(scene),
    )


def _apply_ortep_ellipse_thickness(scene):
    # If the template object was deleted, recreate it (and rebuild the
    # ellipsoid node group's pointer to it) instead of silently giving up,
    # otherwise the ORTEP ellipsoids are permanently broken.
    if bpy.data.objects.get(_ORTEP_TEMPLATE_OBJECT) is None:
        _make_ellipsoid_node_group()
    template = bpy.data.objects.get(_ORTEP_TEMPLATE_OBJECT)
    if template is None:
        return
    thickness = scene.cgn_ortep_ellipse_thickness
    if _update_ortep_template_mesh(template.data, thickness):
        template.update_tag(refresh={"OBJECT", "DATA"})
        return
    old_mesh = template.data
    template.data = _build_ortep_template_mesh(thickness)
    if old_mesh is not None and old_mesh.users == 0:
        bpy.data.meshes.remove(old_mesh)
    template.update_tag(refresh={"OBJECT", "DATA"})


def _ellipsoid_probability_factor(probability):
    """Scale ADP axes to the requested 3D Gaussian probability surface."""
    probability = max(0.001, min(99.999, float(probability))) / 100.0

    def chi_square_3_cdf(value):
        root = math.sqrt(value / 2.0)
        return math.erf(root) - math.sqrt(2.0 * value / math.pi) * math.exp(-value / 2.0)

    lower = 0.0
    upper = 1.0
    while chi_square_3_cdf(upper) < probability:
        upper *= 2.0
    for _iteration in range(64):
        middle = 0.5 * (lower + upper)
        if chi_square_3_cdf(middle) < probability:
            lower = middle
        else:
            upper = middle
    return math.sqrt(0.5 * (lower + upper) / _ELLIPSOID_CHI2_50)


def _ortep_template_geometry(ellipse_thickness=_ORTEP_ELLIPSE_THICKNESS):
    """Return (vertices, faces, face_types, smooth_faces, tube_radius).

    Only the three ellipse tubes depend on ``ellipse_thickness``; the sphere
    shell and the clipped inner fan are fixed.  The topology is therefore
    stable while the thickness slider moves, which lets the caller refresh the
    mesh in place instead of rebuilding it for every tick.
    """
    latitude_steps = 32
    longitude_steps = 64
    vertices = [(0.0, 0.0, 1.0)]

    def ring_index(latitude, longitude):
        return 1 + (latitude - 1) * longitude_steps + longitude % longitude_steps

    for latitude in range(1, latitude_steps):
        theta = math.pi * latitude / latitude_steps
        for longitude in range(longitude_steps):
            phi = 2.0 * math.pi * longitude / longitude_steps
            vertices.append(
                (
                    math.sin(theta) * math.cos(phi),
                    math.sin(theta) * math.sin(phi),
                    math.cos(theta),
                )
            )
    south = len(vertices)
    vertices.append((0.0, 0.0, -1.0))
    faces = []
    face_types = []
    smooth_faces = []

    def add_sphere_face(face):
        centroid = tuple(
            sum(vertices[index][axis] for index in face) / len(face) for axis in range(3)
        )
        if all(component > 1e-8 for component in centroid):
            return
        faces.append(face)
        face_types.append((True, False, False))
        smooth_faces.append(True)

    for longitude in range(longitude_steps):
        add_sphere_face(
            (
                0,
                ring_index(1, longitude),
                ring_index(1, longitude + 1),
            )
        )
    for latitude in range(1, latitude_steps - 1):
        for longitude in range(longitude_steps):
            current = ring_index(latitude, longitude)
            next_longitude = ring_index(latitude, longitude + 1)
            next_latitude = ring_index(latitude + 1, longitude)
            next_both = ring_index(latitude + 1, longitude + 1)
            add_sphere_face((current, next_latitude, next_both))
            add_sphere_face((current, next_both, next_longitude))
    for longitude in range(longitude_steps):
        add_sphere_face(
            (
                ring_index(latitude_steps - 1, longitude),
                south,
                ring_index(latitude_steps - 1, longitude + 1),
            )
        )

    inner_center = len(vertices)
    vertices.append((0.0, 0.0, 0.0))

    def add_inner_fan(boundary, reverse=False):
        for index in range(len(boundary) - 1):
            first, second = boundary[index : index + 2]
            face = (inner_center, second, first) if reverse else (inner_center, first, second)
            faces.append(face)
            face_types.append((False, True, False))
            smooth_faces.append(False)

    half_latitude = latitude_steps // 2
    quarter_longitude = longitude_steps // 4
    x_cut = [0] + [
        ring_index(latitude, quarter_longitude) for latitude in range(1, half_latitude + 1)
    ]
    y_cut = [0] + [ring_index(latitude, 0) for latitude in range(1, half_latitude + 1)]
    z_cut = [ring_index(half_latitude, longitude) for longitude in range(quarter_longitude + 1)]
    add_inner_fan(x_cut, reverse=True)
    add_inner_fan(y_cut)
    add_inner_fan(z_cut)

    tube_segments = 48
    tube_sides = 6
    tube_radius = max(0.001, float(ellipse_thickness))
    ellipse_planes = (
        lambda angle: (
            (math.cos(angle), math.sin(angle), 0.0),
            (math.cos(angle), math.sin(angle), 0.0),
            (0.0, 0.0, 1.0),
        ),
        lambda angle: (
            (math.cos(angle), 0.0, math.sin(angle)),
            (math.cos(angle), 0.0, math.sin(angle)),
            (0.0, 1.0, 0.0),
        ),
        lambda angle: (
            (0.0, math.cos(angle), math.sin(angle)),
            (0.0, math.cos(angle), math.sin(angle)),
            (1.0, 0.0, 0.0),
        ),
    )
    for plane_index, ellipse in enumerate(ellipse_planes):
        start = len(vertices)
        for segment in range(tube_segments):
            angle = 2.0 * math.pi * segment / tube_segments
            point, radial, normal = ellipse(angle)
            for side in range(tube_sides):
                cross_angle = 2.0 * math.pi * side / tube_sides
                vertices.append(
                    tuple(
                        point[axis] * 1.004
                        + tube_radius
                        * (
                            math.cos(cross_angle) * radial[axis]
                            + math.sin(cross_angle) * normal[axis]
                        )
                        for axis in range(3)
                    )
                )
        for segment in range(tube_segments):
            for side in range(tube_sides):
                current = start + segment * tube_sides + side
                next_side = start + segment * tube_sides + (side + 1) % tube_sides
                next_segment = start + ((segment + 1) % tube_segments) * tube_sides + side
                next_both = (
                    start + ((segment + 1) % tube_segments) * tube_sides + (side + 1) % tube_sides
                )
                if plane_index == 1:
                    faces.extend(
                        (
                            (current, next_both, next_segment),
                            (current, next_side, next_both),
                        )
                    )
                else:
                    faces.extend(
                        (
                            (current, next_segment, next_both),
                            (current, next_both, next_side),
                        )
                    )
                face_types.extend(((False, False, True),) * 2)
                smooth_faces.extend((True, True))

    return vertices, faces, face_types, smooth_faces, tube_radius


def _build_ortep_template_mesh(ellipse_thickness=_ORTEP_ELLIPSE_THICKNESS):
    """Create a clipped ellipsoid template with cut faces and three rings."""
    vertices, faces, face_types, smooth_faces, tube_radius = _ortep_template_geometry(
        ellipse_thickness
    )
    mesh = bpy.data.meshes.new("CGN_ORTEP_Template_Mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    for name, flag_index in (
        ("cgn_ortep_surface", 0),
        ("cgn_ortep_inner", 1),
        ("cgn_ortep_ellipse", 2),
    ):
        attribute = mesh.attributes.new(name, "BOOLEAN", "FACE")
        for polygon_index, face_type in enumerate(face_types):
            attribute.data[polygon_index].value = face_type[flag_index]
    for polygon, smooth in zip(mesh.polygons, smooth_faces, strict=True):
        polygon.use_smooth = smooth
    mesh["cgn_ortep_template_version"] = 3
    mesh["cgn_ortep_ellipse_thickness"] = tube_radius
    return mesh


def _update_ortep_template_mesh(mesh, ellipse_thickness):
    """Refresh an existing template mesh in place.

    Returns ``False`` when the mesh cannot be updated in place (missing or
    stale attributes, different topology), in which case the caller must
    rebuild it.  ``foreach_set`` avoids reallocating the mesh and recreating
    the faces/attributes on every thickness tick.
    """
    if mesh is None or mesh.get("cgn_ortep_template_version") != 3:
        return False
    vertices, faces, _face_types, _smooth_faces, tube_radius = _ortep_template_geometry(
        ellipse_thickness
    )
    if len(mesh.vertices) != len(vertices) or len(mesh.polygons) != len(faces):
        return False
    for name in ("cgn_ortep_surface", "cgn_ortep_inner", "cgn_ortep_ellipse"):
        if mesh.attributes.get(name) is None:
            return False
    coordinates = [component for vertex in vertices for component in vertex]
    mesh.vertices.foreach_set("co", coordinates)
    mesh.update()
    mesh["cgn_ortep_ellipse_thickness"] = tube_radius
    return True


def _ensure_ortep_template():
    obj = bpy.data.objects.get(_ORTEP_TEMPLATE_OBJECT)
    if obj is None:
        scene = bpy.context.scene
        obj = bpy.data.objects.new(
            _ORTEP_TEMPLATE_OBJECT,
            _build_ortep_template_mesh(scene.cgn_ortep_ellipse_thickness),
        )
    elif (
        obj.type != "MESH"
        or obj.data.get("cgn_ortep_template_version") != 3
        or not math.isclose(
            float(obj.data.get("cgn_ortep_ellipse_thickness", -1.0)),
            bpy.context.scene.cgn_ortep_ellipse_thickness,
            rel_tol=1e-6,
        )
    ):
        old_mesh = obj.data
        obj.data = _build_ortep_template_mesh(bpy.context.scene.cgn_ortep_ellipse_thickness)
        if old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)
    collection = bpy.data.collections.get("CGN_ORTEP_Assets")
    if collection is None:
        collection = bpy.data.collections.new("CGN_ORTEP_Assets")
    if collection.name not in {child.name for child in bpy.context.scene.collection.children}:
        bpy.context.scene.collection.children.link(collection)
    if obj.name not in {item.name for item in collection.objects}:
        collection.objects.link(obj)
    obj.hide_render = True
    obj.hide_set(True)
    return obj


def _make_ellipsoid_node_group():
    """Build the ORTEP cutaway ellipsoid instancing node group."""
    node_group = bpy.data.node_groups.get(_NODE_GROUP_ELLIPSOIDS)
    if node_group is not None:
        # The group may already exist while the ORTEP template object was
        # deleted; refresh the Object Info pointer so it self-heals.
        template = _ensure_ortep_template()
        for node in node_group.nodes:
            if node.bl_idname == "GeometryNodeObjectInfo":
                node.inputs["Object"].default_value = template
        return node_group

    node_group = bpy.data.node_groups.new(_NODE_GROUP_ELLIPSOIDS, "GeometryNodeTree")
    sockets = {}
    sockets["Geometry"] = node_group.interface.new_socket(
        name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"
    )
    for name, socket_type in (
        ("Material", "NodeSocketMaterial"),
        ("Inner Face Material", "NodeSocketMaterial"),
        ("Ellipse Material", "NodeSocketMaterial"),
        ("Probability Scale", "NodeSocketFloat"),
    ):
        sockets[name] = node_group.interface.new_socket(
            name=name,
            in_out="INPUT",
            socket_type=socket_type,
        )
    output_geometry = node_group.interface.new_socket(
        name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
    )
    sockets["Probability Scale"].default_value = 1.0

    nodes = node_group.nodes
    links = node_group.links
    group_in = nodes.new("NodeGroupInput")
    group_out = nodes.new("NodeGroupOutput")
    group_in.location = (-1050, 100)
    group_out.location = (800, 100)
    object_info = nodes.new("GeometryNodeObjectInfo")
    object_info.transform_space = "ORIGINAL"
    object_info.inputs["Object"].default_value = _ensure_ortep_template()
    object_info.inputs["As Instance"].default_value = False
    object_info.location = (-800, -220)
    scale_attribute = nodes.new("GeometryNodeInputNamedAttribute")
    rotation_attribute = nodes.new("GeometryNodeInputNamedAttribute")
    scale_attribute.data_type = "FLOAT_VECTOR"
    scale_attribute.inputs["Name"].default_value = "cgn_scale"
    scale_attribute.location = (-800, 240)
    rotation_attribute.data_type = "FLOAT_VECTOR"
    rotation_attribute.inputs["Name"].default_value = "cgn_rotation"
    rotation_attribute.location = (-800, 450)
    vector_scale = nodes.new("ShaderNodeVectorMath")
    vector_scale.operation = "SCALE"
    vector_scale.location = (-350, 240)
    instance = nodes.new("GeometryNodeInstanceOnPoints")
    instance.location = (500, 100)

    material_nodes = []
    for index, (attribute_name, material_name) in enumerate(
        (
            ("cgn_ortep_surface", "Material"),
            ("cgn_ortep_inner", "Inner Face Material"),
            ("cgn_ortep_ellipse", "Ellipse Material"),
        )
    ):
        named_attribute = nodes.new("GeometryNodeInputNamedAttribute")
        named_attribute.data_type = "BOOLEAN"
        named_attribute.inputs["Name"].default_value = attribute_name
        set_material = nodes.new("GeometryNodeSetMaterial")
        set_material.location = (-400 + index * 220, -220)
        named_attribute.location = (-600 + index * 220, -400)
        links.new(
            named_attribute.outputs["Attribute"],
            set_material.inputs["Selection"],
        )
        links.new(
            group_in.outputs[sockets[material_name].identifier],
            set_material.inputs["Material"],
        )
        material_nodes.append(set_material)

    links.new(object_info.outputs["Geometry"], material_nodes[0].inputs["Geometry"])
    links.new(
        material_nodes[0].outputs["Geometry"],
        material_nodes[1].inputs["Geometry"],
    )
    links.new(
        material_nodes[1].outputs["Geometry"],
        material_nodes[2].inputs["Geometry"],
    )
    links.new(material_nodes[2].outputs["Geometry"], instance.inputs["Instance"])
    links.new(group_in.outputs[sockets["Geometry"].identifier], instance.inputs["Points"])
    links.new(scale_attribute.outputs["Attribute"], vector_scale.inputs[0])
    links.new(
        group_in.outputs[sockets["Probability Scale"].identifier],
        vector_scale.inputs["Scale"],
    )
    links.new(vector_scale.outputs["Vector"], instance.inputs["Scale"])
    links.new(rotation_attribute.outputs["Attribute"], instance.inputs["Rotation"])
    links.new(
        instance.outputs["Instances"],
        group_out.inputs[output_geometry.identifier],
    )
    return node_group


def _euler_xyz_rotation_matrices(euler_values):
    """Return (N, 3, 3) rotation matrices for XYZ Euler triples.

    Matches ``mathutils.Euler(values, "XYZ").to_matrix()``, i.e. the
    composition ``R = Rz @ Ry @ Rx``.
    """
    angles = np.asarray(euler_values, dtype=np.float64).reshape(-1, 3)
    cos = np.cos(angles)
    sin = np.sin(angles)
    cx, cy, cz = cos[:, 0], cos[:, 1], cos[:, 2]
    sx, sy, sz = sin[:, 0], sin[:, 1], sin[:, 2]
    matrices = np.empty((angles.shape[0], 3, 3), dtype=np.float64)
    matrices[:, 0, 0] = cz * cy
    matrices[:, 0, 1] = cz * sy * sx - sz * cx
    matrices[:, 0, 2] = cz * sy * cx + sz * sx
    matrices[:, 1, 0] = sz * cy
    matrices[:, 1, 1] = sz * sy * sx + cz * cx
    matrices[:, 1, 2] = sz * sy * cx - cz * sx
    matrices[:, 2, 0] = -sy
    matrices[:, 2, 1] = cy * sx
    matrices[:, 2, 2] = cy * cx
    return matrices


def _matrix_to_euler_xyz(matrices):
    """Return (N, 3) XYZ Euler angles for (N, 3, 3) rotation matrices.

    Inverse of :func:`_euler_xyz_rotation_matrices`, following the same
    convention as ``mathutils.Matrix.to_euler("XYZ")``.
    """
    matrix = np.asarray(matrices, dtype=np.float64)
    cosine_y = np.hypot(matrix[:, 0, 0], matrix[:, 1, 0])
    x = np.arctan2(matrix[:, 2, 1], matrix[:, 2, 2])
    y = np.arctan2(-matrix[:, 2, 0], cosine_y)
    z = np.arctan2(matrix[:, 1, 0], matrix[:, 0, 0])
    singular = cosine_y < 1e-8
    if np.any(singular):
        # Gimbal lock (y = ±90°): the X/Z split is ambiguous, so fold the
        # rotation into X and set Z to zero.
        negative = matrix[:, 2, 0] < 0.0
        gimbal_x = np.arctan2(
            np.where(negative, matrix[:, 0, 1], -matrix[:, 0, 1]),
            np.where(negative, matrix[:, 0, 2], -matrix[:, 0, 2]),
        )
        gimbal_y = np.where(negative, 0.5 * np.pi, -0.5 * np.pi)
        x = np.where(singular, gimbal_x, x)
        y = np.where(singular, gimbal_y, y)
        z = np.where(singular, 0.0, z)
    return np.stack((x, y, z), axis=1)


def _add_ellipsoid_attributes(mesh, atoms):
    """Store per-point semi-axes and rotations on an atom point mesh.

    All displacement tensors are decomposed in one batched ``eigh`` call and
    both attributes are written with ``foreach_set``.  The previous per-atom
    ``eigh`` plus per-element attribute writes dominated import time on large
    structures.
    """
    scene = getattr(bpy.context, "scene", None)
    hydrogen_scale = scene.cgn_hydrogen_scale if scene is not None else 1.0
    count = len(atoms)
    scales = np.empty((count, 3), dtype=np.float64)
    rotations = np.zeros((count, 3), dtype=np.float64)

    tensors = []
    tensor_indices = []
    tensor_size_scales = []
    for index, atom in enumerate(atoms):
        size_scale = hydrogen_scale if str(atom.get("element", "")).upper() == "H" else 1.0
        values = atom.get("u_cart")
        if values and len(values) == 6:
            numbers = [float(value) for value in values]
            u11, u22, u33 = numbers[0], numbers[1], numbers[2]
            if (
                all(math.isfinite(value) for value in numbers)
                and u11 > 0.0
                and u22 > 0.0
                and u33 > 0.0
            ):
                u12, u13, u23 = numbers[3], numbers[4], numbers[5]
                tensors.append(((u11, u12, u13), (u12, u22, u23), (u13, u23, u33)))
                tensor_indices.append(index)
                tensor_size_scales.append(size_scale)
                continue
        # No usable ADP: keep the atom spherical on the ball-and-stick radius.
        radius = _atom_radius(atom.get("vdw_radius", _DEFAULT_VDW_RADIUS), "BALL_STICK")
        scales[index] = radius * size_scale

    if tensors:
        eigenvalues, eigenvectors = np.linalg.eigh(np.asarray(tensors, dtype=np.float64))
        eigenvalues = np.clip(eigenvalues, 0.0, None)
        axes = np.sqrt(eigenvalues * _ELLIPSOID_CHI2_50)
        axes = np.maximum(
            axes * _DISPLAY_SCALE * np.asarray(tensor_size_scales, dtype=np.float64)[:, np.newaxis],
            1e-4,
        )
        flip = np.linalg.det(eigenvectors) < 0.0
        eigenvectors[flip, :, 2] *= -1.0
        indices = np.asarray(tensor_indices, dtype=np.intp)
        scales[indices] = axes
        rotations[indices] = _matrix_to_euler_xyz(eigenvectors)

    scale_attribute = mesh.attributes.new("cgn_scale", "FLOAT_VECTOR", "POINT")
    rotation_attribute = mesh.attributes.new("cgn_rotation", "FLOAT_VECTOR", "POINT")
    scale_attribute.data.foreach_set("vector", scales.astype(np.float32).ravel())
    rotation_attribute.data.foreach_set("vector", rotations.astype(np.float32).ravel())


def _orient_ortep_openings(scene, view_direction=None, camera_position=None):
    """Point each ellipsoid's open quadrant at the viewer/camera.

    Works on the whole ``cgn_scale`` attribute at once (``foreach_get`` /
    ``foreach_set``) instead of building a ``mathutils.Euler`` and writing one
    element at a time per vertex.
    """
    root = _active_root(scene)
    if root is None or scene.cgn_model != "ELLIPSOID":
        return
    if camera_position is not None:
        camera_vector = np.array(tuple(camera_position), dtype=np.float64)
        direction_world = None
    elif view_direction is not None:
        camera_vector = None
        direction_world = np.array(tuple(view_direction), dtype=np.float64)
    else:
        return

    for obj in root.objects:
        if obj.get("cgn_role") != "atoms" or str(obj.get("cgn_element", "")).upper() == "H":
            continue
        data = obj.data
        scale_attribute = data.attributes.get("cgn_scale")
        rotation_attribute = data.attributes.get("cgn_rotation")
        if scale_attribute is None or rotation_attribute is None:
            continue
        count = len(data.vertices)
        if count == 0:
            continue
        scales = np.empty(count * 3, dtype=np.float32)
        rotations = np.empty(count * 3, dtype=np.float32)
        scale_attribute.data.foreach_get("vector", scales)
        rotation_attribute.data.foreach_get("vector", rotations)
        scales = scales.reshape(-1, 3).astype(np.float64)
        rotations = rotations.reshape(-1, 3)

        world_to_object = obj.matrix_world.to_3x3().inverted_safe()
        to_object = np.array(
            [[world_to_object[row][column] for column in range(3)] for row in range(3)],
            dtype=np.float64,
        )
        if camera_vector is None:
            direction = to_object @ direction_world
            directions = np.broadcast_to(direction, scales.shape)
        else:
            coordinates = np.empty(count * 3, dtype=np.float32)
            data.vertices.foreach_get("co", coordinates)
            coordinates = coordinates.reshape(-1, 3).astype(np.float64)
            world_matrix = obj.matrix_world
            to_world = np.array(
                [[world_matrix[row][column] for column in range(3)] for row in range(3)],
                dtype=np.float64,
            )
            translation = np.array(tuple(world_matrix.translation), dtype=np.float64)
            points = coordinates @ to_world.T + translation
            directions = (camera_vector - points) @ to_object.T

        matrices = _euler_xyz_rotation_matrices(rotations)
        local_directions = np.einsum("nji,nj->ni", matrices, directions)
        oriented = np.abs(scales) * np.where(local_directions >= 0.0, 1.0, -1.0)
        if np.any(oriented != scales):
            scale_attribute.data.foreach_set("vector", oriented.astype(np.float32).ravel())
            data.update()
            obj.update_tag(refresh={"OBJECT", "DATA"})


def _orient_ortep_to_camera(scene, camera):
    if camera.data.type == "ORTHO":
        camera_direction = camera.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))
        _orient_ortep_openings(scene, view_direction=camera_direction)
    else:
        _orient_ortep_openings(scene, camera_position=camera.matrix_world.translation.copy())


def _ortep_view_signature(view_direction=None, camera=None):
    if camera is not None:
        if camera.data.type == "ORTHO":
            direction = camera.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))
            return ("ortho", *(round(value, 4) for value in direction))
        position = camera.matrix_world.translation
        return ("camera", *(round(value, 4) for value in position))
    direction = view_direction.normalized()
    return ("view", *(round(value, 4) for value in direction))


_ORTEP_VIEW_TIMER_INTERVAL = 0.25


def _start_ortep_view_timer():
    if not bpy.app.timers.is_registered(_update_ortep_view_orientation):
        bpy.app.timers.register(
            _update_ortep_view_orientation,
            first_interval=_ORTEP_VIEW_TIMER_INTERVAL,
            persistent=True,
        )


def _stop_ortep_view_timer():
    if bpy.app.timers.is_registered(_update_ortep_view_orientation):
        bpy.app.timers.unregister(_update_ortep_view_orientation)


def _sync_ortep_view_timer(scene=None):
    """Run the ORTEP view timer only while some scene is in ELLIPSOID.

    The ellipsoids have to follow the viewport, but outside ORTEP mode there is
    nothing to orient: keeping the 4 Hz timer registered forever woke Blender
    up for no reason.  Every scene is considered so switching between scenes
    cannot leave the timer stopped while an ORTEP scene is still open.
    """
    scenes = list(getattr(bpy.data, "scenes", ()))
    if scene is not None and scene.name not in {item.name for item in scenes}:
        scenes.append(scene)
    if any(_current_model(item) == "ELLIPSOID" for item in scenes):
        _start_ortep_view_timer()
    else:
        _stop_ortep_view_timer()


def _update_ortep_view_orientation():
    if not any(_current_model(item) == "ELLIPSOID" for item in bpy.data.scenes):
        # Safety net: if the model changed without going through
        # _update_model, stop instead of polling forever.
        return None
    scene = bpy.context.scene
    if scene is None or _current_model(scene) != "ELLIPSOID":
        # Another scene is in ORTEP mode; keep the timer alive for it.
        return _ORTEP_VIEW_TIMER_INTERVAL
    view_direction = None
    camera = None
    window_manager = getattr(bpy.context, "window_manager", None)
    windows = getattr(window_manager, "windows", ())
    for window in windows:
        screen = getattr(window, "screen", None)
        if screen is None:
            continue
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            region = area.spaces.active.region_3d
            if region.view_perspective == "CAMERA" and scene.camera is not None:
                camera = scene.camera
            else:
                view_direction = region.view_rotation @ Vector((0.0, 0.0, 1.0))
            break
        if view_direction is not None or camera is not None:
            break
    if view_direction is None and camera is None:
        if scene.camera is not None:
            camera = scene.camera
        else:
            view_direction = Vector((1.0, 1.0, 1.0))
    signature = _ortep_view_signature(view_direction, camera)
    scene_key = scene.as_pointer()
    if _ORTEP_VIEW_SIGNATURES.get(scene_key) != signature:
        if camera is not None:
            _orient_ortep_to_camera(scene, camera)
        else:
            _orient_ortep_openings(scene, view_direction=view_direction)
        _ORTEP_VIEW_SIGNATURES[scene_key] = signature
    return _ORTEP_VIEW_TIMER_INTERVAL
