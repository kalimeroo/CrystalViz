"""Shader and material factories for every drawing model."""

import bpy

from .style import _polyhedron_style_values, _unit_cell_values


def _principled_shader(material):
    """Return *material*'s Principled BSDF node, enabling nodes if necessary.

    Materials are looked up by name, so a same-named datablock can already
    exist with ``use_nodes`` disabled (the user toggled it, or it came from an
    appended/imported file).  ``material.node_tree`` is None in that state, so
    every caller must go through here instead of dereferencing it.
    """
    if material is None:
        return None
    if material.node_tree is None:
        material.use_nodes = True
    if material.node_tree is None:  # pragma: no cover - Blender always builds one
        return None
    return material.node_tree.nodes.get("Principled BSDF")


def _make_ortep_materials(scene):
    inner = _make_material(
        "CGN_ORTEP_Inner_Faces",
        scene.cgn_ortep_inner_color,
        scene.cgn_ortep_inner_roughness,
    )
    ellipses = _make_material(
        "CGN_ORTEP_Ellipse_Lines",
        scene.cgn_ortep_ellipse_color,
        scene.cgn_ortep_ellipse_roughness,
    )
    return inner, ellipses


def _make_material(name, color, roughness=0.25):
    material = bpy.data.materials.get(name)
    if material is None:
        material = bpy.data.materials.new(name)
    # An existing material of this name may have nodes disabled, which would
    # make material.node_tree None.
    material.use_nodes = True
    material.diffuse_color = color
    shader = _principled_shader(material)
    if shader is not None:
        shader.inputs["Base Color"].default_value = color
        shader.inputs["Roughness"].default_value = roughness
    return material


def _make_unit_cell_face_material(settings=None):
    material = bpy.data.materials.get("CGN_UnitCell_Face_Material")
    if material is None:
        material = bpy.data.materials.new("CGN_UnitCell_Face_Material")
    material.use_nodes = True
    color, alpha, _edge, _thickness = _unit_cell_values(settings)
    material.diffuse_color = (color[0], color[1], color[2], alpha)
    shader = material.node_tree.nodes.get("Principled BSDF")
    if shader is not None:
        shader.inputs["Base Color"].default_value = (
            color[0],
            color[1],
            color[2],
            1.0,
        )
        shader.inputs["Roughness"].default_value = 0.5
        if "Alpha" in shader.inputs:
            shader.inputs["Alpha"].default_value = alpha
    if hasattr(material, "surface_render_method"):
        material.surface_render_method = "BLENDED"
    elif hasattr(material, "blend_method"):
        material.blend_method = "BLEND"
    if hasattr(material, "show_transparent_back"):
        material.show_transparent_back = True
    material.use_backface_culling = False
    return material


def _make_unit_cell_edge_material(settings=None):
    material = bpy.data.materials.get("CGN_UnitCell_Edge_Material")
    if material is None:
        material = bpy.data.materials.new("CGN_UnitCell_Edge_Material")
    material.use_nodes = True
    _face, _alpha, color, _thickness = _unit_cell_values(settings)
    material.diffuse_color = color
    shader = material.node_tree.nodes.get("Principled BSDF")
    if shader is not None:
        shader.inputs["Base Color"].default_value = color
        shader.inputs["Roughness"].default_value = 0.5
    return material


def _make_polyhedron_face_material(element, style, site_label=""):
    suffix = f"_{site_label}" if site_label else ""
    material = bpy.data.materials.get(f"CGN_Polyhedron_Face_Material_{element}{suffix}")
    if material is None:
        material = bpy.data.materials.new(f"CGN_Polyhedron_Face_Material_{element}{suffix}")
    material.use_nodes = True
    face_rgba, _edge, _thickness = _polyhedron_style_values(style)
    color, alpha = face_rgba[:3], face_rgba[3]
    material.diffuse_color = (*color, alpha)
    shader = material.node_tree.nodes.get("Principled BSDF")
    if shader is not None:
        shader.inputs["Base Color"].default_value = (*color, 1.0)
        shader.inputs["Roughness"].default_value = 0.4
        if "Alpha" in shader.inputs:
            shader.inputs["Alpha"].default_value = alpha
    if hasattr(material, "surface_render_method"):
        material.surface_render_method = "BLENDED"
    elif hasattr(material, "blend_method"):
        material.blend_method = "BLEND"
    if hasattr(material, "show_transparent_back"):
        material.show_transparent_back = True
    material.use_backface_culling = False
    return material


def _make_polyhedron_edge_material(element, style, site_label=""):
    suffix = f"_{site_label}" if site_label else ""
    material = bpy.data.materials.get(f"CGN_Polyhedron_Edge_Material_{element}{suffix}")
    if material is None:
        material = bpy.data.materials.new(f"CGN_Polyhedron_Edge_Material_{element}{suffix}")
    material.use_nodes = True
    _face, edge_rgba, _thickness = _polyhedron_style_values(style)
    color, alpha = edge_rgba[:3], edge_rgba[3]
    material.diffuse_color = (*color, alpha)
    shader = material.node_tree.nodes.get("Principled BSDF")
    if shader is not None:
        shader.inputs["Base Color"].default_value = (*color, 1.0)
        shader.inputs["Roughness"].default_value = 0.5
        if "Alpha" in shader.inputs:
            shader.inputs["Alpha"].default_value = alpha
    if hasattr(material, "surface_render_method"):
        material.surface_render_method = "BLENDED"
    elif hasattr(material, "blend_method"):
        material.blend_method = "BLEND"
    material.use_backface_culling = False
    return material
