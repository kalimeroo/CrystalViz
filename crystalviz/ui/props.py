"""Property groups, scene properties and their update callbacks."""

import json
import traceback

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, StringProperty
from bpy.types import PropertyGroup

from ..blender.collections import _active_root, _remove_object
from ..blender.modifiers import _set_modifier_input
from ..constants import (
    _DEFAULT_VDW_RADIUS,
    _DISPLAY_SCALE,
    _MAX_BOND_WINDOW,
    _NODE_GROUP_ATOMS,
    _NODE_GROUP_BONDS,
    _NODE_GROUP_DELOCALISED_DASH,
    _NODE_GROUP_HAPTIC,
    _NODE_GROUP_INTERACTIONS,
    _POLY_EDGE_COLOR,
    _POLY_EDGE_THICKNESS,
    _POLY_FACE_ALPHA,
    _POLY_MIN_LIGANDS,
    _UNIT_CELL_EDGE_COLOR,
    _UNIT_CELL_EDGE_THICKNESS,
    _UNIT_CELL_FACE_ALPHA,
    _UNIT_CELL_FACE_COLOR,
)
from ..materials import (
    _make_polyhedron_edge_material,
    _make_polyhedron_face_material,
    _principled_shader,
)
from ..structure.atoms import _apply_hydrogen_visibility, _rebuild_atom_objects
from ..structure.bonds import _bond_objects
from ..structure.polyhedra.build import (
    _build_polyhedra_objects,
    _polyhedron_prototype_for,
    _polyhedron_style,
    _rebuild_polyhedron_prototype,
)
from ..structure.polyhedra.search import _cached_polyhedron_elements
from ..structure.tables import _materialize_atoms, _structure_atoms, _structure_tables
from ..structure.unit_cell import _apply_unit_cell_settings
from ..style import _polyhedron_style_values


class CGN_ConnectivityPair(PropertyGroup):
    element_a: StringProperty(options={"HIDDEN"})
    element_b: StringProperty(options={"HIDDEN"})
    enabled: BoolProperty(name="Connect", default=True)
    min_distance: FloatProperty(
        name="Min (Å)",
        default=0.1,
        min=0.0,
        max=_MAX_BOND_WINDOW,
        precision=3,
    )
    max_distance: FloatProperty(
        name="Max (Å)",
        default=3.0,
        min=0.0,
        max=_MAX_BOND_WINDOW,
        precision=3,
    )


def _update_atom_style(self, context):
    material = bpy.data.materials.get(f"CGN_Mat_{self.element}")
    if material is None:
        return
    material.diffuse_color = self.color
    shader = _principled_shader(material)
    if shader is not None:
        shader.inputs["Base Color"].default_value = self.color
        shader.inputs["Roughness"].default_value = self.roughness
    root = _active_root(context.scene)
    if root is not None and context.scene.cgn_model == "BALL_STICK":
        for obj in root.objects:
            if obj.get("cgn_role") != "atoms" or obj.get("cgn_element") != self.element:
                continue
            radius = float(obj.get("cgn_vdw_radius", _DEFAULT_VDW_RADIUS))
            for modifier in obj.modifiers:
                if modifier.type == "NODES" and modifier.node_group is not None:
                    _set_modifier_input(
                        modifier,
                        modifier.node_group,
                        "Radius",
                        radius * self.size * _DISPLAY_SCALE,
                    )
            obj.update_tag(refresh={"OBJECT", "DATA"})


class CGN_AtomStyle(PropertyGroup):
    element: StringProperty(options={"HIDDEN"})
    color: FloatVectorProperty(
        name="Color",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        update=_update_atom_style,
    )
    roughness: FloatProperty(
        name="Roughness",
        default=0.25,
        min=0.0,
        max=1.0,
        precision=2,
        update=_update_atom_style,
    )
    size: FloatProperty(
        name="Size",
        description="Atom radius as a fraction of its van der Waals radius",
        subtype="FACTOR",
        default=0.25,
        min=0.0,
        max=1.0,
        update=_update_atom_style,
    )


def _unit_cell_settings_updated(self, context):
    scene = getattr(context, "scene", None)
    if scene is None:
        return
    try:
        _apply_unit_cell_settings(scene)
    except Exception:
        traceback.print_exc()


class CGN_UnitCellSettings(PropertyGroup):
    show_unit_cell: BoolProperty(
        name="Show Unit Cell",
        description="Display the unit-cell box around the structure",
        default=True,
        update=_unit_cell_settings_updated,
    )
    face_color: FloatVectorProperty(
        name="Face Color",
        description="Unit-cell face color",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=_UNIT_CELL_FACE_COLOR,
        update=_unit_cell_settings_updated,
    )
    face_transparency: FloatProperty(
        name="Transparency",
        description="Unit-cell face transparency (1 is fully transparent)",
        default=1.0 - _UNIT_CELL_FACE_ALPHA,
        min=0.0,
        max=1.0,
        precision=2,
        update=_unit_cell_settings_updated,
    )
    edge_color: FloatVectorProperty(
        name="Edge Color",
        description="Unit-cell edge color",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=_UNIT_CELL_EDGE_COLOR,
        update=_unit_cell_settings_updated,
    )
    edge_thickness: FloatProperty(
        name="Edge Thickness",
        description="Unit-cell edge thickness",
        default=_UNIT_CELL_EDGE_THICKNESS,
        min=0.0,
        max=1.0,
        precision=3,
        update=_unit_cell_settings_updated,
    )


def _polyhedron_element_items(_self, context):
    """Enum items: structure elements able to carry four or more bonds.

    Elements qualify when at least one of their atoms currently has four or
    more connected neighbours under the enabled connectivity windows, which is
    the weakest arrangement that still forms a closed polyhedron.
    """
    scene = getattr(context, "scene", None)
    if scene is None:
        return (("", "No eligible element", "No structure is active"),)
    root = _active_root(scene)
    elements = _cached_polyhedron_elements(root, scene)
    if not elements:
        return (
            (
                "",
                "No eligible element",
                "Import a structure and enable connectivity windows; listed "
                "elements need at least one atom with four bonded neighbours",
            ),
        )
    return tuple(
        (
            element,
            element,
            f"Build polyhedra around every {element} site with "
            f"{_POLY_MIN_LIGANDS} or more bonded neighbours",
        )
        for element in elements
    )


def _polyhedron_element_changed(self, context):
    scene = getattr(context, "scene", None)
    if scene is None:
        return
    element = str(getattr(self, "element", ""))
    if element:
        _polyhedron_style(scene, element)


class CGN_PolyhedronSettings(PropertyGroup):
    element: EnumProperty(
        name="Element",
        description=(
            "Coordination center element; only elements that currently have "
            "atoms with four or more bonded neighbours are offered"
        ),
        items=_polyhedron_element_items,
        update=_polyhedron_element_changed,
    )


def _update_polyhedron_style(self, context):
    scene = getattr(context, "scene", None)
    if scene is None:
        return
    root = _active_root(scene)
    if root is None:
        return
    element = str(getattr(self, "element", ""))
    if not element:
        return
    site_label = str(getattr(self, "site_label", ""))
    face_material = _make_polyhedron_face_material(element, self, site_label)
    edge_material = _make_polyhedron_edge_material(element, self, site_label)
    _face, _edge, thickness = _polyhedron_style_values(self)

    prototypes = {}
    prototype_users = {}
    legacy = []
    for obj in list(root.all_objects):
        if obj.get("cgn_role") != "polyhedron":
            continue
        if str(obj.get("cgn_poly_element", "")) != element:
            continue
        if str(obj.get("cgn_poly_site_label", "")) != site_label:
            continue
        prototype = _polyhedron_prototype_for(obj)
        if prototype is None:
            # Scaffold from the baked-mesh implementation (or a prototype the
            # user deleted): fall back to a full rebuild below.
            legacy.append(obj)
            continue
        prototypes[prototype.name] = prototype
        prototype_users.setdefault(prototype.name, []).append(obj)

    for name, prototype in prototypes.items():
        mesh = prototype.data if isinstance(prototype.data, bpy.types.Mesh) else None
        if mesh is None:
            continue
        # Colour/transparency changes only swap the prototype's material slots;
        # every image is an instance of it, so nothing else needs rebuilding.
        if len(mesh.materials) >= 2:
            mesh.materials[0] = face_material
            mesh.materials[1] = edge_material
        else:
            mesh.materials.clear()
            mesh.materials.append(face_material)
            mesh.materials.append(edge_material)
        try:
            stored_width = float(prototype.get("cgn_poly_edge_width", thickness))
        except (TypeError, ValueError):
            stored_width = thickness
        # Custom properties are stored as 32-bit floats, so compare with a
        # tolerance above float32 rounding instead of 1e-9: otherwise every
        # colour tweak after a width change would rebuild the tubes again.
        if abs(stored_width - thickness) > 1e-6 and _rebuild_polyhedron_prototype(
            prototype, thickness
        ):
            # Keep the scaffold's stored width in sync so the next style change
            # does not rebuild the prototype again for the same value.
            for obj in prototype_users.get(name, ()):
                obj["cgn_poly_edge_width"] = float(thickness)

    if not legacy:
        return
    centers = []
    for obj in legacy:
        try:
            centers.extend(int(index) for index in json.loads(obj.get("cgn_poly_centers", "[]")))
        except (TypeError, ValueError):
            continue
    for obj in legacy:
        _remove_object(obj)
    if not centers:
        return
    try:
        atoms = _structure_atoms(root)
    except (ValueError, TypeError):
        return
    _build_polyhedra_objects(
        root,
        atoms,
        centers,
        scene,
        clear_existing=False,
        extend_structure=False,
    )


class CGN_PolyhedronStyle(PropertyGroup):
    element: StringProperty(options={"HIDDEN"})
    site_label: StringProperty(options={"HIDDEN"})
    expanded: BoolProperty(
        name="Expanded",
        description="Show this polyhedron's style controls",
        default=False,
    )
    face_color: FloatVectorProperty(
        name="Face Color",
        description="Polyhedron face color (defaults to the central atom colour)",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=(1.0, 1.0, 1.0, 1.0),
        update=_update_polyhedron_style,
    )
    face_transparency: FloatProperty(
        name="Transparency",
        description="Polyhedron face transparency (1 is fully transparent)",
        default=1.0 - _POLY_FACE_ALPHA,
        min=0.0,
        max=1.0,
        precision=2,
        update=_update_polyhedron_style,
    )
    edge_color: FloatVectorProperty(
        name="Edge Color",
        description="Polyhedron edge color",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=_POLY_EDGE_COLOR,
        update=_update_polyhedron_style,
    )
    edge_transparency: FloatProperty(
        name="Edge Transparency",
        description="Polyhedron edge transparency (1 is fully transparent)",
        default=0.0,
        min=0.0,
        max=1.0,
        precision=2,
        update=_update_polyhedron_style,
    )
    edge_width: FloatProperty(
        name="Edge Width",
        description="Polyhedron edge width",
        default=_POLY_EDGE_THICKNESS,
        min=0.0,
        max=0.25,
        precision=3,
        update=_update_polyhedron_style,
    )


def _update_model(scene, context):
    """Rebuild atoms and bonds when the rendering model changes."""
    root = _active_root(scene)
    if root is None:
        return
    try:
        sites, instances, cell_matrix, initial_count = _structure_tables(root)
        atoms = _materialize_atoms(sites, cell_matrix, instances, initial_count)
        _rebuild_atom_objects(root, atoms)
        _bond_objects(root, atoms, scene.cgn_connectivity_pairs)
        _apply_hydrogen_visibility(root, scene.cgn_show_hydrogens)
        context.view_layer.update()
    except Exception:
        traceback.print_exc()


_APPLYING_QUALITY = False


def _quality_preset_values(preset):
    if preset == "LOW":
        return (2, 8)
    if preset == "HIGH":
        return (4, 16)
    return (3, 12)


def _apply_quality_settings(scene):
    global _APPLYING_QUALITY
    if scene is None:
        return
    preset = getattr(scene, "cgn_quality_preset", "MEDIUM")
    if preset in ("LOW", "MEDIUM", "HIGH"):
        atom_subdiv, bond_res = _quality_preset_values(preset)
    else:
        atom_subdiv = int(getattr(scene, "cgn_atom_subdivisions", 3))
        bond_res = int(getattr(scene, "cgn_bond_resolution", 12))
    for name, bl_id, attr, val in (
        (_NODE_GROUP_ATOMS, "GeometryNodeMeshIcoSphere", "Subdivisions", atom_subdiv),
        (_NODE_GROUP_BONDS, "GeometryNodeCurvePrimitiveCircle", "Resolution", bond_res),
        (_NODE_GROUP_HAPTIC, "GeometryNodeMeshCylinder", "Vertices", bond_res),
        (
            _NODE_GROUP_DELOCALISED_DASH,
            "GeometryNodeMeshCylinder",
            "Vertices",
            bond_res,
        ),
        (_NODE_GROUP_INTERACTIONS, "GeometryNodeMeshCylinder", "Vertices", bond_res),
    ):
        node_group = bpy.data.node_groups.get(name)
        if node_group is None:
            continue
        for node in node_group.nodes:
            if node.bl_idname == bl_id:
                node.inputs[attr].default_value = val
    unit_cell_group = bpy.data.node_groups.get("CGN_GN_UnitCell")
    if unit_cell_group is not None:
        for node in unit_cell_group.nodes:
            if node.bl_idname == "GeometryNodeMeshIcoSphere":
                node.inputs["Subdivisions"].default_value = atom_subdiv


def _update_quality_preset(self, context):
    global _APPLYING_QUALITY
    scene = getattr(context, "scene", None)
    if scene is None:
        return
    preset = str(getattr(self, "cgn_quality_preset", "MEDIUM"))
    if preset in ("LOW", "MEDIUM", "HIGH"):
        atom_subdiv, bond_res = _quality_preset_values(preset)
        _APPLYING_QUALITY = True
        try:
            scene.cgn_atom_subdivisions = atom_subdiv
            scene.cgn_bond_resolution = bond_res
        finally:
            _APPLYING_QUALITY = False
    _apply_quality_settings(scene)


def _update_quality_manual(self, context):
    global _APPLYING_QUALITY
    scene = getattr(context, "scene", None)
    if scene is None:
        return
    if _APPLYING_QUALITY:
        return
    if getattr(scene, "cgn_quality_preset", "MEDIUM") in ("LOW", "MEDIUM", "HIGH"):
        scene.cgn_quality_preset = "CUSTOM"
    _apply_quality_settings(scene)


# --------------------------------------------------------------------------
# Coordination polyhedra: convex hulls around connected ligand atoms.
# Faces and edges reuse the unit-cell rendering (transparent face mesh plus
# beveled edge curves) so both stay visually consistent.
# --------------------------------------------------------------------------
