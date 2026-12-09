"""The CrystalViz sidebar panels and menus."""

import json
import os

from bpy.types import Menu, Panel

from ..blender.collections import _active_root, _unlinked_active_structure
from ..blender.objects import _structure_root_object
from ..constants import _POLY_ROLE_ROLES
from ..structure.model import _existing_atom_style
from ..structure.polyhedra.build import _polyhedron_style
from ..structure.tables import _structure_atom_count
from ..structure.unit_cell import _format_cell_parameter


class CGN_MT_fill(Menu):
    bl_idname = "CGN_MT_fill"
    bl_label = "Fill"

    def draw(self, context):
        layout = self.layout
        layout.operator("cgn.fill_asu", text="Asymmetric Unit-cell")
        layout.operator("cgn.fill_cell", text="Unit-Cell")
        layout.operator("cgn.fill_pack", text="Pack Unit-cells...")


class CGN_PT_panel(Panel):
    bl_label = "CrystalViz"
    bl_idname = "CGN_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "CrystalViz"
    bl_order = 0

    def draw(self, context):
        layout = self.layout
        layout.operator("cgn.import_cif", icon="IMPORT")
        root = _active_root(context.scene)
        if root is None:
            unlinked = _unlinked_active_structure(context.scene)
            layout.label(
                text=(
                    f"'{unlinked.name}' is not linked to this scene."
                    if unlinked is not None
                    else "Import a CIF to begin."
                )
            )
            return

        cif_path = root.get("cgn_cif_path", "")
        filename = os.path.splitext(os.path.basename(cif_path))[0]
        if filename:
            layout.label(text=filename)
        layout.label(text=f"Space group: {root.get('cgn_space_group', 'unknown')}")
        try:
            parameters = json.loads(root.get("cgn_unit_cell", "[]"))
        except (ValueError, TypeError):
            parameters = []
        try:
            cell_display = json.loads(root.get("cgn_unit_cell_display", "[]"))
        except (ValueError, TypeError):
            cell_display = []
        if len(parameters) >= 6:
            a, b, c, alpha, beta, gamma = (float(value) for value in parameters[:6])
            displayed = [
                _format_cell_parameter(
                    value,
                    cell_display[index] if index < len(cell_display) else "",
                    angle=index >= 3,
                )
                for index, value in enumerate((a, b, c, alpha, beta, gamma))
            ]
            grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
            grid.label(text=f"a = {displayed[0]} Å")
            grid.label(text=f"α = {displayed[3]}°")
            grid.label(text=f"b = {displayed[1]} Å")
            grid.label(text=f"β = {displayed[4]}°")
            grid.label(text=f"c = {displayed[2]} Å")
            grid.label(text=f"γ = {displayed[5]}°")
        has_count = root.get("cgn_atom_count", None) is not None
        if has_count or root.get("cgn_instances", ""):
            layout.label(
                text=f"Atoms: {_structure_atom_count(root)}",
                icon="MESH_UVSPHERE",
            )
            layout.prop(context.scene, "cgn_display_labels", text="Display Labels")
        else:
            layout.label(
                text="Re-import this CIF (old structure format).",
                icon="ERROR",
            )


class CGN_PT_view(Panel):
    bl_label = "View"
    bl_idname = "CGN_PT_view"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "CrystalViz"
    bl_parent_id = "CGN_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 1

    @classmethod
    def poll(cls, context):
        return _active_root(context.scene) is not None

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        layout.label(text="Project the structure along a direction or towards a plane.")
        row = layout.row(align=True)
        for direction in ("A", "B", "C"):
            op = row.operator(
                "cgn.view_along",
                text=f"Along {direction.lower()}",
            )
            op.direction = direction
        box = layout.box()
        box.prop(scene, "cgn_view_kind", text="View")
        box.prop(scene, "cgn_view_h", text="h")
        box.prop(scene, "cgn_view_k", text="k")
        box.prop(scene, "cgn_view_l", text="l")
        apply = box.operator(
            "cgn.view_along",
            text="View along [u v w]" if scene.cgn_view_kind == "HKL" else "View towards (h k l)",
        )
        apply.direction = scene.cgn_view_kind


class CGN_PT_unit_cell(Panel):
    bl_label = "Unit Cell"
    bl_idname = "CGN_PT_unit_cell"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "CrystalViz"
    bl_parent_id = "CGN_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 2

    @classmethod
    def poll(cls, context):
        return _active_root(context.scene) is not None

    def draw(self, context):
        layout = self.layout
        settings = context.scene.cgn_unit_cell_settings
        layout.prop(settings, "show_unit_cell", text="Show Unit Cell", icon="MESH_CUBE")
        layout.operator(
            "cgn.pack_cell_boxes",
            text="Pack Unit-Cells (Faces & Edges)...",
            icon="MESH_CUBE",
        )
        if not settings.show_unit_cell:
            return
        column = layout.column(align=True)
        column.prop(settings, "face_color", text="Face Color")
        column.prop(settings, "face_transparency", text="Face Transparency")
        column.prop(settings, "edge_color", text="Edge Color")
        column.prop(settings, "edge_thickness", text="Edge Thickness")


class CGN_PT_connectivity(Panel):
    bl_label = "Connectivity"
    bl_idname = "CGN_PT_connectivity"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "CrystalViz"
    bl_parent_id = "CGN_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 3

    @classmethod
    def poll(cls, context):
        return _active_root(context.scene) is not None

    def draw(self, context):
        layout = self.layout
        if _active_root(context.scene) is None:
            return
        layout.label(text="Distances in Å. Toggle pairs and set inclusive minimum/maximum.")
        for item in context.scene.cgn_connectivity_pairs:
            row = layout.row(align=True)
            row.prop(item, "enabled", text="")
            row.label(text=f"{item.element_a} — {item.element_b}")
            row.prop(item, "min_distance", text="Min")
            row.prop(item, "max_distance", text="Max")
        buttons = layout.row(align=True)
        buttons.operator("cgn.update_connectivity", text="Update Bonds", icon="FILE_REFRESH")
        buttons.operator("cgn.rebuild_connectivity", text="Reset Default", icon="LOOP_BACK")


class CGN_PT_build(Panel):
    bl_label = "Build"
    bl_idname = "CGN_PT_build"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "CrystalViz"
    bl_parent_id = "CGN_PT_panel"
    bl_order = 4

    @classmethod
    def poll(cls, context):
        return _active_root(context.scene) is not None

    def draw(self, context):
        layout = self.layout
        layout.menu("CGN_MT_fill", text="Fill", icon="MESH_GRID")
        layout.operator("cgn.grow_further", text="Grow Structure", icon="ADD").all_atoms = True
        layout.operator(
            "cgn.select_growth_atoms",
            text="Grow Selected Atoms",
            icon="RESTRICT_SELECT_OFF",
        )
        layout.separator()
        layout.operator("cgn.delete_atoms", text="Delete Atoms", icon="X")
        layout.separator()
        layout.prop(
            context.scene,
            "cgn_show_hydrogens",
            text="Show Hydrogens",
            icon="HIDE_OFF" if context.scene.cgn_show_hydrogens else "HIDE_ON",
        )


class CGN_PT_model_style(Panel):
    bl_label = "Atom Model & Style"
    bl_idname = "CGN_PT_model_style"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "CrystalViz"
    bl_parent_id = "CGN_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 5

    @classmethod
    def poll(cls, context):
        return _active_root(context.scene) is not None

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        layout.prop(scene, "cgn_model", text="Model")
        if scene.cgn_model == "WIRE_STICKS":
            layout.prop(
                scene,
                "cgn_wire_sticks_radius",
                text="Atom & Bond Radius (Å)",
                slider=True,
            )
        if scene.cgn_model == "ELLIPSOID":
            layout.prop(
                scene,
                "cgn_ellipsoid_probability",
                text="Probability (%)",
                slider=True,
            )
            ortep_box = layout.box()
            ortep_box.label(text="ORTEP Cutaway")
            ortep_box.prop(scene, "cgn_ortep_inner_color", text="Inner Faces")
            ortep_box.prop(scene, "cgn_ortep_inner_roughness", text="Inner Roughness")
            ortep_box.prop(scene, "cgn_ortep_ellipse_color", text="Ellipses")
            ortep_box.prop(scene, "cgn_ortep_ellipse_roughness", text="Ellipse Roughness")
            ortep_box.prop(
                scene,
                "cgn_ortep_ellipse_thickness",
                text="Ellipse Thickness",
                slider=True,
            )
        if scene.cgn_model == "ELLIPSOID":
            layout.prop(
                scene,
                "cgn_hydrogen_scale",
                text="Hydrogen Size",
                slider=True,
            )
        elements = sorted(
            {
                str(obj.get("cgn_element", "")).upper()
                for obj in _active_root(scene).objects
                if obj.get("cgn_role") == "atoms"
            }
        )
        if elements:
            box = layout.box()
            box.label(text="Atom Appearance")
            for element in elements:
                style = _existing_atom_style(scene, element)
                if style is None:
                    # No data mutation during draw; styles are created when
                    # atom objects are built (import / fill / grow / model
                    # change).  Hint instead of drawing controls.
                    box.label(
                        text=f"{element}: switch the model or re-import to configure.",
                        icon="INFO",
                    )
                    continue
                row = box.row(align=True)
                row.label(text=element)
                row.prop(style, "color", text="")
                row.prop(style, "roughness", text="Roughness")
                if scene.cgn_model == "BALL_STICK":
                    box.prop(
                        style,
                        "size",
                        text=f"{element} Size (× VdW)",
                        slider=True,
                    )
        if scene.cgn_model == "SPACE_FILLING":
            layout.label(
                text="Full van der Waals radii; bonds are hidden.",
                icon="INFO",
            )


class CGN_PT_bond_style(Panel):
    bl_label = "Bond Style"
    bl_idname = "CGN_PT_bond_style"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "CrystalViz"
    bl_parent_id = "CGN_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 6

    @classmethod
    def poll(cls, context):
        return _active_root(context.scene) is not None

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        layout.prop(scene, "cgn_bond_style", text="Style")
        if scene.cgn_bond_style == "SINGLE_COLOR":
            layout.prop(scene, "cgn_bond_color", text="Color")
        if scene.cgn_model == "WIRE_STICKS":
            layout.label(
                text="Bond radius follows the Wire-sticks atom radius.",
                icon="INFO",
            )
        elif scene.cgn_model != "SPACE_FILLING":
            layout.prop(
                scene,
                "cgn_bond_radius_scale",
                text="Bond Radius",
                slider=True,
            )
        layout.prop(scene, "cgn_chemdraw", text="ChemDraw")
        if scene.cgn_chemdraw:
            if scene.cgn_model != "SPACE_FILLING":
                layout.prop(
                    scene,
                    "cgn_multiple_bond_radius_scale",
                    text="Multiple Bond Radius",
                    slider=True,
                )
            layout.prop(
                scene,
                "cgn_bond_spacing",
                text="Bond Spacing",
                slider=True,
            )
            layout.prop(scene, "cgn_delocalised_bonds", text="Delocalised Bonds")
            layout.prop(scene, "cgn_aromatic_torus_size", slider=True)
            layout.prop(scene, "cgn_aromatic_torus_width", slider=True)
            layout.prop(scene, "cgn_aromatic_torus_color", text="Torus Color")
            layout.prop(scene, "cgn_haptic_bonds", text="Haptic Bonds")
            if scene.cgn_haptic_bonds:
                layout.prop(
                    scene,
                    "cgn_haptic_bond_color",
                    text="Haptic Color",
                )
                layout.prop(
                    scene,
                    "cgn_haptic_bond_radius",
                    text="Haptic Radius",
                    slider=True,
                )
                layout.prop(
                    scene,
                    "cgn_haptic_dash_length",
                    text="Dash Length",
                    slider=True,
                )
                layout.prop(
                    scene,
                    "cgn_haptic_dash_gap",
                    text="Dash Gap",
                    slider=True,
                )


class CGN_PT_interactions(Panel):
    bl_label = "Interactions"
    bl_idname = "CGN_PT_interactions"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "CrystalViz"
    bl_parent_id = "CGN_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 7

    @classmethod
    def poll(cls, context):
        return _active_root(context.scene) is not None

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        layout.prop(scene, "cgn_show_interactions", text="Draw Interactions")
        if not scene.cgn_show_interactions:
            return
        hbond_box = layout.box()
        hbond_box.label(text="Hydrogen Bonds")
        hbond_box.prop(scene, "cgn_interactions_hbonds", text="Draw")
        if scene.cgn_interactions_hbonds:
            hbond_box.prop(scene, "cgn_interaction_hbond_color", text="Color")
            hbond_box.prop(
                scene,
                "cgn_interaction_hbond_h_max",
                text="H...A Max (Å)",
                slider=True,
            )
            hbond_box.prop(
                scene,
                "cgn_interaction_hbond_angle_min",
                text="D-H...A Min (°)",
                slider=True,
            )
        stack_box = layout.box()
        stack_box.label(text="Pi Stacking")
        stack_box.prop(scene, "cgn_interactions_pi_stack", text="Draw")
        if scene.cgn_interactions_pi_stack:
            stack_box.prop(scene, "cgn_interaction_pi_stack_color", text="Color")
            stack_box.prop(
                scene,
                "cgn_interaction_pi_stack_min",
                text="Centroid Min (Å)",
                slider=True,
            )
            stack_box.prop(
                scene,
                "cgn_interaction_pi_stack_max",
                text="Centroid Max (Å)",
                slider=True,
            )
            stack_box.prop(
                scene,
                "cgn_interaction_pi_stack_angle_max",
                text="Plane Angle Max (°)",
                slider=True,
            )
        ch_pi_box = layout.box()
        ch_pi_box.label(text="C-H...Pi")
        ch_pi_box.prop(scene, "cgn_interactions_ch_pi", text="Draw")
        if scene.cgn_interactions_ch_pi:
            ch_pi_box.prop(scene, "cgn_interaction_ch_pi_color", text="Color")
            ch_pi_box.prop(
                scene,
                "cgn_interaction_ch_pi_max",
                text="H...Centroid Max (Å)",
                slider=True,
            )
        short_box = layout.box()
        short_box.label(text="Short Contacts")
        short_box.prop(scene, "cgn_interactions_short_contacts", text="Draw")
        if scene.cgn_interactions_short_contacts:
            short_box.prop(scene, "cgn_interaction_short_contact_color", text="Color")
            short_box.prop(
                scene,
                "cgn_interaction_short_contact_overlap",
                text="VdW Overlap Min (Å)",
                slider=True,
            )
        layout.separator()
        layout.prop(scene, "cgn_interaction_radius", text="Radius", slider=True)
        layout.prop(
            scene,
            "cgn_interaction_dash_length",
            text="Dash Length (Å)",
            slider=True,
        )
        layout.prop(
            scene,
            "cgn_interaction_dash_gap",
            text="Dash Gap (Å)",
            slider=True,
        )


class CGN_PT_polyhedra(Panel):
    bl_label = "Polyhedra"
    bl_idname = "CGN_PT_polyhedra"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "CrystalViz"
    bl_parent_id = "CGN_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 8

    @classmethod
    def poll(cls, context):
        return _active_root(context.scene) is not None

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        root = _active_root(scene)
        settings = scene.cgn_polyhedron_settings
        col = layout.column(align=True)
        col.prop(settings, "element", text="Element")
        col.operator("cgn.create_polyhedra", text="Create Polyhedra", icon="MESH_GRID")
        col.operator(
            "cgn.create_polyhedra_selected",
            text="Create from Selected",
            icon="RESTRICT_SELECT_OFF",
        )
        col.prop(
            scene,
            "cgn_hide_polyhedron_bonds",
            text="Hide Bonds Inside Polyhedra",
            icon="HIDE_ON" if scene.cgn_hide_polyhedron_bonds else "HIDE_OFF",
        )
        # Per-element delete buttons
        present_elements = sorted(
            {
                str(obj.get("cgn_poly_element", "")).upper()
                for obj in root.objects
                if obj.get("cgn_role") in _POLY_ROLE_ROLES
                and str(obj.get("cgn_poly_element", "")).strip()
            }
        )
        if present_elements:
            box = layout.box()
            box.label(text="Delete polyhedra")
            for element in present_elements:
                op = box.operator(
                    "cgn.clear_polyhedra",
                    text=f"Delete {element} polyhedra",
                    icon="X",
                )
                op.element = element
        layout.operator("cgn.clear_polyhedra", text="Clear All Polyhedra", icon="TRASH")
        self._draw_styles(layout, scene, root)

    def _draw_styles(self, layout, scene, root):
        # Collect the styles we actually own: one per (element, site_label)
        # that has at least one built polyhedron object, plus the set of
        # element-level defaults for sites that have no per-site style yet.
        present = set()
        for obj in root.objects if root is not None else []:
            if obj.get("cgn_role") not in _POLY_ROLE_ROLES:
                continue
            el = str(obj.get("cgn_poly_element", "")).upper()
            site = str(obj.get("cgn_poly_site_label", ""))
            if el:
                present.add((el, site))
        shown = False
        for element, site_label in sorted(present):
            style = _polyhedron_style(scene, element, site_label)
            shown = True
            title = f"{element} · {site_label}" if site_label else element
            box = layout.box()
            head = box.row()
            head.prop(
                style,
                "expanded",
                text="",
                emboss=False,
                icon="DOWNARROW_HLT" if style.expanded else "RIGHTARROW",
            )
            head.label(text=f"{title} polyhedron")
            if style.expanded:
                box.prop(style, "face_color", text="Face")
                box.prop(style, "face_transparency", text="Face Transparency", slider=True)
                box.prop(style, "edge_color", text="Edge")
                box.prop(style, "edge_transparency", text="Edge Transparency", slider=True)
                box.prop(style, "edge_width", text="Edge Width", slider=True)
        if not shown:
            layout.label(
                text="Create polyhedra above to configure their style.",
                icon="INFO",
            )


class CGN_PT_transform(Panel):
    bl_label = "Structure Transform"
    bl_idname = "CGN_PT_transform"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "CrystalViz"
    bl_parent_id = "CGN_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 9

    @classmethod
    def poll(cls, context):
        return _active_root(context.scene) is not None

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        empty = _structure_root_object(_active_root(scene))
        if empty is None:
            layout.label(text="Move, rotate and scale the whole structure.")
            layout.operator(
                "cgn.add_structure_root",
                text="Enable Transform Root",
                icon="EMPTY_AXIS",
            )
            return
        layout.label(text="Atoms, bonds, unit cell and polyhedra follow:")
        layout.label(text=empty.name, icon="EMPTY_AXIS")
        column = layout.column(align=True)
        column.prop(empty, "location", text="Move")
        column.prop(empty, "rotation_euler", text="Rotate")
        layout.prop(scene, "cgn_structure_scale", text="Scale")
        layout.operator(
            "cgn.center_structure_cog",
            text="Centre on Centre of Gravity",
            icon="PIVOT_CURSOR",
        )
        layout.operator(
            "cgn.reset_structure_transform",
            text="Reset Transform",
            icon="LOOP_BACK",
        )


class CGN_PT_quality(Panel):
    bl_label = "Render Quality"
    bl_idname = "CGN_PT_quality"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "CrystalViz"
    bl_parent_id = "CGN_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 10

    @classmethod
    def poll(cls, context):
        return _active_root(context.scene) is not None

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        layout.prop(scene, "cgn_quality_preset", text="Preset")
        if scene.cgn_quality_preset == "CUSTOM":
            layout.prop(scene, "cgn_atom_subdivisions", text="Atom Subdivisions")
            layout.prop(scene, "cgn_bond_resolution", text="Bond Resolution")


class CGN_MT_viewport(Menu):
    bl_idname = "CGN_MT_viewport"
    bl_label = "CrystalViz"

    def draw(self, context):
        layout = self.layout
        layout.operator("cgn.import_cif", text="Import CIF...", icon="IMPORT")
        if _active_root(context.scene) is None:
            return
        layout.separator()
        layout.menu("CGN_MT_fill", text="Fill", icon="MESH_GRID")
        layout.operator("cgn.grow_further", text="Grow Structure", icon="ADD").all_atoms = True
        layout.operator(
            "cgn.select_growth_atoms",
            text="Grow Selected Atoms",
            icon="RESTRICT_SELECT_OFF",
        )
        layout.operator("cgn.delete_atoms", text="Delete Atoms", icon="X")
        layout.separator()
        layout.operator("cgn.update_connectivity", text="Update Bonds", icon="FILE_REFRESH")
        layout.operator("cgn.rebuild_connectivity", text="Reset Default", icon="LOOP_BACK")


def _draw_viewport_menu(self, context):
    self.layout.menu("CGN_MT_viewport")


def _draw_file_import(self, context):
    self.layout.operator("cgn.import_cif", text="CIF (.cif)", icon="IMPORT")


def _structure_scale_get(scene):
    """Uniform scale factor of the active structure's root Empty."""
    empty = _structure_root_object(_active_root(scene))
    return float(empty.scale[0]) if empty is not None else 1.0


def _structure_scale_set(scene, value):
    """Scale the whole structure by one factor on X, Y and Z."""
    empty = _structure_root_object(_active_root(scene))
    if empty is None:
        return
    factor = max(float(value), 1e-4)
    empty.scale = (factor, factor, factor)
    empty.update_tag(refresh={"OBJECT"})
