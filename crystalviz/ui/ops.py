"""The ``cgn.*`` operators."""

import json
import os
import traceback

import bpy
import gpu
import numpy as np
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty
from bpy.types import Operator
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from ..backends import _gemmi_worker
from ..blender.collections import _active_root, _no_structure_message
from ..blender.objects import (
    _apply_origin_offset,
    _ensure_structure_root_object,
    _structure_origin_offset_display,
    _structure_root_object,
    _structure_world_matrix,
)
from ..constants import _MAX_FILL_REPEATS, _POLY_ROLE_ROLES, _display_point
from ..structure.atoms import (
    _apply_hydrogen_visibility,
    _rebuild_atom_objects,
    _refresh_growth_selection,
    _update_growth_selection,
)
from ..structure.bonds import _bond_objects, _cached_atoms_for_growth, _rebuild_bonds
from ..structure.fill import _default_connectivity_pairs, _fill_structure
from ..structure.grow import _grow_from_selection
from ..structure.import_cif import _import_result
from ..structure.model import _current_model, _hide_polyhedron_bonds
from ..structure.polyhedra.build import _build_polyhedra_objects, _clear_polyhedra, _remap_polyhedra
from ..structure.selection import (
    _click_candidate,
    _project_points,
    _select_click,
    _visible_atom_mask,
)
from ..structure.state import _rollback_structure_state, _snapshot_structure_state
from ..structure.tables import (
    _materialize_atoms,
    _set_instances,
    _structure_atoms,
    _structure_tables,
)
from ..structure.unit_cell import _show_unit_cell, _stored_cell_matrix
from ..viewport import (
    _align_view,
    _plane_normal,
    _structure_direction,
    _structure_view_center,
    _view3d_target,
    _view_basis,
    _view_reference_axes,
)


class CGN_OT_import_cif(Operator):
    bl_idname = "cgn.import_cif"
    bl_label = "Import CIF"
    bl_options = {"REGISTER"}

    filepath: StringProperty(subtype="FILE_PATH")
    block_name: StringProperty(
        name="CIF Block",
        description="Optional exact data-block name for multi-structure CIF files",
    )
    keep_disorder: BoolProperty(
        name="Keep All Disorder Components",
        description=(
            "Keep every disorder component instead of omitting the alternates: "
            "the prime- and ?-labelled sites are kept alongside the plain ones, "
            "and each symmetry-generated alternate position is kept instead of "
            "resolving every anchored disordered group to one component"
        ),
        default=False,
    )

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        if not os.path.isfile(self.filepath):
            self.report({"ERROR"}, "The selected CIF file does not exist.")
            return {"CANCELLED"}
        try:
            worker = _gemmi_worker()
        except RuntimeError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        try:
            result = worker.load_structure(
                bpy.path.abspath(self.filepath),
                self.block_name or None,
                keep_disorder=self.keep_disorder,
            )
            root = _import_result(context.scene, result, self.filepath)
        except Exception as exc:
            traceback.print_exc()
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        omitted = int(result.get("omitted_disorder", 0) or 0)
        resolved = int(result.get("resolved_disorder", 0) or 0)
        dropped = int(result.get("dropped_disorder", 0) or 0)
        notes = []
        if omitted:
            noun = "site" if omitted == 1 else "sites"
            notes.append(f"{omitted} alternate disorder {noun} omitted")
        if resolved and dropped:
            groups = "group" if resolved == 1 else "groups"
            sites = "site" if dropped == 1 else "sites"
            notes.append(
                f"{resolved} symmetry-disordered {groups} resolved "
                f"({dropped} alternate {sites} omitted)"
            )
        elif resolved:
            groups = "group" if resolved == 1 else "groups"
            notes.append(f"{resolved} symmetry-disordered {groups} kept")
        note = (", " + "; ".join(notes)) if notes else ""
        self.report(
            {"INFO"},
            f"Imported {len(result.get('instances', [])) // 4} ASU atoms "
            f"({root.get('cgn_space_group')}{note}).",
        )
        return {"FINISHED"}


class CGN_OT_rebuild_connectivity(Operator):
    bl_idname = "cgn.rebuild_connectivity"
    bl_label = "Reset Default"
    bl_description = (
        "Restore the default connectivity windows for the next growth. "
        "Already-rendered bonds are kept; the restored settings steer future "
        "growing of selected atoms."
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        root = _active_root(context.scene)
        if root is None:
            self.report({"ERROR"}, _no_structure_message(context.scene, "resetting connectivity"))
            return {"CANCELLED"}
        try:
            atoms = _structure_atoms(root)
        except (ValueError, TypeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        # Non-destructive: restore the default pair windows but DO NOT tear down
        # the bonds already on screen.  Under Option B the restored settings are
        # used the next time the user grows selected atoms.
        _default_connectivity_pairs(context.scene, atoms, root=root)
        self.report(
            {"INFO"},
            "Connectivity reset to defaults. Existing bonds kept; the next grow "
            "uses these windows.",
        )
        return {"FINISHED"}


class CGN_OT_update_connectivity(Operator):
    bl_idname = "cgn.update_connectivity"
    bl_label = "Update Bonds"
    bl_description = (
        "Rebuild the bonds of the displayed atoms using the current connectivity "
        "windows (apply edited min/max distances without growing)"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _active_root(context.scene) is not None

    def execute(self, context):
        root = _active_root(context.scene)
        if root is None:
            self.report({"ERROR"}, _no_structure_message(context.scene, "updating bonds"))
            return {"CANCELLED"}
        try:
            atoms = _structure_atoms(root)
        except (ValueError, TypeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        try:
            _bond_objects(root, atoms, context.scene.cgn_connectivity_pairs)
            _apply_hydrogen_visibility(root, context.scene.cgn_show_hydrogens)
            context.view_layer.update()
        except Exception:
            traceback.print_exc()
            self.report({"ERROR"}, "Could not rebuild the bonds.")
            return {"CANCELLED"}
        self.report({"INFO"}, "Bonds updated from the current connectivity windows.")
        return {"FINISHED"}


class CGN_OT_fill_asu(Operator):
    bl_idname = "cgn.fill_asu"
    bl_label = "Fill Asymmetric Unit-cell"
    bl_description = "Show only the atoms of the CIF asymmetric unit"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        return _fill_structure(self, context, "ASU")


class CGN_OT_fill_cell(Operator):
    bl_idname = "cgn.fill_cell"
    bl_label = "Fill Unit-Cell"
    bl_description = "Show one unit cell and complete finite molecules across its boundaries"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        return _fill_structure(self, context, "CELL")


class CGN_OT_fill_pack(Operator):
    bl_idname = "cgn.fill_pack"
    bl_label = "Pack Unit-cells"
    bl_description = "Show repeated unit cells with finite molecules completed at the edges"
    bl_options = {"REGISTER", "UNDO"}

    repeat_a: IntProperty(
        name="a",
        description="Number of unit cells along a",
        default=2,
        min=1,
        max=_MAX_FILL_REPEATS,
    )
    repeat_b: IntProperty(
        name="b",
        description="Number of unit cells along b",
        default=2,
        min=1,
        max=_MAX_FILL_REPEATS,
    )
    repeat_c: IntProperty(
        name="c",
        description="Number of unit cells along c",
        default=2,
        min=1,
        max=_MAX_FILL_REPEATS,
    )

    def invoke(self, context, event):
        root = _active_root(context.scene)
        if root is not None:
            try:
                repeats = [int(value) for value in json.loads(root.get("cgn_fill_repeats", "[]"))]
            except (ValueError, TypeError):
                repeats = []
            if len(repeats) == 3:
                self.repeat_a = max(1, min(_MAX_FILL_REPEATS, repeats[0]))
                self.repeat_b = max(1, min(_MAX_FILL_REPEATS, repeats[1]))
                self.repeat_c = max(1, min(_MAX_FILL_REPEATS, repeats[2]))
        return context.window_manager.invoke_props_dialog(self, width=320)

    def draw(self, context):
        layout = self.layout
        layout.label(text="Number of unit cells along each axis:")
        row = layout.row(align=True)
        row.prop(self, "repeat_a")
        row.prop(self, "repeat_b")
        row.prop(self, "repeat_c")
        root = _active_root(context.scene)
        if root is not None:
            try:
                sites = json.loads(root.get("cgn_sites", "[]"))
            except (ValueError, TypeError):
                sites = []
            if sites:
                cell_atoms = int(root.get("cgn_cell_atoms", len(sites)))
                count = cell_atoms * self.repeat_a * self.repeat_b * self.repeat_c
                layout.label(text=f"Atoms (approx.): {count}")

    def execute(self, context):
        return _fill_structure(
            self,
            context,
            "PACK",
            (self.repeat_a, self.repeat_b, self.repeat_c),
        )


class CGN_OT_pack_cell_boxes(Operator):
    bl_idname = "cgn.pack_cell_boxes"
    bl_label = "Pack Unit-Cells (Faces & Edges)"
    bl_description = "Show a packed unit-cell grid without adding or changing atoms"
    bl_options = {"REGISTER", "UNDO"}

    repeat_a: IntProperty(name="a", default=2, min=1, max=_MAX_FILL_REPEATS)
    repeat_b: IntProperty(name="b", default=2, min=1, max=_MAX_FILL_REPEATS)
    repeat_c: IntProperty(name="c", default=2, min=1, max=_MAX_FILL_REPEATS)

    def invoke(self, context, event):
        root = _active_root(context.scene)
        if root is not None:
            try:
                repeats = [
                    int(value)
                    for value in json.loads(root.get("cgn_cell_pack_repeats", "[2, 2, 2]"))
                ]
            except (ValueError, TypeError):
                repeats = []
            if len(repeats) == 3:
                self.repeat_a, self.repeat_b, self.repeat_c = (
                    max(1, min(_MAX_FILL_REPEATS, value)) for value in repeats
                )
        return context.window_manager.invoke_props_dialog(self, width=320)

    def draw(self, context):
        layout = self.layout
        layout.label(text="Number of unit-cell boxes along each axis:")
        row = layout.row(align=True)
        row.prop(self, "repeat_a")
        row.prop(self, "repeat_b")
        row.prop(self, "repeat_c")
        layout.label(text="Draws faces and edges only; atoms are unchanged.")

    def execute(self, context):
        root = _active_root(context.scene)
        if root is None:
            self.report({"ERROR"}, _no_structure_message(context.scene, "packing unit cells"))
            return {"CANCELLED"}
        cell_matrix = _stored_cell_matrix(root)
        if cell_matrix is None:
            self.report({"ERROR"}, "The structure has no valid unit-cell data.")
            return {"CANCELLED"}
        repeats = tuple(
            max(1, min(_MAX_FILL_REPEATS, int(value)))
            for value in (self.repeat_a, self.repeat_b, self.repeat_c)
        )
        root["cgn_cell_pack_repeats"] = json.dumps(list(repeats))
        settings = context.scene.cgn_unit_cell_settings
        settings.show_unit_cell = True
        _show_unit_cell(root, cell_matrix, settings, repeats)
        self.report(
            {"INFO"},
            f"Displayed {repeats[0]}×{repeats[1]}×{repeats[2]} unit-cell boxes.",
        )
        return {"FINISHED"}


class _CGN_OT_select_atoms(Operator):
    """Shared click/box atom selection modal for the grow and delete tools."""

    max_pixel_distance = 20.0
    box_drag_threshold = 6.0
    select_action = "selecting atoms"
    status_text = ""
    keep_stored_selection = True
    # The grow operator keeps its seed sphere visible until the deferred grow
    # runs; delete and polyhedra operators do not, so their confirm (and any
    # early-return) path must drop the selection sphere instead of leaving an
    # orphan behind.
    keep_selection_sphere = True

    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"ERROR"}, "Run atom selection from the 3D Viewport.")
            return {"CANCELLED"}
        root = _active_root(context.scene)
        if root is None:
            self.report({"ERROR"}, _no_structure_message(context.scene, self.select_action))
            return {"CANCELLED"}
        self._region = next(
            (region for region in context.area.regions if region.type == "WINDOW"),
            None,
        )
        if self._region is None:
            self.report({"ERROR"}, "The 3D Viewport window region is unavailable.")
            return {"CANCELLED"}

        self._root_name = root.name
        self._root_id = root.get("cgn_instance_id")
        try:
            self._atoms = _structure_atoms(root)
        except (ValueError, TypeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        try:
            self._initial_selection = set(json.loads(root.get("cgn_selected_indices", "[]")))
        except (ValueError, TypeError) as exc:
            self.report({"ERROR"}, f"Stored atom selection is invalid: {exc}")
            return {"CANCELLED"}
        self._selected = set(self._initial_selection) if self.keep_stored_selection else set()
        self._drag_start = None
        self._drag_end = None
        self._drag_additive = False
        self._dragging = False
        matrix = _structure_world_matrix(root)
        offset = _structure_origin_offset_display(root)
        projected = []
        for atom in self._atoms:
            point = Vector(_display_point(atom["cart"]))
            if offset is not None:
                point -= Vector(offset)
            if matrix is not None:
                point = matrix @ point
            projected.append((point[0], point[1], point[2], 1.0))
        self._projection_coords = np.asarray(projected, dtype=np.float64).reshape((-1, 4))
        self._atom_visibility = _visible_atom_mask(self._atoms, root)
        self._projection_cache_key = None
        self._projection_cache = None
        _update_growth_selection(root, self._atoms, self._selected)
        self._draw_handle = bpy.types.SpaceView3D.draw_handler_add(
            self._draw_box, (), "WINDOW", "POST_PIXEL"
        )
        context.workspace.status_text_set(self.status_text)
        context.window.cursor_set("CROSSHAIR")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _finish(self, context, cancel=False):
        if cancel:
            final = set(self._initial_selection)
        elif not self.keep_selection_sphere:
            final = set()
        else:
            final = set(self._selected)
        root = bpy.data.collections.get(self._root_name)
        if root is not None and root.get("cgn_instance_id") == self._root_id:
            # Persist the final selection exactly once, at the modal boundary.
            # The live set is kept in memory during the modal, so ``_apply``
            # only refreshes the highlight and never re-serializes here.
            _update_growth_selection(root, self._atoms, final)
        if getattr(self, "_draw_handle", None) is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._draw_handle, "WINDOW")
            self._draw_handle = None
        context.workspace.status_text_set(None)
        context.window.cursor_set("DEFAULT")
        if context.area is not None:
            context.area.tag_redraw()

    def _region_mouse(self, event, clamp=False):
        point = Vector(
            (
                event.mouse_x - self._region.x,
                event.mouse_y - self._region.y,
            )
        )
        if clamp:
            point.x = min(max(point.x, 0), self._region.width - 1)
            point.y = min(max(point.y, 0), self._region.height - 1)
            return point
        if 0 <= point.x < self._region.width and 0 <= point.y < self._region.height:
            return point
        return None

    def _project_atoms(self, context):
        """Return cached projected atoms as NumPy arrays."""
        region_3d = context.area.spaces.active.region_3d
        matrix = region_3d.perspective_matrix
        key = (
            self._region.width,
            self._region.height,
            matrix.copy(),
        )
        if self._projection_cache_key != key:
            indices, points, depths = _project_points(
                self._projection_coords,
                matrix,
                self._region.width,
                self._region.height,
            )
            self._projection_cache_key = key
            self._projection_cache = (
                indices,
                points,
                depths,
                self._atom_visibility[indices],
            )
        return self._projection_cache

    def _draw_box(self):
        if not self._dragging or self._drag_start is None or self._drag_end is None:
            return
        x_min, x_max = sorted((self._drag_start.x, self._drag_end.x))
        y_min, y_max = sorted((self._drag_start.y, self._drag_end.y))
        points = (
            (x_min, y_min),
            (x_max, y_min),
            (x_max, y_max),
            (x_min, y_max),
            (x_min, y_min),
        )
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        batch = batch_for_shader(shader, "LINE_STRIP", {"pos": points})
        gpu.state.blend_set("ALPHA")
        gpu.state.line_width_set(2.0)
        try:
            shader.bind()
            shader.uniform_float("color", (1.0, 0.55, 0.05, 0.9))
            batch.draw(shader)
        finally:
            gpu.state.line_width_set(1.0)
            gpu.state.blend_set("NONE")

    def _apply_selection(self, context):
        if self._drag_start is None or self._drag_end is None:
            return
        root = bpy.data.collections.get(self._root_name)
        if root is None or root.get("cgn_instance_id") != self._root_id:
            self.report({"ERROR"}, "The active structure changed during selection.")
            return

        if self._dragging:
            if not self._drag_additive:
                self._selected.clear()
            x_min, x_max = sorted((self._drag_start.x, self._drag_end.x))
            y_min, y_max = sorted((self._drag_start.y, self._drag_end.y))
            indices, points, _depths, visible = self._project_atoms(context)
            boxed = (
                (points[:, 0] >= x_min)
                & (points[:, 0] <= x_max)
                & (points[:, 1] >= y_min)
                & (points[:, 1] <= y_max)
            )
            # Hidden atoms (e.g. hydrogens) are projected too; keep the box
            # selection consistent with click selection and skip them.
            self._selected.update(int(index) for index in indices[boxed & visible])
        else:
            indices, points, depths, visible = self._project_atoms(context)
            nearest = _click_candidate(
                indices,
                points,
                depths,
                visible,
                self._drag_start,
                self.max_pixel_distance,
            )
            _select_click(self._selected, nearest, self._drag_additive)

        _refresh_growth_selection(root, self._atoms, self._selected)
        context.area.tag_redraw()

    def modal(self, context, event):
        if event.type == "ESC":
            self._finish(context, cancel=True)
            return {"CANCELLED"}
        if event.type in {"RET", "NUMPAD_ENTER"} and event.value == "PRESS":
            return self._confirm(context)
        if event.type == "RIGHTMOUSE" and event.value == "PRESS":
            return self._confirm(context)

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            point = self._region_mouse(event)
            if point is not None:
                self._drag_start = point
                self._drag_end = point.copy()
                self._drag_additive = event.shift
                self._dragging = False
            return {"RUNNING_MODAL"}
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"} and self._drag_start is not None:
            point = self._region_mouse(event, clamp=True)
            self._drag_end = point
            if (self._drag_end - self._drag_start).length >= self.box_drag_threshold:
                self._dragging = True
            if context.area is not None:
                context.area.tag_redraw()
            return {"RUNNING_MODAL"}
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            if self._drag_start is not None:
                point = self._region_mouse(event, clamp=True)
                if point is not None:
                    self._drag_end = point
                self._apply_selection(context)
                self._drag_start = None
                self._drag_end = None
                self._dragging = False
            return {"RUNNING_MODAL"}
        return {"PASS_THROUGH"}


class CGN_OT_select_growth_atoms(_CGN_OT_select_atoms):
    bl_idname = "cgn.select_growth_atoms"
    bl_label = "Grow Selected Atoms"
    bl_description = (
        "Select atoms in the viewport, then confirm to grow around them; "
        "click a selected atom to remove it, Shift adds to the selection"
    )
    # NOTE: this REGISTER/UNDO modal, together with the grow operator it defers
    # to a bpy.app.timers callback, MERGES into a single undo step in Blender
    # 5.2 (verified empirically). One Ctrl+Z reverts the whole select-and-grow
    # back to the pre-modal baseline -- it does NOT restore an intermediate
    # "seeds still selected, growth reverted" state. The old comment claiming
    # two separate undo steps was wrong; don't rely on that.
    bl_options = {"REGISTER", "UNDO"}

    select_action = "selecting growth atoms"
    status_text = (
        "Click atoms to add/remove, drag a box to select; Shift adds. "
        "Enter/right-click grows around them, Esc cancels."
    )

    def _confirm(self, context):
        if not self._selected:
            self._finish(context)
            self.report({"ERROR"}, "Select one or more atoms before growing.")
            return {"CANCELLED"}
        self._finish(context)
        # The grow operator is modal on the cctbx build, and starting a modal
        # operator from inside this modal does not receive events. Defer it
        # until the selection operator has returned. (On this gemmi build the
        # grow is synchronous, so the deferral only buys a 10 ms window with a
        # stale seed sphere on screen -- harmless, kept for cctbx parity.)
        bpy.app.timers.register(_grow_from_selection, first_interval=0.01)
        return {"FINISHED"}


class CGN_OT_delete_atoms(_CGN_OT_select_atoms):
    bl_idname = "cgn.delete_atoms"
    bl_label = "Delete Atoms"
    bl_description = (
        "Click atoms or drag a box around them, then confirm to delete; "
        "click a selected atom to remove it, Shift adds to the selection"
    )
    bl_options = {"REGISTER", "UNDO"}

    select_action = "deleting atoms"
    status_text = (
        "Click atoms to add/remove, drag a box to select; Shift adds. "
        "Enter/right-click deletes them, Esc cancels."
    )
    keep_stored_selection = False
    keep_selection_sphere = False

    def _confirm(self, context):
        if not self._selected:
            self._finish(context)
            self.report({"ERROR"}, "Select one or more atoms before deleting.")
            return {"CANCELLED"}
        root = bpy.data.collections.get(self._root_name)
        if root is None or root.get("cgn_instance_id") != self._root_id:
            self._finish(context)
            self.report({"ERROR"}, "The active structure changed during selection.")
            return {"CANCELLED"}
        try:
            sites, instances, cell_matrix, initial_count = _structure_tables(root)
        except (ValueError, TypeError) as exc:
            self._finish(context)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        atom_count = len(instances) // 4
        removed = sorted(
            {
                index
                for index in self._selected
                if isinstance(index, int) and 0 <= index < atom_count
            }
        )
        if not removed:
            self._finish(context)
            self.report({"ERROR"}, "Select one or more atoms before deleting.")
            return {"CANCELLED"}
        if len(removed) >= atom_count:
            self._finish(context)
            self.report(
                {"ERROR"},
                "Deleting every atom is not supported; re-import the CIF instead.",
            )
            return {"CANCELLED"}

        removed_offsets = {index * 4 for index in removed}
        removed_quads = {
            (
                int(instances[index * 4]),
                int(instances[index * 4 + 1]),
                int(instances[index * 4 + 2]),
                int(instances[index * 4 + 3]),
            )
            for index in removed
        }
        new_instances = [
            value
            for offset, value in enumerate(instances)
            if (offset - offset % 4) not in removed_offsets
        ]
        removed_below_initial = sum(1 for index in removed if index < initial_count)
        new_initial_count = max(0, initial_count - removed_below_initial)
        atoms = _materialize_atoms(sites, cell_matrix, new_instances, new_initial_count)

        self._finish(context)
        snapshot = _snapshot_structure_state(root, context.scene.cgn_connectivity_pairs)
        _set_instances(root, new_instances)
        root["cgn_initial_count"] = new_initial_count
        try:
            _rebuild_atom_objects(root, atoms)
            _update_growth_selection(root, atoms, [])
            # Polyhedra first: remapping renumbers the surviving centre images,
            # and the bond rebuild below masks the centre→ligand spokes from the
            # rebuilt polyhedra (stale indices would hide the wrong bonds).
            _remap_polyhedra(root, removed, atoms, context.scene, removed_quads)
            _bond_objects(root, atoms, context.scene.cgn_connectivity_pairs)
        except Exception as exc:
            traceback.print_exc()
            # Roll the stored state back so the viewport and data stay
            # consistent even when a rebuild fails mid-way (e.g. a polyhedron
            # regen error) instead of leaving half-mutated instances behind.
            try:
                _rollback_structure_state(
                    root,
                    snapshot,
                    context.scene,
                    context.scene.cgn_connectivity_pairs,
                )
            except Exception as rollback_exc:  # pragma: no cover - defensive
                traceback.print_exc()
                self.report(
                    {"ERROR"},
                    f"Delete failed and rollback also failed: {rollback_exc}",
                )
                return {"CANCELLED"}
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report(
            {"INFO"},
            f"Deleted {len(removed)} atoms; structure now contains {len(atoms)} atoms.",
        )
        return {"FINISHED"}


class CGN_OT_grow_further(Operator):
    bl_idname = "cgn.grow_further"
    bl_label = "Grow Structure"
    bl_description = "Add one shell around all atoms or the selected growth atoms"
    bl_options = {"REGISTER", "UNDO"}

    all_atoms: BoolProperty(
        name="Grow from all atoms",
        description="Use every atom as a growth seed",
        default=True,
        options={"HIDDEN"},
    )

    def execute(self, context):
        root = _active_root(context.scene)
        if root is None:
            self.report({"ERROR"}, _no_structure_message(context.scene, "growing the structure"))
            return {"CANCELLED"}
        enabled_pairs = [
            item
            for item in context.scene.cgn_connectivity_pairs
            if item.enabled and item.max_distance >= item.min_distance
        ]
        if not enabled_pairs:
            self.report({"ERROR"}, "Enable at least one valid connectivity pair.")
            return {"CANCELLED"}
        try:
            sites, instances, cell_matrix, initial_count = _structure_tables(root)
        except (ValueError, TypeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        try:
            selected_indices = json.loads(root.get("cgn_selected_indices", "[]"))
        except (ValueError, TypeError) as exc:
            self.report({"ERROR"}, f"Stored growth selection is invalid: {exc}")
            return {"CANCELLED"}
        atom_count = len(instances) // 4
        if not atom_count:
            self.report({"ERROR"}, "The active structure contains no atoms.")
            return {"CANCELLED"}
        if self.all_atoms:
            selected_indices = list(range(atom_count))
        else:
            selected_indices = sorted(
                {
                    index
                    for index in selected_indices
                    if isinstance(index, int) and 0 <= index < atom_count
                }
            )
        if not selected_indices:
            self.report(
                {"ERROR"},
                "Select one or more atoms before growing the structure.",
            )
            return {"CANCELLED"}
        seed_instances = []
        for index in selected_indices:
            offset = index * 4
            seed_instances.extend(instances[offset : offset + 4])

        try:
            worker = _gemmi_worker()
        except RuntimeError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        try:
            result = worker.grow_connectivity_shell(
                json.loads(root.get("cgn_unit_cell", "[]")),
                [{"element": site["element"], "frac": site["frac"]} for site in sites],
                instances,
                seed_instances,
                [
                    {
                        "element_a": item.element_a,
                        "element_b": item.element_b,
                        "enabled": item.enabled,
                        "min_distance": item.min_distance,
                        "max_distance": item.max_distance,
                    }
                    for item in context.scene.cgn_connectivity_pairs
                ],
            )
        except Exception as exc:
            traceback.print_exc()
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        grew_by = int(result.get("grew_by", 0))
        if grew_by == 0:
            # Nothing matched, so the growth is finished; drop the lingering
            # selection sphere that was shown while choosing the seed atoms.
            _update_growth_selection(root, [], [])
            # A grow right after a fill displays atoms only and must still bond
            # the atoms already on screen even when no shell could be added
            # (small finite molecules like Ferrocene.cif / multiple_bonds.cif
            # that do not pack again within the connectivity window). With
            # nothing to preserve, build the full set; otherwise leave existing
            # bonds untouched.
            if _current_model(context.scene) != "SPACE_FILLING":
                if not any(obj.get("cgn_role") == "bonds" for obj in root.all_objects):
                    atoms = _materialize_atoms(sites, cell_matrix, instances, initial_count)
                    _bond_objects(root, atoms, context.scene.cgn_connectivity_pairs)
                    bpy.context.view_layer.update()
            self.report(
                {"INFO"},
                "No additional atoms match the current connectivity settings.",
            )
            return {"FINISHED"}
        new_instances = result.get("new_instances", [])
        if len(new_instances) < grew_by * 4:
            self.report({"ERROR"}, "The gemmi worker returned an invalid growth result.")
            return {"CANCELLED"}
        snapshot = _snapshot_structure_state(root, context.scene.cgn_connectivity_pairs)
        try:
            old_atom_count = len(instances) // 4
            instances = instances + new_instances
            # new_instances holds only the freshly grown shell, so every atom
            # of it is a grown atom: label each with its generating symmetry
            # position regardless of the base count.  (The old gate
            # "initial_count + old_atom_count" could never fire on the shell's
            # own indices, leaving the new shell plain on the cached-growth
            # path while the uncached re-materialise below used the base.)
            new_atoms = _materialize_atoms(
                sites,
                cell_matrix,
                new_instances,
                0,
            )
            # Re-derive the full atom list once and make the per-element atom
            # objects reflect it.  A grow must not spawn a fresh CGN_Atoms_*
            # object per element per shell (the outliner would accumulate one
            # per grow); instead rebuild the single per-element objects in
            # place so the outliner stays flat while growth still works.
            atoms = (
                _cached_atoms_for_growth(
                    root,
                    context.scene.cgn_connectivity_pairs,
                    old_atom_count,
                    new_atoms,
                )
                if old_atom_count > 0
                else None
            )
            if atoms is None:
                atoms = _materialize_atoms(sites, cell_matrix, instances, initial_count)
            _rebuild_atom_objects(root, atoms)
            _update_growth_selection(root, [], [])
            # Option B: growing always APPENDS bonds for the newly grown atoms
            # and never tears down bonds that were built under earlier
            # connectivity settings.  The current pair toggles act as a query
            # filter for this growth only; a full rebuild is done by the other
            # actions (Create Polyhedra, Delete Atoms, model change), or by the
            # fallback below when there is nothing to preserve.
            if _current_model(context.scene) != "SPACE_FILLING":
                if any(obj.get("cgn_role") == "bonds" for obj in root.all_objects):
                    _bond_objects(
                        root,
                        atoms,
                        context.scene.cgn_connectivity_pairs,
                        start_index=old_atom_count,
                        append_only=True,
                    )
                else:
                    # A fill displays atoms only, so growing right afterwards
                    # starts from a bond-less structure.  Append-only would
                    # bond the new atoms to the old ones but never re-derive
                    # the bonds among the initial atoms; with nothing to
                    # preserve, build the full set instead.
                    _bond_objects(root, atoms, context.scene.cgn_connectivity_pairs)
            _set_instances(root, instances)
            root["cgn_growth_shells"] = int(root.get("cgn_growth_shells", 0)) + 1
        except Exception as exc:
            traceback.print_exc()
            # A mid-rebuild failure must not leave the displayed atoms
            # inconsistent with the stored data: restore the pre-operation
            # state atomically.
            _rollback_structure_state(
                root,
                snapshot,
                context.scene,
                context.scene.cgn_connectivity_pairs,
            )
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report(
            {"INFO"},
            f"Added {grew_by} atoms; structure now contains {len(instances) // 4} atoms.",
        )
        return {"FINISHED"}


class CGN_OT_create_polyhedra(Operator):
    bl_idname = "cgn.create_polyhedra"
    bl_label = "Create Polyhedra"
    bl_description = (
        "Build convex polyhedra around every atom of the selected element "
        "that has four or more bonded neighbours"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _active_root(context.scene) is not None

    def execute(self, context):
        scene = context.scene
        root = _active_root(scene)
        if root is None:
            self.report({"ERROR"}, _no_structure_message(context.scene, "creating polyhedra"))
            return {"CANCELLED"}
        try:
            atoms = _structure_atoms(root)
        except (ValueError, TypeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        element = str(getattr(scene.cgn_polyhedron_settings, "element", ""))
        if not element:
            self.report(
                {"ERROR"},
                "No eligible element is available; enable connectivity "
                "windows so an element gains four or more neighbours.",
            )
            return {"CANCELLED"}
        # All matching atoms are centers; _build_polyhedra_objects groups them
        # by crystallographic site (p1_index) and bakes one polyhedron object
        # per site covering every corresponding atom image.
        centers = [
            index
            for index, atom in enumerate(atoms)
            if str(atom.get("element", "X")).upper() == element
        ]
        if not centers:
            self.report({"ERROR"}, f"The structure contains no {element} atoms.")
            return {"CANCELLED"}
        try:
            built, skipped = _build_polyhedra_objects(root, atoms, centers, scene)
        except Exception as exc:
            traceback.print_exc()
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if built == 0:
            self.report(
                {"ERROR"},
                f"No {element} atom has four or more bonded neighbours to enclose a polyhedron.",
            )
            return {"CANCELLED"}
        message = f"Built {built} {element} polyhedra."
        if skipped:
            message += f" {skipped} site(s) skipped (too few ligands or planar)."
        self.report({"INFO"}, message)
        return {"FINISHED"}


class CGN_OT_create_polyhedra_selected(_CGN_OT_select_atoms):
    bl_idname = "cgn.create_polyhedra_selected"
    bl_label = "Create from Selected"
    bl_description = (
        "Select atoms in the viewport, then confirm to build polyhedra "
        "around them and their connected ligands"
    )
    bl_options = {"REGISTER", "UNDO"}

    select_action = "selecting polyhedron centers"
    status_text = (
        "Click atoms to add/remove, drag a box to select; Shift adds. "
        "Enter/right-click creates the polyhedra, Esc cancels."
    )
    keep_stored_selection = False
    keep_selection_sphere = False

    def _confirm(self, context):
        if not self._selected:
            self._finish(context)
            self.report({"ERROR"}, "Select one or more atoms before building.")
            return {"CANCELLED"}
        root = bpy.data.collections.get(self._root_name)
        if root is None or root.get("cgn_instance_id") != self._root_id:
            self._finish(context)
            self.report({"ERROR"}, "The active structure changed during selection.")
            return {"CANCELLED"}
        try:
            atoms = _structure_atoms(root)
        except (ValueError, TypeError) as exc:
            self._finish(context)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        centers = sorted(
            {
                index
                for index in self._selected
                if isinstance(index, int) and 0 <= index < len(atoms)
            }
        )
        self._finish(context)
        try:
            built, skipped = _build_polyhedra_objects(
                root,
                atoms,
                centers,
                context.scene,
                clear_existing=False,
            )
        except Exception as exc:
            traceback.print_exc()
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        # The viewport highlight wrote the transient selection into the
        # growth-selection storage; restore what was there before the modal.
        try:
            _update_growth_selection(root, atoms, self._initial_selection)
        except Exception:
            traceback.print_exc()
        if built == 0:
            self.report(
                {"ERROR"},
                "Skipped every selected atom: its site already has a "
                "polyhedron covering it, or the atom has fewer than four "
                "bonded neighbours / a planar coordination.",
            )
            return {"CANCELLED"}
        message = f"Built {built} polyhedra."
        if skipped:
            message += f" {skipped} selected atom(s) skipped."
        self.report({"INFO"}, message)
        return {"FINISHED"}


class CGN_OT_clear_polyhedra(Operator):
    bl_idname = "cgn.clear_polyhedra"
    bl_label = "Clear Polyhedra"
    bl_description = "Remove polyhedra faces and edges (all, or one element)"
    bl_options = {"REGISTER", "UNDO"}

    element: StringProperty(default="", options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        root = _active_root(context.scene)
        return root is not None and any(
            obj.get("cgn_role") in _POLY_ROLE_ROLES for obj in root.objects
        )

    def execute(self, context):
        root = _active_root(context.scene)
        if root is None:
            self.report({"ERROR"}, _no_structure_message(context.scene, "clearing polyhedra"))
            return {"CANCELLED"}
        target = str(self.element).upper() if self.element else None
        _clear_polyhedra(root, target)
        if _hide_polyhedron_bonds(context.scene):
            # The mask is baked into the bond objects; rebuild them so the
            # spokes of the cleared polyhedra become visible again.
            _rebuild_bonds(context.scene)
            context.view_layer.update()
        if target:
            self.report({"INFO"}, f"Removed {target} polyhedra.")
        else:
            self.report({"INFO"}, "Removed every polyhedron.")
        return {"FINISHED"}


class CGN_OT_view_along(Operator):
    bl_idname = "cgn.view_along"
    bl_label = "Project Structure"
    bl_description = (
        "Orient the 3D viewport along a crystallographic direction or towards "
        "a lattice plane and snap to orthographic projection"
    )
    bl_options = {"REGISTER", "UNDO"}

    direction: EnumProperty(
        name="Projection",
        description="How to project the structure",
        items=(
            ("A", "Along a", "Look along the a axis"),
            ("B", "Along b", "Look along the b axis"),
            ("C", "Along c", "Look along the c axis"),
            ("HKL", "View along [u v w]", "Look along the user-defined u v w direction"),
            ("PLANE", "View towards (h k l)", "Look towards the user-defined (h k l) plane"),
        ),
        default="HKL",
    )

    @classmethod
    def poll(cls, context):
        return _active_root(context.scene) is not None

    def execute(self, context):
        root = _active_root(context.scene)
        if root is None:
            self.report(
                {"ERROR"},
                _no_structure_message(context.scene, "projecting the structure"),
            )
            return {"CANCELLED"}
        cell_matrix = _stored_cell_matrix(root)
        if cell_matrix is None:
            self.report({"ERROR"}, "The stored unit-cell matrix is invalid.")
            return {"CANCELLED"}
        scene = context.scene
        if self.direction == "PLANE":
            direction = _plane_normal(
                cell_matrix,
                scene.cgn_view_h,
                scene.cgn_view_k,
                scene.cgn_view_l,
            )
            if direction is None:
                self.report(
                    {"ERROR"},
                    "That plane normal is zero (h = k = l = 0).",
                )
                return {"CANCELLED"}
        else:
            direction = _structure_direction(
                cell_matrix,
                self.direction,
                scene.cgn_view_h,
                scene.cgn_view_k,
                scene.cgn_view_l,
            )
            if direction is None:
                self.report({"ERROR"}, "That direction is zero (h = k = l = 0).")
                return {"CANCELLED"}
        rv3d, area = _view3d_target(context)
        if rv3d is None:
            self.report({"ERROR"}, "No 3D viewport found to project into.")
            return {"CANCELLED"}
        layout = _view_reference_axes(cell_matrix, self.direction, direction)
        if layout is None:
            self.report(
                {"ERROR"},
                "Fewer than two reference axes are usable for that direction.",
            )
            return {"CANCELLED"}
        primary, secondary = layout
        # The projection is defined in the structure's own frame; when the root
        # Empty has been rotated the viewport must follow it, or "along a" would
        # point away from the a axis the user sees on screen.
        root_matrix = _structure_world_matrix(root)
        if root_matrix is not None:
            rotation = root_matrix.to_quaternion().to_matrix()
            direction = (rotation @ direction).normalized()
            primary = rotation @ primary
            secondary = rotation @ secondary
        basis = _view_basis(
            direction,
            primary,
            secondary,
            fix_sense=self.direction == "PLANE",
        )
        if basis is None:
            self.report(
                {"ERROR"},
                "A reference axis is parallel to that direction; "
                "no conventional in-plane orientation exists.",
            )
            return {"CANCELLED"}
        _align_view(rv3d, basis)
        center = _structure_view_center(root)
        if center is not None:
            rv3d.view_location = Vector(center)
        if area is not None:
            area.tag_redraw()
        if self.direction == "PLANE":
            message = (
                f"View aligned towards ({scene.cgn_view_h:g} "
                f"{scene.cgn_view_k:g} {scene.cgn_view_l:g}) plane"
            )
        elif self.direction in ("A", "B", "C"):
            message = f"View aligned along {self.direction.lower()}"
        else:
            message = (
                f"View aligned along [{scene.cgn_view_h:g} "
                f"{scene.cgn_view_k:g} {scene.cgn_view_l:g}]"
            )
        self.report({"INFO"}, message)
        return {"FINISHED"}


class CGN_OT_add_structure_root(Operator):
    """Add the Empty that moves, rotates and scales the whole structure"""

    bl_idname = "cgn.add_structure_root"
    bl_label = "Enable Transform Root"

    @classmethod
    def poll(cls, context):
        root = _active_root(context.scene)
        return root is not None and _structure_root_object(root) is None

    def execute(self, context):
        root = _active_root(context.scene)
        if root is None:
            self.report(
                {"ERROR"},
                _no_structure_message(context.scene, "adding a transform root"),
            )
            return {"CANCELLED"}
        empty = _ensure_structure_root_object(root)
        context.view_layer.update()
        self.report({"INFO"}, f"The structure now follows '{empty.name}'.")
        return {"FINISHED"}


class CGN_OT_reset_structure_transform(Operator):
    """Move, rotate and scale the structure back to its imported placement"""

    bl_idname = "cgn.reset_structure_transform"
    bl_label = "Reset Transform"

    @classmethod
    def poll(cls, context):
        return _structure_root_object(_active_root(context.scene)) is not None

    def execute(self, context):
        root = _active_root(context.scene)
        empty = _structure_root_object(root)
        if empty is None:
            self.report(
                {"ERROR"},
                _no_structure_message(context.scene, "resetting the transform"),
            )
            return {"CANCELLED"}
        empty.location = (0.0, 0.0, 0.0)
        empty.rotation_mode = "XYZ"
        empty.rotation_euler = (0.0, 0.0, 0.0)
        empty.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        empty.scale = (1.0, 1.0, 1.0)
        if "cgn_origin_offset" in root:
            del root["cgn_origin_offset"]
        _apply_origin_offset(root)
        empty.update_tag(refresh={"OBJECT"})
        context.view_layer.update()
        return {"FINISHED"}


class CGN_OT_center_structure_cog(Operator):
    """Put the gizmo pivot on the centre of gravity of the displayed atoms.

    The atoms never move: their coordinates stay in the crystallographic
    frame.  The centre of gravity (the mean of the displayed atom positions,
    Angstrom) is stored as ``cgn_origin_offset`` on the structure collection
    and every displayed object is re-homed by the negation of that offset, so
    the controller Empty's pivot lands on the centre of gravity while the
    frame the drawing lives in stays untouched.  Fill/Grow/Delete re-apply the
    stored offset through ``_link_structure_object``, so the centring survives
    a rebuild until Reset Transform clears it.
    """

    bl_idname = "cgn.center_structure_cog"
    bl_label = "Centre on Centre of Gravity"

    @classmethod
    def poll(cls, context):
        return _structure_root_object(_active_root(context.scene)) is not None

    def execute(self, context):
        root = _active_root(context.scene)
        if _structure_root_object(root) is None:
            self.report(
                {"ERROR"},
                _no_structure_message(context.scene, "centring on the centre of gravity"),
            )
            return {"CANCELLED"}
        try:
            atoms = _structure_atoms(root)
        except (ValueError, TypeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if not atoms:
            self.report({"ERROR"}, "The active structure contains no atoms to centre.")
            return {"CANCELLED"}
        cog = [sum(float(atom["cart"][axis]) for atom in atoms) / len(atoms) for axis in range(3)]
        root["cgn_origin_offset"] = json.dumps(cog)
        _apply_origin_offset(root)
        context.view_layer.update()
        self.report({"INFO"}, "The gizmo now sits on the centre of gravity.")
        return {"FINISHED"}
