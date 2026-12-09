"""CIF import: gemmi result to structure collection."""

import json
import uuid

import bpy

from ..blender.collections import _clear_collection, _purge_structure_roots
from ..blender.objects import _ensure_structure_root_object
from .atoms import _make_atom_objects
from .connectivity import _default_pair_window
from .state import _invalidate_structure_cache
from .tables import _materialize_atoms, _set_instances
from .unit_cell import _apply_unit_cell_settings


def _set_scene_units(scene):
    """Display the scene at 1 Å = 1 cm (1 Blender unit = 10 Å)."""
    units = scene.unit_settings
    units.system = "METRIC"
    units.scale_length = 0.1
    units.length_unit = "CENTIMETERS"


def _import_result(scene, result, cif_path):
    """Display an imported structure as its asymmetric unit, without bonds.

    Same behaviour as Fill → Asymmetric Unit: atoms and unit-cell settings are
    created, the default connectivity pairs are stored for later grow/bond
    operations, but no bond objects are built.
    """
    # A new structure is about to replace the active one; drop any parsed tables
    # cached for the previous structure so they do not linger in memory.
    _invalidate_structure_cache()
    sites = result.get("sites", [])
    instances = result.get("instances", [])
    cell_matrix = result.get("cell_matrix", [])
    if len(cell_matrix) != 9:
        raise ValueError("The CIF reader returned an invalid cell matrix.")
    initial_count = len(instances) // 4
    atoms = _materialize_atoms(sites, cell_matrix, instances, initial_count)
    if not atoms:
        raise ValueError("The selected CIF contains no atoms.")

    root = bpy.data.collections.new("CrystalViz_Structure")
    root["cgn_role"] = "structure"
    root["cgn_instance_id"] = uuid.uuid4().hex
    root["cgn_space_group"] = result.get("space_group", "unknown")
    root["cgn_space_group_ops"] = json.dumps(result.get("space_group_ops", []))
    root["cgn_unit_cell"] = json.dumps(result.get("unit_cell", []))
    root["cgn_unit_cell_display"] = json.dumps(result.get("unit_cell_display", []))
    root["cgn_cif_block"] = result.get("label", "")
    root["cgn_cif_path"] = cif_path
    root["cgn_sites"] = json.dumps(sites)
    _set_instances(root, instances)
    root["cgn_asu_instances"] = json.dumps(instances)
    root["cgn_cell_matrix"] = json.dumps(cell_matrix)
    # The published _geom_bond standard uncertainties, so the bond hover
    # labels can show the (n) the deposition reports for each bond.
    root["cgn_bond_esds"] = json.dumps(result.get("bond_esds") or [], sort_keys=True)
    # Persist the charge/ionic/metal chemistry so a later "Reset Default" can
    # recompute the exact import-time connectivity windows.  Without these,
    # reset falls back to covalent radii and disagrees with import for ionic
    # cation-anion pairs (e.g. Ti-O, Ag-O) whose Shannon radii enlarge the window.
    root["cgn_atom_charges"] = json.dumps(result.get("atom_type_charges") or {}, sort_keys=True)
    root["cgn_ionic_radii"] = json.dumps(result.get("ionic_radii") or {}, sort_keys=True)
    root["cgn_metal_elements"] = json.dumps(
        sorted(str(e).upper() for e in (result.get("metal_elements") or []))
    )
    root["cgn_initial_count"] = initial_count
    root["cgn_selected_indices"] = "[]"
    root["cgn_growth_shells"] = 0
    root["cgn_fill_mode"] = "ASU"
    root["cgn_fill_repeats"] = json.dumps([2, 2, 2])
    scene.collection.children.link(root)
    # The Empty every displayed object hangs on, so the user can move, rotate
    # and scale the whole structure without a rebuild losing the placement.
    _ensure_structure_root_object(root)
    old_pairs = [
        (
            pair.element_a,
            pair.element_b,
            pair.enabled,
            pair.min_distance,
            pair.max_distance,
        )
        for pair in scene.cgn_connectivity_pairs
    ]
    try:
        _make_atom_objects(root, atoms)
        scene.cgn_connectivity_pairs.clear()
        elements = sorted({str(a.get("element", "X")).upper() for a in atoms})
        radii = {}
        for atom in atoms:
            element = str(atom.get("element", "X")).upper()
            radii[element] = float(atom.get("covalent_radius", 0.75))
        charges = {
            str(key).upper(): float(value)
            for key, value in (result.get("atom_type_charges") or {}).items()
        }
        metals = {str(element).upper() for element in result.get("metal_elements", [])}
        ionic = {
            str(key).upper(): float(value)
            for key, value in (result.get("ionic_radii") or {}).items()
        }
        elemental_metal = len(elements) == 1 and elements[0] in metals
        for index, element_a in enumerate(elements):
            for element_b in elements[index:]:
                item = scene.cgn_connectivity_pairs.add()
                item.element_a = element_a
                item.element_b = element_b
                item.enabled = True
                minimum, maximum = _default_pair_window(
                    element_a, element_b, radii, charges, metals, ionic, elemental_metal
                )
                item.min_distance = minimum
                item.max_distance = maximum
        # Import displays atoms only, exactly like Fill → Asymmetric Unit: the
        # default connectivity pairs above steer later grows/bond rebuilds, but
        # no bond objects are created here.
        # Single-structure view: drop every previous structure (not just the
        # one the scene pointer happens to name) so repeated imports cannot
        # accumulate hidden collections and their meshes.
        _purge_structure_roots(scene, keep=root)
        scene.cgn_active_structure = root.name
        _set_scene_units(scene)
        _apply_unit_cell_settings(scene)
    except Exception:
        if bpy.data.collections.get(root.name) == root:
            _clear_collection(root)
            bpy.data.collections.remove(root, do_unlink=True)
        scene.cgn_connectivity_pairs.clear()
        for element_a, element_b, enabled, minimum, maximum in old_pairs:
            item = scene.cgn_connectivity_pairs.add()
            item.element_a = element_a
            item.element_b = element_b
            item.enabled = enabled
            item.min_distance = minimum
            item.max_distance = maximum
        raise
    return root
