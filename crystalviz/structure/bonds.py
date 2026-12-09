"""Connectivity graph to bond-object geometry, including ChemDraw strokes."""

import json
import math
import traceback

import bmesh
import bpy

from ..blender.collections import _active_root, _remove_object
from ..blender.modifiers import _add_geometry_nodes_modifier, _set_modifier_input
from ..blender.objects import _link_structure_object
from ..constants import (
    _AROMATIC_TORUS_SIZE_DEFAULT,
    _AROMATIC_TORUS_WIDTH_DEFAULT,
    _BOND_COLOR_DEFAULT,
    _BOND_RADIUS_SCALE_DEFAULT,
    _BOND_VDW_FACTOR,
    _CHEMDRAW_BOND_SPACING_DEFAULT,
    _CHEMDRAW_DASH_GAP,
    _CHEMDRAW_DASH_LENGTH,
    _CHEMDRAW_MULTIPLE_BOND_RADIUS_SCALE,
    _DEFAULT_VDW_RADIUS,
    _DISPLAY_SCALE,
    _ELEMENT_COLORS,
    _ELLIPSOID_BOND_VDW_FACTOR,
    _HAPTIC_BOND_COLOR_DEFAULT,
    _HAPTIC_BOND_RADIUS_SCALE_DEFAULT,
    _HAPTIC_DASH_GAP,
    _HAPTIC_DASH_LENGTH,
    _INTERACTION_ROLE,
    _MULTIPLE_BOND_RADIUS_SCALE_DEFAULT,
    _NODE_GROUP_BONDS,
    _WIRE_RADIUS_DEFAULT,
    _display_point,
)
from ..materials import _make_material
from ..nodes import _make_delocalised_dash_node_group, _make_haptic_node_group, _make_node_group
from .chemdraw import (
    _aromatic_torus_segments,
    _chemdraw_bond_orders,
    _chemdraw_delocalised_edges,
    _chemdraw_segments,
    _classify_aromatic_rings,
    _color_half_segments,
    _haptic_bonds,
    _multiple_bond_plane_directions,
)
from .connectivity import (
    _bond_edge_key,
    _bond_point_key,
    _connectivity_settings_signature,
    _enabled_pair_windows,
)
from .model import _atom_style, _current_model, _hide_polyhedron_bonds, _show_hydrogens
from .polyhedra.search import _polyhedron_centre_keys
from .tables import _structure_atoms

_BOND_SPATIAL_CACHE = None


def _bond_radius(vdw_a, vdw_b, model=None):
    """Display-space bond radius for the active model."""
    if model is None:
        model = _current_model()
    if model == "WIRE_STICKS":
        scene = getattr(bpy.context, "scene", None)
        wire_radius = getattr(scene, "cgn_wire_sticks_radius", _WIRE_RADIUS_DEFAULT)
        return float(wire_radius) * _DISPLAY_SCALE
    mean_vdw = 0.5 * (float(vdw_a) + float(vdw_b))
    if model == "ELLIPSOID":
        factor = _ELLIPSOID_BOND_VDW_FACTOR
    else:
        factor = _BOND_VDW_FACTOR
    return mean_vdw * factor * _DISPLAY_SCALE


def _clear_bonds(root):
    """Remove every bond object (chemdraw tori included) from the structure.

    Fills display atoms only: the bonds derived from the previous atom set no
    longer describe the structure, so they are dropped instead of rebuilt.
    The non-covalent interaction strokes ride the same remove-and-redraw path
    (``_rebuild_interactions`` removes its own set again before drawing, but a
    space-filling switch calls ``_clear_bonds`` directly and the dashes would
    otherwise survive a full rebuild that returned before the hook).
    """
    global _BOND_SPATIAL_CACHE
    _BOND_SPATIAL_CACHE = None
    if root is None:
        return
    for obj in list(root.all_objects):
        if obj.get("cgn_role") in ("bonds", _INTERACTION_ROLE):
            _remove_object(obj)


def _cached_atoms_for_growth(root, pair_settings, atom_count, new_atoms):
    cached = _BOND_SPATIAL_CACHE
    if (
        cached is None
        or cached["root_id"] != root.get("cgn_instance_id", root.name)
        or cached["settings_signature"] != _connectivity_settings_signature(pair_settings)
        or cached["atom_count"] != atom_count
    ):
        return None
    return cached["atoms"] + new_atoms


def _bond_group_objects(root, pair_name, order, element=None):
    """Return the bond objects that all represent one pair/order(/element) group.

    ``element`` selects the two-colour half-bond object of that element; when
    ``None`` the single-colour object (which has no ``cgn_bond_element``) is
    returned.  A healthy structure has exactly one match per group, but files
    grown with older builds can contain several (``CGN_Bonds_C_O.001``…); the
    caller merges them back into one.
    """
    matches = []
    for obj in root.objects:
        if obj.get("cgn_role") != "bonds" or obj.get("cgn_aromatic_torus"):
            continue
        if obj.get("cgn_pair") != pair_name:
            continue
        if int(obj.get("cgn_bond_order", 1)) != int(order):
            continue
        if element is None:
            if "cgn_bond_element" in obj:
                continue
        elif str(obj.get("cgn_bond_element", "")) != str(element):
            continue
        matches.append(obj)
    return matches


def _bond_object_segments(obj):
    """Read an existing bond mesh back as display-space ``(start, end)`` pairs."""
    mesh = obj.data
    coordinates = [vertex.co for vertex in mesh.vertices]
    return [(coordinates[edge.vertices[0]], coordinates[edge.vertices[1]]) for edge in mesh.edges]


def _bond_mesh_edge_keys(obj):
    """Return the display-space edge keys already present in a bond mesh."""
    mesh = obj.data
    coordinates = [vertex.co for vertex in mesh.vertices]
    return {
        _bond_edge_key(
            coordinates[edge.vertices[0]],
            coordinates[edge.vertices[1]],
        )
        for edge in mesh.edges
    }


def _append_bond_segments(obj, segments, dedupe=False):
    """Append display-space segments to an existing bond edge mesh.

    Blender 5.2 crashes when ``Mesh.edges.add()`` is called on a mesh that
    already holds edges (``ED_mesh_edges_add``), so in-place edge growth is not
    an option.  The new segments are added through a bmesh copy instead: that
    keeps the per-edge work in optimized C and is roughly 8x cheaper than
    rebuilding Python vertex/edge lists and calling ``from_pydata``.

    ``segments`` is deduped against itself.  ``dedupe`` additionally compares
    against the mesh's existing edges; it is only used when folding duplicate
    bond objects left behind by older builds, because the grow path never
    re-derives a bond it already drew.
    """
    if not segments:
        return 0
    mesh = obj.data
    seen = _bond_mesh_edge_keys(obj) if dedupe else set()
    new_segments = []
    for first, second in segments:
        key = _bond_edge_key(first, second)
        if key in seen:
            continue
        seen.add(key)
        new_segments.append((tuple(first), tuple(second)))
    if not new_segments:
        return 0
    bm = bmesh.new()
    bm.from_mesh(mesh)
    for first, second in new_segments:
        start = bm.verts.new(first)
        end = bm.verts.new(second)
        bm.edges.new((start, end))
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    obj.update_tag(refresh={"OBJECT", "DATA"})
    return len(new_segments)


def _merge_into_existing_bond_object(root, pair_name, order, element, segments):
    """Extend the existing bond object for a group instead of creating one.

    Returns ``True`` when an existing object was found (and therefore nothing
    new should be created).  Any duplicate objects left behind by older builds
    are folded into the first match and deleted, so the outliner converges back
    to one object per pair/order(/element) instead of growing on every grow.
    """
    matches = _bond_group_objects(root, pair_name, order, element)
    if not matches:
        return False
    target = matches[0]
    duplicates = matches[1:]
    if not duplicates:
        # Fast grow path: append the new bonds only.
        _append_bond_segments(target, segments)
        return True
    # One-off repair of a legacy .blend: collect the duplicate geometry, fold
    # it into the survivor and remove the extra objects.
    merged = list(segments)
    for duplicate in duplicates:
        merged.extend(_bond_object_segments(duplicate))
        _remove_object(duplicate)
    _append_bond_segments(target, merged, dedupe=True)
    return True


def _drawn_segments_for(root_id):
    """Cart-space bond segments last drawn for *root_id*, or ``[]``.

    ``_bond_objects`` records the full set of drawn cart segments on the
    spatial cache so the grow path can classify the union of what is on screen
    with the freshly grown bonds (see ``_bond_objects``).  The cache is cleared
    by ``_clear_bonds``, so a missing/foreign entry simply means "no reliable
    record": the caller then falls back to the old partial-graph behaviour.
    """
    cached = _BOND_SPATIAL_CACHE
    if cached is None or cached.get("root_id") != root_id:
        return []
    return list(cached.get("segments", []))


def _dedupe_segments(segments):
    """Collapse *segments* (``(first, second, element_a, element_b)``) onto one
    entry per rounded geometric edge, keeping the first occurrence."""
    seen = set()
    kept = []
    for segment in segments:
        key = _bond_edge_key(segment[0], segment[1])
        if key in seen:
            continue
        seen.add(key)
        kept.append(segment)
    return kept


def _segments_by_element_pair(segments):
    """Bucket cart-space segments by their (sorted) element pair.

    The stored segments keep whichever orientation the spatial search produced,
    so the pair key is normalised to the sorted element pair: ``C|N`` and
    ``N|C`` segments land in the same object, exactly as the full rebuild keyed
    them by the window's shared (element_a, element_b) entry.
    """
    grouped = {}
    for first, second, element_a, element_b in segments:
        pair = tuple(sorted((str(element_a).upper(), str(element_b).upper())))
        grouped.setdefault(pair, []).append((first, second, element_a, element_b))
    return grouped


def _canonical_atom_indices(atoms):
    """Index of the representative atom for every element/position duplicate.

    Disordered CIFs can list the same element twice at one site, and the P1
    expansion then contains two atoms at the same point.  For bonding they are
    one atom: only the first occurrence is bucketed and receives bonds, so a
    disordered site yields one drawn bond instead of a pair of overlapping
    ones.  Mirrors the worker's canonical base-atom rule (``element`` plus the
    rounded position), which is what stops growth adding the copies.
    """
    groups = {}
    canonical = []
    for index, atom in enumerate(atoms):
        key = (
            str(atom.get("element", "X")).upper(),
            _bond_point_key(atom["cart"]),
        )
        canonical.append(groups.setdefault(key, index))
    return canonical


def _bond_objects(root, atoms, pair_settings, start_index=0, append_only=False):
    """Build (or, with ``append_only``, extend) the structure's bond objects.

    ``start_index`` is the first atom index whose bonds are computed; buckets
    are built from the earlier atoms so bonds among pre-existing atoms are
    never re-derived.  With ``append_only`` the existing bond objects are left
    untouched and only bonds for atoms ``[start_index, len(atoms))`` are added
    — this is the grow path, which must never tear down bonds that were built
    under earlier connectivity settings.  Connectivity toggles therefore only
    *add* to the scene; re-deriving everything from the current windows is the
    job of the full-rebuild callers (``append_only=False``): Create Polyhedra,
    Delete Atoms, a rendering-model change, the polyhedron bond-visibility
    toggle, and a grow that starts with no bond objects (right after a fill or
    import).

    Duplicate atoms — same element at the same point, e.g. a disordered CIF
    that lists one site twice — are bonded as a single atom: the copies get no
    bonds of their own, so the pair cannot produce a zero-length bond (and a
    doubled set of bonds to its neighbours) when ``min_distance`` is 0.
    """
    global _BOND_SPATIAL_CACHE
    start_index = max(0, min(int(start_index), len(atoms)))
    scene = getattr(bpy.context, "scene", None)
    chemdraw = bool(getattr(scene, "cgn_chemdraw", False))
    model = _current_model()
    enabled = _enabled_pair_windows(pair_settings)
    settings_signature = _connectivity_settings_signature(pair_settings)
    max_distance = max((pair[1] for pair in enabled.values()), default=0.0)

    if append_only:
        # Grow: never remove or rebuild existing bonds.  If there is nothing to
        # bond (no enabled windows, not enough atoms, space-filling, or no new
        # atoms to append to), leave the current bonds exactly as they are.
        if (
            model == "SPACE_FILLING"
            or not enabled
            or len(atoms) < 2
            or max_distance <= 0
            or start_index <= 0
        ):
            return 0
    else:
        # Full rebuild: re-derive all bonds from the current windows.  Any of
        # these invalidation conditions drops the existing bonds.
        if model == "SPACE_FILLING" or not enabled or len(atoms) < 2 or max_distance <= 0:
            root["cgn_bond_settings_signature"] = settings_signature
            # Nothing can be bonded, so a full rebuild must also *remove* the
            # previous set: deleting down to a single atom, disabling every
            # pair, or switching to space-filling would otherwise leave bonds
            # that no longer describe the structure.
            _clear_bonds(root)
            return 0
        start_index = 0

    cell_width = max(max_distance, 1e-6)
    root_id = root.get("cgn_instance_id", root.name)
    # Whatever was last drawn for this structure stays the authoritative
    # "old membership" for the next append: grow never re-derives bonds that
    # were built under earlier connectivity settings, so the union graph for
    # chemdraw classification is exactly what is on screen plus the new bonds.
    prior_segments = _drawn_segments_for(root_id)
    # Duplicate atoms (same element, same point) collapse onto their
    # representative: only it is bucketed and only it receives bonds.
    canonical = _canonical_atom_indices(atoms)
    cached = _BOND_SPATIAL_CACHE
    cache_matches = (
        cached is not None
        and cached["root_id"] == root_id
        and cached["settings_signature"] == settings_signature
        and cached["cell_width"] == cell_width
        and cached["atom_count"] == start_index
    )
    if start_index == 0:
        for obj in list(root.objects):
            if obj.get("cgn_role") == "bonds":
                _remove_object(obj)

    # One lookup entry per (element, neighbour element): the enabled window and
    # its canonical pair key.  Rebuilding that key (two ``str.upper`` plus
    # ``sorted``) for every spatial candidate used to dominate the search on
    # packed supercells, although only a few percent of candidates are bonds.
    # ``reach[element]`` is that element's widest enabled window, which bounds
    # how far away any of its bonds can lie.  It is only an early-rejection
    # distance: the bucket geometry stays at the global ``cell_width`` with a
    # one-cell halo (identical coverage to before), but a centre rejects far
    # candidates against its *own* reach instead of the largest global window,
    # so one permissive pair never inflates every centre's distance tests --
    # only centres of that element pay for it.
    pair_entries = {}
    reach = {}
    for (element_a, element_b), (low, high) in enabled.items():
        entry = (low, high, (element_a, element_b))
        pair_entries.setdefault(element_a, {})[element_b] = entry
        pair_entries.setdefault(element_b, {})[element_a] = entry
        reach[element_a] = max(reach.get(element_a, 0.0), high)
        reach[element_b] = max(reach.get(element_b, 0.0), high)

    if cache_matches:
        buckets = cached["buckets"]
        vdw_by_element = cached["vdw_by_element"]
        elements = list(cached["elements"])
        elements.extend([None] * (len(atoms) - len(elements)))
    else:
        buckets = {}
        vdw_by_element = {}
        elements = [None] * len(atoms)
        for index in range(start_index):
            if canonical[index] != index:
                continue
            atom = atoms[index]
            element = str(atom.get("element", "X")).upper()
            elements[index] = element
            vdw_by_element.setdefault(element, float(atom.get("vdw_radius", _DEFAULT_VDW_RADIUS)))
            x, y, z = atom["cart"]
            cell = (
                math.floor(x / cell_width),
                math.floor(y / cell_width),
                math.floor(z / cell_width),
            )
            buckets.setdefault(cell, []).append(index)
    by_pair = {}
    for index in range(start_index, len(atoms)):
        if canonical[index] != index:
            continue
        atom = atoms[index]
        atom_cart = atom["cart"]
        element = str(atom.get("element", "X")).upper()
        elements[index] = element
        component = int(atom.get("component", 0) or 0)
        element_entries = pair_entries.get(element, {})
        element_reach = reach.get(element, 0.0)
        if element_reach <= 0.0:
            buckets.setdefault(
                (
                    math.floor(atom_cart[0] / cell_width),
                    math.floor(atom_cart[1] / cell_width),
                    math.floor(atom_cart[2] / cell_width),
                ),
                [],
            ).append(index)
            continue
        vdw_by_element.setdefault(element, float(atom.get("vdw_radius", _DEFAULT_VDW_RADIUS)))
        x, y, z = atom_cart
        cell = (
            math.floor(x / cell_width),
            math.floor(y / cell_width),
            math.floor(z / cell_width),
        )
        # ``reach_squared`` is this element's own widest window squared -- the
        # safe upper bound for every bond it can form (each enabled window
        # involving the element has ``high <= reach``).  Far candidates are
        # rejected against it rather than the global maximum distance, so a
        # single permissive pair no longer forces every other centre to test
        # out to that answer.
        reach_squared = element_reach * element_reach
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    neighbor_cell = (cell[0] + dx, cell[1] + dy, cell[2] + dz)
                    for other_index in buckets.get(neighbor_cell, ()):
                        # Cheapest rejections first: the distance needs no string
                        # work, and most candidates fall outside this element's
                        # own reach (not the largest global window).
                        other = atoms[other_index]
                        # Alternate components of a symmetry-disordered group
                        # are alternatives, never bonded to each other.  With
                        # "Keep All Disorder Components" the site table stores
                        # every image, so the per-site component id (0 for
                        # shared, fully occupied atoms) gates the pair.
                        other_component = int(other.get("component", 0) or 0)
                        if component and other_component and component != other_component:
                            continue
                        other_cart = other["cart"]
                        delta_x = x - other_cart[0]
                        delta_y = y - other_cart[1]
                        delta_z = z - other_cart[2]
                        distance_squared = delta_x * delta_x + delta_y * delta_y + delta_z * delta_z
                        if distance_squared > reach_squared:
                            continue
                        if distance_squared <= 1e-12:
                            continue
                        other_element = elements[other_index]
                        entry = element_entries.get(other_element)
                        if entry is None:
                            continue
                        distance = math.sqrt(distance_squared)
                        if entry[0] <= distance <= entry[1]:
                            by_pair.setdefault(entry[2], []).append(
                                (
                                    other_cart,
                                    atom_cart,
                                    other_element,
                                    element,
                                )
                            )
        buckets.setdefault(cell, []).append(index)
    _BOND_SPATIAL_CACHE = {
        "root_id": root_id,
        "settings_signature": settings_signature,
        "cell_width": cell_width,
        "atom_count": len(atoms),
        "atoms": atoms,
        "buckets": buckets,
        "elements": elements,
        "vdw_by_element": vdw_by_element,
    }

    node_group = _make_node_group(_NODE_GROUP_BONDS, is_bond_group=True)
    bond_count = 0
    all_segments = [segment for segments in by_pair.values() for segment in segments]
    covalent_radii = {
        _bond_point_key(atom["cart"]): float(atom.get("covalent_radius", 0.0)) for atom in atoms
    }
    if append_only and chemdraw and start_index > 0:
        # The grow path adds bonds for the freshly grown atoms only.  Inferring
        # orders and aromatic rings from that partial graph alone is wrong: a
        # new bond whose context is missing is valence-promoted (a lone C-C
        # becomes a spurious triple) and a ring closed by a mix of old and new
        # bonds is never detected.  Reclassify over the union of what is on
        # screen plus the new bonds, then redraw the whole set so existing
        # bonds whose order changed (a Kekule shift on ring closure) are
        # repainted too.  Membership is preserved -- the old segments are
        # exactly the bonds on screen -- so this never tears down bonds that
        # were built under earlier connectivity settings.
        union = _dedupe_segments(prior_segments + all_segments)
        by_pair = _segments_by_element_pair(union)
        all_segments = union
        for obj in list(root.all_objects):
            if obj.get("cgn_role") == "bonds":
                _remove_object(obj)
    # Centre→ligand bonds ("spokes") can be suppressed so the polyhedron faces
    # read as the coordination instead of being crossed by their own bonds.
    # The mask comes from the polyhedra that are actually displayed, so a
    # "Create from Selected" subset only hides its own spokes, and clearing
    # polyhedra restores every bond.  Filtering happens at emission (below),
    # after the chemdraw classification, so multiple-bond orders and aromatic
    # rings are still inferred from the complete bond set.
    centre_keys = _polyhedron_centre_keys(root, atoms) if _hide_polyhedron_bonds(scene) else set()
    bond_orders = _chemdraw_bond_orders(all_segments, covalent_radii) if chemdraw else {}
    delocalised_edges = (
        _chemdraw_delocalised_edges(all_segments, covalent_radii)
        if chemdraw and getattr(scene, "cgn_delocalised_bonds", True)
        else frozenset()
    )
    aromatic_edges, aromatic_rings = (
        _classify_aromatic_rings(all_segments, covalent_radii, bond_orders)
        if chemdraw
        else ({}, [])
    )
    multiple_bond_directions = (
        _multiple_bond_plane_directions(all_segments, bond_orders, delocalised_edges)
        if chemdraw
        else {}
    )
    # Haptic bonds (metal -> ring centroid) are computed once, before the
    # emission loop: their hidden rings' metal->ring-atom sigma bonds are
    # suppressed below exactly like the polyhedron spokes, so the dotted bond
    # is the only drawn representation of the pi coordination.  The detection
    # still runs on the *complete* graph (orders and aromatic rings are
    # inferred with the M-C bonds in place).
    haptic_hidden_pairs = set()
    haptic_bonds = []
    if chemdraw and getattr(scene, "cgn_haptic_bonds", False):
        haptic_bonds = _haptic_bonds(all_segments, covalent_radii, bond_orders)
        for _metal, _centroid, _metal_element, _ring_element, hidden in haptic_bonds:
            haptic_hidden_pairs |= hidden
    two_color = getattr(scene, "cgn_bond_style", "SINGLE_COLOR") == "TWO_COLOR"
    # One inside-offset line per delocalised edge: the solid stroke of each
    # 1.5 bond goes to its pair's order-2 stream below, and the parallel
    # dashed stroke is collected here and rendered by the dedicated
    # delocalised-dash object after the loop (Geometry Nodes resamples each
    # stored line into the ChemDraw dash run).
    dash_strokes = []
    for key, segments in sorted(by_pair.items()):
        if centre_keys:
            segments = [
                segment
                for segment in segments
                if _bond_point_key(_display_point(segment[0])) not in centre_keys
                and _bond_point_key(_display_point(segment[1])) not in centre_keys
            ]
            if not segments:
                continue
        if haptic_hidden_pairs:
            segments = [
                segment
                for segment in segments
                if frozenset(
                    (
                        _bond_point_key(_display_point(segment[0])),
                        _bond_point_key(_display_point(segment[1])),
                    )
                )
                not in haptic_hidden_pairs
            ]
            if not segments:
                continue
        rendered_segments = (
            _chemdraw_segments(
                segments,
                bond_orders,
                aromatic_edges,
                multiple_bond_directions,
                getattr(
                    scene,
                    "cgn_bond_spacing",
                    _CHEMDRAW_BOND_SPACING_DEFAULT,
                ),
                delocalised_edges,
                dash_strokes=dash_strokes,
            )
            if chemdraw
            else segments
        )
        pair_name = "_".join(key)
        vdw_a = vdw_by_element.get(key[0], _DEFAULT_VDW_RADIUS)
        vdw_b = vdw_by_element.get(key[1], _DEFAULT_VDW_RADIUS)
        bond_radius = _bond_radius(vdw_a, vdw_b, model)
        segments_by_order = {}
        for segment in rendered_segments:
            order = int(segment[4]) if len(segment) > 4 else 1
            segments_by_order.setdefault(order, []).append(segment)
        for order, order_segments in sorted(segments_by_order.items()):
            order_scale = _CHEMDRAW_MULTIPLE_BOND_RADIUS_SCALE.get(order, 1.0)
            order_bond_radius = bond_radius * order_scale
            order_base_radius = bond_radius * order_scale
            if order == 1:
                radius_scale = 1.0
                if model != "WIRE_STICKS":
                    radius_scale = getattr(
                        scene,
                        "cgn_bond_radius_scale",
                        _BOND_RADIUS_SCALE_DEFAULT,
                    )
                order_bond_radius *= radius_scale
            else:
                order_bond_radius *= getattr(
                    scene,
                    "cgn_multiple_bond_radius_scale",
                    _MULTIPLE_BOND_RADIUS_SCALE_DEFAULT,
                )
            order_suffix = f"_Order_{order}" if order > 1 else ""
            if two_color:
                segments_by_element = {}
                for segment in order_segments:
                    first, second, first_element, second_element = segment[:4]
                    bond_midpoint = segment[5] if len(segment) > 5 else None
                    for element, half_segment in _color_half_segments(
                        first, second, first_element, second_element, bond_midpoint
                    ):
                        segments_by_element.setdefault(element, []).append(half_segment)
                for element, element_segments in sorted(segments_by_element.items()):
                    if append_only and _merge_into_existing_bond_object(
                        root,
                        "|".join(key),
                        order,
                        element,
                        [
                            (_display_point(first), _display_point(second))
                            for first, second in element_segments
                        ],
                    ):
                        continue
                    vertices = []
                    edges = []
                    for first, second in element_segments:
                        start = len(vertices)
                        vertices.extend((_display_point(first), _display_point(second)))
                        edges.append((start, start + 1))
                    obj_name = f"CGN_Bonds_{pair_name}_{element}{order_suffix}"
                    mesh = bpy.data.meshes.new(f"{obj_name}_Edges")
                    mesh.from_pydata(vertices, edges, [])
                    mesh.update()
                    obj = bpy.data.objects.new(obj_name, mesh)
                    style = _atom_style(scene, element)
                    material = _make_material(f"CGN_Mat_{element}", style.color, style.roughness)
                    mesh.materials.append(material)
                    obj["cgn_role"] = "bonds"
                    obj["cgn_pair"] = "|".join(key)
                    obj["cgn_bond_element"] = element
                    obj["cgn_bond_order"] = order
                    obj["cgn_base_radius"] = order_base_radius
                    _link_structure_object(root, obj)
                    if "H" in key and not _show_hydrogens():
                        obj.hide_viewport = True
                        obj.hide_render = True
                    _add_geometry_nodes_modifier(obj, node_group, order_bond_radius, material)
            else:
                if append_only and _merge_into_existing_bond_object(
                    root,
                    "|".join(key),
                    order,
                    None,
                    [
                        (_display_point(first), _display_point(second))
                        for first, second, _first_element, _second_element in (
                            segment[:4] for segment in order_segments
                        )
                    ],
                ):
                    continue
                vertices = []
                edges = []
                for first, second, _first_element, _second_element in (
                    segment[:4] for segment in order_segments
                ):
                    start = len(vertices)
                    vertices.extend((_display_point(first), _display_point(second)))
                    edges.append((start, start + 1))
                obj_name = f"CGN_Bonds_{pair_name}{order_suffix}"
                mesh = bpy.data.meshes.new(f"{obj_name}_Edges")
                mesh.from_pydata(vertices, edges, [])
                mesh.update()
                obj = bpy.data.objects.new(obj_name, mesh)
                obj["cgn_role"] = "bonds"
                obj["cgn_pair"] = "|".join(key)
                obj["cgn_bond_order"] = order
                obj["cgn_base_radius"] = order_base_radius
                _link_structure_object(root, obj)
                if "H" in key and not _show_hydrogens():
                    obj.hide_viewport = True
                    obj.hide_render = True
                material = _make_material(
                    f"CGN_Bond_Mat_{pair_name}",
                    getattr(scene, "cgn_bond_color", _BOND_COLOR_DEFAULT),
                )
                _add_geometry_nodes_modifier(obj, node_group, order_bond_radius, material)
        bond_count += len(segments)
    torus_width = getattr(scene, "cgn_aromatic_torus_width", _AROMATIC_TORUS_WIDTH_DEFAULT)
    torus_rings = _aromatic_torus_segments(
        aromatic_rings,
        getattr(
            scene,
            "cgn_aromatic_torus_size",
            _AROMATIC_TORUS_SIZE_DEFAULT,
        ),
    )
    # Group every aromatic ring into a single object so the scene does not
    # spawn one CGN_Bonds_Aromatic_<n> per ring.  Each ring is an independent
    # closed polyline; all rings share one bevel radius and one material.
    if aromatic_rings:
        vertices = []
        edges = []
        base_radii = []
        for ring_segments in torus_rings:
            first_segment = ring_segments[0]
            element = first_segment[2]
            vdw_radius = vdw_by_element.get(element, _DEFAULT_VDW_RADIUS)
            base_radii.append(_bond_radius(vdw_radius, vdw_radius, model))
            base = len(vertices)
            for first, _second, _first_element, _second_element in ring_segments:
                vertices.append(_display_point(first))
            count = len(vertices) - base
            edges.extend((base + index, base + (index + 1) % count) for index in range(count))
        # One shared bevel radius: use the largest so no ring is under-drawn.
        torus_base_bond_radius = max(base_radii)
        torus_bond_radius = torus_base_bond_radius * torus_width
        existing_torus = next(
            (
                obj
                for obj in root.objects
                if obj.get("cgn_role") == "bonds" and obj.get("cgn_aromatic_torus")
            ),
            None,
        )
        if append_only and existing_torus is not None:
            # Fold the rings detected during this grow into the single aromatic
            # object: creating a new one per grow would add
            # CGN_Bonds_Aromatic.001, .002, ... to the outliner forever.
            try:
                entries = list(json.loads(existing_torus.get("cgn_aromatic_rings", "[]")))
            except (TypeError, ValueError):
                entries = []
            known = {
                (tuple(_bond_point_key(entry[0])), round(float(entry[3]), 4)) for entry in entries
            }
            for center, axis_u, axis_v, radius, element in aromatic_rings:
                key = (tuple(_bond_point_key(center)), round(float(radius), 4))
                if key in known:
                    continue
                known.add(key)
                entries.append(list(map(list, (center, axis_u, axis_v))) + [radius, element])
            existing_torus["cgn_aromatic_rings"] = json.dumps(entries)
            existing_torus["cgn_aromatic_base_bond_radius"] = max(
                float(existing_torus.get("cgn_aromatic_base_bond_radius", 0.0)),
                torus_base_bond_radius,
            )
            try:
                _update_aromatic_torus_style(scene, bpy.context)
            except Exception:
                traceback.print_exc()
        else:
            obj_name = "CGN_Bonds_Aromatic"
            mesh = bpy.data.meshes.new(f"{obj_name}_Edges")
            mesh.from_pydata(vertices, edges, [])
            mesh.update()
            obj = bpy.data.objects.new(obj_name, mesh)
            obj["cgn_role"] = "bonds"
            obj["cgn_aromatic_torus"] = True
            # Store the raw ring definitions so the style updater can rebuild
            # every ring polyline in the single mesh from a size/width/color
            # change.
            obj["cgn_aromatic_rings"] = json.dumps(
                [
                    list(map(list, (center, axis_u, axis_v))) + [radius, element]
                    for center, axis_u, axis_v, radius, element in aromatic_rings
                ]
            )
            obj["cgn_aromatic_base_bond_radius"] = torus_base_bond_radius
            obj["cgn_base_radius"] = torus_bond_radius
            _link_structure_object(root, obj)
            material = _make_material(
                "CGN_Aromatic_Torus_Mat",
                getattr(
                    scene,
                    "cgn_aromatic_torus_color",
                    _ELEMENT_COLORS["C"],
                ),
            )
            _add_geometry_nodes_modifier(obj, node_group, torus_bond_radius, material)
    if haptic_bonds:
        # A pi-coordinated ring (eta5-Cp, eta6-arene, eta8-COT) is drawn as a
        # dotted bond from the haptic metal to the ring's centre of gravity,
        # and the ring's metal->ring-atom sigma bonds are suppressed (the mask
        # above).  Group every such bond into a single object so the scene
        # does not spawn one CGN_Bonds_Haptic_<n> per ring; the haptic
        # Geometry-Nodes group instances one dotted cylinder run per stored
        # metal->centroid edge, all sharing one dash radius and one material
        # that matches the normal bond style.
        entries = []
        base_radii = []
        for metal, centroid, metal_element, ring_element, _hidden in haptic_bonds:
            entries.append([list(metal), list(centroid), metal_element, ring_element])
            vdw_a = vdw_by_element.get(metal_element, _DEFAULT_VDW_RADIUS)
            vdw_b = vdw_by_element.get(ring_element, _DEFAULT_VDW_RADIUS)
            base_radii.append(_bond_radius(vdw_a, vdw_b, model))
        # One shared bevel radius: use the largest so no dot is under-drawn.
        haptic_base_bond_radius = max(base_radii)
        haptic_bond_radius = _haptic_displayed_radius(haptic_base_bond_radius, scene)
        existing_haptic = next(
            (
                obj
                for obj in root.objects
                if obj.get("cgn_role") == "bonds" and obj.get("cgn_haptic_bond")
            ),
            None,
        )
        if append_only and existing_haptic is not None:
            # Fold the bonds detected during this grow into the single haptic
            # object: creating a new one per grow would add
            # CGN_Bonds_Haptic.001, .002, ... to the outliner forever.
            try:
                known = list(json.loads(existing_haptic.get("cgn_haptic_bonds", "[]")))
            except (TypeError, ValueError):
                known = []
            known_keys = {
                (
                    tuple(_bond_point_key(entry[0])),
                    tuple(_bond_point_key(entry[1])),
                )
                for entry in known
            }
            for entry in entries:
                key = (
                    tuple(_bond_point_key(entry[0])),
                    tuple(_bond_point_key(entry[1])),
                )
                if key in known_keys:
                    continue
                known_keys.add(key)
                known.append(entry)
            existing_haptic["cgn_haptic_bonds"] = json.dumps(known)
            existing_haptic["cgn_haptic_hidden"] = _haptic_hidden_json(haptic_hidden_pairs)
            existing_haptic["cgn_haptic_base_bond_radius"] = max(
                float(existing_haptic.get("cgn_haptic_base_bond_radius", 0.0)),
                haptic_base_bond_radius,
            )
            # The dash graph renders the stored edges, so the fold must rewrite
            # them on the mesh before the style updater refreshes the modifier
            # inputs (radius/materials/dashes never touch the mesh).
            _rebuild_haptic_mesh(existing_haptic, [tuple(entry) for entry in known])
            try:
                _update_haptic_bond_style(scene, bpy.context)
            except Exception:
                traceback.print_exc()
        else:
            obj_name = "CGN_Bonds_Haptic"
            vertices, edges = _haptic_edge_geometry(entries)
            mesh = bpy.data.meshes.new(f"{obj_name}_Edges")
            mesh.from_pydata(vertices, edges, [])
            mesh.update()
            obj = bpy.data.objects.new(obj_name, mesh)
            obj["cgn_role"] = "bonds"
            obj["cgn_haptic_bond"] = True
            # Store the raw metal->centroid pairs so the style updater can
            # refresh the modifier inputs on a radius/colour/dash change, and
            # the display-space hidden metal->ring-atom pairs so the hover
            # overlay applies the same suppression reading the object (like
            # the polyhedron centre keys).  The dots themselves are instanced
            # by the haptic node group at render time, never baked here.
            obj["cgn_haptic_bonds"] = json.dumps(entries)
            obj["cgn_haptic_hidden"] = _haptic_hidden_json(haptic_hidden_pairs)
            obj["cgn_haptic_base_bond_radius"] = haptic_base_bond_radius
            obj["cgn_base_radius"] = haptic_bond_radius
            _link_structure_object(root, obj)
            material = _haptic_bond_material(scene, entries)
            _add_geometry_nodes_modifier(
                obj,
                _make_haptic_node_group(),
                haptic_bond_radius,
                material,
                dash_length=_haptic_dash_length(scene),
                dash_gap=_haptic_dash_gap(scene),
            )
    if dash_strokes:
        # A resonance oxo group (carboxylate, phosphate, ...) draws its 1.5
        # bond as one solid stroke in the pair stream above plus a dashed
        # stroke *inside* the O-X-O angle.  The dashes are not baked into the
        # stream: each delocalised edge's inside line is stored as one edge of
        # a single CGN_Bonds_Delocalised object and the dedicated Geometry-
        # Nodes graph resamples every edge into the ChemDraw dash run (Dash
        # Length / Dash Gap mirror ``_CHEMDRAW_DASH_*``), so the whole dashed
        # layer is instanced exactly like the haptic dots instead of
        # Python-baked per-dash tubes.  Two-colour style splits each inside
        # line at the bond middle and buckets the halves per element, so every
        # element-side object paints with that element's half of every bond.
        base_radii = []
        entries = []
        for first, second, element_a, element_b in dash_strokes:
            vdw_a = vdw_by_element.get(str(element_a).upper(), _DEFAULT_VDW_RADIUS)
            vdw_b = vdw_by_element.get(str(element_b).upper(), _DEFAULT_VDW_RADIUS)
            base_radii.append(
                _bond_radius(vdw_a, vdw_b, model) * _CHEMDRAW_MULTIPLE_BOND_RADIUS_SCALE.get(2, 1.0)
            )
            entries.append([list(first), list(second), str(element_a), str(element_b)])
        delocalised_base_bond_radius = max(base_radii)
        delocalised_radius = _delocalised_displayed_radius(delocalised_base_bond_radius, scene)
        if two_color:
            # Split every inside line at its own middle: the inside stroke is a
            # parallel translation of the bond, so the stroke middle is exactly
            # the bond's middle (the line the old per-dash splitter cut at).
            halves_by_element = {}
            for first, second, element_a, element_b in entries:
                midpoint = tuple(
                    0.5 * (float(first[axis]) + float(second[axis])) for axis in range(3)
                )
                halves_by_element.setdefault(element_a, []).append(
                    [list(first), list(midpoint), element_a, element_a]
                )
                halves_by_element.setdefault(element_b, []).append(
                    [list(midpoint), list(second), element_b, element_b]
                )
            for element, half_entries in sorted(halves_by_element.items()):
                existing = _existing_delocalised_dash_object(root, element)
                if append_only and existing is not None:
                    _append_delocalised_dash_strokes(
                        existing, half_entries, delocalised_base_bond_radius, scene
                    )
                    continue
                vertices, edges = _delocalised_dash_edge_geometry(half_entries)
                if not edges:
                    continue
                obj_name = f"CGN_Bonds_Delocalised_{element}"
                mesh = bpy.data.meshes.new(f"{obj_name}_Edges")
                mesh.from_pydata(vertices, edges, [])
                mesh.update()
                obj = bpy.data.objects.new(obj_name, mesh)
                obj["cgn_role"] = "bonds"
                obj["cgn_delocalised_dash"] = True
                obj["cgn_bond_element"] = element
                obj["cgn_delocalised_base_bond_radius"] = delocalised_base_bond_radius
                obj["cgn_base_radius"] = delocalised_radius
                _link_structure_object(root, obj)
                material = _delocalised_dash_material(scene, element)
                _add_geometry_nodes_modifier(
                    obj,
                    _make_delocalised_dash_node_group(),
                    delocalised_radius,
                    material,
                    dash_length=_delocalised_dash_length(),
                    dash_gap=_delocalised_dash_gap(),
                )
        else:
            existing = _existing_delocalised_dash_object(root, None)
            if append_only and existing is not None:
                _append_delocalised_dash_strokes(
                    existing, entries, delocalised_base_bond_radius, scene
                )
            else:
                vertices, edges = _delocalised_dash_edge_geometry(entries)
                if edges:
                    obj_name = "CGN_Bonds_Delocalised"
                    mesh = bpy.data.meshes.new(f"{obj_name}_Edges")
                    mesh.from_pydata(vertices, edges, [])
                    mesh.update()
                    obj = bpy.data.objects.new(obj_name, mesh)
                    obj["cgn_role"] = "bonds"
                    obj["cgn_delocalised_dash"] = True
                    obj["cgn_delocalised_base_bond_radius"] = delocalised_base_bond_radius
                    obj["cgn_base_radius"] = delocalised_radius
                    _link_structure_object(root, obj)
                    material = _delocalised_dash_material(scene, None)
                    _add_geometry_nodes_modifier(
                        obj,
                        _make_delocalised_dash_node_group(),
                        delocalised_radius,
                        material,
                        dash_length=_delocalised_dash_length(),
                        dash_gap=_delocalised_dash_gap(),
                    )
    try:
        from .interactions import _rebuild_interactions

        _rebuild_interactions(scene, root, atoms, all_segments)
    except Exception:
        traceback.print_exc()
    root["cgn_bond_settings_signature"] = settings_signature
    if _BOND_SPATIAL_CACHE is not None and _BOND_SPATIAL_CACHE.get("root_id") == root_id:
        # Remember the cart-space segments this call left on screen so the next
        # append can classify the union of the old and new graphs.  On a full
        # build (or a chemdraw redraw) ``all_segments`` is the whole drawn set;
        # on plain appends it grows by the newly merged segments.
        _BOND_SPATIAL_CACHE["segments"] = (
            all_segments
            if not append_only or chemdraw
            else _dedupe_segments(prior_segments + all_segments)
        )
    return bond_count


def _rebuild_bonds(scene):
    """Rebuild all bond objects for the active structure (the heavy core)."""
    root = _active_root(scene)
    if root is None:
        return
    try:
        atoms = _structure_atoms(root)
        _bond_objects(root, atoms, scene.cgn_connectivity_pairs)
    except Exception:
        traceback.print_exc()


def _update_aromatic_torus_style(scene, context):
    root = _active_root(scene)
    if root is None:
        return
    material = _make_material(
        "CGN_Aromatic_Torus_Mat",
        getattr(scene, "cgn_aromatic_torus_color", _ELEMENT_COLORS["C"]),
    )
    size_scale = getattr(scene, "cgn_aromatic_torus_size", _AROMATIC_TORUS_SIZE_DEFAULT)
    for obj in root.objects:
        if not obj.get("cgn_aromatic_torus"):
            continue
        try:
            rings = [
                (
                    tuple(item[0]),
                    tuple(item[1]),
                    tuple(item[2]),
                    float(item[3]),
                    str(item[4]),
                )
                for item in json.loads(obj.get("cgn_aromatic_rings", "[]"))
            ]
        except (TypeError, ValueError, IndexError):
            continue
        if not rings:
            continue
        torus_rings = _aromatic_torus_segments(rings, size_scale)
        vertices = []
        edges = []
        for ring_segments in torus_rings:
            for first, _second, _first_element, _second_element in ring_segments:
                vertices.append(_display_point(first))
            count = len(ring_segments)
            base = len(vertices) - count
            edges.extend((base + index, base + (index + 1) % count) for index in range(count))
        mesh = obj.data
        if len(mesh.vertices) != len(vertices):
            mesh.clear_geometry()
            mesh.from_pydata(vertices, edges, [])
        else:
            for vertex, position in zip(mesh.vertices, vertices, strict=True):
                vertex.co = position
            if len(mesh.edges) != len(edges):
                mesh.edges.clear()
                for first, second in edges:
                    mesh.edges.new((first, second))
        mesh.update()
        base_radius = float(obj["cgn_aromatic_base_bond_radius"]) * scene.cgn_aromatic_torus_width
        obj["cgn_base_radius"] = base_radius
        radius = base_radius
        for modifier in obj.modifiers:
            if modifier.type == "NODES" and modifier.node_group is not None:
                _set_modifier_input(modifier, modifier.node_group, "Radius", radius)
                _set_modifier_input(modifier, modifier.node_group, "Material", material)
        obj.update_tag(refresh={"OBJECT", "DATA"})
    if context.view_layer is not None:
        context.view_layer.update()


def _haptic_displayed_radius(base_radius, scene):
    """Displayed bevel radius of a haptic bond for *scene*, in Blender units.

    The base radius is the metal-ring-element bond radius the dotted bond
    replaces.  The general bond-radius scale applies exactly as it does to an
    order-1 bond (ignored only by the wire-sticks model) and the Haptic Radius
    slider is the extra user-controlled factor on top, so at its default of
    1.0 the dots are exactly as thick as the M-C bonds they replace.
    """
    radius_scale = getattr(scene, "cgn_bond_radius_scale", _BOND_RADIUS_SCALE_DEFAULT)
    if _current_model(scene) == "WIRE_STICKS":
        radius_scale = 1.0
    haptic_scale = getattr(
        scene,
        "cgn_haptic_bond_radius",
        _HAPTIC_BOND_RADIUS_SCALE_DEFAULT,
    )
    return float(base_radius) * radius_scale * haptic_scale


def _haptic_bond_material(scene, entries):
    """The material of the dotted haptic bonds, matching the normal bonds.

    A user Haptic Color different from the default overrides the bond style
    and paints the dots with that colour in both styles.  At the default the
    dots match the normal bonds: single-colour style paints them with the
    scene bond colour like every order-1 bond (refreshed by
    ``_update_bond_color``); two-colour style reuses the haptic metal's own
    ``CGN_Mat_<element>`` material so a palette edit recolours the dots
    exactly like the M-C bonds they replace (which are suppressed while the
    haptic bond is shown).  With rings around several metals the most
    frequent one wins, ties by element symbol.
    """
    haptic_color = getattr(scene, "cgn_haptic_bond_color", _HAPTIC_BOND_COLOR_DEFAULT)
    try:
        customized = any(
            abs(float(a) - float(b)) > 1e-6
            for a, b in zip(haptic_color, _HAPTIC_BOND_COLOR_DEFAULT, strict=False)
        )
    except (TypeError, ValueError):
        customized = False
    if customized:
        return _make_material("CGN_Haptic_Bond_Mat", tuple(haptic_color))
    if getattr(scene, "cgn_bond_style", "SINGLE_COLOR") == "TWO_COLOR":
        counts = {}
        for entry in entries:
            element = str(entry[2]).upper()
            counts[element] = counts.get(element, 0) + 1
        element = min(counts, key=lambda value: (-counts[value], value)) if counts else "FE"
        style = _atom_style(scene, element)
        return _make_material(f"CGN_Mat_{element}", style.color, style.roughness)
    return _make_material(
        "CGN_Haptic_Bond_Mat",
        getattr(scene, "cgn_bond_color", _BOND_COLOR_DEFAULT),
    )


def _haptic_hidden_json(pairs):
    """JSON encoding of the display-space hidden metal->ring-atom pair keys.

    Each pair is a ``frozenset`` of two point keys; the two keys of a pair
    and the pairs themselves are sorted so the encoding is deterministic and
    orientation never matters.
    """
    return json.dumps(
        [
            [list(key) for key in sorted(pair)]
            for pair in sorted(pairs, key=lambda pair: sorted(pair))
        ]
    )


def _haptic_hidden_keys(root):
    """Display-space metal->ring-atom pairs hidden while haptic bonds show.

    The dotted metal->centroid bond replaces the individual metal->ring-atom
    bonds of a pi-coordinated ring; those sigma bonds are kept out of the
    build (``_bond_objects``) and out of the hover overlay (labels), which
    reads this mask back from the haptic object exactly like the polyhedron
    centre keys.
    """
    keys = set()
    if root is None:
        return keys
    for obj in root.objects:
        if obj.get("cgn_role") != "bonds" or not obj.get("cgn_haptic_bond"):
            continue
        try:
            pairs = json.loads(obj.get("cgn_haptic_hidden", "[]"))
        except (TypeError, ValueError):
            continue
        for pair in pairs:
            try:
                keys.add(frozenset((tuple(pair[0]), tuple(pair[1]))))
            except (TypeError, ValueError, IndexError):
                continue
    return keys


def _haptic_edge_geometry(entries):
    """Mesh edges for the stored metal->centroid pairs, in display space.

    One edge per bond: the haptic Geometry-Nodes graph resamples every edge
    into a dotted cylinder run at render time, so the stored mesh carries the
    raw metal->ring-centroid line instead of the Python-baked dot tiling.  A
    degenerate zero-length bond (metal and centroid coincident) is dropped,
    mirroring the old ``_haptic_dot_segments`` guard.
    """
    vertices = []
    edges = []
    for metal, centroid, _metal_element, _ring_element in entries:
        if all(
            math.isclose(float(a), float(b), abs_tol=1e-9)
            for a, b in zip(metal, centroid, strict=False)
        ):
            continue
        start = len(vertices)
        vertices.extend((_display_point(metal), _display_point(centroid)))
        edges.append((start, start + 1))
    return vertices, edges


def _rebuild_haptic_mesh(obj, entries):
    """Rewrite the haptic object's edges from the stored metal->centroid pairs.

    Only the grow-fold path needs this: a full build creates the mesh from
    ``_haptic_edge_geometry`` directly, and style updates never touch the mesh
    (the dash graph renders the same edges with new modifier inputs).
    """
    vertices, edges = _haptic_edge_geometry(entries)
    mesh = obj.data
    mesh.clear_geometry()
    mesh.from_pydata(vertices, edges, [])
    mesh.update()


def _haptic_dash_length(scene):
    """Display units of one haptic dot for *scene*, from the Angstrom slider."""
    return float(getattr(scene, "cgn_haptic_dash_length", _HAPTIC_DASH_LENGTH)) * _DISPLAY_SCALE


def _haptic_dash_gap(scene):
    """Display units of the haptic dot gap for *scene*, from the Angstrom slider."""
    return float(getattr(scene, "cgn_haptic_dash_gap", _HAPTIC_DASH_GAP)) * _DISPLAY_SCALE


def _update_haptic_bond_style(scene, context):
    """Re-apply colour, radius and dash inputs to the haptic bond object.

    The dotted metal->centroid bonds are instanced by the haptic Geometry-Nodes
    graph (the mesh is one edge per bond), so a colour, radius or dash-length
    change never needs a full bond rebuild or even a mesh rewrite: the stored
    pairs are kept for the material choice and the hover mask, and only the
    modifier inputs are refreshed, mirroring ``_update_aromatic_torus_style``.
    """
    root = _active_root(scene)
    if root is None:
        return
    dash_length = _haptic_dash_length(scene)
    dash_gap = _haptic_dash_gap(scene)
    for obj in root.objects:
        if not obj.get("cgn_haptic_bond"):
            continue
        try:
            entries = [
                (tuple(item[0]), tuple(item[1]), str(item[2]), str(item[3]))
                for item in json.loads(obj.get("cgn_haptic_bonds", "[]"))
            ]
        except (TypeError, ValueError, IndexError):
            continue
        radius = _haptic_displayed_radius(
            float(obj.get("cgn_haptic_base_bond_radius", 0.0)),
            scene,
        )
        obj["cgn_base_radius"] = radius
        material = _haptic_bond_material(scene, entries)
        for modifier in obj.modifiers:
            if modifier.type == "NODES" and modifier.node_group is not None:
                _set_modifier_input(modifier, modifier.node_group, "Radius", radius)
                _set_modifier_input(modifier, modifier.node_group, "Material", material)
                _set_modifier_input(modifier, modifier.node_group, "Dash Length", dash_length)
                _set_modifier_input(modifier, modifier.node_group, "Dash Gap", dash_gap)
        obj.update_tag(refresh={"OBJECT", "DATA"})
    if context.view_layer is not None:
        context.view_layer.update()


def _append_delocalised_dash_strokes(obj, entries, base_radius, scene):
    """Fold new inside strokes into an existing delocalised dash object.

    Duplicate edges already on the mesh are skipped, the stored base radius
    grows to the largest seen, and the style updater refreshes the modifier
    inputs so the new strokes inherit the current radius / materials.
    """
    segments = [
        (_display_point(first), _display_point(second))
        for first, second, _element_a, _element_b in entries
    ]
    _append_bond_segments(obj, segments, dedupe=True)
    obj["cgn_delocalised_base_bond_radius"] = max(
        float(obj.get("cgn_delocalised_base_bond_radius", 0.0)),
        float(base_radius),
    )
    try:
        _update_delocalised_dash_style(scene, bpy.context)
    except Exception:
        traceback.print_exc()
    return True


def _update_delocalised_dash_style(scene, context):
    """Re-apply colour, radius and dash inputs to the delocalised dash object(s).

    The dashed inside strokes of the 1.5 bonds are instanced by the
    delocalised-dash Geometry-Nodes graph (the mesh is one edge per stored
    line), so a colour, radius or style change never needs a full bond rebuild
    or a mesh rewrite: only the modifier inputs are refreshed, mirroring
    ``_update_haptic_bond_style``.
    """
    root = _active_root(scene)
    if root is None:
        return
    dash_length = _delocalised_dash_length()
    dash_gap = _delocalised_dash_gap()
    for obj in root.objects:
        if not obj.get("cgn_delocalised_dash"):
            continue
        radius = _delocalised_displayed_radius(
            float(obj.get("cgn_delocalised_base_bond_radius", 0.0)),
            scene,
        )
        obj["cgn_base_radius"] = radius
        material = _delocalised_dash_material(scene, obj.get("cgn_bond_element") or None)
        for modifier in obj.modifiers:
            if modifier.type == "NODES" and modifier.node_group is not None:
                _set_modifier_input(modifier, modifier.node_group, "Radius", radius)
                _set_modifier_input(modifier, modifier.node_group, "Material", material)
                _set_modifier_input(modifier, modifier.node_group, "Dash Length", dash_length)
                _set_modifier_input(modifier, modifier.node_group, "Dash Gap", dash_gap)
        obj.update_tag(refresh={"OBJECT", "DATA"})
    if context.view_layer is not None:
        context.view_layer.update()


def _existing_delocalised_dash_object(root, element):
    """The delocalised-dash object for *element* (``None`` = single-colour)."""
    for obj in root.objects:
        if obj.get("cgn_role") != "bonds" or not obj.get("cgn_delocalised_dash"):
            continue
        if (obj.get("cgn_bond_element") or None) != element:
            continue
        return obj
    return None


def _delocalised_dash_length():
    """Display units of one delocalised dash (from ``_CHEMDRAW_DASH_LENGTH``)."""
    return _CHEMDRAW_DASH_LENGTH * _DISPLAY_SCALE


def _delocalised_dash_gap():
    """Display units of the delocalised dash gap (from ``_CHEMDRAW_DASH_GAP``)."""
    return _CHEMDRAW_DASH_GAP * _DISPLAY_SCALE


def _delocalised_displayed_radius(base_radius, scene):
    """Displayed bevel radius of a delocalised dash for *scene*.

    The dashed stroke replaces the second stroke of the 1.5 bond: its
    thickness is the order-2 multiple-bond radius
    (``_CHEMDRAW_MULTIPLE_BOND_RADIUS_SCALE`` applied at build time) and
    follows the Multiple Bond Radius slider exactly like the solid stroke it
    pairs with.
    """
    scale = getattr(
        scene,
        "cgn_multiple_bond_radius_scale",
        _MULTIPLE_BOND_RADIUS_SCALE_DEFAULT,
    )
    return float(base_radius) * scale


def _delocalised_dash_material(scene, element):
    """The material of the delocalised dash object(s).

    Single-colour style paints the dashes with the scene bond colour
    (refreshed by ``_update_bond_color``, like every order-1 bond); two-colour
    style uses the element half's own ``CGN_Mat_<element>`` material exactly
    like the solid double strokes, so a palette edit recolours the dashes with
    the rest of that element's bonds.
    """
    if element is not None and getattr(scene, "cgn_bond_style", "SINGLE_COLOR") == "TWO_COLOR":
        style = _atom_style(scene, element)
        return _make_material(f"CGN_Mat_{element}", style.color, style.roughness)
    return _make_material(
        "CGN_Delocalised_Dash_Mat",
        getattr(scene, "cgn_bond_color", _BOND_COLOR_DEFAULT),
    )


def _delocalised_dash_edge_geometry(entries):
    """Mesh edges for the stored inside strokes, in display space.

    One edge per stroke: the delocalised-dash Geometry-Nodes graph resamples
    every edge into the ChemDraw dash run at render time, so the stored mesh
    carries each raw offset line instead of the Python-baked dash tiling.  A
    degenerate zero-length stroke (an exactly-coincident midpoint after the
    two-colour split) is dropped, mirroring the old ``_dashed_stroke`` guard.
    """
    vertices = []
    edges = []
    for first, second, _element_a, _element_b in entries:
        if all(
            math.isclose(float(a), float(b), abs_tol=1e-9)
            for a, b in zip(first, second, strict=False)
        ):
            continue
        start = len(vertices)
        vertices.extend((_display_point(first), _display_point(second)))
        edges.append((start, start + 1))
    return vertices, edges
