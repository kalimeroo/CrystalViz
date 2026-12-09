"""Polyhedron prototypes and the scaffold objects."""

import json
import traceback

import bpy

from ...blender.collections import _remove_object
from ...blender.modifiers import _set_modifier_input
from ...blender.objects import _link_structure_object
from ...constants import (
    _DEFAULT_COLOR,
    _DISPLAY_SCALE,
    _ELEMENT_COLORS,
    _POLY_DELETE_ROLES,
    _POLY_EDGE_COLOR,
    _POLY_EDGE_THICKNESS,
    _POLY_FACE_ALPHA,
    _POLY_MIN_LIGANDS,
    _POLY_PROTOTYPE_COLLECTION,
    _display_point,
)
from ...materials import _make_polyhedron_edge_material, _make_polyhedron_face_material
from ...nodes import _make_polyhedra_node_group
from ...style import _polyhedron_style_values
from ..atoms import _rebuild_atom_objects, _update_growth_selection
from ..bonds import _bond_objects
from ..tables import _materialize_atoms, _set_instances, _structure_atoms, _structure_tables
from ..unit_cell import _apply_unit_cell_settings
from .geometry import _polyhedron_edge_tube_geometry, _polyhedron_topology
from .search import _polyhedron_search


def _polyhedron_style(scene, element, site_label=""):
    """Look up or create the style for an element (and optionally a site).

    Defaults to the atom colour.  When ``site_label`` is non-empty the style is
    per crystallographic site (e.g. ``AG``/``Ag1`` vs ``AG``/``Ag2``) so each
    site's polyhedron keeps its own editable style.
    """
    site_label = str(site_label or "")
    for style in scene.cgn_polyhedron_styles:
        if style.element == element and str(style.site_label or "") == site_label:
            return style
    color = _ELEMENT_COLORS.get(element, _DEFAULT_COLOR)
    style = scene.cgn_polyhedron_styles.add()
    style.element = element
    style.site_label = site_label
    style.face_color = color
    style.face_transparency = 1.0 - _POLY_FACE_ALPHA
    style.edge_color = _POLY_EDGE_COLOR
    style.edge_transparency = 0.0
    style.edge_width = _POLY_EDGE_THICKNESS
    return style


def _clear_polyhedra(root, element=None):
    """Remove polyhedron scaffolds and their prototypes (all, or one element)."""
    for obj in list(root.all_objects):
        if obj.get("cgn_role") not in _POLY_DELETE_ROLES:
            continue
        if element is not None and str(obj.get("cgn_poly_element", "")) != element:
            continue
        _remove_object(obj)
    # Drop the helper collection once its last prototype is gone; leaving empty
    # child collections behind clutters the outliner on every clear/rebuild.
    for child in list(root.children):
        if child.get("cgn_role") == "polyhedron_prototypes" and not child.all_objects:
            bpy.data.collections.remove(child)


def _remap_polyhedra(root, removed_indices, atoms=None, scene=None, removed_quads=None):
    """Rebuild polyhedra after atoms were deleted.

    Polyhedra are baked per crystallographic site into one mesh object, so
    incremental remapping of the baked geometry is not feasible.  Instead all
    existing polyhedra are cleared and rebuilt for every element that
    previously had them, keeping the displayed coordination consistent with
    the remaining atoms.

    ``removed_quads`` lists the ``(site, tx, ty, tz)`` images the user erased.
    A centre image whose coordination shell used one of them loses its
    polyhedron, exactly like deleting that central atom would — the surviving
    images of the same site keep theirs.
    """
    removed = sorted({int(index) for index in removed_indices})
    if not removed:
        return
    if scene is None:
        scene = getattr(bpy.context, "scene", None)
    if atoms is None:
        try:
            atoms = _structure_atoms(root)
        except (ValueError, TypeError, KeyError):
            return
    if not atoms:
        return

    # Elements that had polyhedra before the deletion.
    elements_with_poly = {
        str(obj.get("cgn_poly_element", "")).upper()
        for obj in root.objects
        if obj.get("cgn_role") == "polyhedron"
    }
    _clear_polyhedra(root)

    search = _polyhedron_search(root, scene) if removed_quads else None
    for element in elements_with_poly:
        centers = [i for i, a in enumerate(atoms) if str(a.get("element", "X")).upper() == element]
        if removed_quads and search is not None:
            # Drop only the centre images that lost a ligand vertex.  Their
            # periodic copies use different ligand instances, so they keep a
            # valid polyhedron -- the same per-image outcome as deleting a
            # central atom.
            centers = [
                index
                for index in centers
                if not any(
                    (site_index, tx, ty, tz) in removed_quads
                    for _pos, site_index, (tx, ty, tz) in search.ligands(
                        atoms[index]["cart"], element
                    )
                )
            ]
        if centers:
            _build_polyhedra_objects(
                root,
                atoms,
                centers,
                scene,
                clear_existing=False,
                extend_structure=False,
            )


def _polyhedron_prototype_collection(root):
    """Hidden child collection holding the per-site polyhedron prototypes."""
    for child in root.children:
        if child.get("cgn_role") == "polyhedron_prototypes":
            return child
    collection = bpy.data.collections.new(_POLY_PROTOTYPE_COLLECTION)
    collection["cgn_role"] = "polyhedron_prototypes"
    collection.hide_viewport = True
    collection.hide_render = True
    collection.hide_select = True
    root.children.link(collection)
    return collection


def _make_polyhedron_prototype_mesh(
    name,
    local_vertices,
    local_faces,
    local_edges,
    thickness,
    face_material,
    edge_material,
):
    """Build one canonical polyhedron (faces + edge tubes) at the origin.

    The mesh is stored once per crystallographic site and instanced on every
    image by the ``CGN_GN_Polyhedra`` node group.  Material slot 0 is the face
    material, slot 1 the edge-tube material, matching the old baked layout.
    """
    tube_vertices, tube_faces = _polyhedron_edge_tube_geometry(
        local_vertices, local_edges, thickness * _DISPLAY_SCALE
    )
    vertices = [tuple(vertex) for vertex in local_vertices] + list(tube_vertices)
    base = len(local_vertices)
    faces = [tuple(loop) for loop in local_faces] + [
        tuple(base + index for index in loop) for loop in tube_faces
    ]
    material_indices = [0] * len(local_faces) + [1] * len(tube_faces)

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    for polygon, material_index in zip(mesh.polygons, material_indices, strict=True):
        polygon.use_smooth = False
        polygon.material_index = material_index
    mesh.materials.append(face_material)
    mesh.materials.append(edge_material)
    return mesh


def _polyhedron_prototype_for(obj):
    """Return the prototype object of a polyhedron scaffold, if it still exists."""
    name = str(obj.get("cgn_poly_prototype", "") or "")
    if not name:
        return None
    prototype = bpy.data.objects.get(name)
    if prototype is None or prototype.get("cgn_role") != "polyhedron_prototype":
        return None
    return prototype


def _rebuild_polyhedron_prototype(prototype, thickness):
    """Recompute the edge-tube geometry of one prototype at a new width.

    Only the prototype changes: every image of the site is an instance of it,
    so the scaffold points and their transforms are untouched.
    """
    try:
        local_vertices = json.loads(prototype.get("cgn_poly_local_vertices", "[]"))
        local_faces = json.loads(prototype.get("cgn_poly_local_faces", "[]"))
        local_edges = json.loads(prototype.get("cgn_poly_local_edges", "[]"))
    except (TypeError, ValueError):
        return False
    if not local_vertices or not local_faces:
        return False
    tube_vertices, tube_faces = _polyhedron_edge_tube_geometry(
        local_vertices, local_edges, thickness * _DISPLAY_SCALE
    )
    vertices = [tuple(vertex) for vertex in local_vertices] + list(tube_vertices)
    base = len(local_vertices)
    faces = [tuple(loop) for loop in local_faces] + [
        tuple(base + index for index in loop) for loop in tube_faces
    ]
    material_indices = [0] * len(local_faces) + [1] * len(tube_faces)
    mesh = prototype.data
    mesh.clear_geometry()
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    for polygon, material_index in zip(mesh.polygons, material_indices, strict=True):
        polygon.use_smooth = False
        polygon.material_index = material_index
    prototype["cgn_poly_edge_width"] = float(thickness)
    return True


def _append_polyhedron_points(obj, points):
    """Append image centres to a polyhedron scaffold (points-only mesh).

    Appending vertices alone is safe; the Blender 5.2 ``Mesh.edges.add`` crash
    only affects meshes that already hold edges, and this scaffold never has
    any.  The prototype geometry is shared, so a grow is O(new images).
    """
    if not points:
        return 0
    mesh = obj.data
    base = len(mesh.vertices)
    mesh.vertices.add(len(points))
    for offset, point in enumerate(points):
        mesh.vertices[base + offset].co = tuple(point)
    mesh.update()
    obj.update_tag(refresh={"OBJECT", "DATA"})
    return len(points)


def _build_polyhedra_objects(
    root, atoms, center_indices, scene, clear_existing=True, extend_structure=True
):
    """Build one Geometry Nodes polyhedron object per crystallographic site.

    Centers are grouped by ``p1_index`` so a single canonical prototype is
    built per site.  Each object holds a points scaffold (one vertex per image)
    and instances the prototype with the ``CGN_GN_Polyhedra`` node group, which
    keeps the outliner flat (one entry per site, not one per image) while
    storing the face/edge geometry only once per site.

    When ``clear_existing`` is True (default), existing polyhedra of the
    element(s) being built are removed first — other elements are left
    untouched.  When False, new images of an already-built site are appended to
    its scaffold, which is O(new images): the prototype is shared.

    When ``extend_structure`` is False, newly discovered ligand images are
    not added to the instance table — used by ``_remap_polyhedra`` after
    atom deletion, where the structure is already correct.
    """
    if scene is None:
        scene = bpy.context.scene
    search = _polyhedron_search(root, scene)
    if search is None or not search.pool or not search.windows:
        return 0, len(center_indices)

    if clear_existing:
        # Only replace the polyhedra of the element(s) being built: asking for
        # Cr polyhedra must not wipe the Ag ones.
        for element in {
            str(atoms[center].get("element", "X")).upper()
            for center in center_indices
            if 0 <= center < len(atoms)
        }:
            _clear_polyhedra(root, element)

    # Group centers by crystallographic site (p1_index).
    site_groups = {}  # p1_index -> list of atom indices
    site_rep = {}  # p1_index -> representative atom index (home cell first)
    for center in center_indices:
        atom = atoms[center]
        p1_index = atom.get("p1_index", center)
        site_groups.setdefault(p1_index, []).append(center)
        trans = tuple(atom.get("growth_translation", (0, 0, 0)))
        if p1_index not in site_rep or trans == (0, 0, 0):
            site_rep[p1_index] = center

    # Existing site objects.  When adding (clear_existing=False) the new images
    # of an existing site are appended to its scaffold, otherwise a freshly
    # grown image could never get a polyhedron ("Create from Selected" reported
    # a bogus skip).  A scaffold whose prototype vanished is rebuilt instead.
    existing_sites = {}
    if not clear_existing:
        for obj in list(root.objects):
            if obj.get("cgn_role") != "polyhedron":
                continue
            p1 = obj.get("cgn_p1_index")
            if p1 is None:
                continue
            if _polyhedron_prototype_for(obj) is None:
                _remove_object(obj)
                continue
            try:
                previous = [int(index) for index in json.loads(obj.get("cgn_poly_centers", "[]"))]
            except (TypeError, ValueError):
                previous = []
            existing_sites[int(p1)] = (obj, previous)

    new_ligand_keys = set()
    new_ligand_quads = []
    built_total = 0
    skipped_total = 0

    for p1_index, centers in site_groups.items():
        p1_index = int(p1_index)
        existing = existing_sites.get(p1_index)
        previous = []
        if existing is not None:
            existing_obj, previous = existing
            valid_previous = [index for index in previous if 0 <= index < len(atoms)]
            merged = list(dict.fromkeys(valid_previous + centers))
            if len(merged) == len(valid_previous):
                # Every requested image is already represented by the scaffold.
                skipped_total += len(centers)
                continue
            known = set(valid_previous)
            centers_to_add = [center for center in merged if center not in known]
            previous = valid_previous
        else:
            existing_obj = None
            merged = list(dict.fromkeys(centers))
            centers_to_add = merged

        rep_center = site_rep[p1_index]
        rep_atom = atoms[rep_center]
        element = str(rep_atom.get("element", "X")).upper()

        # Canonical site label: normally the plain ``source_label``; the
        # split fallback also strips a stored "[P1:...]" translation suffix
        # from pre-split structures so all images of the same site share one
        # style and one panel entry.
        raw_label = str(rep_atom.get("source_label", rep_atom.get("label", "")) or "").strip()
        site_label = raw_label.split(" [")[0] if " [" in raw_label else raw_label

        style = _polyhedron_style(scene, element, site_label)

        # Canonical geometry at the representative (home-cell) center.
        center_cart = rep_atom["cart"]
        ligands = search.ligands(center_cart, element)
        if len(ligands) < _POLY_MIN_LIGANDS:
            skipped_total += len(centers_to_add)
            continue

        # Collect ligand quads for the images being added so the structure can
        # be extended with them.  The coordination search runs once around the
        # representative image; every other image of the same site has the same
        # shell shifted by its integer cell translation.  Translating the quads
        # (and not just using the representative's) is what makes a box-selected
        # batch complete the edge atoms of *every* polyhedron.
        rep_translation = tuple(
            int(value) for value in rep_atom.get("growth_translation", (0, 0, 0))
        )
        for center in centers_to_add:
            translation = tuple(
                int(value) for value in atoms[center].get("growth_translation", (0, 0, 0))
            )
            delta = tuple(translation[axis] - rep_translation[axis] for axis in range(3))
            for _pos, site_index, (tx, ty, tz) in ligands:
                quad = (
                    int(site_index),
                    int(tx) + delta[0],
                    int(ty) + delta[1],
                    int(tz) + delta[2],
                )
                if quad not in new_ligand_keys:
                    new_ligand_keys.add(quad)
                    new_ligand_quads.append(quad)

        if existing_obj is not None:
            # Growing an existing site only appends one vertex per new image;
            # the canonical prototype (and its materials) is already there.
            _append_polyhedron_points(
                existing_obj,
                [_display_point(atoms[center]["cart"]) for center in centers_to_add],
            )
            existing_obj["cgn_poly_centers"] = json.dumps([int(center) for center in merged])
            existing_obj["cgn_poly_map"] = json.dumps({str(int(center)): [] for center in merged})
            built_total += 1
            continue

        topology = _polyhedron_topology([item[0] for item in ligands])
        if topology is None:
            skipped_total += len(centers_to_add)
            continue
        local_vertices, _kept, local_faces, local_edges = topology

        # Shift canonical vertices so the site centre is at the origin.
        # ``local_vertices`` are already in display units (the ligand search
        # returns ``_display_point`` positions), so only the display-space
        # centre may be subtracted here — no second scale conversion.
        cx, cy, cz = _display_point(center_cart)
        local = [(v[0] - cx, v[1] - cy, v[2] - cz) for v in local_vertices]

        _face, _edge, thickness = _polyhedron_style_values(style)
        face_material = _make_polyhedron_face_material(element, style, site_label)
        edge_material = _make_polyhedron_edge_material(element, style, site_label)

        prototype = bpy.data.objects.new(
            f"CGN_Polyhedron_Prototype_{element}_P1{p1_index}",
            _make_polyhedron_prototype_mesh(
                f"CGN_Polyhedron_Prototype_{element}_P1{p1_index}",
                local,
                local_faces,
                local_edges,
                thickness,
                face_material,
                edge_material,
            ),
        )
        prototype["cgn_role"] = "polyhedron_prototype"
        prototype["cgn_poly_element"] = element
        prototype["cgn_poly_site_label"] = site_label
        prototype["cgn_p1_index"] = p1_index
        prototype["cgn_poly_edge_width"] = float(thickness)
        prototype["cgn_poly_local_vertices"] = json.dumps([list(vertex) for vertex in local])
        prototype["cgn_poly_local_faces"] = json.dumps([list(loop) for loop in local_faces])
        prototype["cgn_poly_local_edges"] = json.dumps([list(edge) for edge in local_edges])
        _polyhedron_prototype_collection(root).objects.link(prototype)

        # The scaffold is a points-only mesh: one vertex per image.  The node
        # group instances the prototype on those points and realizes the
        # instances so the object stays editable and exports without special
        # cases.
        mesh = bpy.data.meshes.new(f"CGN_Polyhedron_{element}_P1{p1_index}_Points")
        mesh.from_pydata([_display_point(atoms[center]["cart"]) for center in merged], [], [])
        mesh.update()

        obj = bpy.data.objects.new(f"CGN_Polyhedron_{element}_P1{p1_index}", mesh)
        obj["cgn_role"] = "polyhedron"
        obj["cgn_poly_element"] = element
        obj["cgn_poly_site_label"] = site_label
        obj["cgn_p1_index"] = p1_index
        obj["cgn_poly_centers"] = json.dumps([int(center) for center in merged])
        obj["cgn_poly_map"] = json.dumps({str(int(center)): [] for center in merged})
        obj["cgn_poly_edge_width"] = float(thickness)
        obj["cgn_poly_prototype"] = prototype.name
        _link_structure_object(root, obj)

        modifier = obj.modifiers.new("Geometry Nodes", "NODES")
        modifier.node_group = _make_polyhedra_node_group()
        _set_modifier_input(modifier, modifier.node_group, "Prototype", prototype)

        built_total += 1

    # Add the ligand atoms (polyhedron vertices) to the displayed structure
    # so the polyhedron edges connect to real atoms.
    bonds_rebuilt = False
    if new_ligand_quads and extend_structure:
        try:
            sites, instances, cell_matrix, initial_count = _structure_tables(root)
        except (ValueError, TypeError):
            sites, instances, cell_matrix, initial_count = None, None, None, 0
        if sites is not None:
            # _structure_tables returns shared (cached) lists; copy before the
            # extend below so the parsed-tables cache is not mutated in place.
            instances = list(instances)
            existing = set()
            count = len(instances) - len(instances) % 4
            for offset in range(0, count, 4):
                existing.add(
                    (
                        int(instances[offset]),
                        int(instances[offset + 1]),
                        int(instances[offset + 2]),
                        int(instances[offset + 3]),
                    )
                )
            added = False
            for quad in new_ligand_quads:
                if quad in existing:
                    continue
                instances.extend(quad)
                existing.add(quad)
                added = True
            if added:
                atoms = _materialize_atoms(sites, cell_matrix, instances, initial_count)
                try:
                    _rebuild_atom_objects(root, atoms)
                    _update_growth_selection(root, atoms, [])
                    _bond_objects(root, atoms, scene.cgn_connectivity_pairs)
                    bonds_rebuilt = True
                    _apply_unit_cell_settings(scene)
                except Exception:
                    traceback.print_exc()
                _set_instances(root, instances)
                root["cgn_initial_count"] = initial_count

    # A selected atom whose ligand atoms are already displayed adds no new
    # instance, so the extension branch above does not touch the bonds.  The
    # polyhedron vertices still need centre–ligand bonds (same result as the
    # full "Create Polyhedra" path, which always rebuilds them while
    # extending), so redraw them here.
    if built_total > 0 and extend_structure and not bonds_rebuilt:
        try:
            current_atoms = _structure_atoms(root)
            _bond_objects(root, current_atoms, scene.cgn_connectivity_pairs)
        except (ValueError, TypeError):
            traceback.print_exc()
    return built_total, skipped_total
