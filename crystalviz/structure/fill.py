"""Asymmetric-unit, cell and packed fills."""

import json
import math
import traceback

from mathutils import Matrix, Vector

from ..blender.collections import _active_root, _no_structure_message
from ..constants import _MAX_FILL_ATOMS, _MAX_FILL_REPEATS
from .atoms import _rebuild_atom_objects, _update_growth_selection
from .bonds import _clear_bonds
from .connectivity import _default_pair_window, _enabled_pair_windows, _pair_key
from .polyhedra.build import _clear_polyhedra
from .state import _rollback_structure_state, _snapshot_structure_state
from .tables import _materialize_atoms, _set_instances, _structure_tables
from .unit_cell import _apply_unit_cell_settings


def _unwrapped_cell_instances(sites, cell_matrix, pair_settings, max_instances=_MAX_FILL_ATOMS):
    """Return one whole image of each finite molecule plus periodic contents.

    A finite molecule is unwrapped once and shifted so its center is near the
    unit-cell center. Periodic components cannot be represented as finite
    molecules, so their original unit-cell contents are retained.
    """
    windows = _enabled_pair_windows(pair_settings)
    if not windows:
        return None
    if len(sites) > max_instances:
        raise ValueError(f"Molecule completion exceeds the {max_instances}-atom fill limit.")
    max_distance = max(bound[1] for bound in windows.values())
    if max_distance <= 0.0:
        return None

    try:
        matrix = Matrix(
            (
                (cell_matrix[0], cell_matrix[3], cell_matrix[6]),
                (cell_matrix[1], cell_matrix[4], cell_matrix[7]),
                (cell_matrix[2], cell_matrix[5], cell_matrix[8]),
            )
        )
        inverse = matrix.inverted()
    except (ValueError, ZeroDivisionError):
        return None

    # A Cartesian move of max_distance cannot change a fractional coordinate
    # by more than max_distance times the length of that row of the inverse.
    reach = [max_distance * inverse.row[axis].length for axis in range(3)]
    cells = [max(1, int(math.ceil(value))) for value in reach]

    # The image bank costs len(sites) * prod(2*cells[i]+1) entries and the
    # adjacency pass visits every one of them, so bound the product *before*
    # allocating it.  A small cell with a wide bond window explodes here: the
    # 10 A ceiling in a 1 A cell is 21^3 = 9261 images per site.
    image_count = len(sites)
    for axis in range(3):
        image_count *= 2 * cells[axis] + 1
    if image_count > max_instances:
        raise ValueError(
            f"The connectivity window spans {image_count} cell images "
            f"({2 * cells[0] + 1}x{2 * cells[1] + 1}x{2 * cells[2] + 1} per "
            f"site); reduce the max bond distance or use a larger unit cell."
        )

    fracs = [Vector(site["frac"]) for site in sites]
    carts = [matrix @ frac for frac in fracs]
    elements = [str(site.get("element", "X")).upper() for site in sites]
    width = max(max_distance, 1e-6)

    bank = {}
    for index, frac in enumerate(fracs):
        for tx in range(-cells[0], cells[0] + 1):
            for ty in range(-cells[1], cells[1] + 1):
                for tz in range(-cells[2], cells[2] + 1):
                    image_frac = Vector(
                        (
                            frac.x + tx,
                            frac.y + ty,
                            frac.z + tz,
                        )
                    )
                    image_cart = matrix @ image_frac
                    key = (
                        math.floor(image_cart.x / width),
                        math.floor(image_cart.y / width),
                        math.floor(image_cart.z / width),
                    )
                    bank.setdefault(key, []).append((index, (tx, ty, tz), image_cart))

    adjacency = [[] for _ in sites]
    seen = set()
    for index, cart in enumerate(carts):
        key = (
            math.floor(cart.x / width),
            math.floor(cart.y / width),
            math.floor(cart.z / width),
        )
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    neighbour = (key[0] + dx, key[1] + dy, key[2] + dz)
                    for other_index, translation, image_cart in bank.get(neighbour, ()):
                        bounds = windows.get(_pair_key(elements[index], elements[other_index]))
                        if bounds is None:
                            continue
                        distance = (image_cart - cart).length
                        if distance <= 1e-8:
                            continue
                        if not (bounds[0] <= distance <= bounds[1]):
                            continue
                        if other_index == index and translation == (0, 0, 0):
                            continue
                        edge = (index, other_index, translation)
                        if edge in seen:
                            continue
                        reverse = (
                            other_index,
                            index,
                            (-translation[0], -translation[1], -translation[2]),
                        )
                        seen.add(edge)
                        seen.add(reverse)
                        adjacency[index].append((other_index, translation))
                        adjacency[other_index].append((index, reverse[2]))

    translations = [None] * len(sites)
    components = []
    periodic = []
    # Detect molecular (organic/metal-organic) vs framework structures.
    # Molecular structures get their molecules unwrapped (atoms may extend
    # outside [0,1]); frameworks (diamond, Cu, Cu2O, graphite, Brookite, ...)
    # keep their plain cell contents inside [0,1].
    _NONMETAL = {
        "C",
        "H",
        "N",
        "O",
        "F",
        "P",
        "S",
        "CL",
        "B",
        "SI",
        "BR",
        "I",
        "HE",
        "NE",
        "AR",
        "KR",
        "XE",
        "RN",
    }
    _elements = {str(site.get("element", "X")).upper() for site in sites}
    is_molecular = ("C" in _elements) and (
        ("H" in _elements) or any(e not in _NONMETAL for e in _elements)
    )
    for start in range(len(sites)):
        if translations[start] is not None:
            continue
        translations[start] = (0, 0, 0)
        component = []
        is_periodic = False
        queue = [start]
        while queue:
            current = queue.pop()
            component.append(current)
            current_t = translations[current]
            for other, translation in adjacency[current]:
                expected = (
                    current_t[0] + translation[0],
                    current_t[1] + translation[1],
                    current_t[2] + translation[2],
                )
                if translations[other] is None:
                    translations[other] = expected
                    queue.append(other)
                elif translations[other] != expected:
                    # A cycle whose net translation is not zero means the
                    # component runs through the cell in every direction (a
                    # framework). Such a structure cannot be unwrapped into a
                    # finite molecule, so it keeps its plain cell contents.
                    is_periodic = True
        components.append(component)
        if is_periodic and not is_molecular:
            periodic.append(len(components) - 1)

    instances = set()
    for component_index, component in enumerate(components):
        if component_index in periodic:
            instances.update((index, 0, 0, 0) for index in component)
            continue
        anchors = {
            (-translations[index][0], -translations[index][1], -translations[index][2])
            for index in component
        }
        # "Assemble residue": keep the molecule as close to its original cell
        # position as possible, translating only the cut-off pieces the minimum
        # amount needed to reconnect them (minimize total displacement).
        anchor = min(
            anchors,
            key=lambda value: (
                sum(
                    (translations[index][axis] + value[axis]) ** 2
                    for index in component
                    for axis in range(3)
                ),
                value,
            ),
        )
        for index in component:
            translation = translations[index]
            instances.add(
                (
                    index,
                    translation[0] + anchor[0],
                    translation[1] + anchor[1],
                    translation[2] + anchor[2],
                )
            )
            if len(instances) > max_instances:
                raise ValueError(
                    f"Molecule completion exceeds the {max_instances}-atom fill limit."
                )

    # "Assemble residue": if a site was moved outside the unit cell (non-zero
    # translation), drop its in-cell (0,0,0) counterpart so the molecule is not
    # duplicated - the inside atom is replaced by the outside (complete) one.
    moved_sites = {inst[0] for inst in instances if inst[1:] != (0, 0, 0)}
    instances = {
        inst for inst in instances if not (inst[0] in moved_sites and inst[1:] == (0, 0, 0))
    }

    return [value for instance in sorted(instances) for value in instance]


def _extend_cell_boundary_instances(
    sites, instances, pack_repeats=None, tolerance=1e-4, max_instances=None
):
    """Extend P1 cell instances so atoms appear at both [0] and [1] cell faces.

    For CELL fill mode, periodic frameworks (diamond, MOFs, etc.) keep each
    site only at translation (0, 0, 0). An atom at fractional coordinate 0.0
    therefore appears at one corner only. This function adds the equivalent
    boundary images so corner atoms appear at all 8 corners, edge atoms on all
    edges, and face atoms on both faces — giving a complete cell in [0, 1]
    range.

    For PACK fill mode, every cell extends frac≈0 atoms by +1 on every axis,
    giving a ``[0,1)[0,1)[0,1]...[0,1]`` scheme along each axis.  Atoms on
    shared internal faces are deduplicated by the ``seen`` set, so no atom
    appears twice.

    ``pack_repeats`` is (ra, rb, rc) for PACK mode, or None for CELL mode.
    It is accepted for interface compatibility but all cells are extended
    identically; ``seen`` handles deduplication.

    Returns an extended flat quadruple list with boundary images appended.

    When *max_instances* is given the atom count is checked while the images
    are generated, so an over-limit fill is abandoned instead of allocated.
    """
    if not instances:
        return instances

    expanded = []
    seen = set()
    count = len(instances) - len(instances) % 4

    # Keep all original instances.
    for offset in range(0, count, 4):
        key = (
            int(instances[offset]),
            int(instances[offset + 1]),
            int(instances[offset + 2]),
            int(instances[offset + 3]),
        )
        expanded.extend(key)
        seen.add(key)
    if max_instances is not None and len(seen) > max_instances:
        raise ValueError(
            f"This fill would create more than {max_instances} atoms; reduce the repeats."
        )

    # Add boundary images where local frac is near 0 on any axis.  Every cell
    # extends by +1 on all axes; duplicates at internal faces are skipped
    # by ``seen``.
    for offset in range(0, count, 4):
        site_index = int(instances[offset])
        tx0, ty0, tz0 = (
            int(instances[offset + 1]),
            int(instances[offset + 2]),
            int(instances[offset + 3]),
        )
        if (tx0, ty0, tz0) != (0, 0, 0):
            continue
        frac = sites[site_index]["frac"]  # LOCAL fractional position in [0, 1)

        # Cumulatively build +1 boundary translations.
        translations = [(0, 0, 0)]
        for axis, coord in enumerate(frac):
            new_translations = []
            for t in translations:
                if coord < tolerance:
                    t_list = list(t)
                    t_list[axis] += 1
                    new_translations.append(tuple(t_list))
            translations.extend(new_translations)

        for t in translations:
            if t == (0, 0, 0):
                continue
            key = (site_index, tx0 + t[0], ty0 + t[1], tz0 + t[2])
            if key not in seen:
                seen.add(key)
                expanded.extend(key)
                if max_instances is not None and len(seen) > max_instances:
                    raise ValueError(
                        f"This fill would create more than {max_instances} "
                        "atoms; reduce the repeats."
                    )

    return expanded


def _fill_structure(operator, context, mode, repeats=(1, 1, 1)):
    """Replace displayed atoms with the ASU, completed cell, or packed cells.

    Fills show atoms only and never create bonds (the previous set is cleared);
    bonds are built by import, grow, Create Polyhedra, delete or a model
    change.
    """
    root = _active_root(context.scene)
    if root is None:
        operator.report({"ERROR"}, _no_structure_message(context.scene, "filling the structure"))
        return {"CANCELLED"}
    try:
        sites, _instances, cell_matrix, _initial_count = _structure_tables(root)
    except (ValueError, TypeError) as exc:
        operator.report({"ERROR"}, str(exc))
        return {"CANCELLED"}
    if not sites:
        operator.report({"ERROR"}, "The stored site table is empty.")
        return {"CANCELLED"}

    if mode == "ASU":
        baseline = root.get("cgn_asu_instances", "")
        if not baseline:
            operator.report(
                {"ERROR"},
                "Re-import this CIF once to enable the Fill menu.",
            )
            return {"CANCELLED"}
        try:
            new_instances = json.loads(baseline)
        except (ValueError, TypeError) as exc:
            operator.report({"ERROR"}, f"Stored asymmetric-unit table is invalid: {exc}")
            return {"CANCELLED"}
        if not new_instances:
            operator.report(
                {"ERROR"},
                "Re-import this CIF once to enable the Fill menu.",
            )
            return {"CANCELLED"}
        repeats = (1, 1, 1)
        description = "asymmetric unit"
    else:
        if mode == "PACK":
            repeats = tuple(max(1, min(_MAX_FILL_REPEATS, int(value))) for value in repeats)
            description = f"{repeats[0]}×{repeats[1]}×{repeats[2]} unit cells"
        else:
            repeats = (1, 1, 1)
            description = "one unit cell"

        try:
            cell_instances = _unwrapped_cell_instances(
                sites,
                cell_matrix,
                context.scene.cgn_connectivity_pairs,
            )
        except ValueError as exc:
            operator.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if cell_instances is None:
            cell_instances = [
                value for site_index in range(len(sites)) for value in (site_index, 0, 0, 0)
            ]
        cell_atom_count = len(cell_instances) // 4

        seen = set()
        new_instances = []
        for tx in range(repeats[0]):
            for ty in range(repeats[1]):
                for tz in range(repeats[2]):
                    for offset in range(0, len(cell_instances), 4):
                        key = (
                            cell_instances[offset],
                            cell_instances[offset + 1] + tx,
                            cell_instances[offset + 2] + ty,
                            cell_instances[offset + 3] + tz,
                        )
                        if key in seen:
                            continue
                        seen.add(key)
                        if len(seen) > _MAX_FILL_ATOMS:
                            operator.report(
                                {"ERROR"},
                                f"This fill would create more than "
                                f"{_MAX_FILL_ATOMS} atoms; reduce the repeats.",
                            )
                            return {"CANCELLED"}
                        new_instances.extend(key)

        # Extend P1 cell instances to [0, 1] range so atoms on cell boundaries
        # appear on all faces/corners for periodic frameworks (diamond, MOFs).
        # Scheme: [0,1)[0,1)[0,1]...[0,1] along each axis; seen() prevents
        # duplicates at shared internal faces.
        # For molecular structures the unwrapper already completes molecules by
        # moving fragments, so boundary extension would only create duplicate
        # (extra) molecules - skip it.
        _NONMETAL_EXT = {
            "C",
            "H",
            "N",
            "O",
            "F",
            "P",
            "S",
            "CL",
            "B",
            "SI",
            "BR",
            "I",
            "HE",
            "NE",
            "AR",
            "KR",
            "XE",
            "RN",
        }
        _elems_ext = {str(s.get("element", "X")).upper() for s in sites}
        _is_molecular_ext = ("C" in _elems_ext) and (
            ("H" in _elems_ext) or any(e not in _NONMETAL_EXT for e in _elems_ext)
        )
        pack_repeats = repeats if mode == "PACK" else None
        if not _is_molecular_ext:
            try:
                new_instances = _extend_cell_boundary_instances(
                    sites,
                    new_instances,
                    pack_repeats=pack_repeats,
                    max_instances=_MAX_FILL_ATOMS,
                )
            except ValueError as exc:
                operator.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
        # The raise above stops the extension mid-loop; this final check keeps
        # the guarantee explicit for callers that pass no max_instances.
        if len(new_instances) // 4 > _MAX_FILL_ATOMS:
            operator.report(
                {"ERROR"},
                f"This fill would create more than {_MAX_FILL_ATOMS} atoms; reduce the repeats.",
            )
            return {"CANCELLED"}
        cell_atom_count = len(new_instances) // 4

    # Fill ASU redraws the base site set, so its atoms keep the plain site
    # label.  A completed cell or packed cells are all symmetry images of base
    # sites, so every atom is labelled with its generating symmetry position
    # like a grown atom (stored sites without the per-site operator fall back
    # to the plain label inside _materialize_atoms).
    label_initial = len(new_instances) // 4 if mode == "ASU" else 0
    atoms = _materialize_atoms(
        sites,
        cell_matrix,
        new_instances,
        label_initial,
    )
    if not atoms:
        operator.report({"ERROR"}, "The fill produced no atoms.")
        return {"CANCELLED"}
    snapshot = _snapshot_structure_state(root, context.scene.cgn_connectivity_pairs)
    try:
        _rebuild_atom_objects(root, atoms)
        _update_growth_selection(root, atoms, [])
        # A fill replaces the displayed atom set and builds no bonds: the old
        # ones no longer describe the structure, so they are dropped rather
        # than rebuilt (bonds reappear through grow, Create Polyhedra or a
        # model change).  Polyhedra are dropped too, since their centre
        # indices refer to the pre-fill atom list.
        _clear_polyhedra(root)
        _clear_bonds(root)
        _apply_unit_cell_settings(context.scene)
    except Exception as exc:
        traceback.print_exc()
        # A mid-rebuild failure must not leave the displayed atoms inconsistent
        # with the stored data: restore the pre-operation state atomically.
        _rollback_structure_state(
            root, snapshot, context.scene, context.scene.cgn_connectivity_pairs
        )
        operator.report({"ERROR"}, str(exc))
        return {"CANCELLED"}

    _set_instances(root, new_instances)
    # The ASU redraw is the base site set again (plain labels).  Completed
    # cells are all symmetry images of base sites, so their stored initial
    # count is 0: any later read (the hover-label overlay goes through
    # _structure_atoms with this stored count) keeps the generating symmetry
    # position labels too.
    root["cgn_initial_count"] = len(atoms) if mode == "ASU" else 0
    root["cgn_fill_mode"] = mode
    if mode != "ASU":
        root["cgn_cell_atoms"] = cell_atom_count
    if mode == "PACK":
        root["cgn_fill_repeats"] = json.dumps(list(repeats))
    root["cgn_growth_shells"] = 0
    operator.report({"INFO"}, f"Filled {len(atoms)} atoms ({description}).")
    return {"FINISHED"}


def _default_connectivity_pairs(scene, atoms, root=None):
    """Repopulate ``scene.cgn_connectivity_pairs`` with the default windows for
    the elements present in ``atoms``.

    When *root* is the structure collection it may carry the chemistry the
    import persisted (``cgn_atom_charges``, ``cgn_ionic_radii``,
    ``cgn_metal_elements``), which makes the reset reproduce the exact
    import-time windows for ionic cation-anion pairs.  Without a root (or with
    a root that predates those props) the covalent-radius defaults are used,
    exactly as import computes for the common case.
    """
    charges = {}
    ionic = {}
    metals = set()
    if root is not None:
        try:
            charges = {
                str(key).upper(): float(value)
                for key, value in json.loads(root.get("cgn_atom_charges", "{}")).items()
            }
            ionic = {
                str(key).upper(): float(value)
                for key, value in json.loads(root.get("cgn_ionic_radii", "{}")).items()
            }
            metals = {
                str(element).upper() for element in json.loads(root.get("cgn_metal_elements", "[]"))
            }
        except (TypeError, ValueError):
            charges, ionic, metals = {}, {}, set()
    scene.cgn_connectivity_pairs.clear()
    # Restore a window for every element the structure was imported with, not
    # just the ones still displayed: deleting atoms must not drop a pair's
    # min/max from the list.  The P1 site table keeps the full element set even
    # after instances are deleted, so prefer it and fall back to the displayed
    # atoms only when it is unavailable (legacy structure).
    source_atoms = atoms
    if root is not None:
        try:
            site_atoms = json.loads(root.get("cgn_sites", "") or "[]")
        except (TypeError, ValueError):
            site_atoms = []
        if site_atoms:
            source_atoms = site_atoms
    elements = sorted({str(a.get("element", "X")).upper() for a in source_atoms})
    radii = {}
    for atom in source_atoms:
        element = str(atom.get("element", "X")).upper()
        radii[element] = float(atom.get("covalent_radius", 0.75))
    # A one-element structure that is a metal is an elemental metal: its
    # close-packed contacts are bonds and must keep the wide window.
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
