"""The JSON state tables, their parsed cache and the P1 pool."""

import json
import math

from ..backends import _gemmi_worker
from ..constants import _DEFAULT_VDW_RADIUS, _LEGACY_STRUCTURE_ERROR
from .unit_cell import _stored_cell_matrix

_STRUCTURE_CACHE = None


def _materialize_atoms(sites, cell_matrix, instances, initial_count=0):
    """Expand the site table and instance quadruples into atom dictionaries.

    An instance is (site index, tx, ty, tz): the atom sits at the site's
    fractional position translated by that integer cell offset. Atom order
    follows the instance order, so selection indices stay valid. Only the
    atoms actually needed are built; nothing full-size is stored.
    """
    atoms = []
    count = len(instances) - len(instances) % 4
    symmetry_triplet = None
    for index, offset in enumerate(range(0, count, 4)):
        site_index = int(instances[offset])
        if not 0 <= site_index < len(sites):
            continue
        site = sites[site_index]
        translation = (
            int(instances[offset + 1]),
            int(instances[offset + 2]),
            int(instances[offset + 3]),
        )
        frac = [float(site["frac"][axis]) + translation[axis] for axis in range(3)]
        cart = [
            frac[0] * cell_matrix[axis]
            + frac[1] * cell_matrix[3 + axis]
            + frac[2] * cell_matrix[6 + axis]
            for axis in range(3)
        ]
        atom = dict(site)
        atom.update(
            {
                "frac": frac,
                "cart": cart,
                "p1_index": site_index,
                "growth_translation": list(translation),
            }
        )
        if index >= initial_count:
            # A grown atom is labelled with its generating symmetry position,
            # e.g. "C1(x+1, y-1/2, -z+3)": the operator stored per site at
            # import, with the growth translation folded into its lattice
            # term.  Older stored structures carry no per-site operator and
            # keep the plain label.
            source = site.get("source_label", site.get("label", "X"))
            rotation = site.get("rotation")
            base_tran = site.get("translation")
            if (
                isinstance(rotation, list)
                and len(rotation) == 3
                and all(isinstance(row, list) and len(row) == 3 for row in rotation)
                and isinstance(base_tran, list)
                and len(base_tran) == 3
            ):
                if symmetry_triplet is None:
                    symmetry_triplet = _gemmi_worker()._symmetry_triplet
                grown_tran = [
                    int(base_tran[axis]) + 24 * int(translation[axis]) for axis in range(3)
                ]
                triplet = symmetry_triplet(rotation, grown_tran)
                if triplet is not None:
                    atom["label"] = f"{source}({triplet.replace(',', ', ')})"
        atoms.append(atom)
    return atoms


def _structure_cache_key(root):
    """Identity + revision key for the parsed-tables cache.

    ``cgn_revision`` is bumped by every operation that rewrites the stored
    tables, so a matching key means the cached sites/instances/atoms are already
    current and the JSON blobs need not be parsed again.
    """
    return (root.get("cgn_instance_id", root.name), int(root.get("cgn_revision", 0)))


def _bump_structure_revision(root):
    """Mark the stored structure tables as changed for the cache."""
    root["cgn_revision"] = int(root.get("cgn_revision", 0)) + 1


def _structure_tables(root):
    """Return (sites, instances, cell_matrix, initial_count) for a structure.

    The parsed tables are cached per (structure id, revision).  Delete, grow,
    fill and the polyhedron paths call this several times per operation, and
    re-running ``json.loads`` over the full instance table each time dominated
    the cost on large CIFs (e.g. ``Nano.cif``).  The returned lists are
    shared with the cache: callers must not mutate them (copy first if needed).
    """
    global _STRUCTURE_CACHE
    key = _structure_cache_key(root)
    cached = _STRUCTURE_CACHE
    if cached is not None and cached["key"] == key:
        return (
            cached["sites"],
            cached["instances"],
            cached["cell_matrix"],
            cached["initial_count"],
        )
    sites_json = root.get("cgn_sites", "")
    instances_json = root.get("cgn_instances", "")
    matrix_json = root.get("cgn_cell_matrix", "")
    if not sites_json or not instances_json or not matrix_json:
        raise ValueError(_LEGACY_STRUCTURE_ERROR)
    sites = json.loads(sites_json)
    instances = json.loads(instances_json)
    cell_matrix = json.loads(matrix_json)
    if len(cell_matrix) != 9:
        raise ValueError("The stored unit-cell matrix is invalid.")
    initial_count = int(root.get("cgn_initial_count", 0))
    _STRUCTURE_CACHE = {
        "key": key,
        "sites": sites,
        "instances": instances,
        "cell_matrix": cell_matrix,
        "initial_count": initial_count,
        "atoms": None,
    }
    return sites, instances, cell_matrix, initial_count


def _structure_atoms(root):
    """Return the materialized atom list, cached per (structure id, revision)."""
    global _STRUCTURE_CACHE
    key = _structure_cache_key(root)
    cached = _STRUCTURE_CACHE
    if cached is not None and cached["key"] == key and cached["atoms"] is not None:
        return cached["atoms"]
    sites, instances, cell_matrix, initial_count = _structure_tables(root)
    atoms = _materialize_atoms(sites, cell_matrix, instances, initial_count)
    if _STRUCTURE_CACHE is not None and _STRUCTURE_CACHE["key"] == key:
        _STRUCTURE_CACHE["atoms"] = atoms
    return atoms


def _structure_atom_count(root):
    """Number of atom instances, read from the cached scalar when available.

    Panel draws call this on every redraw, so avoid json.loads on the whole
    instance table: ``cgn_atom_count`` is written alongside ``cgn_instances``
    by :func:`_set_instances`. Structures stored before that scalar existed fall
    back to counting the JSON once.
    """
    count = root.get("cgn_atom_count")
    if count is not None:
        return int(count)
    instances_json = root.get("cgn_instances", "")
    if not instances_json:
        return 0
    return len(json.loads(instances_json)) // 4


def _set_instances(root, instances):
    """Store the instance table and its derived atom count in one place.

    Bumping ``cgn_revision`` invalidates the parsed-tables cache so the next
    read re-parses only when the underlying data actually changed.
    """
    root["cgn_instances"] = json.dumps(instances)
    root["cgn_atom_count"] = len(instances) // 4
    _bump_structure_revision(root)


def _p1_pool(root):
    """P1 site list as atom dicts (cart in Angstrom), for coordination search."""
    try:
        sites = json.loads(root.get("cgn_sites", "[]"))
    except (TypeError, ValueError):
        return [], []
    cell_matrix = _stored_cell_matrix(root)
    if not cell_matrix:
        return [], []
    pool = []
    for site in sites:
        try:
            frac = [float(value) for value in site["frac"]]
        except (TypeError, ValueError, KeyError):
            continue
        cart = [
            frac[0] * cell_matrix[axis]
            + frac[1] * cell_matrix[3 + axis]
            + frac[2] * cell_matrix[6 + axis]
            for axis in range(3)
        ]
        pool.append(
            {
                "element": str(site.get("element", "X")).upper(),
                "frac": frac,
                "cart": cart,
                "covalent_radius": float(site.get("covalent_radius", 0.0))
                or _DEFAULT_VDW_RADIUS * 0.5,
                "index": len(pool),
            }
        )
    return pool, cell_matrix


def _gemmi_cell(cell_matrix):
    """gemmi.UnitCell built from the column-major orthogonalized cell matrix.

    The matrix holds the cell vectors as COLUMNS (that is how ``_p1_pool`` and
    the worker read it), so a is ``(m0, m1, m2)``.  Reading it row-wise instead
    gives a sheared cell for every triclinic structure (Ag2Cr2O7:
    a/b/c = 7.004/7.520/6.072 instead of 6.968/7.148/6.544), which produced
    wrong coordination spheres there.
    """
    worker = _gemmi_worker()
    a_vec = (cell_matrix[0], cell_matrix[1], cell_matrix[2])
    b_vec = (cell_matrix[3], cell_matrix[4], cell_matrix[5])
    c_vec = (cell_matrix[6], cell_matrix[7], cell_matrix[8])

    def _vec_len(v):
        return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])

    def _vec_angle(u, v):
        lu = _vec_len(u)
        lv = _vec_len(v)
        if lu <= 1e-12 or lv <= 1e-12:
            return 90.0
        dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
        return math.degrees(math.acos(max(-1.0, min(1.0, dot / (lu * lv)))))

    return worker.gemmi.UnitCell(
        _vec_len(a_vec),
        _vec_len(b_vec),
        _vec_len(c_vec),
        _vec_angle(b_vec, c_vec),
        _vec_angle(a_vec, c_vec),
        _vec_angle(a_vec, b_vec),
    )


def _clear_structure_cache():
    """Drop the parsed sites/instances/atoms cache."""
    global _STRUCTURE_CACHE
    _STRUCTURE_CACHE = None
