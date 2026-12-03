"""Coordination-sphere search around a candidate centre."""

import json
import math

from ...backends import _gemmi_worker
from ...constants import _POLY_MIN_LIGANDS, _POLY_ROLE_ROLES, _display_point
from ..connectivity import _bond_point_key, _enabled_pair_windows, _pair_key
from ..tables import _gemmi_cell, _p1_pool, _structure_cache_key


class _PolyhedronSearch:
    """Coordination search for one structure revision, shared by every pass.

    The eligibility scan (``_cached_polyhedron_elements``) and the build pass
    (``_build_polyhedra_objects``) ask for the same ligand lists, so one gemmi
    ``NeighborSearch`` is built per revision, ligand lists are memoised per
    (element, centre position), and only the atoms gemmi reports near a centre
    are asked for exact periodic images.  Before this, every centre rebuilt its
    own ``gemmi.UnitCell`` and rescanned every P1 site in Python.
    """

    def __init__(self, pool, cell_matrix):
        self.pool = pool
        self.cell_matrix = cell_matrix
        self.windows = {}
        self.windows_key = ()
        self.radius = 0.0
        self._reach = {}
        self.cell = None
        self._index = None
        self._ligands = {}
        self._eligible = None
        if pool and cell_matrix:
            try:
                self.cell = _gemmi_cell(cell_matrix)
            except Exception:
                self.cell = None

    def update_windows(self, windows):
        """Adopt the enabled windows; drops the memo only if they changed."""
        key = tuple(sorted(windows.items()))
        if key == self.windows_key:
            return
        self.windows_key = key
        self.windows = dict(windows)
        # Widest window involving each element: a ligand of a centre can never
        # be further away, so the spatial index query can stop there.
        reach = {}
        for (element_a, element_b), (_minimum, maximum) in windows.items():
            reach[element_a] = max(reach.get(element_a, 0.0), maximum)
            reach[element_b] = max(reach.get(element_b, 0.0), maximum)
        self._reach = reach
        self.radius = max(reach.values(), default=0.0)
        self._index = None
        self._ligands.clear()
        self._eligible = None

    def _neighbor_index(self):
        """gemmi ``NeighborSearch`` over the P1 pool, built once per revision.

        Returns ``(search, structure, query)`` or ``None`` when no index can be
        built (no cell, no window, or a gemmi error), in which case the caller
        scans the whole pool.  The structure must outlive the search, and the
        query site is reused for every centre.
        """
        if self._index is not None:
            return self._index or None
        if self.cell is None or self.radius <= 0.0:
            self._index = ()
            return None
        worker = _gemmi_worker()
        gemmi = worker.gemmi
        structure = gemmi.SmallStructure()
        structure.cell = self.cell
        sites = []
        for atom in self.pool:
            site = gemmi.SmallStructure.Site()
            frac = atom["frac"]
            site.fract = gemmi.Fractional(frac[0], frac[1], frac[2])
            site.label = str(atom["index"])
            sites.append(site)
        structure.sites = sites
        try:
            search = gemmi.NeighborSearch(structure, self.radius + 1e-4)
            for position, site in enumerate(structure.sites):
                search.add_site(site, position)
        except Exception:
            self._index = ()
            return None
        self._index = (search, structure, gemmi.SmallStructure.Site())
        return self._index

    def eligible_elements(self):
        """Elements with at least one site carrying enough ligands."""
        if self._eligible is None:
            eligible = set()
            elements = {site["element"] for site in self.pool}
            for site in self.pool:
                element = site["element"]
                if element in eligible:
                    continue
                ligands = self.ligands(site["cart"], element, limit=_POLY_MIN_LIGANDS)
                if len(ligands) >= _POLY_MIN_LIGANDS:
                    eligible.add(element)
                    if len(eligible) == len(elements):
                        break
            self._eligible = sorted(eligible)
        return self._eligible

    def ligands(self, center_cart, center_element, limit=None):
        """Ligand display positions for one centre, including periodic images.

        ``limit`` stops the scan once that many ligands are found, for callers
        that only ask "is this centre eligible?"; such a partial answer is not
        memoised, so a later full request recomputes it.
        """
        if self.cell is None or not self.windows:
            return ()
        key = (
            center_element,
            round(float(center_cart[0]), 6),
            round(float(center_cart[1]), 6),
            round(float(center_cart[2]), 6),
        )
        cached = self._ligands.get(key)
        if cached is not None:
            return cached
        ligands = self._search(center_cart, center_element, limit)
        if limit is None or len(ligands) < limit:
            self._ligands[key] = ligands
        return ligands

    def _search(self, center_cart, center_element, limit):
        reach = self._reach.get(center_element)
        if reach is None:
            return ()
        worker = _gemmi_worker()
        cell = self.cell
        center_frac = cell.fractionalize(worker.gemmi.Position(*center_cart))
        index = self._neighbor_index()
        if index is None:
            candidates = range(len(self.pool))
        else:
            search, _structure, query = index
            query.fract = center_frac
            candidates = sorted(
                {mark.atom_idx for mark in search.find_site_neighbors(query, 0.0, reach)}
            )
        ligands = []
        seen = set()
        for position in candidates:
            atom = self.pool[position]
            bounds = self.windows.get(_pair_key(center_element, atom["element"]))
            if bounds is None:
                continue
            minimum, maximum = bounds
            if maximum <= 0.0:
                continue
            pj = atom["frac"]
            site_index = atom["index"]
            pj_gemmi = worker.gemmi.Fractional(pj[0], pj[1], pj[2])
            for im in cell.find_nearest_pbc_images(center_frac, maximum, pj_gemmi, 0):
                f_img = cell.fract_image(im, pj_gemmi)
                tx = int(round(f_img.x - pj[0]))
                ty = int(round(f_img.y - pj[1]))
                tz = int(round(f_img.z - pj[2]))
                c_img = cell.orthogonalize(f_img)
                delta = (
                    center_cart[0] - c_img.x,
                    center_cart[1] - c_img.y,
                    center_cart[2] - c_img.z,
                )
                d2 = delta[0] ** 2 + delta[1] ** 2 + delta[2] ** 2
                if d2 <= 1e-12:
                    continue
                distance = math.sqrt(d2)
                if distance < minimum or distance > maximum:
                    continue
                pos = _display_point(c_img)
                key = tuple(round(v, 6) for v in pos)
                if key in seen:
                    continue
                seen.add(key)
                ligands.append((pos, site_index, (tx, ty, tz)))
                if limit is not None and len(ligands) >= limit:
                    break
            if limit is not None and len(ligands) >= limit:
                break
        return tuple(ligands)


_POLY_SEARCH_CACHE = None


def _polyhedron_search(root, scene):
    """The shared ligand search for this structure revision and scene."""
    global _POLY_SEARCH_CACHE
    if root is None or not root.get("cgn_sites"):
        return None
    key = _structure_cache_key(root)
    cached = _POLY_SEARCH_CACHE
    if cached is not None and cached[0] == key:
        search = cached[1]
    else:
        pool, cell_matrix = _p1_pool(root)
        if not pool:
            return None
        search = _PolyhedronSearch(pool, cell_matrix)
        _POLY_SEARCH_CACHE = (key, search)
    search.update_windows(_enabled_pair_windows(scene.cgn_connectivity_pairs))
    return search


def _polyhedron_centre_keys(root, atoms):
    """Keys of every displayed polyhedron centre image, in display space.

    ``cgn_poly_centers`` stores atom indices, so the keys are resolved against
    the *current* atom list: they follow grow (appended atoms keep their
    indices), delete (``_remap_polyhedra`` rebuilds with fresh indices) and
    fill (polyhedra are cleared).  Only polyhedra that are actually displayed
    contribute, so "Create from Selected" subsets mask only their own spokes.
    """
    keys = set()
    if root is None:
        return keys
    for obj in root.objects:
        if obj.get("cgn_role") not in _POLY_ROLE_ROLES:
            continue
        try:
            centers = json.loads(obj.get("cgn_poly_centers", "[]"))
        except (TypeError, ValueError):
            continue
        for index in centers:
            try:
                index = int(index)
            except (TypeError, ValueError):
                continue
            if 0 <= index < len(atoms):
                keys.add(_bond_point_key(_display_point(atoms[index]["cart"])))
    return keys


def _cached_polyhedron_elements(root, scene):
    """Eligible center elements based on P1 sites + periodic images.

    Backed by the structure's shared ligand search, so a panel redraw asks the
    memoised ligand lists rather than rescanning every site.
    """
    search = _polyhedron_search(root, scene)
    if search is None:
        return []
    return search.eligible_elements()


def _clear_polyhedron_cache():
    """Drop the cached coordination search for one structure revision."""
    global _POLY_SEARCH_CACHE
    _POLY_SEARCH_CACHE = None
