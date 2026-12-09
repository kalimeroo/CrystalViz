"""Passive hover-atom labels drawn with the 3D cursor.

The "Display labels" checkbox in the sidebar panel (scene boolean
``cgn_display_labels``) drives a single ``WindowManager.draw_cursor_add``
handler.  The handler is called every time the VIEW_3D window region's cursor
is drawn, so it tracks the mouse without a modal operator: autosave keeps
running and the grow/delete selection modals stay untouched.

Each draw resolves the mouse position to a region-relative point from the
window-space coordinates, re-uses the structure's world-space atom points from
a small cache (keyed on the structure identity + world transform + COG offset
— the camera-independent part), and projects them against the *live*
`context.region_data.perspective_matrix` of the region Blender is actually
drawing for the cursor, so a viewport move can never reuse a stale camera.
``_click_candidate`` then picks the frontmost visible atom within a pixel
radius, and that atom's label (already stored on grown instances, or the
site's source label for the initial import) is drawn next to the cursor with
``blf`` over a translucent quad.

The picking core (``_hover_text``) is pure NumPy and unit-testable headless.
"""

import json
import math

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from .blender.collections import _active_root
from .blender.objects import _structure_origin_offset_display, _structure_world_matrix
from .constants import _DISPLAY_SCALE, _display_point
from .structure import bonds as _bonds
from .structure.connectivity import _bond_point_key
from .structure.model import _hide_polyhedron_bonds, _show_hydrogens
from .structure.polyhedra.search import _polyhedron_centre_keys
from .structure.selection import _click_candidate, _project_points, _visible_atom_mask
from .structure.tables import _structure_atoms, _structure_cache_key
from .structure.unit_cell import _stored_cell_matrix

_HOVER_MAX_PIXEL_DISTANCE = 20.0
_BOND_HOVER_MAX_PIXEL_DISTANCE = 12.0
_LABELS_FONT_SIZE = 14
_LABELS_PADDING = 6.0
_LABELS_CURSOR_OFFSET = 14.0
_LABELS_BG_COLOR = (0.04, 0.04, 0.06, 0.62)
_LABELS_TEXT_COLOR = (1.0, 1.0, 1.0, 1.0)

# Runtime state: the registered draw-cursor handle and the world-coords cache.
# These are rebound at runtime and deliberately never re-exported on the
# facade (see the MUTABLE set in tests/test_package_layout.py).
_LABELS_HANDLE = None
_LABELS_CACHE = {}


def _atom_label(atom):
    """User-facing label of one atom dict, for the hover overlay."""
    return str(atom.get("label") or atom.get("source_label") or atom.get("element", "X"))


def _atom_bond_name(atom):
    """Plain atom name for a bond readout, without the symmetry code.

    The hover atom label of a grown atom is ``Na2(x+1, y, z)``, but a bond
    readout wants the bare ``Na2``: ``source_label`` always holds the plain
    site label for structures stored after the per-site operator existed.
    Older sites carry no ``source_label``, so strip any trailing ``(…)``
    triplet from ``label`` (returning it unstripped when there is none) and
    fall back to the element symbol.
    """
    text = str(atom.get("source_label") or "")
    if not text:
        text = str(atom.get("label") or "")
        if text.endswith(")") and "(" in text:
            text = text[: text.index("(")]
    return text or str(atom.get("element", "X"))


def _stored_bond_esds(root):
    """Published ``_geom_bond`` standard uncertainties of a structure.

    The import operator persists the worker's ``bond_esds`` rows as
    ``cgn_bond_esds``: ``[[label_a, label_b, [[distance, esd], ...]], ...]``
    keyed by the plain atom labels.  Reloaded as
    ``{sorted label pair: [(distance, esd), ...]}`` for the bond readout; an
    older structure without the property yields ``{}`` and the labels fall
    back to the propagated per-site esd, or no esd at all.
    """
    bond_esds = {}
    raw = root.get("cgn_bond_esds", "")
    if not raw:
        return bond_esds
    try:
        rows = json.loads(raw)
    except (TypeError, ValueError):
        return bond_esds
    for label_a, label_b, entries in rows:
        key = tuple(sorted((str(label_a).strip(), str(label_b).strip())))
        parsed = []
        for distance, esd in entries:
            try:
                parsed.append((float(distance), float(esd)))
            except (TypeError, ValueError):
                continue
        if parsed:
            bond_esds[key] = parsed
    return bond_esds


def _pair_bond_esd(bond_esds, name_a, name_b, length):
    """Published standard uncertainty of one bond, or ``None``.

    Rows are keyed by the sorted plain label pair; when a pair carries more
    than one row (two symmetry-distinct bonds between the same sites) the
    row whose published distance lies nearest the drawn *length* is the one
    being hovered — the two distances differ beyond their esds in practice.
    """
    names = tuple(sorted((str(name_a).strip(), str(name_b).strip())))
    rows = bond_esds.get(names)
    if not rows:
        return None
    return min(rows, key=lambda entry: abs(entry[0] - length))[1]


def _hover_text(
    origin,
    atoms,
    coords,
    matrix,
    width,
    height,
    visible=None,
    max_distance=_HOVER_MAX_PIXEL_DISTANCE,
    project=_project_points,
):
    """Return the label of the frontmost visible atom near *origin*, or None.

    Pure projection/pick core: *coords* are the display-space homogeneous
    points, *matrix* the view-projection matrix, *width*/*height* the region
    size in pixels and *visible* an optional boolean mask aligned with
    *atoms* (hidden elements are never picked).  *project* mirrors the
    point-projection step so the hot path can substitute its cache.
    """
    indices, points, depths = project(coords, matrix, width, height)
    if len(indices) == 0:
        return None
    mask = np.ones(len(indices), dtype=bool) if visible is None else np.asarray(visible)[indices]
    candidate = _click_candidate(indices, points, depths, mask, origin, max_distance)
    if candidate is None:
        return None
    return _atom_label(atoms[candidate])


def _format_length_with_esd(value, esd=None):
    """IUCr-bond-length number: ``1.430(3)``, or ``1.430`` without an esd.

    The esd is written to two significant figures while its leading mantissa
    stays below 1.5 (``12`` in ``1.4328(12)``), one figure otherwise, and the
    value is rounded so its last digit sits on the same decimal place as the
    esd's last digit (``decimals = exponent - sigfigs + 1``).  A missing or
    non-positive *esd* yields the bare length at three decimals, which is what
    the hover shows when the CIF publishes no per-site positional esds.
    """
    value = float(value)
    if not math.isfinite(value):
        value = 0.0
    if esd is None:
        return f"{value:.3f}"
    try:
        esd = float(esd)
    except (TypeError, ValueError):
        return f"{value:.3f}"
    if not math.isfinite(esd) or esd <= 0.0:
        return f"{value:.3f}"
    exponent = math.floor(math.log10(esd))
    mantissa = esd / (10.0**exponent)
    sig_figs = 2 if mantissa < 1.5 else 1
    # The esd is written in units of the value's last decimal place:
    # ``1.430(3)`` (esd 0.003) has one digit at 10⁻³, ``1.4328(12)`` (esd
    # 0.0012) two digits straddling 10⁻³..10⁻⁴.
    decimals = -exponent + sig_figs - 1
    esd_digits = int(round(esd * (10.0**decimals)))
    return f"{value:.{decimals}f}({esd_digits})"


def _bond_label_text(value, esd=None, name_a=None, name_b=None):
    """Hover label of one bond: ``C2–O1 1.430(3) Å``, or the bare ``1.430 Å``.

    The end names are the plain atom labels — numbers included, no symmetry
    code: the endpoints are snapped onto atoms, so a grown atom whose hover
    label is ``Na2(x+1, y, z)`` reads as ``Na2`` here.  The names are sorted,
    so a segment drawn either way (or read back from a mesh edge in arbitrary
    order) names the bond the same.  With fewer than two names known the
    prefix is dropped and only the length (with or without its esd) is shown.
    """
    names = sorted(name.strip() for name in (name_a, name_b) if name and name.strip())
    text = _format_length_with_esd(value, esd)
    if len(names) == 2:
        return f"{'–'.join(names)} {text} Å"
    return f"{text} Å"


def _matrix_key(matrix):
    """Hashable fingerprint of a 4x4 matrix (or None)."""
    return None if matrix is None else tuple(matrix)


def _labels_world_coords(root, atoms):
    """Cached homogeneous display-space points for the pick.

    The cache follows the selection modal's projection coordinates: each atom
    is re-homed by the origin offset and world-transformed by the structure
    root Empty.  The key covers the structure identity/revision, the Empty's
    current matrix and the offset, so a rebuild or a user transform recomputes
    the points while idle draws reuse them.  The projection itself is never
    cached: it depends on the camera, whose matrix is only refreshed by a
    real 3D-view update, so a cached projection can outlive a viewport move
    (a stale camera picks neighbour atoms under the cursor).
    """
    matrix = _structure_world_matrix(root)
    offset = _structure_origin_offset_display(root)
    key = (
        _structure_cache_key(root),
        _matrix_key(matrix),
        None if offset is None else tuple(offset),
    )
    cached = _LABELS_CACHE.get("coords")
    if cached is not None and cached[0] == key:
        return cached[1], key
    projected = []
    for atom in atoms:
        point = Vector(_display_point(atom["cart"]))
        if offset is not None:
            point -= Vector(offset)
        if matrix is not None:
            point = matrix @ point
        projected.append((point[0], point[1], point[2], 1.0))
    coords = np.asarray(projected, dtype=np.float64).reshape((-1, 4))
    _LABELS_CACHE["coords"] = (key, coords)
    return coords, key


def _bond_measurement_batch(frac_a, frac_b, esd_a, esd_b, cell_matrix):
    """Vectorised lengths and esds (Å) of a batch of bonds.

    Mirrors the scalar ``_bond_length_esd`` propagation in gemmi_worker
    exactly: ``d = |M · Δr|`` for the length (``M`` the column-major cell
    matrix) and, treating the three fractional axes of the two sites as
    uncorrelated, ``var(d) = Σ_i ((MᵀM Δr)_i / d)² · (σA_i² + σB_i²)``.
    Computed cheaply as ``g = Mᵀ(M Δr)`` — the running cartesian vector
    rotated back through the same columns that produced it.

    ``frac_a``/``frac_b`` are (N, 3) fractional arrays, ``esd_a``/``esd_b``
    the matching per-axis positional esds ((N, 3), NaN where a site carries
    none) and ``cell_matrix`` the 9-float, column-major cell matrix.  Returns
    ``(lengths, esds)``: the lengths array is exact, the esds array holds a
    NaN wherever either endpoint's esd row is missing.
    """
    m = np.asarray(cell_matrix, dtype=np.float64).reshape((3, 3))
    delta = np.asarray(frac_b, dtype=np.float64) - np.asarray(frac_a, dtype=np.float64)
    cart = delta @ m
    length = np.sqrt(np.einsum("ij,ij->i", cart, cart))
    safe = np.maximum(length, 1e-12)
    gradient = (cart @ m.T) / safe[:, None]
    variance = np.einsum(
        "ij,ij->i",
        gradient * gradient,
        np.asarray(esd_a, dtype=np.float64) ** 2 + np.asarray(esd_b, dtype=np.float64) ** 2,
    )
    return length, np.sqrt(variance)


def _bond_world_point(cart, matrix, offset):
    """Structure-frame cart point → display-space world point (Empty frame).

    The same re-home + Empty transform ``_labels_world_coords`` applies to
    atoms: display units, offset subtracted first, then the root Empty's
    matrix — so bond hovers and atom hovers share one frame.
    """
    point = Vector(_display_point(cart))
    if offset is not None:
        point = point - Vector(offset)
    if matrix is not None:
        point = matrix @ point
    return point


def _labels_bond_coords(root, atoms):
    """Cached display-world bond segments with their precomputed labels.

    Everything frame-independent happens here once per key change: the drawn
    segments are filtered to what is actually on screen (hydrogens toggle,
    polyhedron spokes), each bond is named from its snapped atom pair (length
    plus an esd — the published ``_geom_bond`` s.u. for that pair when the CIF
    reports one, otherwise the positional-esd propagation, computed in
    one NumPy batch), and the endpoints are transformed into the structure
    Empty's frame.  The per-draw hover pass only projects these cached
    endpoints and picks the closest bond — the camera-dependent work in the
    draw callback never touches this cache.

    The key covers the structure identity/revision, the Empty transform and
    the two scene booleans that filter the segments, so a rebuild, a user
    transform or a visibility toggle recomputes while idle draws reuse it.
    The bond geometry itself is pinned through the spatial cache's identity:
    ``_BOND_SPATIAL_CACHE`` is replaced by every full bond build and nulled
    by ``_clear_bonds``, while grow-with-no-new-atoms, model changes and
    bond-style rebuilds rewrite the bond objects without bumping the
    structure revision — so without that fingerprint a fill's ``[]`` (bonds
    legitimately cleared) could be served for the freshly drawn bonds of a
    regrow, and bond hovers would only come back after re-toggling the
    labels checkbox.
    """
    matrix = _structure_world_matrix(root)
    offset = _structure_origin_offset_display(root)
    root_id = root.get("cgn_instance_id", root.name)
    spatial = _bonds._BOND_SPATIAL_CACHE
    bonds_fingerprint = (
        None if spatial is None or spatial.get("root_id") != root_id else id(spatial)
    )
    key = (
        _structure_cache_key(root),
        _matrix_key(matrix),
        None if offset is None else tuple(offset),
        _show_hydrogens(),
        _hide_polyhedron_bonds(),
        bonds_fingerprint,
    )
    cached = _LABELS_CACHE.get("bond_coords")
    if cached is not None and cached[0] == key:
        return cached[1]
    segments = _hover_segments(root, atoms)
    cell_matrix = _stored_cell_matrix(root)
    bond_esds = _stored_bond_esds(root)
    atom_by_key = {_bond_point_key(atom["cart"]): atom for atom in atoms}
    # Snapped bonds — both endpoints on atoms with fractional coordinates and a
    # cell matrix — get the exact length and the propagated positional esd.
    snapped = []
    for index, (a, b, _element_a, _element_b) in enumerate(segments):
        atom_a = atom_by_key.get(_bond_point_key(a))
        atom_b = atom_by_key.get(_bond_point_key(b))
        if (
            cell_matrix is not None
            and atom_a is not None
            and atom_b is not None
            and atom_a.get("frac") is not None
            and atom_b.get("frac") is not None
        ):
            snapped.append(index)
    lengths = {}
    esds = {}
    if snapped:
        rows_a = [atom_by_key[_bond_point_key(segments[i][0])] for i in snapped]
        rows_b = [atom_by_key[_bond_point_key(segments[i][1])] for i in snapped]
        frac_a = np.asarray([atom["frac"] for atom in rows_a], dtype=np.float64)
        frac_b = np.asarray([atom["frac"] for atom in rows_b], dtype=np.float64)
        sigma_a = np.asarray(
            [atom.get("frac_esd") or [np.nan, np.nan, np.nan] for atom in rows_a],
            dtype=np.float64,
        )
        sigma_b = np.asarray(
            [atom.get("frac_esd") or [np.nan, np.nan, np.nan] for atom in rows_b],
            dtype=np.float64,
        )
        batch_lengths, batch_esds = _bond_measurement_batch(
            frac_a, frac_b, sigma_a, sigma_b, cell_matrix
        )
        for position, index in enumerate(snapped):
            lengths[index] = float(batch_lengths[position])
            esd_value = float(batch_esds[position])
            esds[index] = esd_value if math.isfinite(esd_value) else None
    transformed = []
    for index, (a, b, element_a, element_b) in enumerate(segments):
        length = lengths.get(index)
        if length is None:
            length = math.sqrt(sum((float(b[axis]) - float(a[axis])) ** 2 for axis in range(3)))
        atom_a = atom_by_key.get(_bond_point_key(a))
        atom_b = atom_by_key.get(_bond_point_key(b))
        name_a = _atom_bond_name(atom_a) if atom_a is not None else element_a
        name_b = _atom_bond_name(atom_b) if atom_b is not None else element_b
        # A published _geom_bond su for this exact pair wins over the
        # propagated per-site esd: it is the crystallographer's own s.u. for
        # the bond, matched by the nearest published distance when the pair
        # occurs twice at two symmetry positions.
        published = _pair_bond_esd(bond_esds, name_a, name_b, length)
        text = _bond_label_text(
            length, published if published is not None else esds.get(index), name_a, name_b
        )
        transformed.append(
            (_bond_world_point(a, matrix, offset), _bond_world_point(b, matrix, offset), text)
        )
    _LABELS_CACHE["bond_coords"] = (key, transformed)
    return transformed


def _join_half_segments(halves, elements_by_key):
    """Re-join two-colour element halves into full bond segments.

    Each half runs from an atom centre to the bond midpoint shared with its
    counterpart, so halves are grouped by that midpoint (a rounded cartesian
    key): a group holding exactly one outer endpoint from each side is the
    full bond ``(outer_a, outer_b)``, with the element pair resolved from the
    snapped atoms.  Anything else keeps its drawn geometry -- a lone half is
    degraded to its half length, a dash fragment with no atom centre keeps
    its stroke with unknown elements -- both read short, which is the
    accepted limitation of reading meshes.
    """
    groups = {}
    stray = []
    fragments = []
    for _colour, first, second in halves:
        key_a = _bond_point_key(first)
        key_b = _bond_point_key(second)
        element_a = elements_by_key.get(key_a)
        element_b = elements_by_key.get(key_b)
        if element_a is not None and element_b is not None:
            stray.append((first, second, element_a, element_b))
        elif element_a is not None:
            groups.setdefault(key_b, []).append((first, element_a, second))
        elif element_b is not None:
            groups.setdefault(key_a, []).append((second, element_b, first))
        else:
            fragments.append((first, second, "", ""))
    segments = list(stray)
    for entries in groups.values():
        if len(entries) == 2:
            (outer_a, element_a, _mid_a), (outer_b, element_b, _mid_b) = entries
            segments.append((outer_a, outer_b, element_a, element_b))
        else:
            for outer, element, midpoint in entries:
                # A lone half: only its atom end is known, so the midpoint end
                # carries no element and the label falls back to the bare length.
                fragments.append((outer, midpoint, element, ""))
    segments.extend(fragments)
    return segments


def _segments_from_meshes(root, atoms):
    """Cart-space bond segments read back from the structure's bond meshes.

    Fallback source when the spatial cache is cold: a structure switch keeps
    ``_BOND_SPATIAL_CACHE`` pointing at the last-built root, and a fill clears
    it entirely, so the meshes themselves are the only record of what bond
    objects are on screen.  Every ``cgn_role == "bonds"`` edge is read
    verbatim, converted display→cart (÷ ``_DISPLAY_SCALE``) and tagged with
    the elements of its ``cgn_pair``; hidden objects (hydrogen bonds whose
    atoms are hidden) are skipped.  Two-colour element halves are re-joined
    into their full bonds through their shared midpoint, so the fallback
    length and hit test cover the whole bond; the delocalised-dash object is
    skipped (its edges are the *inside* offset lines, resampled into dashes by
    Geometry Nodes — the underlying 1.5 bond is already covered by its solid
    stroke).
    """
    elements_by_key = {
        _bond_point_key(atom["cart"]): str(atom.get("element", "X")).upper() for atom in atoms
    }
    full = []
    halves = []
    for obj in root.objects:
        if (
            obj.get("cgn_role") != "bonds"
            or obj.get("cgn_aromatic_torus")
            or obj.get("cgn_haptic_bond")
            or obj.get("cgn_delocalised_dash")
        ):
            continue
        if obj.hide_viewport or not obj.visible_get():
            continue
        pair = str(obj.get("cgn_pair", ""))
        elements = [value for value in (part.strip() for part in pair.split("|")) if value]
        two_colour = "cgn_bond_element" in obj
        mesh = obj.data
        vertices = [tuple(vertex.co) for vertex in mesh.vertices]
        for edge in mesh.edges:
            first = tuple(value / _DISPLAY_SCALE for value in vertices[edge.vertices[0]])
            second = tuple(value / _DISPLAY_SCALE for value in vertices[edge.vertices[1]])
            if two_colour:
                halves.append((str(obj["cgn_bond_element"]), first, second))
            else:
                full.append(
                    (
                        first,
                        second,
                        elements[0] if len(elements) > 0 else "",
                        elements[1] if len(elements) > 1 else "",
                    )
                )
    if halves:
        full.extend(_join_half_segments(halves, elements_by_key))
    return _bonds._dedupe_segments(full)


def _hover_segments(root, atoms):
    """Cart-space bond segments eligible for hover.

    Primary source is the spatial cache (exact, one entry per bond,
    chemdraw-immune).  When that is cold the segments are read back from the
    bond meshes.  Both sources are then filtered exactly like the build
    filters what it draws, because the cache records the *unfiltered* graph:
    bonds of hidden elements (the hydrogens toggle keeps their objects but
    hides them) and the centre→ligand spokes of displayed polyhedra (the
    polyhedron-bonds toggle, applied at emission only) never hover.
    """
    root_id = root.get("cgn_instance_id", root.name)
    segments = _bonds._drawn_segments_for(root_id)
    if not segments:
        segments = _segments_from_meshes(root, atoms)
    if not _show_hydrogens():
        segments = [
            segment
            for segment in segments
            if str(segment[2]).upper() != "H" and str(segment[3]).upper() != "H"
        ]
    if _hide_polyhedron_bonds():
        centre_keys = _polyhedron_centre_keys(root, atoms)
        if centre_keys:
            segments = [
                segment
                for segment in segments
                if _bond_point_key(_display_point(segment[0])) not in centre_keys
                and _bond_point_key(_display_point(segment[1])) not in centre_keys
            ]
    scene = bpy.context.scene
    if getattr(scene, "cgn_chemdraw", False) and getattr(scene, "cgn_haptic_bonds", False):
        # A haptic dotted bond replaces the ring's metal->ring-atom sigma
        # bonds, which the build suppresses: the cache records the unfiltered
        # graph, so the hover overlay applies the same mask read back from the
        # haptic object (like the polyhedron spokes above).
        hidden = _bonds._haptic_hidden_keys(root)
        if hidden:
            segments = [
                segment
                for segment in segments
                if frozenset(
                    (
                        _bond_point_key(_display_point(segment[0])),
                        _bond_point_key(_display_point(segment[1])),
                    )
                )
                not in hidden
            ]
    return segments


def _cursor_region_point(xy, region):
    """Resolve the cursor draw-callback position to a region-relative point.

    ``draw_cursor_add`` callbacks receive the mouse position in the window
    coordinate space of an event (the same space as ``event.mouse_x`` /
    ``event.mouse_y``) and Blender runs them for the region under the cursor
    (the active region, with ``bpy.context.area``/``region``/``region_data``
    set to it), so the region-relative point is ``xy`` minus the region's
    window origin — exactly the conversion the selection modal uses in
    ``_region_mouse``.  Returns ``(x, y)`` when the point lies inside the
    region, else ``None``.
    """
    point = (float(xy[0]) - float(region.x), float(xy[1]) - float(region.y))
    if 0 <= point[0] < region.width and 0 <= point[1] < region.height:
        return point
    return None


def _bond_hover_text(
    origin,
    segments,
    matrix,
    width,
    height,
    max_distance=_BOND_HOVER_MAX_PIXEL_DISTANCE,
):
    """The hovered bond's label for a cursor position, or None.

    Pure NumPy mirror of ``_hover_text`` for bond segments.  ``segments`` are
    ``(start, end, label)`` display-world tuples from :func:`_labels_bond_coords`.
    Both endpoints of every segment are projected by the live camera; a bond
    only hovers when both endpoints are in front of the camera and inside the
    region, so a bond running off-screen never picks.  The cursor-to-segment
    pixel distance is computed vectorised, the closest bond within
    *max_distance* wins, and ties are broken by the nearer mean depth (so an
    overlapping stroke behind the pointed-at bond never steals the label).
    """
    if not segments:
        return None
    packed = np.asarray(
        [value for segment in segments for value in (segment[0], segment[1])],
        dtype=np.float64,
    ).reshape((-1, 3))
    homogeneous = np.ones((len(packed), 4), dtype=np.float64)
    homogeneous[:, :3] = packed
    indices, points, depths = _project_points(homogeneous, matrix, width, height)
    if len(indices) == 0:
        return None
    # Rank of each packed endpoint among the survivors (0 = didn't project): a
    # segment is complete when both of its endpoint ranks are non-zero, and
    # their projected pixels/depths then live at ``rank - 1`` in the arrays.
    rank = np.zeros(len(packed), dtype=np.int64)
    rank[indices] = np.arange(1, len(indices) + 1)
    first_rank = rank[0::2]
    second_rank = rank[1::2]
    complete = np.nonzero((first_rank > 0) & (second_rank > 0))[0]
    if complete.size == 0:
        return None
    first = points[first_rank[complete] - 1]
    second = points[second_rank[complete] - 1]
    mean_depth = 0.5 * (depths[first_rank[complete] - 1] + depths[second_rank[complete] - 1])
    delta = second - first
    length_squared = np.einsum("ij,ij->i", delta, delta)
    # Guard the division: a zero-length endpoint pair keeps t at 0, whose
    # projection is the point itself — the correct degenerate distance.
    t = np.clip(
        np.einsum("ij,ij->i", origin - first, delta) / np.maximum(length_squared, 1e-12),
        0.0,
        1.0,
    )
    closest = first + t[:, None] * delta
    distance = np.hypot(closest[:, 0] - origin[0], closest[:, 1] - origin[1])
    candidates = np.nonzero(distance <= max_distance)[0]
    if candidates.size == 0:
        return None
    # lexsort keys are applied last-key-first: pixel distance, then depth.
    best = candidates[np.lexsort((mean_depth[candidates], distance[candidates]))[0]]
    return segments[int(complete[best])][2]


def _hover_for_region(root, region, region_data, point):
    """The hovered atom (or bond) label for a region-relative cursor position, or None.

    The camera comes from ``region_data`` (the live ``RegionView3D`` of the
    region being drawn — read from ``bpy.context.region_data`` in the draw
    callback), so the projection always matches the frame the user sees.  An
    atom under the cursor always wins: the bond pass only runs on a miss, so
    hovering the nucleus of a bonded atom still shows the atom's label.
    """
    try:
        atoms = _structure_atoms(root)
    except (ValueError, TypeError):
        return None
    if not atoms:
        return None
    coords, _coords_key = _labels_world_coords(root, atoms)
    matrix = getattr(region_data, "perspective_matrix", None)
    if matrix is None:
        return None
    visible = _visible_atom_mask(atoms, root)
    atom_text = _hover_text(
        point,
        atoms,
        coords,
        matrix,
        region.width,
        region.height,
        visible=visible,
    )
    if atom_text is not None:
        return atom_text
    segments = _labels_bond_coords(root, atoms)
    return _bond_hover_text(point, segments, matrix, region.width, region.height)


def _draw_label(text, point, region):
    """Draw the hover label next to the cursor, clamped into the region."""
    font_id = 0
    blf.size(font_id, _LABELS_FONT_SIZE)
    width, height = blf.dimensions(font_id, text)
    pad = _LABELS_PADDING
    size_x = width + 2 * pad
    size_y = height + 2 * pad
    offset = _LABELS_CURSOR_OFFSET
    x = point[0] + offset
    y = point[1] + offset
    if x + size_x > region.width:
        x = point[0] - size_x - offset
    if y + size_y > region.height:
        y = point[1] - size_y - offset
    x = min(max(x, 0.0), max(region.width - size_x, 0.0))
    y = min(max(y, 0.0), max(region.height - size_y, 0.0))
    if _LABELS_BG_COLOR[3] > 0.0:
        corners = ((x, y), (x + size_x, y), (x + size_x, y + size_y), (x, y + size_y))
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        batch = batch_for_shader(shader, "TRI_FAN", {"pos": corners})
        gpu.state.blend_set("ALPHA")
        try:
            shader.bind()
            shader.uniform_float("color", _LABELS_BG_COLOR)
            batch.draw(shader)
        finally:
            gpu.state.blend_set("NONE")
    blf.color(font_id, *_LABELS_TEXT_COLOR)
    blf.position(font_id, x + pad, y + pad, 0)
    blf.draw(font_id, text)


def _draw_cursor_cb(*args):
    """Draw-cursor callback: show the hovered atom's label when ticked on.

    ``WindowManager.draw_cursor_add`` invokes the callback with the registered
    positional ``args`` followed by the mouse position tuple ``(x, y)`` in
    window coordinates (bpy_rna_draw.cc ``cb_wm_cursor_draw`` appends it
    positionally), so ``*args`` is the correct shape — a keyword-only
    parameter would raise ``TypeError`` on every draw.

    The callback only fires for the region under the cursor (Blender guards
    ``region == screen->active_region`` in wm_draw.cc), and it sets
    ``bpy.context.area``/``region``/``region_data`` to that region before the
    call, so the camera read here is the one the viewport just drew — a
    viewport move can never leave the projection against an old camera.
    """
    if not args:
        return
    xy = args[-1]
    # ``bpy.context`` attribute access can itself raise in transient states
    # (window teardown, no active scene), and this callback's exceptions are
    # swallowed by Blender's draw bridge — so guard every attribute read.
    context = getattr(bpy, "context", None)
    scene = getattr(context, "scene", None) if context is not None else None
    if scene is None:
        return
    if not getattr(scene, "cgn_display_labels", False):
        return
    root = _active_root(scene)
    if root is None:
        return
    area = getattr(context, "area", None)
    region = getattr(context, "region", None)
    region_data = getattr(context, "region_data", None)
    if area is None or region is None or region_data is None:
        return
    if getattr(area, "type", "") != "VIEW_3D" or getattr(region, "type", "") != "WINDOW":
        return
    point = _cursor_region_point(xy, region)
    if point is None:
        return
    text = _hover_for_region(root, region, region_data, point)
    if not text:
        return
    _draw_label(text, point, region)


def _update_display_labels(scene, context):
    """Start or stop the passive draw-cursor hover handler."""
    global _LABELS_HANDLE
    if getattr(scene, "cgn_display_labels", False):
        if _LABELS_HANDLE is None:
            wm = getattr(context, "window_manager", None) or getattr(
                bpy.context, "window_manager", None
            )
            if wm is not None:
                _LABELS_HANDLE = wm.draw_cursor_add(_draw_cursor_cb, (), "VIEW_3D", "WINDOW")
    else:
        _remove_labels_handler()


def _remove_labels_handler():
    """Drop the draw-cursor handler and the cached pick data."""
    global _LABELS_HANDLE
    handle = _LABELS_HANDLE
    _LABELS_HANDLE = None
    _LABELS_CACHE.clear()
    if handle is None:
        return
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    try:
        wm.draw_cursor_remove(handle)
    except (AttributeError, RuntimeError):
        # The window manager may already be torn down during unregister.
        pass
