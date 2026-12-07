"""ChemDraw depiction: bond orders, rings, dashes and delocalised bonds."""

import math

import numpy as np

from ..backends import _chemistry
from ..constants import (
    _AROMATIC_PLANARITY_MAX,
    _AROMATIC_TORUS_SIZE_DEFAULT,
    _CHEMDRAW_BOND_SPACING_DEFAULT,
    _CHEMDRAW_DASH_GAP,
    _CHEMDRAW_DASH_LENGTH,
    _HAPTIC_DASH_GAP,
    _HAPTIC_DASH_LENGTH,
    _display_point,
)
from .connectivity import _bond_edge_key, _bond_point_key


def _chemdraw_graph(segments, covalent_radii):
    """Collapse bond segments into the plain graph ``chemistry.py`` expects.

    Returns ``(elements, edges, lengths, points)``: the element symbol and the
    cartesian coordinates of every rounded point key, the unique bonds, and
    each bond length normalised by the sum of the two covalent radii (1.0 means
    "as long as the radii predict").  Edges without a radius on both ends are
    simply left out of ``lengths``; the chemistry module then treats them as
    full-length contacts and never promotes them.
    """
    elements = {}
    points = {}
    edges = []
    lengths = {}
    seen_edges = set()
    for first, second, element_a, element_b in segments:
        first_key = _bond_point_key(first)
        second_key = _bond_point_key(second)
        points[first_key] = tuple(float(value) for value in first)
        points[second_key] = tuple(float(value) for value in second)
        elements[first_key] = str(element_a).upper()
        elements[second_key] = str(element_b).upper()
        edge_key = _bond_edge_key(first, second)
        if edge_key in seen_edges:
            continue
        seen_edges.add(edge_key)
        edges.append(edge_key)
        radius_a = float(covalent_radii.get(first_key, 0.0))
        radius_b = float(covalent_radii.get(second_key, 0.0))
        if radius_a <= 0.0 or radius_b <= 0.0:
            continue
        distance = math.sqrt(
            sum((points[first_key][axis] - points[second_key][axis]) ** 2 for axis in range(3))
        )
        lengths[edge_key] = distance / (radius_a + radius_b)
    return elements, edges, lengths, points


def _chemdraw_bond_orders(segments, covalent_radii):
    """Infer multiple-bond orders from valence bookkeeping.

    The chemistry lives in ``chemistry.py`` (pure Python, unit tested outside
    Blender); this adapter only turns the display segments into its graph.
    """
    elements, edges, lengths, _points = _chemdraw_graph(segments, covalent_radii)
    return _chemistry().bond_orders(elements, edges, lengths)


def _chemdraw_delocalised_edges(segments, covalent_radii):
    """Terminal oxo bonds to draw as resonance (1.5) bonds.

    A carboxylate, carbonate, nitrate, phosphate, sulfate or sulfonate group
    has more terminal oxygens than its valence ladder can draw as genuine
    doubles; the chemistry module returns every X-O edge of such a group,
    except that in a metal-touched group (some terminal oxygen also
    coordinates a metal) only the coordinating oxygens are delocalised and the
    metal-free ones keep their genuine ``X=O`` double.
    """
    elements, edges, lengths, _points = _chemdraw_graph(segments, covalent_radii)
    return _chemistry().delocalised_oxo_edges(elements, edges, lengths)


def _classify_aromatic_rings(segments, covalent_radii, bond_orders):
    """Find the aromatic rings of the Kekulé structure and their torus geometry.

    A ring whose sextet needs a heteroatom lone pair is left out when every one
    of its remaining atoms carries a drawn double bond (furan, pyrrole, the
    azoles, a thiophene fused into a larger Kekulé system): IUPAC GR-6.3 prefers
    that localized depiction over a delocalization curve.  Leaving it out of
    ``aromatic_edges`` is what makes its double bonds render as strokes.  When
    no such arrangement exists — borazine and an h-BN sheet have three donating
    heteroatoms in a six-ring and no B=N at all — the curve is the only honest
    depiction and the ring keeps its torus.  A haptically coordinated ring (the
    cyclopentadienyl of a metallocene) is the other no-arrangement case: IUPAC
    GR-1.7.2 requires the curve.
    """
    elements, edges, lengths, points = _chemdraw_graph(segments, covalent_radii)
    aromatic_edges = set()
    aromatic_rings = []
    for ring in _chemistry().aromatic_rings(
        elements, edges, bond_orders, detail=True, lengths=lengths
    ):
        if ring.lone_pair_electrons and ring.kekule:
            continue
        coordinates = np.asarray([points[node] for node in sorted(ring.nodes)], dtype=float)
        centroid_array = coordinates.mean(axis=0)
        _left, singular_values, plane_axes = np.linalg.svd(
            coordinates - centroid_array, full_matrices=False
        )
        if (
            len(singular_values) < 3
            or singular_values[-1] / math.sqrt(len(ring.nodes)) > _AROMATIC_PLANARITY_MAX
        ):
            continue
        centroid = tuple(float(value) for value in centroid_array)
        ring_symbols = [elements[node] for node in sorted(ring.nodes)]
        ring_element = min(
            set(ring_symbols),
            key=lambda element: (
                -ring_symbols.count(element),
                element != "C",
                element,
            ),
        )
        inner_radius = float(np.linalg.norm(coordinates - centroid_array, axis=1).mean())
        aromatic_rings.append(
            (
                centroid,
                tuple(float(value) for value in plane_axes[0]),
                tuple(float(value) for value in plane_axes[1]),
                inner_radius,
                ring_element,
            )
        )
        aromatic_edges.update(ring.edges)
    return aromatic_edges, aromatic_rings


def _aromatic_torus_segments(
    aromatic_rings,
    radius_scale=_AROMATIC_TORUS_SIZE_DEFAULT,
    sample_count=48,
):
    rings = []
    for center, axis_u, axis_v, radius, element in aromatic_rings:
        points = []
        for sample in range(sample_count):
            angle = 2.0 * math.pi * sample / sample_count
            points.append(
                tuple(
                    center[axis]
                    + radius
                    * radius_scale
                    * (math.cos(angle) * axis_u[axis] + math.sin(angle) * axis_v[axis])
                    for axis in range(3)
                )
            )
        rings.append(
            [
                (
                    first,
                    points[(index + 1) % sample_count],
                    element,
                    element,
                )
                for index, first in enumerate(points)
            ]
        )
    return rings


def _multiple_bond_plane_directions(segments, bond_orders, delocalised_edges=frozenset()):
    """Find each multiple-bond offset direction from its neighboring atoms.

    Each multiple bond is drawn as parallel strokes offset perpendicular to
    the bond, and that perpendicular should lie in the molecular plane.  The
    per-bond fit below is made over each edge's own neighbouring atoms, so a
    centre that carries two or more multiple bonds (an O=S=O, O=P=O, Se/Te
    analogue, a cumulene) would otherwise get one independent fit per bond and
    could end up with its double bonds drawn in different planes; the
    coplanarity pass at the end re-derives every such centre's offsets inside
    the shared plane of its bond axes instead.  Delocalised 1.5 bonds are
    drawn at the multiple-bond spacing too, so they get the same per-edge fit
    and the same shared-centre resolution: without a direction the second
    ``X-O`` of a resonance group (the second P-O of a hypophosphite ``PO2H``
    or carboxylate C-O) would fall back to the arbitrary reference-axis
    perpendicular inside ``_chemdraw_segments`` and tilt that bond out of the
    O-X-O plane.
    """
    points = {}
    neighbors = {}
    seen_edges = set()
    for first, second, _element_a, _element_b in segments:
        first_key = _bond_point_key(first)
        second_key = _bond_point_key(second)
        edge_key = tuple(sorted((first_key, second_key)))
        points[first_key] = tuple(float(value) for value in first)
        points[second_key] = tuple(float(value) for value in second)
        if edge_key in seen_edges:
            continue
        seen_edges.add(edge_key)
        neighbors.setdefault(first_key, set()).add(second_key)
        neighbors.setdefault(second_key, set()).add(first_key)

    multiple_edges = set(bond_orders)
    multiple_edges.update(delocalised_edges)
    directions = {}
    for edge_key in multiple_edges:
        first_key, second_key = edge_key
        first = points.get(first_key)
        second = points.get(second_key)
        if first is None or second is None:
            continue
        delta = tuple(second[axis] - first[axis] for axis in range(3))
        length = math.sqrt(sum(value * value for value in delta))
        if length <= 1e-8:
            continue
        axis = tuple(value / length for value in delta)
        midpoint = tuple(0.5 * (first[index] + second[index]) for index in range(3))
        neighbor_vectors = []
        for node, opposite in ((first_key, second_key), (second_key, first_key)):
            for neighbor in neighbors.get(node, ()):
                if neighbor == opposite:
                    continue
                vector = tuple(points[neighbor][index] - midpoint[index] for index in range(3))
                projection = sum(vector[index] * axis[index] for index in range(3))
                vector = tuple(vector[index] - projection * axis[index] for index in range(3))
                if sum(value * value for value in vector) > 1e-12:
                    neighbor_vectors.append(vector)
        if neighbor_vectors:
            _left, _singular_values, right = np.linalg.svd(
                np.asarray(neighbor_vectors, dtype=float),
                full_matrices=False,
            )
            perpendicular = tuple(float(value) for value in right[0])
        else:
            reference_axis = min(range(3), key=lambda index: abs(axis[index]))
            reference = tuple(1.0 if index == reference_axis else 0.0 for index in range(3))
            perpendicular = (
                axis[1] * reference[2] - axis[2] * reference[1],
                axis[2] * reference[0] - axis[0] * reference[2],
                axis[0] * reference[1] - axis[1] * reference[0],
            )
        perpendicular_length = math.sqrt(sum(value * value for value in perpendicular))
        if perpendicular_length > 1e-8:
            directions[edge_key] = tuple(value / perpendicular_length for value in perpendicular)
    _resolve_shared_centre_planes(points, directions, bond_orders, delocalised_edges)
    return directions


def _resolve_shared_centre_planes(points, directions, bond_orders, delocalised_edges=frozenset()):
    """Force every multiple bond of one centre into a single stroke plane.

    Each multiple bond's offset is fitted independently over its own
    neighbours, so a centre that carries two or more of them (an O=S=O,
    O=P=O, Se/Te analogue, a cumulene) can get one double bond tilted in a
    different plane than the other.  Such a centre must read as one flat unit:
    fit its multiple-bond axes to their shared plane (the direction of least
    variance of the axes) and re-derive every edge's offset inside that plane,
    so both stroke pairs of an X(=O)2 group stay coplanar.  A collinear
    cumulene (O=C=O) spans no plane; its axes are all one line, so all its
    edges share a single common offset vector instead, which is the flat 2D
    depiction of a linear group.  The pass touches only centres with at least
    two order-2+ bonds; delocalised 1.5 edges count as their own kind of
    multiple bond, since ``_chemdraw_segments`` draws them at the
    multiple-bond spacing and they must read flat with the group's genuine
    doubles.  A lone multiple bond keeps its per-edge fit.
    """
    by_centre = {}
    for edge_key in directions:
        if int(bond_orders.get(edge_key, 0)) < 2 and edge_key not in delocalised_edges:
            continue
        by_centre.setdefault(edge_key[0], []).append(edge_key)
        by_centre.setdefault(edge_key[1], []).append(edge_key)
    for edge_keys in by_centre.values():
        if len(edge_keys) < 2:
            continue
        axes = []
        for edge_key in edge_keys:
            first, second = edge_key
            first_point = points.get(first)
            second_point = points.get(second)
            if first_point is None or second_point is None:
                break
            delta = tuple(second_point[axis] - first_point[axis] for axis in range(3))
            size = math.sqrt(sum(value * value for value in delta))
            if size <= 1e-8:
                break
            axes.append((edge_key, tuple(value / size for value in delta)))
        if len(axes) < 2:
            continue
        _left, singular_values, right = np.linalg.svd(
            np.asarray([axis for _edge, axis in axes], dtype=float),
            full_matrices=True,
        )
        if singular_values[0] > 1e-12 and singular_values[1] / singular_values[0] > 1e-3:
            normal = tuple(float(value) for value in right[2])
            for edge_key, axis in axes:
                perpendicular = (
                    axis[1] * normal[2] - axis[2] * normal[1],
                    axis[2] * normal[0] - axis[0] * normal[2],
                    axis[0] * normal[1] - axis[1] * normal[0],
                )
                size = math.sqrt(sum(value * value for value in perpendicular))
                if size > 1e-8:
                    directions[edge_key] = tuple(value / size for value in perpendicular)
        else:
            common = directions[axes[0][0]]
            for edge_key, _axis in axes:
                directions[edge_key] = common


def _bond_perpendicular(direction, edge_key, multiple_bond_directions):
    """Offset direction for a multiple-bond stroke, in the molecular plane.

    Falls back to an arbitrary perpendicular when the edge has no neighbour
    vectors to fit a plane to (a terminal oxygen has none of its own).
    """
    perpendicular = multiple_bond_directions.get(edge_key)
    if perpendicular is not None:
        return perpendicular
    reference_axis = min(range(3), key=lambda axis: abs(direction[axis]))
    reference = tuple(1.0 if index == reference_axis else 0.0 for index in range(3))
    perpendicular = (
        direction[1] * reference[2] - direction[2] * reference[1],
        direction[2] * reference[0] - direction[0] * reference[2],
        direction[0] * reference[1] - direction[1] * reference[0],
    )
    perpendicular_length = math.sqrt(sum(value * value for value in perpendicular))
    return tuple(value / perpendicular_length for value in perpendicular)


def _delocalised_inside_directions(segments, delocalised_edges):
    """Unit "inside" direction of each delocalised edge, toward the angle interior.

    A delocalised X-O bond of a 1.5-oxo group (carboxylate, nitrite,
    carbonate, nitrate, phosphate, ...) is drawn as a solid stroke plus a
    dashed stroke at the multiple-bond spacing.  The two strokes of the two
    bonds of an O-X-O pair look right only when the group is laid out the way
    ChemDraw does it: the *dashed* stroke sits inside the O-X-O angle (toward
    the other delocalised oxygen) and the *solid* stroke on the outside.

    This helper maps each delocalised edge to the unit vector pointing from
    its oxygen toward the centroid of the other delocalised terminal oxygens
    of the same centre; ``_chemdraw_segments`` flips the perpendicular so the
    offset stroke (+perpendicular) lands on that side.  A lone delocalised
    edge (no other oxygen on its centre) gets no entry and keeps an arbitrary
    stroke side.
    """
    centres = {}
    for first, second, element_a, _element_b in segments:
        edge_key = _bond_edge_key(first, second)
        if edge_key not in delocalised_edges:
            continue
        if str(element_a).upper() == "O":
            centre, oxygen = second, first
        else:
            centre, oxygen = first, second
        centre_key = _bond_point_key(centre)
        centres.setdefault(centre_key, []).append(
            (edge_key, tuple(float(value) for value in oxygen))
        )
    inside = {}
    for terms in centres.values():
        if len(terms) < 2:
            continue
        for edge_key, oxygen in terms:
            others = [other for other_edge, other in terms if other_edge != edge_key]
            centroid = tuple(
                sum(other[axis] for other in others) / len(others) for axis in range(3)
            )
            vector = tuple(centroid[axis] - oxygen[axis] for axis in range(3))
            size = math.sqrt(sum(value * value for value in vector))
            if size > 1e-12:
                inside[edge_key] = tuple(value / size for value in vector)
    return inside


def _dashed_stroke(first, second, perpendicular, offset, element_a, element_b, bond_midpoint=None):
    """Split one offset bond line into short collinear dash segments.

    The dashes are ordinary order-2 segments, so the pair bucketing, the
    multiple-bond radius and the two-colour split all apply unchanged.  Each
    dash carries the original bond's midpoint in its trailing field (``None``
    for a degenerate zero-length bond): the two-colour splitter then colours a
    whole dash with the element whose half of the *bond* it belongs to, so the
    dashes are one colour up to the middle of the bond instead of every dash
    being split in two at its own centre.
    """
    start = tuple(float(first[axis]) + perpendicular[axis] * offset for axis in range(3))
    end = tuple(float(second[axis]) + perpendicular[axis] * offset for axis in range(3))
    delta = tuple(end[axis] - start[axis] for axis in range(3))
    length = math.sqrt(sum(value * value for value in delta))
    if length <= 1e-8:
        return [(start, end, element_a, element_b, 2, bond_midpoint)]
    direction = tuple(value / length for value in delta)
    dashes = []
    position = 0.0
    while position < length:
        stop = min(position + _CHEMDRAW_DASH_LENGTH, length)
        dashes.append(
            (
                tuple(start[axis] + direction[axis] * position for axis in range(3)),
                tuple(start[axis] + direction[axis] * stop for axis in range(3)),
                element_a,
                element_b,
                2,
                bond_midpoint,
            )
        )
        position = stop + _CHEMDRAW_DASH_GAP
    return dashes


def _haptic_dot_segments(first, second, element):
    """Split a metal->ring-centroid line into a dotted run of short tubes.

    Each dot is an ordinary order-1 segment, so the bond pipeline renders it
    as its own little tube.  The dash is nearly as long as the gap
    (``_HAPTIC_DASH_LENGTH`` / ``_HAPTIC_DASH_GAP``), so the line reads as a
    clear dotted bond rather than the dense hatch of a delocalised stroke.
    """
    start = tuple(float(value) for value in first)
    end = tuple(float(value) for value in second)
    delta = tuple(end[axis] - start[axis] for axis in range(3))
    length = math.sqrt(sum(value * value for value in delta))
    if length <= 1e-8:
        return [(start, end, element, element, 1)]
    direction = tuple(value / length for value in delta)
    dots = []
    position = 0.0
    while position < length:
        stop = min(position + _HAPTIC_DASH_LENGTH, length)
        dots.append(
            (
                tuple(start[axis] + direction[axis] * position for axis in range(3)),
                tuple(start[axis] + direction[axis] * stop for axis in range(3)),
                element,
                element,
                1,
            )
        )
        position = stop + _HAPTIC_DASH_GAP
    return dots


def _haptic_bonds(segments, covalent_radii, bond_orders):
    """Metal->ring-centroid haptic bonds of the pi-coordinated rings.

    A metallocene cyclopentadienyl, an arene, a tropylium or a COT ligand is a
    ring of non-metal atoms every one of which bonds the same haptic metal;
    chemistry reports those rings with an ``AromaticRing.haptic_metal``.  Each
    such ring is drawn (optionally) as a dotted bond from the metal atom to
    the ring's centre of gravity.  Returns ``(metal, centroid, metal_element,
    ring_element, hidden)`` tuples in Angstrom: the metal and centroid
    coordinates, the two elements, and the set of display-space
    metal->ring-atom pair keys (``frozenset`` of two point keys) that the
    dotted bond replaces -- those sigma bonds are suppressed while the haptic
    bond is shown.

    The metal is chosen deterministically among the atoms of the ring's common
    element: the one bonded to the most ring atoms, ties broken by the
    smallest point key.
    """
    elements, edges, lengths, points = _chemdraw_graph(segments, covalent_radii)
    result = []
    for ring in _chemistry().aromatic_rings(
        elements, edges, bond_orders, detail=True, lengths=lengths
    ):
        metal_element = ring.haptic_metal
        if not metal_element:
            continue
        node_keys = set(ring.nodes)
        metal_contacts = {}
        for first, second, element_a, element_b in segments:
            first_key = _bond_point_key(first)
            second_key = _bond_point_key(second)
            if str(element_a).upper() == metal_element and second_key in node_keys:
                metal_contacts[first_key] = metal_contacts.get(first_key, 0) + 1
            if str(element_b).upper() == metal_element and first_key in node_keys:
                metal_contacts[second_key] = metal_contacts.get(second_key, 0) + 1
        if not metal_contacts:
            continue
        metal_key = min(
            metal_contacts,
            key=lambda key: (-metal_contacts[key], key),
        )
        coordinates = np.asarray([points[node] for node in sorted(node_keys)], dtype=float)
        centroid = tuple(float(value) for value in coordinates.mean(axis=0))
        ring_symbols = [elements[node] for node in sorted(node_keys)]
        ring_element = min(
            set(ring_symbols),
            key=lambda element: (-ring_symbols.count(element), element != "C", element),
        )
        # Every metal->ring-atom edge of this ring is replaced by the dotted
        # bond.  The pairs are keyed from the segment endpoints themselves --
        # the same values the bond builder compares -- so the suppression mask
        # matches exactly the segments it hides (a rounded raw-space node key
        # alone could map to a slightly different display-space key).
        hidden = frozenset(
            frozenset(
                (
                    _bond_point_key(_display_point(first)),
                    _bond_point_key(_display_point(second)),
                )
            )
            for first, second, _element_a, _element_b in segments
            if (_bond_point_key(first) == metal_key and _bond_point_key(second) in node_keys)
            or (_bond_point_key(second) == metal_key and _bond_point_key(first) in node_keys)
        )
        result.append((points[metal_key], centroid, metal_element, ring_element, hidden))
    return result


def _chemdraw_segments(
    segments,
    bond_orders,
    aromatic_edges,
    multiple_bond_directions=None,
    bond_spacing=_CHEMDRAW_BOND_SPACING_DEFAULT,
    delocalised_edges=frozenset(),
):
    multiple_bond_directions = multiple_bond_directions or {}
    rendered = []
    delocalised_inside = (
        _delocalised_inside_directions(segments, delocalised_edges) if delocalised_edges else {}
    )
    for first, second, element_a, element_b in segments:
        delta = tuple(float(second[axis]) - float(first[axis]) for axis in range(3))
        length = math.sqrt(sum(value * value for value in delta))
        if length <= 1e-8:
            rendered.append((first, second, element_a, element_b, 1))
            continue
        direction = tuple(value / length for value in delta)
        edge_key = _bond_edge_key(first, second)
        order = bond_orders.get(edge_key, 1)
        if edge_key in aromatic_edges:
            rendered.append((first, second, element_a, element_b, 1))
            continue
        if edge_key in delocalised_edges:
            # ChemDraw's delocalised bond: one solid stroke and one dashed
            # stroke, both at the multiple-bond spacing and radius.  The
            # dashed stroke sits inside the O-X-O angle (toward the other
            # delocalised oxygen of the same centre) and the solid stroke
            # on the outside, like a nitrite/carboxylate drawn by hand.
            perpendicular = _bond_perpendicular(direction, edge_key, multiple_bond_directions)
            inside = delocalised_inside.get(edge_key)
            if (
                inside is not None
                and sum(perpendicular[axis] * inside[axis] for axis in range(3)) < 0.0
            ):
                perpendicular = tuple(-value for value in perpendicular)
            half = float(bond_spacing) / 2.0
            rendered.append(
                (
                    tuple(float(first[axis]) - perpendicular[axis] * half for axis in range(3)),
                    tuple(float(second[axis]) - perpendicular[axis] * half for axis in range(3)),
                    element_a,
                    element_b,
                    2,
                )
            )
            bond_midpoint = tuple(
                0.5 * (float(first[axis]) + float(second[axis])) for axis in range(3)
            )
            rendered.extend(
                _dashed_stroke(
                    first, second, perpendicular, half, element_a, element_b, bond_midpoint
                )
            )
            continue

        if order == 1:
            rendered.append((first, second, element_a, element_b, order))
            continue
        perpendicular = _bond_perpendicular(direction, edge_key, multiple_bond_directions)
        spacing = float(bond_spacing)
        offsets = (-spacing / 2.0, spacing / 2.0) if order == 2 else (-spacing, 0.0, spacing)
        for offset in offsets:
            rendered.append(
                (
                    tuple(float(first[axis]) + perpendicular[axis] * offset for axis in range(3)),
                    tuple(float(second[axis]) + perpendicular[axis] * offset for axis in range(3)),
                    element_a,
                    element_b,
                    order,
                )
            )
    return rendered


def _color_half_segments(first, second, element_a, element_b, bond_midpoint=None):
    """Split *first→second* into the element-coloured halves of two-colour mode.

    A full bond (no *bond_midpoint*, i.e. a genuine double stroke or an
    ordinary single bond) is halved at its own middle.  A short dash of a
    delocalised bond carries the original bond midpoint in its trailing
    field: the split then lands at the middle of the *bond*, so a dash lying
    entirely on the first element's side of the middle keeps that element's
    colour outright and only the dash the middle crosses gets cut.  A dashed
    bond is therefore one colour up to the middle of the bond instead of
    every dash being two-toned; the solid stroke of the same delocalised bond
    spans the whole bond and is halved at its own middle, which is the same
    line.  Returns ``(element, (start, end))`` pairs in colour order.
    """
    delta = tuple(second[axis] - first[axis] for axis in range(3))
    length_squared = sum(value * value for value in delta)
    if bond_midpoint is not None and length_squared > 1e-12:
        position = (
            sum((bond_midpoint[axis] - first[axis]) * delta[axis] for axis in range(3))
            / length_squared
        )
        if position <= 0.0:
            return ((element_b, (first, second)),)
        if position >= 1.0:
            return ((element_a, (first, second)),)
        split = tuple(first[axis] + position * delta[axis] for axis in range(3))
        return ((element_a, (first, split)), (element_b, (split, second)))
    midpoint = tuple(0.5 * (first[axis] + second[axis]) for axis in range(3))
    return ((element_a, (first, midpoint)), (element_b, (midpoint, second)))
