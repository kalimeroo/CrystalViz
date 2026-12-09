"""Non-covalent interaction detection (pure Python, no Blender).

The four contacts CrystalViz draws between *drawn* fragments:

  * hydrogen bonds (D-H...A)          -> ``_h_bonds``
  * pi-stacking (aromatic ring pairs) -> ``_pi_stacks``
  * C-H...pi contacts                 -> ``_ch_pi``
  * van der Waals short contacts      -> ``_short_contacts``

Everything here is plain math over atom-key dictionaries (the rounded point
keys of ``connectivity._bond_point_key``, the same tuples the drawn bond graph
uses).  The Blender adapter (``structure/interactions.py``) feeds it the drawn
segments and the aromatic rings and renders the returned entries as dashes.

Like ``chemistry.py`` this module is bpy-free by contract: the plain-CPython
unit tests import it standalone (``importlib`` straight from the file), so it
never imports the package, only the standard library.
"""

import math

# Atoms whose element counts as a hydrogen-bond acceptor (or deuterium-like
# donor hydrogen).  Keys and elements are always uppercase.
_HBOND_ACCEPTORS = frozenset({"N", "O", "F", "S", "CL"})
_HYDROGEN_LIKE = frozenset({"H", "D"})

# Detection thresholds in Angstrom / degrees.  These mirror the ``_INTERACTION_*``
# constants in ``constants.py`` (the UI sliders start there and the adapter
# passes the scene values down explicitly); keeping the literals here lets the
# module stay importable standalone by the plain-CPython tests.
_HBOND_H_MAX = 2.5
_HBOND_ANGLE_MIN = 120.0
_PI_STACK_MIN = 3.0
_PI_STACK_MAX = 3.9
_PI_STACK_ANGLE_MAX = 30.0
_CH_PI_MAX = 3.5
_SHORT_CONTACT_OVERLAP = 0.2

# Fall-back van der Waals radius (Angstrom) when an atom carries none, and the
# atom-count guard mirroring ``_MAX_INTERACTION_ATOMS`` / ``_MAX_FILL_ATOMS``.
_FALLBACK_VDW_RADIUS = 1.5
_MAX_ATOMS = 50000

_EPSILON = 1e-9


def _vec_diff(first, second):
    return tuple(first[axis] - second[axis] for axis in range(3))


def _vec_dot_product(first, second):
    return sum(first[axis] * second[axis] for axis in range(3))


def _vec_len(vector):
    return math.sqrt(_vec_dot_product(vector, vector))


def _vec_unit(vector):
    size = _vec_len(vector)
    if size <= _EPSILON:
        return None
    return tuple(value / size for value in vector)


def _distance(first, second):
    return _vec_len(_vec_diff(first, second))


def _angle_at(first, vertex, third):
    """Angle (degrees) at *vertex* between the first->vertex and third->vertex arms."""
    arm_a = _vec_unit(_vec_diff(first, vertex))
    arm_b = _vec_unit(_vec_diff(third, vertex))
    if arm_a is None or arm_b is None:
        return 0.0
    cosine = max(-1.0, min(1.0, _vec_dot_product(arm_a, arm_b)))
    return math.degrees(math.acos(cosine))


def _components(bonded_pairs, keys):
    """Connectivity-component id of every key, from the bonded-pair set.

    The drawn bond graph can be disconnected (an ionic packing, a solvate
    beside a molecule); atoms of the same molecule share a component.  Pairwise
    BFS keeps this cheap for the small drawn graphs the detectors see.
    """
    neighbours = {key: [] for key in keys}
    for first, second in bonded_pairs:
        if first in neighbours and second in neighbours:
            neighbours[first].append(second)
            neighbours[second].append(first)
    component = {}
    next_id = 0
    for key in keys:
        if key in component:
            continue
        pending = [key]
        component[key] = next_id
        while pending:
            current = pending.pop()
            for other in neighbours[current]:
                if other not in component:
                    component[other] = next_id
                    pending.append(other)
        next_id += 1
    return component


def _cycle_order(nodes, edges):
    """Order the ring nodes into a polygon cycle, or ``None``.

    A ring's node set alone has no winding, and the Newell normal needs one.
    Walking the ring's own edges from the smallest node yields a consistent
    cycle (and fails loudly on a broken edge set).
    """
    nodes = set(nodes)
    adjacency = {node: [] for node in nodes}
    for first, second in edges:
        if first in nodes and second in nodes:
            adjacency[first].append(second)
            adjacency[second].append(first)
    start = min(nodes)
    order = []
    seen = {start}
    current = start
    previous = None
    while True:
        order.append(current)
        next_node = None
        for candidate in adjacency[current]:
            if candidate == previous:
                continue
            if candidate not in seen:
                next_node = candidate
                break
        if next_node is None:
            break
        seen.add(next_node)
        previous, current = current, next_node
    if len(order) == len(nodes) and start in adjacency.get(order[-1], ()) and len(order) >= 3:
        return order
    return None


def _ring_geometry(keys, points, edges):
    """Centroid and Newell unit normal of one ring, or ``None`` when degenerate.

    A zero-area or unorderable ring (a broken edge set, a collapsed triangle)
    has no usable plane and is skipped by both ring-pair detectors.
    """
    order = _cycle_order(keys, edges)
    if order is None or len(order) < 3:
        return None
    centroid = tuple(sum(points[node][axis] for node in order) / len(order) for axis in range(3))
    normal = [0.0, 0.0, 0.0]
    for index in range(len(order)):
        first = points[order[index]]
        second = points[order[(index + 1) % len(order)]]
        normal[0] += (first[1] - second[1]) * (first[2] + second[2])
        normal[1] += (first[2] - second[2]) * (first[0] + second[0])
        normal[2] += (first[0] - second[0]) * (first[1] + second[1])
    size = math.sqrt(sum(value * value for value in normal))
    if size <= _EPSILON:
        return None
    return centroid, tuple(value / size for value in normal)


def _bucketed_neighbours(points, cell_width, centre):
    """Keys of every point within *cell_width* (Manhattan) of *centre*.

    Builds one flat bucket map per call; the grids here are small (the drawn
    atom set, bounded by ``_MAX_ATOMS``), so the simplest 27-cell query wins.
    """
    cell = (
        math.floor(centre[0] / cell_width),
        math.floor(centre[1] / cell_width),
        math.floor(centre[2] / cell_width),
    )
    buckets = {}
    for key, point in points.items():
        bcell = (
            math.floor(point[0] / cell_width),
            math.floor(point[1] / cell_width),
            math.floor(point[2] / cell_width),
        )
        buckets.setdefault(bcell, []).append(key)
    found = set()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                found.update(buckets.get((cell[0] + dx, cell[1] + dy, cell[2] + dz), ()))
    return found


def _h_bonds(
    atoms,
    bonded_pairs,
    h_max=_HBOND_H_MAX,
    angle_min=_HBOND_ANGLE_MIN,
    acceptors=_HBOND_ACCEPTORS,
):
    """Hydrogen bonds D-H...A between drawn atoms.

    *atoms* maps keys to dicts with at least ``element`` and ``cart``;
    *bonded_pairs* is the set of covalently drawn pairs.  Every drawn D-H pair
    is a potential donor arm; every short, nearly-linear D-H...A contact to an
    acceptor atom (``element`` in *acceptors*) whose pair with the hydrogen is
    not itself a drawn bond is one hydrogen bond.

    Returns ``[(donor_key, hydrogen_key, acceptor_key, h_a_distance)]`` sorted
    by distance, then keys.
    """
    pairs = {frozenset(pair) for pair in bonded_pairs}
    hydrogen_arms = [
        pair
        for pair in pairs
        if any(atoms.get(key, {}).get("element", "").upper() in _HYDROGEN_LIKE for key in pair)
    ]
    results = []
    for arm in hydrogen_arms:
        donor, hydrogen = sorted(arm, key=repr)
        hydrogen_atom = atoms.get(hydrogen)
        if hydrogen_atom is None or hydrogen_atom.get("element", "").upper() not in _HYDROGEN_LIKE:
            donor, hydrogen = hydrogen, donor
        d_point = atoms.get(donor, {}).get("cart")
        h_point = atoms.get(hydrogen, {}).get("cart")
        if d_point is None or h_point is None:
            continue
        for acceptor, atom in atoms.items():
            if atom.get("element", "").upper() not in acceptors:
                continue
            if acceptor == donor or acceptor == hydrogen:
                continue
            if frozenset((hydrogen, acceptor)) in pairs:
                continue
            a_point = atom["cart"]
            distance = _distance(h_point, a_point)
            if distance > h_max or distance <= _EPSILON:
                continue
            if _angle_at(d_point, h_point, a_point) + _EPSILON < angle_min:
                continue
            results.append((donor, hydrogen, acceptor, distance))
    return sorted(
        results, key=lambda entry: (entry[3], repr(entry[0]), repr(entry[1]), repr(entry[2]))
    )


def _pi_stacks(
    atoms,
    rings,
    bonded_pairs,
    low=_PI_STACK_MIN,
    high=_PI_STACK_MAX,
    angle_max=_PI_STACK_ANGLE_MAX,
):
    """Pi-stacking contacts between distinct aromatic rings.

    *rings* is a list of ``(nodes, edges)`` pairs (the adapter passes the
    ``AromaticRing`` records' ``nodes``/``edges``); *atoms* carries ``element``,
    ``cart`` and optionally ``component``.  A pair of rings stacks when:

    * the rings share no atom (a fused ring is one pi system, not a contact);
    * the rings belong to different connectivity components of the drawn graph
      (an intramolecular pair is a folded ring, not a crystal contact) and no
      disorder component is mixed across the two rings;
    * the centroid distance lies in ``[low, high]``;
    * the acute angle between the ring planes is at most *angle_max* degrees.

    Returns ``[(nodes_a, nodes_b, centroid_a, centroid_b, distance, angle)]``
    sorted by distance, then ring sizes and keys.
    """
    pairs = {frozenset(pair) for pair in bonded_pairs}
    all_keys = {key for nodes, _edges in rings for key in nodes}
    component = _components(pairs, all_keys)
    points = {key: atom["cart"] for key, atom in atoms.items()}
    geometries = []
    for nodes, edges in rings:
        nodes = frozenset(nodes)
        geometry = _ring_geometry(nodes, points, edges)
        if geometry is None:
            geometries.append(None)
        else:
            geometries.append((nodes, geometry))
    results = []
    count = len(geometries)
    for first_index in range(count):
        first = geometries[first_index]
        if first is None:
            continue
        first_nodes, (first_centroid, first_normal) = first
        for second_index in range(first_index + 1, count):
            second = geometries[second_index]
            if second is None:
                continue
            second_nodes, (second_centroid, second_normal) = second
            if not first_nodes.isdisjoint(second_nodes):
                continue
            if component[_ring_min_key(first_nodes)] == component[_ring_min_key(second_nodes)]:
                continue
            if _disorder_clash(first_nodes, second_nodes, atoms):
                continue
            distance = _distance(first_centroid, second_centroid)
            if distance < low or distance > high:
                continue
            normal_dot = max(-1.0, min(1.0, _vec_dot_product(first_normal, second_normal)))
            angle = math.degrees(math.acos(normal_dot))
            if angle > 90.0:
                angle = 180.0 - angle
            if angle > angle_max:
                continue
            results.append(
                (
                    first_nodes,
                    second_nodes,
                    first_centroid,
                    second_centroid,
                    distance,
                    angle,
                )
            )
    return sorted(
        results,
        key=lambda entry: (
            entry[4],
            len(entry[0]),
            len(entry[1]),
            repr(min(entry[0])),
            repr(min(entry[1])),
        ),
    )


def _ch_pi(
    atoms,
    rings,
    bonded_pairs,
    max_distance=_CH_PI_MAX,
):
    """C-H...pi contacts: a drawn C-H arm pointing at an aromatic ring.

    *rings* is again ``(nodes, edges)`` pairs.  A contact is a drawn covalent
    C-H pair whose hydrogen lies within *max_distance* of a ring's centroid.
    The donor's own ring is skipped (an aromatic C-H looks at its own pi
    cloud); a C-H of a substituent beside the ring is exactly the contact that
    should be drawn.

    Returns ``[(donor_key, hydrogen_key, ring_nodes, ring_centroid, distance)]``
    sorted by distance, then keys.
    """
    pairs = {frozenset(pair) for pair in bonded_pairs}
    hydrogen_arms = [
        pair
        for pair in pairs
        if any(atoms.get(key, {}).get("element", "").upper() in _HYDROGEN_LIKE for key in pair)
    ]
    ring_geometry = {}
    points = {key: atom["cart"] for key, atom in atoms.items()}
    for nodes, edges in rings:
        nodes = frozenset(nodes)
        geometry = _ring_geometry(nodes, points, edges)
        if geometry is not None:
            ring_geometry[nodes] = geometry
    results = []
    for arm in hydrogen_arms:
        carbon, hydrogen = sorted(arm, key=repr)
        carbon_atom = atoms.get(carbon)
        if carbon_atom is None or carbon_atom.get("element", "").upper() != "C":
            carbon, hydrogen = hydrogen, carbon
        if atoms.get(carbon, {}).get("element", "").upper() != "C":
            continue
        h_point = atoms.get(hydrogen, {}).get("cart")
        if h_point is None:
            continue
        for nodes, (centroid, _normal) in ring_geometry.items():
            if carbon in nodes:
                continue
            distance = _distance(h_point, centroid)
            if distance > max_distance or distance <= _EPSILON:
                continue
            results.append((carbon, hydrogen, nodes, centroid, distance))
    return sorted(
        results,
        key=lambda entry: (entry[4], repr(entry[0]), repr(entry[1]), repr(min(entry[2]))),
    )


def _short_contacts(
    atoms,
    bonded_pairs,
    overlap=_SHORT_CONTACT_OVERLAP,
    max_atoms=_MAX_ATOMS,
):
    """Van der Waals short contacts between any two drawn atoms.

    A pair is one when its distance is shorter than the sum of the van der
    Waals radii by at least *overlap* Angstrom and the pair is not covalently
    drawn.  Hydrogen (or deuterium) is skipped: every hydrogen sits inside the
    van der Waals sphere of something, and an H-based short-contact flood would
    bury the contacts that actually report close packing.  Different disorder
    components are alternatives and never contact each other.

    Uses a bucketed grid (the maximum contact distance is bounded by twice the
    largest radius) so packed supercells stay linear-ish; past ``max_atoms`` the
    pass is skipped outright, mirroring ``_MAX_FILL_ATOMS``.

    Returns ``[(first_key, second_key, distance, overlap_amount)]`` sorted by
    overlap (largest first), then distance and keys.
    """
    if len(atoms) > max_atoms:
        return []
    pairs = {frozenset(pair) for pair in bonded_pairs}
    radii = {}
    max_vdw = 0.0
    for key, atom in atoms.items():
        element = atom.get("element", "").upper()
        radius = float(atom.get("vdw_radius") or _FALLBACK_VDW_RADIUS)
        radii[key] = radius if element not in _HYDROGEN_LIKE else -1.0
        if element not in _HYDROGEN_LIKE and radius > max_vdw:
            max_vdw = radius
    if max_vdw <= 0.0:
        return []
    cell_width = 2.0 * max_vdw
    points = {key: atom["cart"] for key, atom in atoms.items()}
    results = []
    for first, atom in atoms.items():
        element = atoms[first].get("element", "").upper()
        if element in _HYDROGEN_LIKE:
            continue
        radius_a = radii[first]
        component_a = int(atoms[first].get("component", 0) or 0)
        point = atom["cart"]
        for second in _bucketed_neighbours(points, cell_width, point):
            if second <= first:
                continue
            other = atoms[second]
            if other.get("element", "").upper() in _HYDROGEN_LIKE:
                continue
            other_component = int(other.get("component", 0) or 0)
            if component_a and other_component and component_a != other_component:
                continue
            if frozenset((first, second)) in pairs:
                continue
            distance = _distance(point, other["cart"])
            if distance <= _EPSILON:
                continue
            overlap_amount = radius_a + radii[second] - distance
            if overlap_amount < overlap:
                continue
            results.append((first, second, distance, overlap_amount))
    return sorted(
        results,
        key=lambda entry: (-entry[3], entry[2], repr(entry[0]), repr(entry[1])),
    )


def _disorder_clash(nodes_a, nodes_b, atoms):
    """True when any atom of ring A is an alternate of one of ring B."""
    for key in nodes_a:
        first = int(atoms.get(key, {}).get("component", 0) or 0)
        if not first:
            continue
        for other in nodes_b:
            second = int(atoms.get(other, {}).get("component", 0) or 0)
            if second and second != first:
                return True
    return False


def _ring_min_key(nodes):
    """Smallest key of a ring's node set, for the component lookup."""
    return min(nodes, key=repr)
