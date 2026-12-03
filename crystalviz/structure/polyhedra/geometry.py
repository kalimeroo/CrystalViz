"""Convex hull, face merging, topology and tube geometry."""

import math

from ...constants import _POLY_MIN_LIGANDS


def _polyhedron_geometry(atoms, centers, search, removed_quads=None):
    """Face/edge geometry for *centers*.

    ``search`` is the structure's shared ``_PolyhedronSearch``; the ligand
    lists it already memoised are reused.  Returns
    ``(vertices, faces, edges, built_centers)`` or ``None`` when no centre
    still has enough ligands to enclose a polyhedron.

    ``removed_quads`` lists the ``(site, tx, ty, tz)`` images the user just
    erased.  If any of them is a ligand of *center*, the whole polyhedron is
    dropped instead of being rebuilt around the remaining neighbours.
    """
    vertices = []
    faces = []
    edges = []
    built = []
    for center in centers:
        if not 0 <= center < len(atoms):
            continue
        ligands = search.ligands(
            atoms[center]["cart"],
            str(atoms[center].get("element", "X")).upper(),
        )
        if removed_quads and any(
            (site_index, tx, ty, tz) in removed_quads for _pos, site_index, (tx, ty, tz) in ligands
        ):
            # A ligand was erased: remove this polyhedron entirely rather
            # than re-enclosing the surviving neighbours.
            continue
        if len(ligands) < _POLY_MIN_LIGANDS:
            continue
        topology = _polyhedron_topology([item[0] for item in ligands])
        if topology is None:
            continue
        local_vertices, _kept, local_faces, local_edges = topology
        base = len(vertices)
        vertices.extend(local_vertices)
        faces.extend(tuple(base + index for index in loop) for loop in local_faces)
        edges.extend((base + first, base + second) for first, second in local_edges)
        built.append(center)
    if not vertices or not faces:
        return None
    return vertices, faces, edges, built


def _vec_sub(u, v):
    return (u[0] - v[0], u[1] - v[1], u[2] - v[2])


def _vec_add(u, v):
    return (u[0] + v[0], u[1] + v[1], u[2] + v[2])


def _vec_scale(u, factor):
    return (u[0] * factor, u[1] * factor, u[2] * factor)


def _vec_cross(u, v):
    return (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )


def _vec_dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def _vec_distance_squared(u, v):
    d = _vec_sub(u, v)
    return _vec_dot(d, d)


def _polygon_newell(loop, vertices):
    """Newell normal and plane offset for a polygon index loop."""
    normal = (0.0, 0.0, 0.0)
    count = len(loop)
    for position in range(count):
        u = vertices[loop[position]]
        v = vertices[loop[(position + 1) % count]]
        normal = _vec_add(
            normal,
            (
                (u[1] - v[1]) * (u[2] + v[2]),
                (u[2] - v[2]) * (u[0] + v[0]),
                (u[0] - v[0]) * (u[1] + v[1]),
            ),
        )
    length = math.sqrt(_vec_dot(normal, normal))
    if length <= 1e-12:
        return (0.0, 0.0, 0.0), 0.0
    unit = _vec_scale(normal, 1.0 / length)
    offset = _vec_dot(unit, vertices[loop[0]])
    return unit, offset


def _convex_hull_faces(vertices):
    """Convex hull faces of deduplicated display-unit positions.

    Returns index triples wound outward. The hull grows from an initial
    tetrahedron; every inserted point flips the visible faces over its
    horizon edges. All faces are re-oriented against the current interior
    centroid after each insertion, so winding never depends on input order.
    """
    n = len(vertices)
    if n < 4:
        return []
    index0 = 0
    index1 = max(range(n), key=lambda i: _vec_distance_squared(vertices[i], vertices[index0]))
    if _vec_distance_squared(vertices[index1], vertices[index0]) <= 1e-12:
        return []
    axis = _vec_sub(vertices[index1], vertices[index0])
    index2 = max(
        range(n),
        key=lambda i: _vec_dot(
            _vec_cross(_vec_sub(vertices[i], vertices[index0]), axis),
            _vec_cross(_vec_sub(vertices[i], vertices[index0]), axis),
        ),
    )
    if index2 == index0 or index2 == index1:
        if _vec_distance_squared(vertices[index2], vertices[index0]) <= 1e-12:
            return []
    plane_normal = _vec_cross(
        _vec_sub(vertices[index1], vertices[index0]),
        _vec_sub(vertices[index2], vertices[index0]),
    )
    plane_length = math.sqrt(_vec_dot(plane_normal, plane_normal))
    if plane_length <= 1e-12:
        return []
    index3 = max(
        range(n),
        key=lambda i: abs(_vec_dot(_vec_sub(vertices[i], vertices[index0]), plane_normal)),
    )
    if abs(_vec_dot(_vec_sub(vertices[index3], vertices[index0]), plane_normal)) <= 1e-9:
        return []  # all positions coplanar; no volume to enclose

    seeds = (index0, index1, index2, index3)
    faces = [
        (index0, index1, index2),
        (index0, index1, index3),
        (index0, index2, index3),
        (index1, index2, index3),
    ]
    tetra_centroid = _vec_scale(
        _vec_add(
            _vec_add(vertices[index0], vertices[index1]),
            _vec_add(vertices[index2], vertices[index3]),
        ),
        0.25,
    )
    faces = [
        (
            face
            if _vec_dot(
                _vec_cross(
                    _vec_sub(vertices[face[1]], vertices[face[0]]),
                    _vec_sub(vertices[face[2]], vertices[face[0]]),
                ),
                _vec_sub(
                    _vec_scale(
                        _vec_add(
                            _vec_add(vertices[face[0]], vertices[face[1]]),
                            vertices[face[2]],
                        ),
                        1.0 / 3.0,
                    ),
                    tetra_centroid,
                ),
            )
            > 0.0
            else (face[0], face[2], face[1])
        )
        for face in faces
    ]
    eps = 1e-6
    processed = list(seeds)
    for point_index in range(n):
        if point_index in seeds:
            continue
        point = vertices[point_index]
        visible = []
        for face in faces:
            a, b, c = (vertices[i] for i in face)
            if (
                _vec_dot(
                    _vec_cross(_vec_sub(b, a), _vec_sub(c, a)),
                    _vec_sub(point, a),
                )
                > eps
            ):
                visible.append(face)
        if not visible:
            processed.append(point_index)
            continue
        edge_counts = {}
        for face in visible:
            for position in range(3):
                edge = tuple(sorted((face[position], face[(position + 1) % 3])))
                edge_counts[edge] = edge_counts.get(edge, 0) + 1
        horizon = [edge for edge, count in edge_counts.items() if count == 1]
        if not horizon:  # defensive; cannot happen for a proper horizon
            continue
        visible_set = set(visible)
        faces = [face for face in faces if face not in visible_set] + [
            (edge[0], edge[1], point_index) for edge in horizon
        ]
        # Pivot strictly inside the current hull: the centroid of every point
        # processed so far (each lies in, or on, the current hull).
        pivot = _vec_scale(
            (
                sum(vertices[i][0] for i in processed) / len(processed),
                sum(vertices[i][1] for i in processed) / len(processed),
                sum(vertices[i][2] for i in processed) / len(processed),
            ),
            1.0,
        )
        oriented = []
        for face in faces:
            a, b, c = (vertices[i] for i in face)
            face_center = _vec_scale(_vec_add(_vec_add(a, b), c), 1.0 / 3.0)
            if (
                _vec_dot(
                    _vec_cross(_vec_sub(b, a), _vec_sub(c, a)),
                    _vec_sub(face_center, pivot),
                )
                > 0.0
            ):
                oriented.append(face)
            else:
                oriented.append((face[0], face[2], face[1]))
        faces = oriented
        processed.append(point_index)
    return faces


def _merge_coplanar_faces(faces, vertices):
    """Merge coplanar triangles into n-gons so square faces lose diagonals.

    Returns (polygon_loops, undirected_edge_set) over the input vertex list.
    """
    groups = {}
    for face in faces:
        unit, offset = _polygon_newell(face, vertices)
        key = (
            round(unit[0], 4),
            round(unit[1], 4),
            round(unit[2], 4),
            round(offset, 4),
        )
        groups.setdefault(key, []).append(face)
    merged = []
    for group in groups.values():
        if len(group) == 1:
            merged.append(group[0])
            continue
        # Coplanar triangles are wound consistently, so shared interior edges
        # appear in both directions; boundary edges chain into polygon loops.
        directed = []
        for face in group:
            for position in range(3):
                directed.append((face[position], face[(position + 1) % 3]))
        directed_set = set(directed)
        boundary = [(start, end) for (start, end) in directed if (end, start) not in directed_set]
        next_vertex = {}
        for start, end in boundary:
            existing = next_vertex.get(start)
            # two boundary edges may share a start vertex in non-simple
            # groups; keep pairing unambiguous by falling back
            if existing is not None and existing != end:
                next_vertex = None
                break
            next_vertex[start] = end
        if next_vertex is None:
            merged.extend(group)
            continue
        remaining = set(boundary)
        loops = []
        while remaining:
            start = next(iter(remaining))[0]
            loop = [start]
            while True:
                follower = next_vertex.get(loop[-1])
                if follower is None or (loop[-1], follower) not in remaining:
                    loop = None
                    break
                remaining.discard((loop[-1], follower))
                if follower == start:
                    break
                loop.append(follower)
            if loop is None or len(loop) < 3:
                loops = None
                break
            loops.append(loop)
        if loops is None:
            merged.extend(group)
            continue
        merged.extend(loops)
    return merged, {
        tuple(sorted((loop[i], loop[(i + 1) % len(loop)])))
        for loop in merged
        for i in range(len(loop))
    }


def _polyhedron_topology(points):
    """Return (vertices, faces, edges) for coordination polyhedron faces.

    ``points`` are display-unit positions. Coplanar hull triangles are merged
    into n-gons; the returned edges are the true polyhedron creases (no
    diagonals inside planar faces). Returns None when the positions do not
    enclose a volume.
    """
    deduplicated = []
    kept = []
    for index, point in enumerate(points):
        if any(_vec_distance_squared(point, previous) <= 1e-9 for previous in deduplicated):
            continue
        deduplicated.append(point)
        kept.append(index)
    faces = _convex_hull_faces(deduplicated)
    if not faces:
        return None
    faces, edges = _merge_coplanar_faces(faces, deduplicated)
    if not faces or not edges:
        return None
    pivot = _vec_scale(
        (
            sum(point[0] for point in deduplicated) / len(deduplicated),
            sum(point[1] for point in deduplicated) / len(deduplicated),
            sum(point[2] for point in deduplicated) / len(deduplicated),
        ),
        1.0,
    )
    oriented = []
    for loop in faces:
        unit, _offset = _polygon_newell(loop, deduplicated)
        center = _vec_scale(
            (
                sum(deduplicated[i][0] for i in loop) / len(loop),
                sum(deduplicated[i][1] for i in loop) / len(loop),
                sum(deduplicated[i][2] for i in loop) / len(loop),
            ),
            1.0,
        )
        if _vec_dot(unit, _vec_sub(center, pivot)) > 0.0:
            oriented.append(loop)
        else:
            oriented.append(tuple(reversed(loop)))
    edges = [
        (first, second)
        for first, second in edges
        if first < len(deduplicated) and second < len(deduplicated)
    ]
    # Drop vertices that never appear in a face or edge (interior points).
    used = sorted(
        {index for loop in oriented for index in loop}
        | {index for first, second in edges for index in (first, second)}
    )
    if not used:
        return None
    index_map = {old: new for new, old in enumerate(used)}
    compact_vertices = [deduplicated[index] for index in used]
    compact_kept = [kept[index] for index in used]
    compact_faces = [tuple(index_map[index] for index in loop) for loop in oriented]
    compact_edges = [(index_map[first], index_map[second]) for first, second in edges]
    return (compact_vertices, compact_kept, compact_faces, compact_edges)


def _polyhedron_edge_tube_geometry(vertices, edges, radius, resolution=8):
    """Return ``(vertices, faces)`` for thin cylinders along ``edges``.

    Polyhedron edges used to be a separate bevelled curve object; baking them
    into the site's face mesh keeps one editable object per site.  A zero
    radius (edge width 0) returns empty lists so the edge material simply
    stays unused.
    """
    if radius <= 0.0 or resolution < 3:
        return [], []
    tube_vertices = []
    tube_faces = []
    for first, second in edges:
        start = vertices[first]
        end = vertices[second]
        direction = (
            end[0] - start[0],
            end[1] - start[1],
            end[2] - start[2],
        )
        length = math.sqrt(direction[0] ** 2 + direction[1] ** 2 + direction[2] ** 2)
        if length <= 1e-12:
            continue
        axis = (
            direction[0] / length,
            direction[1] / length,
            direction[2] / length,
        )
        helper = (0.0, 0.0, 1.0) if abs(axis[2]) < 0.9 else (1.0, 0.0, 0.0)
        side_u = (
            axis[1] * helper[2] - axis[2] * helper[1],
            axis[2] * helper[0] - axis[0] * helper[2],
            axis[0] * helper[1] - axis[1] * helper[0],
        )
        side_length = math.sqrt(side_u[0] ** 2 + side_u[1] ** 2 + side_u[2] ** 2)
        if side_length <= 1e-12:
            continue
        side_u = (
            side_u[0] / side_length,
            side_u[1] / side_length,
            side_u[2] / side_length,
        )
        side_v = (
            axis[1] * side_u[2] - axis[2] * side_u[1],
            axis[2] * side_u[0] - axis[0] * side_u[2],
            axis[0] * side_u[1] - axis[1] * side_u[0],
        )
        base = len(tube_vertices)
        for point in (start, end):
            for step in range(resolution):
                angle = 2.0 * math.pi * step / resolution
                cosine = math.cos(angle)
                sine = math.sin(angle)
                tube_vertices.append(
                    (
                        point[0] + radius * (cosine * side_u[0] + sine * side_v[0]),
                        point[1] + radius * (cosine * side_u[1] + sine * side_v[1]),
                        point[2] + radius * (cosine * side_u[2] + sine * side_v[2]),
                    )
                )
        for step in range(resolution):
            following = (step + 1) % resolution
            tube_faces.append(
                (
                    base + step,
                    base + following,
                    base + resolution + following,
                    base + resolution + step,
                )
            )
    return tube_vertices, tube_faces
