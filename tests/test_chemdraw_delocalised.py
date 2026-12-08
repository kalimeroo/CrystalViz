"""ChemDraw depiction of delocalised oxo groups (1.5 bonds).

A carboxylate, carbonate, nitrate, phosphate, sulfate or sulfonate has more
terminal oxygens than its valence ladder can draw as genuine doubles.  Every
terminal X-O bond of such a group is drawn as a ChemDraw delocalised bond: one
solid stroke in the order-2 stream plus one dashed stroke (in a metal-touched
group only the coordinating oxygens are delocalised -- the CSD's own
dashed-where-coordinated rule -- so the metal-free oxygens keep their genuine
``X=O`` double).  The dashed stroke sits *inside* the O-X-O angle (toward the
other delocalised oxygen of the same centre) with the solid stroke *outside*,
like a hand-drawn nitrite or carboxylate.  A nitro ``N(=O)2`` or a sulfone
``S(=O)2`` spends its whole oxo budget and keeps its genuine doubles.

The dashes themselves are not baked into the segment stream: ``_chemdraw_segments``
appends each delocalised edge's inside line to a ``dash_strokes`` collector, and
the dedicated delocalised-dash object (``CGN_Bonds_Delocalised``, or one per
element in two-colour style) stores those lines as mesh edges that the
``CGN_GN_DelocalisedDash`` Geometry-Nodes graph resamples into the ChemDraw
dash run (Dash Length / Dash Gap mirror ``_CHEMDRAW_DASH_*`` in display units) —
the same instanced-dash architecture as the haptic dots.  The dashed strokes
never reach ``_BOND_SPATIAL_CACHE``, so a later grow reclassifies the union
graph with no ghost edges.

Run:
  blender --background --factory-startup --python test_chemdraw_delocalised.py
"""

import math
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: F401  (gemmi + repo root on sys.path)

import crystalviz

crystalviz.register()

FAILURES = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def length(segment):
    return math.sqrt(sum((segment[1][axis] - segment[0][axis]) ** 2 for axis in range(3)))


def cross(first, second):
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def unit(segment):
    delta = tuple(segment[1][axis] - segment[0][axis] for axis in range(3))
    size = math.sqrt(sum(value * value for value in delta))
    return tuple(value / size for value in delta)


def modifier_input(obj, name):
    """Value of a Geometry-Nodes modifier input, or None when not set."""
    node_group = obj.modifiers[0].node_group
    if node_group is None:
        return None
    identifier = None
    for item in node_group.interface.items_tree:
        if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name == name:
            identifier = item.identifier
            break
    if identifier is None:
        return None
    inputs = getattr(getattr(obj.modifiers[0], "properties", None), "inputs", None)
    input_value = getattr(inputs, identifier)
    if input_value is not None and hasattr(input_value, "value"):
        return input_value.value
    return obj.modifiers[0].get(identifier)


def check_rendering():
    """The carboxylate's two C-O edges become one solid order-2 stroke each,
    with the inside dashed lines going to the ``dash_strokes`` collector."""
    carbon = (0.0, 0.0, 0.0)
    oxygen_a = (1.25, 0.0, 0.0)
    oxygen_b = (-0.3, 1.2, 0.0)
    bonds = [(carbon, oxygen_a), (carbon, oxygen_b)]
    segments = [(first, second, "C", "O") for first, second in bonds]
    bond_orders = {
        crystalviz._bond_edge_key(first, second): (2 if index == 0 else 1)
        for index, (first, second) in enumerate(bonds)
    }
    delocalised = frozenset(bond_orders)

    dash_strokes = []
    rendered = crystalviz._chemdraw_segments(
        segments,
        bond_orders,
        {},
        bond_spacing=0.32,
        delocalised_edges=delocalised,
        dash_strokes=dash_strokes,
    )
    check(
        "carboxylate renders only order-2 strokes",
        all(int(segment[4]) == 2 for segment in rendered),
        str(sorted({int(segment[4]) for segment in rendered})),
    )
    check(
        "carboxylate draws one solid stroke per C-O (2 total)",
        len(rendered) == 2,
        str(len(rendered)),
    )
    check(
        "carboxylate collector gets one inside line per C-O",
        len(dash_strokes) == 2,
        str(len(dash_strokes)),
    )
    check(
        "collector lines are the full bond length",
        all(
            abs(length(line) - length(bond)) < 1e-6
            for line, bond in zip(dash_strokes, bonds, strict=True)
        ),
        str([round(length(line), 3) for line in dash_strokes]),
    )

    for index, (first, second) in enumerate(bonds):
        direction = unit((first, second))
        solid = [
            segment
            for segment in rendered
            if max(abs(value) for value in cross(unit(segment), direction)) < 1e-6
        ]
        dash = [
            line
            for line in dash_strokes
            if max(abs(value) for value in cross(unit(line), direction)) < 1e-6
        ]
        check(f"C-O {index + 1} has one solid stroke", len(solid) == 1, str(len(solid)))
        check(f"C-O {index + 1} has one collected dash line", len(dash) == 1, str(len(dash)))
        perpendicular = crystalviz._bond_perpendicular(direction, None, {})
        solid_offset = sum(solid[0][0][axis] * perpendicular[axis] for axis in range(3))
        dash_offset = sum(dash[0][0][axis] * perpendicular[axis] for axis in range(3))
        check(
            f"C-O {index + 1} draws the solid and dashed strokes on opposite sides",
            solid_offset * dash_offset < 0.0,
            f"solid={solid_offset:.3f} dash={dash_offset:.3f}",
        )


def check_inside_outside():
    """The dashed stroke of each O-X-O bond sits inside the angle, the solid
    stroke outside — the nitrite/carboxylate hand-drawing convention."""
    carbon = (0.0, 0.0, 0.0)
    oxygen_a = (1.25, 0.0, 0.0)
    oxygen_b = (-0.3, 1.2, 0.0)
    bonds = [(carbon, oxygen_a), (carbon, oxygen_b)]
    segments = [(first, second, "C", "O") for first, second in bonds]
    bond_orders = {
        crystalviz._bond_edge_key(first, second): (2 if index == 0 else 1)
        for index, (first, second) in enumerate(bonds)
    }
    delocalised = frozenset(bond_orders)
    directions = crystalviz._multiple_bond_plane_directions(segments, bond_orders)
    dash_strokes = []
    rendered = crystalviz._chemdraw_segments(
        segments,
        bond_orders,
        {},
        directions,
        bond_spacing=0.32,
        delocalised_edges=delocalised,
        dash_strokes=dash_strokes,
    )
    # The inside of the O-X-O angle at bond i is the side toward the other
    # oxygen: O_b -> O_a (and O_a -> O_b for the second bond).
    inside = {
        0: tuple(oxygen_b[axis] - oxygen_a[axis] for axis in range(3)),
        1: tuple(oxygen_a[axis] - oxygen_b[axis] for axis in range(3)),
    }
    for index, (first, second) in enumerate(bonds):
        direction = unit((first, second))
        solid = [
            segment
            for segment in rendered
            if max(abs(value) for value in cross(unit(segment), direction)) < 1e-6
        ]
        dash = [
            line
            for line in dash_strokes
            if max(abs(value) for value in cross(unit(line), direction)) < 1e-6
        ]
        check(f"O-C-O {index + 1}: one solid stroke", len(solid) == 1, str(len(solid)))
        check(f"O-C-O {index + 1}: one dash line", len(dash) == 1, str(len(dash)))

        def centre(segment):
            return tuple(0.5 * (segment[0][axis] + segment[1][axis]) for axis in range(3))

        bond_mid = centre((first, second))
        dash_dir = unit((bond_mid, centre(dash[0])))
        solid_dir = unit((bond_mid, centre(solid[0])))
        dash_dot = sum(dash_dir[axis] * inside[index][axis] for axis in range(3))
        solid_dot = sum(solid_dir[axis] * inside[index][axis] for axis in range(3))
        check(
            f"O-C-O {index + 1}: dashes inside the angle, solid outside",
            dash_dot > 0.0 and solid_dot < 0.0,
            f"dash dot={dash_dot:.3f} solid dot={solid_dot:.3f}",
        )


def check_shared_centre_planes():
    """Two double bonds of one centre (O=S=O, O=C=O) are drawn coplanar.

    Each double bond's offset is fitted independently over its own neighbour
    atoms, so without the shared-centre resolution a centre that carries two
    multiple bonds can get each offset tilted in its own plane and the strokes
    no longer read as one flat group.  The resolution forces every
    multiple-bond offset of one centre inside the shared plane of its bond
    axes; a near-linear cumulene spans nearly no plane, so its offsets end up
    sharing one stroke direction and the two double bonds stay parallel.
    """

    def offset_strokes(rendered, edge_key):
        """The two full-length order-2 offset strokes of one double bond."""
        axis = unit(edge_key)
        return [
            segment
            for segment in rendered
            if int(segment[4]) == 2
            and max(abs(value) for value in cross(unit(segment), axis)) < 1e-6
        ]

    def plane_distance(points, origin, direction_a, direction_b):
        normal = cross(direction_a, direction_b)
        size = math.sqrt(sum(value * value for value in normal))
        normal = tuple(value / size for value in normal)
        return max(
            abs(sum((point[axis] - origin[axis]) * normal[axis] for axis in range(3)))
            for point in points
        )

    # Bent sulfone: S with two genuine S=O doubles and two single-bond
    # carbons, deliberately not sitting in one plane so each per-edge fit
    # would tilt its own way without the shared-centre resolution.
    sulfur = (0.0, 0.0, 0.0)
    oxygen_a = (1.42, 0.08, 0.30)
    oxygen_b = (-0.66, 1.26, 0.12)
    carbon_a = (0.55, -0.85, 0.05)
    carbon_b = (-0.95, -0.95, -0.15)
    bends = [(sulfur, oxygen_a), (sulfur, oxygen_b), (sulfur, carbon_a), (sulfur, carbon_b)]
    segments = [
        (first, second, "S", "O" if index < 2 else "C")
        for index, (first, second) in enumerate(bends)
    ]
    orders = {
        crystalviz._bond_edge_key(first, second): (2 if index < 2 else 1)
        for index, (first, second) in enumerate(bends)
    }
    directions = crystalviz._multiple_bond_plane_directions(segments, orders)
    rendered = crystalviz._chemdraw_segments(segments, orders, {}, directions, bond_spacing=0.32)
    axis_a = unit((sulfur, oxygen_a))
    axis_b = unit((sulfur, oxygen_b))
    perp_a = directions[crystalviz._bond_edge_key(sulfur, oxygen_a)]
    perp_b = directions[crystalviz._bond_edge_key(sulfur, oxygen_b)]
    check(
        "O=S=O offsets are perpendicular to their own bonds",
        all(
            abs(sum(perp[index] * bond_axis[index] for index in range(3))) < 1e-6
            for perp, bond_axis in ((perp_a, axis_a), (perp_b, axis_b))
        ),
        f"perp_a={[round(v, 4) for v in perp_a]} perp_b={[round(v, 4) for v in perp_b]}",
    )
    shared_normal = cross(axis_a, axis_b)
    shared_size = math.sqrt(sum(value * value for value in shared_normal))
    shared_normal = tuple(value / shared_size for value in shared_normal)
    check(
        "O=S=O offsets lie in the plane of the two S=O bonds",
        all(
            abs(sum(perp[axis] * shared_normal[axis] for axis in range(3))) < 1e-6
            for perp in (perp_a, perp_b)
        ),
        f"dot_a={sum(perp_a[a] * shared_normal[a] for a in range(3)):.2e} "
        f"dot_b={sum(perp_b[a] * shared_normal[a] for a in range(3)):.2e}",
    )
    stroke_a = offset_strokes(rendered, crystalviz._bond_edge_key(sulfur, oxygen_a))
    stroke_b = offset_strokes(rendered, crystalviz._bond_edge_key(sulfur, oxygen_b))
    endpoints = []
    for stroke in stroke_a + stroke_b:
        endpoints.extend((stroke[0], stroke[1]))
    check(
        "O=S=O: both double bonds are two full strokes",
        len(stroke_a) == 2 and len(stroke_b) == 2,
    )
    check(
        "O=S=O stroke pairs are coplanar",
        plane_distance(endpoints, sulfur, axis_a, perp_a) < 1e-6,
        f"max distance={plane_distance(endpoints, sulfur, axis_a, perp_a):.2e}",
    )

    # Linear cumulene O=C=O: the two offsets resolve to one shared stroke
    # direction, keeping both double bonds parallel.
    carbon = (0.0, 0.0, 0.0)
    chain_a = (1.2, 0.1, 0.3)
    chain_b = (-0.95 * chain_a[0], -0.95 * chain_a[1], -0.95 * chain_a[2])
    chain_segments = [(carbon, chain_a, "C", "O"), (carbon, chain_b, "C", "O")]
    chain_edges = [(carbon, chain_a), (carbon, chain_b)]
    chain_orders = {crystalviz._bond_edge_key(first, second): 2 for first, second in chain_edges}
    chain_directions = crystalviz._multiple_bond_plane_directions(chain_segments, chain_orders)
    chain_rendered = crystalviz._chemdraw_segments(
        chain_segments, chain_orders, {}, chain_directions, bond_spacing=0.32
    )
    chain_perp_a = chain_directions[crystalviz._bond_edge_key(carbon, chain_a)]
    chain_perp_b = chain_directions[crystalviz._bond_edge_key(carbon, chain_b)]
    check(
        "O=C=O offsets are the same shared stroke direction",
        sum(chain_perp_a[axis] * chain_perp_b[axis] for axis in range(3)) > 1.0 - 1e-6,
        f"dot={sum(chain_perp_a[a] * chain_perp_b[a] for a in range(3)):.6f}",
    )
    chain_axis_a = unit((carbon, chain_a))
    chain_endpoints = []
    for stroke in offset_strokes(
        chain_rendered, crystalviz._bond_edge_key(carbon, chain_a)
    ) + offset_strokes(chain_rendered, crystalviz._bond_edge_key(carbon, chain_b)):
        chain_endpoints.extend((stroke[0], stroke[1]))
    check(
        "O=C=O stroke pairs are coplanar",
        plane_distance(chain_endpoints, carbon, chain_axis_a, chain_perp_a) < 1e-6,
        f"max distance={plane_distance(chain_endpoints, carbon, chain_axis_a, chain_perp_a):.2e}",
    )


def check_control_double_bond():
    """A genuine ketone C=O is still two full-length strokes."""
    carbon = (5.0, 0.0, 0.0)
    oxygen = (6.22, 0.0, 0.0)
    segments = [(carbon, oxygen, "C", "O")]
    bond_orders = {crystalviz._bond_edge_key(carbon, oxygen): 2}
    rendered = crystalviz._chemdraw_segments(
        segments, bond_orders, {}, bond_spacing=0.32, delocalised_edges=frozenset()
    )
    check("ketone renders two strokes", len(rendered) == 2, str(len(rendered)))
    check(
        "ketone strokes are full-length",
        all(length(segment) > 1.2 for segment in rendered),
        str([round(length(segment), 3) for segment in rendered]),
    )


def check_detection():
    """The chemistry adapter marks the resonance groups and nothing else."""
    segments = []
    radii = {}

    def add(first, second, element_a, element_b):
        segments.append((first, second, element_a, element_b))
        radii[crystalviz._bond_point_key(first)] = {
            "C": 0.76,
            "N": 0.71,
            "O": 0.66,
            "P": 1.07,
            "S": 1.05,
        }[element_a]
        radii[crystalviz._bond_point_key(second)] = {
            "C": 0.76,
            "N": 0.71,
            "O": 0.66,
            "P": 1.07,
            "S": 1.05,
        }[element_b]

    # Carboxylate: C0 with O1, O2 and the chain carbon C1.
    add((0.0, 0.0, 0.0), (1.25, 0.0, 0.0), "C", "O")  # C0-O1
    add((0.0, 0.0, 0.0), (-0.3, 1.2, 0.0), "C", "O")  # C0-O2
    add((0.0, 0.0, 0.0), (0.0, -1.5, 0.0), "C", "C")  # C0-C1
    # Nitro: N0 with O3, O4 and the chain carbon C2.
    add((10.0, 0.0, 0.0), (11.22, 0.0, 0.0), "N", "O")
    add((10.0, 0.0, 0.0), (10.0, 1.24, 0.0), "N", "O")
    add((10.0, 0.0, 0.0), (10.0, -1.47, 0.0), "N", "C")
    # Phosphate: P0 with four terminal oxygens.
    for point in ((21.52, 0.0, 0.0), (18.48, 0.0, 0.0), (20.0, 1.52, 0.0), (20.0, 0.0, 1.52)):
        add((20.0, 0.0, 0.0), point, "P", "O")
    # Sulfone: S0 with two terminal oxygens and two chain carbons.
    add((30.0, 0.0, 0.0), (31.43, 0.0, 0.0), "S", "O")
    add((30.0, 0.0, 0.0), (30.0, 1.43, 0.0), "S", "O")
    add((30.0, 0.0, 0.0), (30.0, -1.78, 0.0), "S", "C")
    add((30.0, 0.0, 0.0), (28.3, 0.9, 0.0), "S", "C")
    # Ketone: C4 with one terminal oxygen and two chain carbons.
    add((40.0, 0.0, 0.0), (41.22, 0.0, 0.0), "C", "O")
    add((40.0, 0.0, 0.0), (40.0, -1.51, 0.0), "C", "C")
    add((40.0, 0.0, 0.0), (40.0, 1.51, 0.0), "C", "C")

    marked = crystalviz._chemdraw_delocalised_edges(segments, radii)
    keys = {crystalviz._bond_edge_key(first, second) for first, second, _a, _b in segments}
    carboxylate = {
        crystalviz._bond_edge_key((0.0, 0.0, 0.0), (1.25, 0.0, 0.0)),
        crystalviz._bond_edge_key((0.0, 0.0, 0.0), (-0.3, 1.2, 0.0)),
    }
    phosphate = {
        crystalviz._bond_edge_key((20.0, 0.0, 0.0), point)
        for point in ((21.52, 0.0, 0.0), (18.48, 0.0, 0.0), (20.0, 1.52, 0.0), (20.0, 0.0, 1.52))
    }
    check("carboxylate is delocalised", carboxylate <= marked, str(len(carboxylate & marked)))
    check("phosphate is delocalised", phosphate <= marked, str(len(phosphate & marked)))
    check(
        "nitro, sulfone and ketone stay localized",
        not (marked & (keys - carboxylate - phosphate)),
        str(sorted(marked - carboxylate - phosphate)),
    )


def check_delocalised_shared_plane():
    """The two 1.5 strokes of a resonance O-X-O group share one stroke plane.

    A hypophosphite ``PO2H`` (or a carboxylate) centre is drawn as two
    delocalised 1.5 bonds: the valence ladder seeds one genuine ``X=O`` double
    (that edge is in ``bond_orders``) and the whole group is delocalised, so
    the *second* ``X-O`` edge is absent from ``bond_orders``.  The direction
    pass must fit and resolve that edge as a multiple bond too, or its strokes
    fall back to the arbitrary reference-axis perpendicular inside
    ``_chemdraw_segments`` and tilt out of the O-X-O plane -- both the solid
    stroke (in the rendered stream) and the collected dash line.
    """
    phosphorus = (0.0, 0.0, 0.0)
    oxygen_a = (1.42, 0.08, 0.30)
    oxygen_b = (-0.66, 1.26, 0.12)
    hydrogen_a = (0.55, -0.85, 0.05)
    hydrogen_b = (-0.95, -0.95, -0.15)
    bonds = [
        (phosphorus, oxygen_a),
        (phosphorus, oxygen_b),
        (phosphorus, hydrogen_a),
        (phosphorus, hydrogen_b),
    ]
    segments = [
        (first, second, "P", "O" if index < 2 else "H")
        for index, (first, second) in enumerate(bonds)
    ]
    # Hypophosphite bookkeeping: P is covalently 4-connected (2 H + 2 O), so
    # its (3, 5) ladder leaves one spare order — exactly one seeded P=O.  Both
    # P-O edges are terminal oxide, so the group is delocalised as a whole.
    edges = [crystalviz._bond_edge_key(first, second) for first, second in bonds]
    bond_orders = {edges[0]: 2}
    delocalised = frozenset((edges[0], edges[1]))
    directions = crystalviz._multiple_bond_plane_directions(segments, bond_orders, delocalised)
    dash_strokes = []
    rendered = crystalviz._chemdraw_segments(
        segments,
        bond_orders,
        {},
        directions,
        bond_spacing=0.32,
        delocalised_edges=delocalised,
        dash_strokes=dash_strokes,
    )

    axis_a = unit((phosphorus, oxygen_a))
    axis_b = unit((phosphorus, oxygen_b))
    shared_normal = cross(axis_a, axis_b)
    shared_size = math.sqrt(sum(value * value for value in shared_normal))
    shared_normal = tuple(value / shared_size for value in shared_normal)

    def stroke_points(axis, segments, dash_lines):
        points_out = []
        for segment in segments:
            if int(segment[4]) != 2:
                continue
            if max(abs(value) for value in cross(unit(segment), axis)) > 1e-6:
                continue
            points_out.extend((segment[0], segment[1]))
        for line in dash_lines:
            if max(abs(value) for value in cross(unit(line), axis)) > 1e-6:
                continue
            points_out.extend((line[0], line[1]))
        return points_out

    stroke_a = stroke_points(axis_a, rendered, dash_strokes)
    stroke_b = stroke_points(axis_b, rendered, dash_strokes)
    check(
        "PO2H delocalised bonds have strokes (not bare singles)",
        len(stroke_a) >= 2 and len(stroke_b) >= 2,
        f"a={len(stroke_a)} b={len(stroke_b)}",
    )
    worst = max(
        abs(sum((point[axis] - phosphorus[axis]) * shared_normal[axis] for axis in range(3)))
        for point in stroke_a + stroke_b
    )
    check(
        "PO2H delocalised stroke pairs are coplanar",
        worst < 1e-6,
        f"max out-of-plane={worst:.2e}",
    )
    perp_a = directions.get(edges[0])
    perp_b = directions.get(edges[1])
    check(
        "PO2H both P-O edges carry a fitted stroke direction",
        perp_a is not None and perp_b is not None,
        f"a={perp_a is not None} b={perp_b is not None}",
    )
    check(
        "PO2H offsets lie in the plane of the two P-O bonds",
        perp_b is not None
        and abs(sum(perp_b[axis] * shared_normal[axis] for axis in range(3))) < 1e-6,
        f"dot={sum(perp_b[a] * shared_normal[a] for a in range(3)):.2e}" if perp_b else "no perp",
    )
    check(
        "PO2H collector carries one dash line per P-O edge",
        len(dash_strokes) == 2,
        str(len(dash_strokes)),
    )


def check_two_color_bond_objects():
    """End-to-end: the two-colour half objects (solid and dash) colour each
    delocalised bond up to its middle.

    Drives the real ``_bond_objects`` path over a synthetic carboxylate
    (``C(=O)(O-)C``: two delocalised C-O bonds, one of them also a seeded
    double) with TWO_COLOR + ChemDraw + delocalised on, then reads the mesh
    edges of the ``CGN_Bonds_C|O_*_Order_2`` half objects *and* the element
    delocalised-dash objects back into cart space.  Every C-coloured piece of
    a bond (solid or dash) must lie entirely on the carbon side of that bond's
    true middle (from its cart endpoints) and every O-coloured piece on the
    oxygen side, with the boundary exactly at the middle: the solid and dashed
    strokes of a 1.5 bond each read as one colour up to the middle.
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.cgn_chemdraw = True
    scene.cgn_delocalised_bonds = True
    scene.cgn_bond_style = "TWO_COLOR"
    root = bpy.data.collections.new("SynthTwoColor")
    scene.collection.children.link(root)
    carbon = (0.0, 0.0, 0.0)
    oxygen_a = (1.25, 0.0, 0.0)
    oxygen_b = (-0.3, 1.2, 0.0)
    chain = (0.0, -1.5, 0.0)
    atoms = [
        {"element": "C", "cart": carbon, "covalent_radius": 0.76, "component": 0, "index": 0},
        {"element": "O", "cart": oxygen_a, "covalent_radius": 0.66, "component": 0, "index": 1},
        {"element": "O", "cart": oxygen_b, "covalent_radius": 0.66, "component": 0, "index": 2},
        {"element": "C", "cart": chain, "covalent_radius": 0.76, "component": 0, "index": 3},
    ]
    crystalviz._default_connectivity_pairs(scene, atoms, root)
    crystalviz._bond_objects(root, atoms, scene.cgn_connectivity_pairs)
    bpy.context.view_layer.update()

    def half_edges(element):
        obj = next(
            (
                o
                for o in root.objects
                if o.get("cgn_role") == "bonds"
                and not o.get("cgn_aromatic_torus")
                and o.get("cgn_pair") == "C|O"
                and str(o.get("cgn_bond_element", "")) == element
                and int(o.get("cgn_bond_order", 1)) == 2
            ),
            None,
        )
        if obj is None:
            return []
        vertices = obj.data.vertices
        return [
            {
                "element": element,
                "first": tuple(vertices[edge.vertices[0]].co[axis] * 10.0 for axis in range(3)),
                "second": tuple(vertices[edge.vertices[1]].co[axis] * 10.0 for axis in range(3)),
            }
            for edge in obj.data.edges
        ]

    def dash_half_edges(element):
        obj = next(
            (
                o
                for o in root.objects
                if o.get("cgn_role") == "bonds"
                and o.get("cgn_delocalised_dash")
                and str(o.get("cgn_bond_element", "")) == element
            ),
            None,
        )
        if obj is None:
            return []
        vertices = obj.data.vertices
        return [
            {
                "element": element,
                "first": tuple(vertices[edge.vertices[0]].co[axis] * 10.0 for axis in range(3)),
                "second": tuple(vertices[edge.vertices[1]].co[axis] * 10.0 for axis in range(3)),
            }
            for edge in obj.data.edges
        ]

    dash_c = next(
        (
            o
            for o in root.objects
            if o.get("cgn_delocalised_dash") and str(o.get("cgn_bond_element", "")) == "C"
        ),
        None,
    )
    dash_o = next(
        (
            o
            for o in root.objects
            if o.get("cgn_delocalised_dash") and str(o.get("cgn_bond_element", "")) == "O"
        ),
        None,
    )
    check(
        "two-colour: element delocalised-dash objects exist",
        dash_c is not None and dash_o is not None,
        f"C={dash_c is not None} O={dash_o is not None}",
    )
    check(
        "two-colour: each dash half holds one edge per C-O bond",
        dash_c is not None
        and len(dash_c.data.edges) == 2
        and dash_o is not None
        and len(dash_o.data.edges) == 2,
        f"C={len(dash_c.data.edges) if dash_c else 0} O={len(dash_o.data.edges) if dash_o else 0}",
    )
    for element, dash_obj in (("C", dash_c), ("O", dash_o)):
        if dash_obj is None:
            continue
        name = getattr(modifier_input(dash_obj, "Material"), "name", None)
        check(
            f"two-colour: {element} dash halves paint the element material",
            name == f"CGN_Mat_{element}",
            str(name),
        )

    pieces = half_edges("C") + half_edges("O") + dash_half_edges("C") + dash_half_edges("O")
    check(
        "two-colour: solid and dash half objects exist",
        len(pieces) >= 8,
        f"{len(pieces)} pieces",
    )

    # Recover the delocalised bonds as drawn (the spatial search kept one
    # orientation per edge, C end first for this synthetic structure).
    radii = {
        crystalviz._bond_point_key(atom["cart"]): float(atom.get("covalent_radius", 0.0))
        for atom in atoms
    }
    # ``_BOND_SPATIAL_CACHE`` is rebound by ``structure.bonds`` at build time,
    # so it is read through the owning module, never the facade.
    cache = crystalviz.structure.bonds._BOND_SPATIAL_CACHE
    delocalised = crystalviz._chemdraw_delocalised_edges(cache["segments"], radii)
    bonds = []
    for first, second, element_a, element_b in cache["segments"]:
        key = crystalviz._bond_edge_key(first, second)
        if key in delocalised and (element_a, element_b) in (("C", "O"), ("O", "C")):
            bonds.append((first, second) if element_a == "C" else (second, first))
    check(
        "two-colour: both carboxylate C-O bonds are perceived delocalised",
        len(bonds) == 2,
        f"{len(bonds)} bonds",
    )

    failures = []
    for first, second in bonds:
        delta = tuple(second[xyz] - first[xyz] for xyz in range(3))
        length = math.sqrt(sum(value * value for value in delta))
        unit = tuple(value / length for value in delta)
        middle = 0.5 * length
        bond_pieces = []
        for piece in pieces:
            first_point, second_point = piece["first"], piece["second"]
            mid_projection = 0.5 * (
                sum((first_point[xyz] - first[xyz]) * unit[xyz] for xyz in range(3))
                + sum((second_point[xyz] - first[xyz]) * unit[xyz] for xyz in range(3))
            )
            delta_point = tuple(second_point[xyz] - first_point[xyz] for xyz in range(3))
            delta_size = math.sqrt(sum(value * value for value in delta_point))
            parallel = (
                abs(sum(delta_point[xyz] * unit[xyz] for xyz in range(3))) > 0.99 * delta_size
                if delta_size > 0
                else False
            )
            if not parallel:
                continue
            if -0.2 <= mid_projection <= length + 0.2:
                bond_pieces.append((piece, mid_projection))

        c_ends = [
            max(
                sum(p[xyz] * unit[xyz] for xyz in range(3))
                for p in (piece["first"], piece["second"])
            )
            for piece, _projection in bond_pieces
            if piece["element"] == "C"
        ]
        o_starts = [
            min(
                sum(p[xyz] * unit[xyz] for xyz in range(3))
                for p in (piece["first"], piece["second"])
            )
            for piece, _projection in bond_pieces
            if piece["element"] == "O"
        ]
        c_starts = [
            min(
                sum(p[xyz] * unit[xyz] for xyz in range(3))
                for p in (piece["first"], piece["second"])
            )
            for piece, _projection in bond_pieces
            if piece["element"] == "C"
        ]
        o_ends = [
            max(
                sum(p[xyz] * unit[xyz] for xyz in range(3))
                for p in (piece["first"], piece["second"])
            )
            for piece, _projection in bond_pieces
            if piece["element"] == "O"
        ]
        if not c_ends or not o_starts:
            failures.append("missing colour side")
            continue
        if max(c_ends) > middle + 1e-6:
            failures.append(f"C past middle: {max(c_ends):.3f} > {middle:.3f}")
        if min(o_starts) < middle - 1e-6:
            failures.append(f"O before middle: {min(o_starts):.3f} < {middle:.3f}")
        if max(c_ends) < middle - 1e-6:
            failures.append(f"C colour stops short of middle: {max(c_ends):.3f} < {middle:.3f}")
        if min(o_starts) > middle + 1e-6:
            failures.append(f"O colour starts past middle: {min(o_starts):.3f} > {middle:.3f}")
        if min(c_starts) > 1e-6 or max(o_ends) < length - 1e-6:
            failures.append(
                f"coverage gap: C[{min(c_starts):.3f}..{max(c_ends):.3f}] "
                f"O[{min(o_starts):.3f}..{max(o_ends):.3f}] over [0.000..{length:.3f}]"
            )
    check(
        "two-colour: half objects colour each bond up to its middle",
        not failures,
        "; ".join(failures[:3]) if failures else f"{len(bonds)} bonds checked",
    )


def check_gn_delocalised_dash():
    """End-to-end, single colour: the dedicated dashed layer and its graph.

    The carboxylate drives ``_bond_objects`` with ChemDraw + delocalised on:
    one ``CGN_Bonds_Delocalised`` object stores the inside stroke lines (one
    mesh edge per bond, never baked dashes), the ``CGN_GN_DelocalisedDash``
    group instances the dash run with Dash Length / Dash Gap mirroring
    ``_CHEMDRAW_DASH_*`` in display units, the radius follows the Multiple Bond
    Radius slider (not the general Bond Radius), the single-colour material is
    the dedicated bond material, and the dashes never leak into the spatial
    cache.  Toggling delocalised off removes the object entirely.
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.cgn_chemdraw = True
    scene.cgn_delocalised_bonds = True
    scene.cgn_bond_style = "SINGLE_COLOR"
    root = bpy.data.collections.new("SynthDashGN")
    root["cgn_role"] = "structure"
    scene.collection.children.link(root)
    scene.cgn_active_structure = root.name
    carbon = (0.0, 0.0, 0.0)
    oxygen_a = (1.25, 0.0, 0.0)
    oxygen_b = (-0.3, 1.2, 0.0)
    chain = (0.0, -1.5, 0.0)
    atoms = [
        {
            "element": "C",
            "cart": carbon,
            "covalent_radius": 0.76,
            "vdw_radius": 1.7,
            "component": 0,
            "index": 0,
        },
        {
            "element": "O",
            "cart": oxygen_a,
            "covalent_radius": 0.66,
            "vdw_radius": 1.52,
            "component": 0,
            "index": 1,
        },
        {
            "element": "O",
            "cart": oxygen_b,
            "covalent_radius": 0.66,
            "vdw_radius": 1.52,
            "component": 0,
            "index": 2,
        },
        {
            "element": "C",
            "cart": chain,
            "covalent_radius": 0.76,
            "vdw_radius": 1.7,
            "component": 0,
            "index": 3,
        },
    ]
    crystalviz._default_connectivity_pairs(scene, atoms, root)
    crystalviz._bond_objects(root, atoms, scene.cgn_connectivity_pairs)
    bpy.context.view_layer.update()

    objects = [
        o for o in root.objects if o.get("cgn_role") == "bonds" and o.get("cgn_delocalised_dash")
    ]
    check("single-colour: one delocalised dash object", len(objects) == 1, str(len(objects)))
    if not objects:
        return
    obj = objects[0]
    check(
        "dash object stores the inside strokes only",
        len(obj.data.edges) == 2,
        str(len(obj.data.edges)),
    )
    check(
        "dash object is never a scene bond pair/order",
        not obj.get("cgn_pair") and not obj.get("cgn_bond_order"),
        f"pair={obj.get('cgn_pair')} order={obj.get('cgn_bond_order')}",
    )
    check(
        "dash inputs follow the ChemDraw dash length",
        abs(
            modifier_input(obj, "Dash Length")
            - crystalviz._CHEMDRAW_DASH_LENGTH * crystalviz._DISPLAY_SCALE
        )
        < 1e-6,
        str(modifier_input(obj, "Dash Length")),
    )
    check(
        "dash inputs follow the ChemDraw dash gap",
        abs(
            modifier_input(obj, "Dash Gap")
            - crystalviz._CHEMDRAW_DASH_GAP * crystalviz._DISPLAY_SCALE
        )
        < 1e-6,
        str(modifier_input(obj, "Dash Gap")),
    )

    node_group = obj.modifiers[0].node_group
    check(
        "dash object uses the dedicated delocalised-dash graph",
        node_group is not None and node_group.name == crystalviz._NODE_GROUP_DELOCALISED_DASH,
        str(getattr(node_group, "name", None)),
    )
    check(
        "delocalised graph exists as a shared group",
        bpy.data.node_groups.get(crystalviz._NODE_GROUP_DELOCALISED_DASH) is not None,
    )
    if node_group is not None:
        align_rotation = [
            node
            for node in node_group.nodes
            if node.bl_idname == "FunctionNodeAlignRotationToVector"
        ]
        check(
            "dash graph aligns cylinders with Align Rotation to Vector on Z",
            len(align_rotation) == 1 and align_rotation[0].axis == "Z",
            str(
                [
                    (node.bl_idname, getattr(node, "axis", None))
                    for node in node_group.nodes
                    if "Align" in node.bl_idname
                ]
            ),
        )
        check(
            "dash graph has no deprecated Align Euler to Vector node",
            not any(
                node.bl_idname == "FunctionNodeAlignEulerToVector" for node in node_group.nodes
            ),
        )
        check(
            "dash fragments are shaded by the Smooth by Angle node",
            any(
                node.bl_idname == "GeometryNodeGroup"
                and node.node_tree is not None
                and node.node_tree.name == crystalviz._NODE_GROUP_SMOOTH_BY_ANGLE
                for node in node_group.nodes
            ),
        )
        check(
            "dash graph keeps no plain Set Shade Smooth node",
            not any(node.bl_idname == "GeometryNodeSetShadeSmooth" for node in node_group.nodes),
        )
        smooth = [
            node
            for node in node_group.nodes
            if node.bl_idname == "GeometryNodeGroup"
            and node.node_tree is not None
            and node.node_tree.name == crystalviz._NODE_GROUP_SMOOTH_BY_ANGLE
        ]
        if smooth:
            check(
                "smooth-by-angle threshold is 89 degrees",
                abs(
                    smooth[0].inputs["Angle"].default_value
                    - math.radians(crystalviz._HAPTIC_SHADE_SMOOTH_ANGLE)
                )
                < 1e-6,
                str(smooth[0].inputs["Angle"].default_value),
            )
            check(
                "smooth-by-angle ignore sharpness is checked",
                bool(smooth[0].inputs["Ignore Sharpness"].default_value),
                str(smooth[0].inputs["Ignore Sharpness"].default_value),
            )

    # The radius follows the Multiple Bond Radius slider (the dashed stroke
    # replaces the second stroke of the 1.5 bond), never the general scale.
    base = float(obj["cgn_delocalised_base_bond_radius"])
    vdw_c = 1.7
    vdw_o = 1.52
    expected = crystalviz._bond_radius(
        vdw_c, vdw_o, crystalviz._current_model(scene)
    ) * crystalviz._CHEMDRAW_MULTIPLE_BOND_RADIUS_SCALE.get(2, 1.0)
    check(
        "stored base radius is the order-2 bond radius",
        abs(base - expected) < 1e-6,
        f"{base} vs {expected}",
    )
    scene.cgn_multiple_bond_radius_scale = 1.4
    crystalviz._update_delocalised_dash_style(scene, bpy.context)
    check(
        "radius updater rescales the dash modifier input",
        abs(modifier_input(obj, "Radius") - base * 1.4) < 1e-6,
        f"{modifier_input(obj, 'Radius')} vs {base * 1.4}",
    )
    scene.cgn_multiple_bond_radius_scale = 1.0
    crystalviz._update_delocalised_dash_style(scene, bpy.context)
    scene.cgn_bond_radius_scale = 2.0
    crystalviz._update_bond_radius_scale(scene, bpy.context)
    check(
        "general bond radius scale leaves the dashes untouched",
        abs(modifier_input(obj, "Radius") - base) < 1e-6,
        str(modifier_input(obj, "Radius")),
    )
    scene.cgn_bond_radius_scale = 1.0

    # Single-colour dashes share the scene bond colour material.
    material = modifier_input(obj, "Material")
    check(
        "single-colour dashed layer uses the dedicated bond material",
        getattr(material, "name", None) == "CGN_Delocalised_Dash_Mat",
        str(getattr(material, "name", None)),
    )
    crystalviz._update_bond_color(scene, bpy.context)
    material = modifier_input(obj, "Material")
    check(
        "bond colour edit refreshes the dash material",
        getattr(material, "name", None) == "CGN_Delocalised_Dash_Mat",
        str(getattr(material, "name", None)),
    )

    # The inside stroke lines are display-only: they never enter the spatial
    # cache, so a later grow reclassifies the union graph with no ghost edges.
    cache = crystalviz.structure.bonds._BOND_SPATIAL_CACHE
    atom_keys = {crystalviz._bond_point_key(atom["cart"]) for atom in atoms}
    leaked = [
        segment
        for segment in cache["segments"]
        if crystalviz._bond_point_key(segment[0]) not in atom_keys
        or crystalviz._bond_point_key(segment[1]) not in atom_keys
    ]
    check(
        "dash strokes never leak into the spatial cache",
        not leaked,
        str(len(leaked)),
    )

    # Toggling the delocalised toggle off removes the object (the solid
    # strokes of the 1.5 bonds drop too, since the group is no longer drawn).
    scene.cgn_delocalised_bonds = False
    crystalviz._bond_objects(root, atoms, scene.cgn_connectivity_pairs)
    check(
        "delocalised off: dash object removed",
        not [o for o in root.objects if o.get("cgn_delocalised_dash")],
    )


def main():
    check_rendering()
    check_inside_outside()
    check_shared_centre_planes()
    check_delocalised_shared_plane()
    check_control_double_bond()
    check_detection()
    check_two_color_bond_objects()
    check_gn_delocalised_dash()


main()
print("TOTAL FAILURES:", len(FAILURES))
print("RESULT:", "ALL PASS" if not FAILURES else "FAIL")
sys.exit(0 if not FAILURES else 1)
