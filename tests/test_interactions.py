"""Unit tests for the pure-Python interaction detectors (``interactions.py``).

No Blender, no gemmi: run them with either CPython or Blender's Python:

  python tests/test_interactions.py
  blender --background --factory-startup --python tests/test_interactions.py

The module is bpy-free by contract (like ``chemistry.py``), so it is loaded
straight from the package directory instead of importing the package.

Covers the four contacts CrystalViz draws between *drawn* fragments:

  * ``_h_bonds``       -- D-H...A hydrogen bonds (acceptors, distance, angle,
                          covalent-pair exclusion, D/H donors)
  * ``_pi_stacks``     -- aromatic ring pairs (centroid distance window, plane
                          angle, fused / same-component / disorder-clash gates)
  * ``_ch_pi``         -- C-H...pi contacts (donor must be carbon and outside
                          the ring, distance window)
  * ``_short_contacts``-- vdW overlap (hydrogen skip, covalent exclusion,
                          disorder components, atom-count gate, sort order)
"""

import importlib.util
import math
import os
import sys
import unittest

_PACKAGE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "crystalviz"
)
_spec = importlib.util.spec_from_file_location(
    "interactions", os.path.join(_PACKAGE_DIR, "interactions.py")
)
interactions = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(interactions)

# Van der Waals radii used by the short-contact fixtures (Angstrom).
VDW = {"H": 1.2, "C": 1.7, "N": 1.55, "O": 1.52, "F": 1.47}

_SQRT3 = 3.0**0.5


def atom(element, cart, vdw=None, component=0):
    """One atoms-dict record for the pure detectors."""
    return {
        "element": element,
        "cart": cart,
        "vdw_radius": vdw if vdw is not None else VDW.get(element, 1.5),
        "component": component,
    }


def regular_polygon(count, radius, z, offset=0.0):
    """Points of a regular planar polygon in the z=*z* plane, first on +x."""
    return [
        (
            radius * math.cos(2.0 * math.pi * index / count + offset),
            radius * math.sin(2.0 * math.pi * index / count + offset),
            z,
        )
        for index in range(count)
    ]


def ring_atoms(prefix, points, element="C", component=0):
    """{key: atom record} for one ring's nodes."""
    return {
        f"{prefix}{index}": atom(element, point, component=component)
        for index, point in enumerate(points)
    }


def ring_edges(prefix, count):
    """The polygon edge pairs of one ring."""
    return [(f"{prefix}{first}", f"{prefix}{(first + 1) % count}") for first in range(count)]


def tilt(points, angle_deg, axis="x"):
    """Rotate *points* around their origin about an axis, then return them."""
    angle = math.radians(angle_deg)
    cosine, sine = math.cos(angle), math.sin(angle)
    out = []
    for x, y, z in points:
        if axis == "x":
            out.append((x, y * cosine - z * sine, y * sine + z * cosine))
        elif axis == "y":
            out.append((x * cosine + z * sine, y, -x * sine + z * cosine))
        else:
            out.append((x * cosine - y * sine, x * sine + y * cosine, z))
    return out


def translate(points, dx=0.0, dy=0.0, dz=0.0):
    return [(x + dx, y + dy, z + dz) for x, y, z in points]


class HydrogenBondTest(unittest.TestCase):
    """D-H...A: acceptors, distance and angle gates, covalent exclusion."""

    def _donor(self):
        # O-D-H arm along +x; the acceptor goes somewhere beyond the hydrogen.
        return (
            {"O0": atom("O", (0.0, 0.0, 0.0)), "H0": atom("H", (1.0, 0.0, 0.0))},
            [frozenset(("O0", "H0"))],
        )

    def test_linear_hbond_is_detected(self):
        atoms, pairs = self._donor()
        atoms["N0"] = atom("N", (3.0, 0.0, 0.0))
        result = interactions._h_bonds(atoms, pairs)
        self.assertEqual(result, [("O0", "H0", "N0", 2.0)])

    def test_every_acceptor_element_is_detected(self):
        atoms, pairs = self._donor()
        for label, element in (("N0", "N"), ("O1", "O"), ("F0", "F"), ("S0", "S"), ("CL0", "CL")):
            atoms[label] = atom(element, (3.0, 0.0, 0.0))
        atoms["C0"] = atom("C", (5.0, 0.0, 0.0))  # 4.0 away: also not an acceptor
        result = interactions._h_bonds(atoms, pairs)
        self.assertEqual(len(result), 5, result)
        acceptors = sorted(entry[2] for entry in result)
        self.assertEqual(acceptors, ["CL0", "F0", "N0", "O1", "S0"], result)

    def test_donor_and_acceptor_are_not_their_own_partner(self):
        # The O donor also satisfies the acceptor set: it must not h-bond its
        # own hydrogen (distance 1.0 <= 2.5 would otherwise count it).
        atoms, pairs = self._donor()
        result = interactions._h_bonds(atoms, pairs)
        self.assertEqual(result, [])

    def test_distance_gate(self):
        atoms, pairs = self._donor()
        atoms["NEAR"] = atom("N", (3.4, 0.0, 0.0))  # H...A = 2.4  -> in range
        atoms["FAR"] = atom("N", (3.6, 0.0, 0.0))  # H...A = 2.6  -> out of range
        result = interactions._h_bonds(atoms, pairs)
        self.assertEqual([entry[2] for entry in result], ["NEAR"])

    def test_explicit_h_max(self):
        atoms, pairs = self._donor()
        atoms["N0"] = atom("N", (3.0, 0.0, 0.0))
        result = interactions._h_bonds(atoms, pairs, h_max=1.5)
        self.assertEqual(result, [])

    def test_angle_gate(self):
        atoms, pairs = self._donor()
        # Acceptor placed so the D-H...A angle is 180 - alpha for the +x arm.
        atoms["OK"] = atom(
            "N", (1.0 + 2.0 * math.cos(math.radians(40)), 2.0 * math.sin(math.radians(40)), 0.0)
        )
        atoms["BENT"] = atom(
            "N", (1.0 + 2.0 * math.cos(math.radians(100)), 2.0 * math.sin(math.radians(100)), 0.0)
        )
        atoms["BOUNDARY"] = atom(
            "N", (1.0 + 2.0 * math.cos(math.radians(60)), 2.0 * math.sin(math.radians(60)), 0.0)
        )
        result = interactions._h_bonds(atoms, pairs)
        self.assertEqual(sorted(entry[2] for entry in result), ["BOUNDARY", "OK"], result)

    def test_explicit_angle_min(self):
        atoms, pairs = self._donor()
        atoms["OK"] = atom(
            "N", (1.0 + 2.0 * math.cos(math.radians(40)), 2.0 * math.sin(math.radians(40)), 0.0)
        )
        result = interactions._h_bonds(atoms, pairs, angle_min=150.0)
        self.assertEqual(result, [])

    def test_covalently_bonded_pair_is_no_hbond(self):
        atoms, pairs = self._donor()
        atoms["N0"] = atom("N", (3.0, 0.0, 0.0))
        pairs.append(frozenset(("H0", "N0")))
        result = interactions._h_bonds(atoms, pairs)
        self.assertEqual(result, [])

    def test_deuterium_is_a_hydrogen_like_donor(self):
        atoms = {"O0": atom("O", (0.0, 0.0, 0.0)), "D0": atom("D", (1.0, 0.0, 0.0))}
        atoms["N0"] = atom("N", (3.0, 0.0, 0.0))
        result = interactions._h_bonds(atoms, [frozenset(("O0", "D0"))])
        self.assertEqual(result, [("O0", "D0", "N0", 2.0)])

    def test_non_hydrogen_arm_is_not_a_donor(self):
        atoms = {"O0": atom("O", (0.0, 0.0, 0.0)), "C0": atom("C", (1.4, 0.0, 0.0))}
        atoms["N0"] = atom("N", (4.0, 0.0, 0.0))
        result = interactions._h_bonds(atoms, [frozenset(("O0", "C0"))])
        self.assertEqual(result, [])

    def test_results_sorted_by_distance(self):
        atoms, pairs = self._donor()
        atoms["SHORT"] = atom("N", (2.6, 0.0, 0.0))  # H...A = 1.6
        atoms["LONG"] = atom("N", (3.4, 0.0, 0.0))  # H...A = 2.4
        result = interactions._h_bonds(atoms, pairs)
        self.assertEqual([entry[2] for entry in result], ["SHORT", "LONG"])


class PiStackTest(unittest.TestCase):
    """Aromatic ring pairs: geometry and the fused/component/disorder gates."""

    def _rings(self, ring_b_z=3.5, ring_b_tilt=0.0, ring_b_dx=0.0):
        points_a = regular_polygon(6, 1.4, 0.0)
        points_b = translate(
            tilt(regular_polygon(6, 1.4, 0.0), ring_b_tilt), dx=ring_b_dx, dz=ring_b_z
        )
        atoms = dict(ring_atoms("A", points_a))
        atoms.update(ring_atoms("B", points_b))
        rings = [
            (frozenset("A0 A1 A2 A3 A4 A5".split()), ring_edges("A", 6)),
            (frozenset("B0 B1 B2 B3 B4 B5".split()), ring_edges("B", 6)),
        ]
        return atoms, rings

    def _stack(self, atoms, rings, bonded_pairs=(), **kwargs):
        return interactions._pi_stacks(atoms, rings, list(bonded_pairs), **kwargs)

    def test_face_on_stack_is_detected(self):
        atoms, rings = self._rings(3.5)
        result = self._stack(atoms, rings)
        self.assertEqual(len(result), 1)
        nodes_a, nodes_b, centroid_a, centroid_b, distance, angle = result[0]
        self.assertEqual(nodes_a, frozenset("A0 A1 A2 A3 A4 A5".split()))
        self.assertEqual(nodes_b, frozenset("B0 B1 B2 B3 B4 B5".split()))
        self.assertAlmostEqual(distance, 3.5)
        self.assertAlmostEqual(angle, 0.0)
        self.assertTrue(all(abs(c) < 1e-9 for c in centroid_a))
        for axis, expected in enumerate((0.0, 0.0, 3.5)):
            self.assertAlmostEqual(centroid_b[axis], expected)

    def test_centroid_min_gate(self):
        atoms, rings = self._rings(2.5)  # 2.5 < low = 3.0
        self.assertEqual(self._stack(atoms, rings, low=3.0, high=3.9), [])

    def test_centroid_max_gate(self):
        atoms, rings = self._rings(4.2)  # 4.2 > high = 3.9
        self.assertEqual(self._stack(atoms, rings, low=3.0, high=3.9), [])

    def test_plane_angle_gate(self):
        atoms, rings = self._rings(3.5, ring_b_tilt=45.0)
        self.assertEqual(self._stack(atoms, rings, low=3.0, high=3.9, angle_max=30.0), [])
        atoms, rings = self._rings(3.5, ring_b_tilt=20.0)
        result = self._stack(atoms, rings, low=3.0, high=3.9, angle_max=30.0)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0][5], 20.0)

    def test_antiparallel_planes_still_stack(self):
        # Normals 170 degrees apart: the acute angle is 10 degrees and the
        # stack survives (the detector keeps min(angle, 180 - angle)).
        atoms, rings = self._rings(3.5, ring_b_tilt=170.0)
        result = self._stack(atoms, rings)
        self.assertEqual(len(result), 1)
        self.assertLessEqual(result[0][5], 30.0)

    def test_fused_rings_never_stack(self):
        # Coplanar squares sharing an edge: both have a usable plane and no
        # disorder, but the shared atoms make them one fused pi system.  The
        # disjoint check fires before the distance window, so no contact.
        atoms = {
            "A0": atom("C", (0.0, 0.0, 0.0)),
            "A1": atom("C", (2.0, 0.0, 0.0)),
            "A2": atom("C", (2.0, 2.0, 0.0)),
            "A3": atom("C", (0.0, 2.0, 0.0)),
            "B2": atom("C", (2.0, -2.0, 0.0)),
            "B3": atom("C", (0.0, -2.0, 0.0)),
        }
        rings = [
            (
                frozenset("A0 A1 A2 A3".split()),
                [("A0", "A1"), ("A1", "A2"), ("A2", "A3"), ("A3", "A0")],
            ),
            (
                frozenset("A0 A1 B2 B3".split()),
                [("A0", "A1"), ("A1", "B2"), ("B2", "B3"), ("B3", "A0")],
            ),
        ]
        # Sanity: both rings really have a plane, so the skip is the fusion.
        points = {key: record["cart"] for key, record in atoms.items()}
        for nodes, edges in rings:
            self.assertIsNotNone(interactions._ring_geometry(nodes, points, edges))
        self.assertEqual(self._stack(atoms, rings), [])

    def test_same_component_rings_never_stack(self):
        atoms, rings = self._rings(3.5)
        # A covalent linker between the rings pulls them into one connectivity
        # component: an intramolecular pair is a folded ring, not a contact.
        linked = self._stack(atoms, rings, bonded_pairs=[frozenset(("A0", "B0"))])
        self.assertEqual(linked, [])
        plain = self._stack(atoms, rings)
        self.assertEqual(len(plain), 1)

    def test_disorder_components_never_mix(self):
        atoms, rings = self._rings(3.5)
        for key in frozenset("A0 A1 A2 A3 A4 A5".split()):
            atoms[key]["component"] = 1
        for key in frozenset("B0 B1 B2 B3 B4 B5".split()):
            atoms[key]["component"] = 2
        self.assertEqual(self._stack(atoms, rings), [])

    def test_results_sorted_by_distance(self):
        atoms, rings = self._rings(3.5)
        # A third ring closer than the basic pair orders the output.
        points_c = translate(regular_polygon(6, 1.4, 0.0), dz=3.2)
        atoms.update(ring_atoms("C", points_c))
        rings = [
            (frozenset("A0 A1 A2 A3 A4 A5".split()), ring_edges("A", 6)),
            (frozenset("B0 B1 B2 B3 B4 B5".split()), ring_edges("B", 6)),
            (frozenset("C0 C1 C2 C3 C4 C5".split()), ring_edges("C", 6)),
        ]
        result = self._stack(atoms, rings)
        distances = [entry[4] for entry in result]
        self.assertEqual(distances, sorted(distances))
        self.assertLess(distances[0], distances[1])

    def test_rings_need_valid_geometry(self):
        # A ring whose atoms collapse into one point has no plane and is
        # never a stack partner, even when its pair sits in the window.
        atoms, rings = self._rings(3.5)
        for key in frozenset("B0 B1 B2 B3 B4 B5".split()):
            atoms[key]["cart"] = (0.0, 0.0, 3.5)
        self.assertEqual(self._stack(atoms, rings), [])


class CHPiTest(unittest.TestCase):
    """C-H...pi: a drawn C-H arm pointing at a (different) aromatic ring."""

    def _ring_and_donor(self, h_cart, donor="C", donor_in_ring=False):
        points = regular_polygon(6, 1.4, 0.0)
        atoms = dict(ring_atoms("A", points))
        if donor_in_ring:
            donor_key = "A0"
        else:
            donor_key = "ME0"
            atoms[donor_key] = atom(donor, (-1.0, 0.0, 2.4))
        atoms["H_ARM"] = atom("H", h_cart)
        edges = ring_edges("A", 6) + [(donor_key, "H_ARM")]
        rings = [(frozenset("A0 A1 A2 A3 A4 A5".split()), ring_edges("A", 6))]
        return atoms, rings, [frozenset(pair) for pair in edges]

    def test_basic_contact(self):
        # H at sqrt(0.6^2 + 1.2^2) ~ 1.34 from the centroid: in range.
        atoms, rings, pairs = self._ring_and_donor((-0.6, 0.0, 1.2))
        result = interactions._ch_pi(atoms, rings, pairs)
        self.assertEqual(len(result), 1)
        carbon, hydrogen, nodes, centroid, distance = result[0]
        self.assertEqual(carbon, "ME0")
        self.assertEqual(hydrogen, "H_ARM")
        self.assertEqual(nodes, frozenset("A0 A1 A2 A3 A4 A5".split()))
        self.assertAlmostEqual(distance, math.sqrt(0.6**2 + 1.2**2))

    def test_aromatic_c_h_is_not_a_contact(self):
        # The donor *is* a ring atom: its own pi cloud is not a contact.
        atoms, rings, pairs = self._ring_and_donor((0.0, 0.0, 1.2), donor="C", donor_in_ring=True)
        self.assertEqual(interactions._ch_pi(atoms, rings, pairs), [])

    def test_non_carbon_donor_is_not_a_contact(self):
        # An O-H arm near the ring is a hydrogen bond, not a C-H...pi.
        atoms, rings, pairs = self._ring_and_donor((-0.6, 0.0, 1.2), donor="O")
        self.assertEqual(interactions._ch_pi(atoms, rings, pairs), [])

    def test_distance_gate(self):
        atoms, rings, pairs = self._ring_and_donor((-0.6, 0.0, 3.7))
        result = interactions._ch_pi(atoms, rings, pairs)
        self.assertEqual(result, [])
        atoms, rings, pairs = self._ring_and_donor((-0.6, 0.0, 1.2))
        self.assertGreater(len(interactions._ch_pi(atoms, rings, pairs, max_distance=2.0)), 0)
        self.assertEqual(interactions._ch_pi(atoms, rings, pairs, max_distance=1.0), [])


class ShortContactTest(unittest.TestCase):
    """VdW short contacts: overlap, hydrogen/covalent/disorder gates."""

    def test_overlap_detected(self):
        # Two oxygens 2.6 A apart: overlap = 1.52 + 1.52 - 2.6 = 0.44.
        atoms = {"O0": atom("O", (0.0, 0.0, 0.0)), "O1": atom("O", (2.6, 0.0, 0.0))}
        result = interactions._short_contacts(atoms, [])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0][0], "O0")
        self.assertEqual(result[0][1], "O1")
        self.assertAlmostEqual(result[0][2], 2.6)
        self.assertAlmostEqual(result[0][3], 0.44)

    def test_overlap_gate(self):
        atoms = {"O0": atom("O", (0.0, 0.0, 0.0)), "O1": atom("O", (2.9, 0.0, 0.0))}
        self.assertEqual(interactions._short_contacts(atoms, [], overlap=0.2), [])
        result = interactions._short_contacts(atoms, [], overlap=0.1)
        self.assertEqual(len(result), 1)

    def test_carbons_bonded_are_excluded(self):
        atoms = {"C0": atom("C", (0.0, 0.0, 0.0)), "C1": atom("C", (1.5, 0.0, 0.0))}
        self.assertEqual(interactions._short_contacts(atoms, [frozenset(("C0", "C1"))]), [])
        # Unbonded, the same pair is a massive overlap.
        self.assertEqual(len(interactions._short_contacts(atoms, [])), 1)

    def test_hydrogen_is_never_a_contact_partner(self):
        atoms = {"O0": atom("O", (0.0, 0.0, 0.0)), "H0": atom("H", (1.2, 0.0, 0.0))}
        self.assertEqual(interactions._short_contacts(atoms, []), [])

    def test_disorder_components_never_mix(self):
        atoms = {
            "A0": atom("O", (0.0, 0.0, 0.0), component=1),
            "B0": atom("O", (2.6, 0.0, 0.0), component=2),
        }
        self.assertEqual(interactions._short_contacts(atoms, []), [])
        # Same component: the contact is real.
        atoms["B0"]["component"] = 1
        self.assertEqual(len(interactions._short_contacts(atoms, [])), 1)

    def test_atom_count_guard(self):
        atoms = {"O0": atom("O", (0.0, 0.0, 0.0)), "O1": atom("O", (2.6, 0.0, 0.0))}
        self.assertEqual(interactions._short_contacts(atoms, [], max_atoms=0), [])
        self.assertEqual(len(interactions._short_contacts(atoms, [], max_atoms=5)), 1)

    def test_fallback_vdw_radius(self):
        atoms = {
            "O0": {"element": "O", "cart": (0.0, 0.0, 0.0), "component": 0},
            "O1": {"element": "O", "cart": (2.4, 0.0, 0.0), "component": 0},
        }
        # No vdw_radius anywhere: the 1.5 fallback still yields a contact.
        self.assertEqual(len(interactions._short_contacts(atoms, [])), 1)

    def test_results_sorted_by_overlap(self):
        atoms = {
            "O0": atom("O", (0.0, 0.0, 0.0)),
            "A0": atom("N", (2.2, 0.0, 0.0)),  # overlap = 1.52 + 1.55 - 2.2 = 0.87
            "A1": atom("N", (2.9, 0.0, 0.0)),  # overlap = 0.17 < 0.2 -> not listed
            "C0": atom("C", (3.0, 0.0, 0.0)),  # overlap = 1.52 + 1.7 - 3.0 = 0.22
        }
        result = interactions._short_contacts(atoms, [])
        overlaps = [entry[3] for entry in result]
        self.assertEqual(overlaps, sorted(overlaps, reverse=True), result)


class HelperTest(unittest.TestCase):
    """The module's internal geometry/component helpers."""

    def test_distance_and_angle(self):
        self.assertAlmostEqual(interactions._distance((0.0, 0.0, 0.0), (3.0, 4.0, 0.0)), 5.0)
        self.assertAlmostEqual(
            interactions._angle_at((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)), 90.0
        )

    def test_components_partition(self):
        pairs = [frozenset(("C0", "C1")), frozenset(("C1", "C2"))]
        component = interactions._components(pairs, ("C0", "C1", "C2", "X0"))
        self.assertEqual(component["C0"], component["C1"])
        self.assertEqual(component["C0"], component["C2"])
        self.assertNotEqual(component["C0"], component["X0"])

    def test_cycle_order_rounds_a_polygon(self):
        edges = [("A0", "A1"), ("A1", "A2"), ("A2", "A3"), ("A3", "A0")]
        order = interactions._cycle_order(frozenset("A0 A1 A2 A3".split()), edges)
        self.assertEqual(len(order), 4)
        self.assertEqual(len(set(order)), 4)
        broken = [("A0", "A1"), ("A1", "A2")]
        self.assertIsNone(interactions._cycle_order(frozenset("A0 A1 A2".split()), broken))

    def test_ring_geometry_centroid_and_unit_normal(self):
        points = {
            "A0": (1.0, 0.0, 0.0),
            "A1": (0.0, 1.0, 0.0),
            "A2": (-1.0, 0.0, 0.0),
            "A3": (0.0, -1.0, 0.0),
        }
        edges = [("A0", "A1"), ("A1", "A2"), ("A2", "A3"), ("A3", "A0")]
        centroid, normal = interactions._ring_geometry(frozenset(points), points, edges)
        self.assertTrue(all(abs(c) < 1e-9 for c in centroid))
        self.assertEqual(normal, (0.0, 0.0, 1.0))

    def test_bucketed_neighbours(self):
        points = {
            (0, 0): (0.0, 0.0, 0.0),
            (1, 0): (1.9, 0.0, 0.0),
            (1, 1): (1.9, 1.9, 0.0),
            (5, 5): (9.9, 9.9, 0.0),
        }
        found = interactions._bucketed_neighbours(points, 1.0, (0.0, 0.0, 0.0))
        self.assertIn((0, 0), found)
        self.assertIn((1, 0), found)
        self.assertNotIn((5, 5), found)

    def test_ring_min_key_and_disorder_clash(self):
        nodes = frozenset("B3 B1 B2".split())
        self.assertEqual(interactions._ring_min_key(nodes), "B1")
        atoms = {
            "A0": atom("C", (0.0, 0.0, 0.0), component=1),
            "B0": atom("C", (1.0, 0.0, 0.0), component=2),
        }
        self.assertTrue(interactions._disorder_clash({"A0"}, {"B0"}, atoms))
        atoms["B0"]["component"] = 0
        self.assertFalse(interactions._disorder_clash({"A0"}, {"B0"}, atoms))

    def test_epsilon_and_threshold_constants(self):
        self.assertEqual(interactions._HBOND_H_MAX, 2.5)
        self.assertEqual(interactions._HBOND_ANGLE_MIN, 120.0)
        self.assertEqual(interactions._PI_STACK_MIN, 3.0)
        self.assertEqual(interactions._PI_STACK_MAX, 3.9)
        self.assertEqual(interactions._PI_STACK_ANGLE_MAX, 30.0)
        self.assertEqual(interactions._CH_PI_MAX, 3.5)
        self.assertEqual(interactions._SHORT_CONTACT_OVERLAP, 0.2)
        self.assertEqual(interactions._MAX_ATOMS, 50000)


if __name__ == "__main__":
    # Blender keeps its own CLI flags in ``sys.argv``, so ``unittest.main()``
    # would try to parse ``--background``.  Drive the runner explicitly and
    # print the RESULT line ``tests/run_all.ps1`` looks for.
    SUITE = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    RESULT = unittest.TextTestRunner(verbosity=2).run(SUITE)
    print("RESULT: ALL PASS" if RESULT.wasSuccessful() else "RESULT: FAIL")
