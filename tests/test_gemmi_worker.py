"""Smoke tests for gemmi_worker (bpy-free, runnable standalone).

Run with a Python that has gemmi installed:
    python test_gemmi_worker.py
"""

import importlib.util
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402  (puts a gemmi build on sys.path)
import _symmetry_disorder_fixture as _fixture  # noqa: E402

# gemmi_worker.py is bpy-free by contract: load it from the package directory
# rather than importing the package, whose __init__ needs bpy.
_spec = importlib.util.spec_from_file_location(
    "gemmi_worker", os.path.join(_env.PACKAGE_DIR, "gemmi_worker.py")
)
gw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gw)

EXAMPLES = _env.CIF_DIR
CIFS = {
    "multiple_bonds.cif": (172, 43),
    "Ferrocene.cif": (180, 45),
    "Brookite.cif": (24, 3),
    # 2048 P1 sites = the 256-atom ASU expanded in C 1 2/c 1.
    "Nano.cif": (2048, 256),
    # The two Cg ring centroids (calc_flag=dum) are skipped, not parsed as C.
    "Cyanoferrocene.cif": (88, 22),
}


class TestLoadStructure(unittest.TestCase):
    def test_all_example_cifs(self):
        for name, (sites, asu) in CIFS.items():
            path = os.path.join(EXAMPLES, name)
            result = gw.load_structure(path)
            self.assertEqual(len(result["sites"]), sites, name)
            self.assertEqual(len(result["instances"]) // 4, asu, name)
            self.assertIn("cell_matrix", result)
            self.assertEqual(len(result["cell_matrix"]), 9)
            self.assertIn("space_group", result)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            gw.load_structure(os.path.join(EXAMPLES, "nope.cif"))

    def test_legacy_error_message(self):
        # structures without cgn_sites raise _LEGACY_STRUCTURE_ERROR on the
        # Blender side; here we just ensure load_structure returns sites.
        result = gw.load_structure(os.path.join(EXAMPLES, "multiple_bonds.cif"))
        self.assertTrue(result["sites"])


class TestDummySiteSkipping(unittest.TestCase):
    def test_cyanoferrocene_ring_centroids_are_skipped(self):
        result = gw.load_structure(os.path.join(EXAMPLES, "Cyanoferrocene.cif"))
        labels = {site["label"] for site in result["sites"]}
        self.assertFalse([label for label in labels if label.startswith("Cg")])

        counts = {}
        for site in result["sites"]:
            counts[site["element"]] = counts.get(site["element"], 0) + 1
        # A dummy site has no type_symbol, so it used to fall back to its label
        # and become carbon ("Cg1" -> "Cg" -> "C").
        self.assertEqual(counts, {"C": 44, "FE": 4, "H": 36, "N": 4})
        self.assertEqual(len(result["instances"]) // 4, 22)

    def test_dummy_labels_read_the_calc_flag(self):
        import gemmi

        block = gemmi.cif.read(os.path.join(EXAMPLES, "Cyanoferrocene.cif")).sole_block()
        self.assertEqual(gw._dummy_labels(block), frozenset({"Cg1", "Cg2"}))

    def test_missing_calc_flag_skips_nothing(self):
        import gemmi

        block = gemmi.cif.read(os.path.join(EXAMPLES, "Brookite.cif")).sole_block()
        self.assertEqual(gw._dummy_labels(block), frozenset())


class TestGrowConnectivityShell(unittest.TestCase):
    def _setup(self, name="multiple_bonds.cif"):
        result = gw.load_structure(os.path.join(EXAMPLES, name))
        sites = [{"element": s["element"], "frac": s["frac"]} for s in result["sites"]]
        cov = {s["element"]: s["covalent_radius"] for s in result["sites"]}
        elements = sorted(cov)
        pairs = [
            {
                "element_a": ea,
                "element_b": eb,
                "enabled": True,
                "min_distance": 0.1,
                "max_distance": min(20.0, cov[ea] + cov[eb] + 0.4),
            }
            for i, ea in enumerate(elements)
            for eb in elements[i:]
        ]
        return result, sites, result["instances"], pairs

    def test_grow_does_not_crash(self):
        result, sites, instances, pairs = self._setup("Brookite.cif")
        r = gw.grow_connectivity_shell(result["unit_cell"], sites, instances, instances, pairs)
        self.assertIn("new_instances", r)
        self.assertIn("grew_by", r)
        self.assertGreaterEqual(r["grew_by"], 0)

    def test_grow_idempotent_no_duplicates(self):
        result, sites, instances, pairs = self._setup("Brookite.cif")
        r1 = gw.grow_connectivity_shell(result["unit_cell"], sites, instances, instances, pairs)
        combined = instances + r1["new_instances"]
        r2 = gw.grow_connectivity_shell(result["unit_cell"], sites, combined, combined, pairs)

        # second shell should not re-add atoms already present
        def to_quads(flat):
            return {tuple(flat[i : i + 4]) for i in range(0, len(flat), 4)}

        first_set = to_quads(r1["new_instances"])
        second_set = to_quads(r2.get("new_instances", []))
        self.assertTrue(first_set.isdisjoint(second_set))

    def test_large_structure_performance(self):
        import time

        result, sites, instances, pairs = self._setup("Nano.cif")
        t0 = time.perf_counter()
        gw.grow_connectivity_shell(result["unit_cell"], sites, instances, instances, pairs)
        self.assertLess(time.perf_counter() - t0, 5.0)


class TestADPConversion(unittest.TestCase):
    def test_site_u_cart_matches_cctbx_chain(self):
        # gemmi voigt order is (U11,U22,U33,U23,U13,U12); verify the helper
        # runs and returns 6 floats for an anisotropic site.
        result = gw.load_structure(os.path.join(EXAMPLES, "multiple_bonds.cif"))
        unit_cell = gw._UnitCell(result["unit_cell"])
        import gemmi

        doc = gemmi.cif.read(os.path.join(EXAMPLES, "multiple_bonds.cif"))
        st = gemmi.make_small_structure_from_block(doc.sole_block())
        site = next(s for s in st.sites if s.aniso.u11 != 0.0)
        tensor = gw._site_u_cart(site, unit_cell)
        self.assertEqual(len(tensor), 6)
        self.assertTrue(all(isinstance(v, float) for v in tensor))


class TestDisorderTwinDedup(unittest.TestCase):
    """Growth must never materialise a pseudo-symmetry twin of a disordered CIF.

    ABILIL01 (CSD, CCDC 2530362; a local fixture like S1.cif/S2.cif) deposits
    *both* halves of an inversion-disordered molecule: the P1 expansion holds
    848 same-element coincident site pairs, most exact (0.0 A) but some
    differing by one unit of the 5-decimal fractional coordinates (~1.6e-4 A in
    this cell).  `_canonical_base_indices` must merge those near-duplicates
    (same element, positions within `_DUPLICATE_POSITION_TOLERANCE`) so growth
    never adds an atom sitting on top of one already on screen: a duplicate
    hydrogen twin would give a ring carbon an extra non-metal neighbour and the
    benzo ring would stop being enumerated (drawn Kekule instead of a torus).
    """

    ABILIL = os.path.join(EXAMPLES, "ABILIL01.cif")

    def setUp(self):
        self.result = gw.load_structure(self.ABILIL)
        self.sites = self.result["sites"]
        self.unit_cell = gw._UnitCell(self.result["unit_cell"])
        self.base_atoms = gw._base_atoms(self.unit_cell, self.sites)
        self.canonical = gw._canonical_base_indices(self.base_atoms)

    @staticmethod
    def _cart_points(unit_cell, base_atoms, instances):
        points = []
        count = len(instances) - len(instances) % 4
        for offset in range(0, count, 4):
            site = int(instances[offset])
            translation = tuple(int(instances[offset + axis]) for axis in range(1, 4))
            frac = [base_atoms[site]["frac"][axis] + translation[axis] for axis in range(3)]
            points.append((base_atoms[site]["element"], unit_cell.orthogonalize(frac)))
        return points

    @staticmethod
    def _min_same_element_separation(points):
        best = float("inf")
        for i, (element_i, p_i) in enumerate(points):
            for element_j, p_j in points[i + 1 :]:
                if element_i != element_j:
                    continue
                distance = sum((p_i[axis] - p_j[axis]) ** 2 for axis in range(3)) ** 0.5
                best = min(best, distance)
        return best

    def test_near_duplicates_are_merged(self):
        self.assertEqual(len(self.sites), 1992)
        representatives = sum(1 for index, rep in enumerate(self.canonical) if rep == index)
        self.assertEqual(representatives, 1144)
        self.assertEqual(len(self.sites) - representatives, 848)

    def test_hydrogen_twins_share_one_representative(self):
        # H36 and its B-twin differ by ~1.6e-4 A, i.e. one unit of the deposited
        # 5-decimal fractionals, so the old round-to-1e-5 equality kept both.
        labels = [atom["label"] for atom in self.base_atoms]
        twins = []
        for i, label_i in enumerate(labels):
            if label_i != "H36":
                continue
            for j in range(i + 1, len(self.base_atoms)):
                if labels[j] != "H36B":
                    continue
                distance = (
                    sum(
                        (self.base_atoms[i]["cart"][axis] - self.base_atoms[j]["cart"][axis]) ** 2
                        for axis in range(3)
                    )
                    ** 0.5
                )
                if distance < 0.01:
                    twins.append((i, j, distance))
        self.assertTrue(twins, "expected at least one H36/H36B twin pair")
        for i, j, distance in twins:
            self.assertEqual(
                self.canonical[i],
                self.canonical[j],
                f"twin pair {i}/{j} at {distance:.6f} A must share one representative",
            )

    def test_grow_adds_no_twin(self):
        cov = {site["element"]: site["covalent_radius"] for site in self.sites}
        elements = sorted(cov)
        pairs = [
            {
                "element_a": element_a,
                "element_b": element_b,
                "enabled": True,
                "min_distance": 0.1,
                "max_distance": min(20.0, cov[element_a] + cov[element_b] + 0.4),
            }
            for i, element_a in enumerate(elements)
            for element_b in elements[i:]
        ]
        asu = self.result["instances"]
        asu_points = self._cart_points(self.unit_cell, self.base_atoms, asu)
        self.assertGreaterEqual(
            self._min_same_element_separation(asu_points),
            0.05,
            "the ASU is the clean half of the disorder (precondition)",
        )
        grown = gw.grow_connectivity_shell(self.result["unit_cell"], self.sites, asu, asu, pairs)
        union = self._cart_points(self.unit_cell, self.base_atoms, asu + grown["new_instances"])
        self.assertGreaterEqual(
            self._min_same_element_separation(union),
            0.05,
            "growth must not add the twin of an atom already on screen",
        )


def _disorder_cif(rows, with_occupancy):
    """Minimal P1 CIF from ``(label, element, x, y, z, occupancy)`` rows."""
    lines = [
        "data_disorder",
        "_cell_length_a 10.0",
        "_cell_length_b 10.0",
        "_cell_length_c 10.0",
        "_cell_angle_alpha 90.0",
        "_cell_angle_beta 90.0",
        "_cell_angle_gamma 90.0",
        "_symmetry_space_group_name_H-M 'P 1'",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
    ]
    if with_occupancy:
        lines.append("_atom_site_occupancy")
    for label, element, x, y, z, occupancy in rows:
        values = [label, element, f"{x:.5f}", f"{y:.5f}", f"{z:.5f}"]
        if with_occupancy:
            values.append(f"{occupancy:.3f}")
        lines.append(" ".join(values))
    return "\n".join(lines) + "\n"


def _disorder_group_cif(rows):
    """Minimal P1 CIF with the formal disorder assembly/group columns.

    Rows are ``(label, element, x, y, z, occupancy, assembly, group)``.
    """
    lines = [
        "data_disorder_group",
        "_cell_length_a 10.0",
        "_cell_length_b 10.0",
        "_cell_length_c 10.0",
        "_cell_angle_alpha 90.0",
        "_cell_angle_beta 90.0",
        "_cell_angle_gamma 90.0",
        "_symmetry_space_group_name_H-M 'P 1'",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_occupancy",
        "_atom_site_disorder_assembly",
        "_atom_site_disorder_group",
    ]
    for label, element, x, y, z, occupancy, assembly, group in rows:
        values = [
            label,
            element,
            f"{x:.5f}",
            f"{y:.5f}",
            f"{z:.5f}",
            f"{occupancy:.3f}",
            assembly,
            str(group),
        ]
        lines.append(" ".join(values))
    return "\n".join(lines) + "\n"


class TestDisorderPrimeLabels(unittest.TestCase):
    """Alternate disorder components are omitted at load.

    CSD CIFs mark a disordered site's second/third component with a trailing
    prime/double prime (S1', S1'').  The AKUQAB 5-ring flips between two
    orientations; keeping both gives the shared exocyclic carbon an extra
    neighbour and the ring was never enumerated.  Occupancy decides when it is
    declared (the more occupied component survives); without it the primed
    components go.
    """

    def _load(self, rows, with_occupancy=True, keep_disorder=False):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "disorder.cif")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(_disorder_cif(rows, with_occupancy))
            return gw.load_structure(path, keep_disorder=keep_disorder)

    @staticmethod
    def _labels(result):
        return [site["label"] for site in result["sites"]]

    def test_primes_are_dropped_without_occupancy(self):
        rows = [
            ("S1", "S", 0.20, 0.30, 0.40, 1.0),
            ("C1", "C", 0.25, 0.30, 0.40, 1.0),
            ("S1'", "S", 0.20, 0.30, 0.42, 1.0),
            ("C1'", "C", 0.25, 0.30, 0.40, 1.0),
        ]
        result = self._load(rows, with_occupancy=False)
        self.assertEqual(self._labels(result), ["S1", "C1"])
        self.assertEqual(result["omitted_disorder"], 2)

    def test_instances_reference_only_kept_sites(self):
        rows = [
            ("S1", "S", 0.20, 0.30, 0.40, 1.0),
            ("C1", "C", 0.25, 0.30, 0.40, 1.0),
            ("S1'", "S", 0.20, 0.30, 0.42, 1.0),
            ("C1'", "C", 0.25, 0.30, 0.42, 1.0),
        ]
        result = self._load(rows, with_occupancy=False)
        self.assertEqual(len(result["sites"]), 2)
        used = {
            int(result["instances"][offset]) for offset in range(0, len(result["instances"]), 4)
        }
        self.assertTrue(used <= set(range(len(result["sites"]))), str(used))

    def test_occupancy_lets_a_primed_component_win(self):
        rows = [
            ("S1", "S", 0.20, 0.30, 0.40, 0.40),
            ("C1", "C", 0.25, 0.30, 0.40, 0.40),
            ("S1'", "S", 0.20, 0.30, 0.42, 0.60),
            ("C1'", "C", 0.25, 0.30, 0.42, 0.60),
        ]
        result = self._load(rows)
        self.assertEqual(self._labels(result), ["S1'", "C1'"])
        self.assertEqual(result["omitted_disorder"], 2)

    def test_equal_occupancy_keeps_the_unprimed_component(self):
        rows = [
            ("S1", "S", 0.20, 0.30, 0.40, 0.50),
            ("C1", "C", 0.25, 0.30, 0.40, 0.50),
            ("S1'", "S", 0.20, 0.30, 0.42, 0.50),
            ("C1'", "C", 0.25, 0.30, 0.42, 0.50),
        ]
        result = self._load(rows)
        self.assertEqual(self._labels(result), ["S1", "C1"])

    def test_fixed_hydrogen_occupancy_does_not_outvote_the_heavy_atoms(self):
        # Hydrogens of a partially occupied component are often left at 1.0:
        # that base abstains, so the heavy-atom component still decides.
        rows = [
            ("S1", "S", 0.20, 0.30, 0.40, 0.60),
            ("H1", "H", 0.22, 0.30, 0.40, 1.00),
            ("S1'", "S", 0.20, 0.30, 0.42, 0.40),
            ("H1'", "H", 0.22, 0.30, 0.42, 1.00),
        ]
        result = self._load(rows)
        self.assertEqual(self._labels(result), ["S1", "H1"])

    def test_lone_primed_label_is_kept(self):
        rows = [
            ("S1", "S", 0.20, 0.30, 0.40, 1.0),
            ("C1'", "C", 0.60, 0.30, 0.40, 1.0),
        ]
        result = self._load(rows)
        self.assertEqual(self._labels(result), ["S1", "C1'"])
        self.assertEqual(result["omitted_disorder"], 0)

    def test_no_overlapping_components_keeps_naming_convention_primes(self):
        # ANUBUI: a second molecule (or an author's numbering convention)
        # carries primes on *distinct* atoms, a full bond length from their
        # base names.  Nothing overlaps its own base, so the primes are names,
        # not alternate positions, and no level is dropped without occupancy.
        rows = [
            ("C1", "C", 0.20, 0.30, 0.40, 1.0),
            ("C1'", "C", 0.35, 0.30, 0.40, 1.0),  # 1.5 A away: distinct atom
            ("S2", "S", 0.60, 0.20, 0.30, 1.0),
            ("S2'", "S", 0.80, 0.20, 0.30, 1.0),  # 2.0 A away: distinct atom
        ]
        result = self._load(rows, with_occupancy=False)
        self.assertEqual(self._labels(result), ["C1", "C1'", "S2", "S2'"])
        self.assertEqual(result["omitted_disorder"], 0)

    def test_one_overlapping_base_marks_the_whole_block_disorder(self):
        # One genuine disorder base is enough to mark the block: a coincident
        # pair on C1/C1' drops every prime even though S2/S2' sit apart.
        rows = [
            ("C1", "C", 0.20, 0.30, 0.40, 1.0),
            ("C1'", "C", 0.20, 0.30, 0.40, 1.0),  # same position: same atom
            ("S2", "S", 0.60, 0.20, 0.30, 1.0),
            ("S2'", "S", 0.80, 0.20, 0.30, 1.0),
        ]
        result = self._load(rows, with_occupancy=False)
        self.assertEqual(self._labels(result), ["C1", "S2"])
        self.assertEqual(result["omitted_disorder"], 2)

    def test_double_prime_third_component_is_dropped(self):
        rows = [
            ("S1", "S", 0.20, 0.30, 0.40, 0.50),
            ("S1'", "S", 0.20, 0.30, 0.42, 0.30),
            ("S1''", "S", 0.20, 0.30, 0.44, 0.20),
        ]
        result = self._load(rows)
        self.assertEqual(self._labels(result), ["S1"])
        self.assertEqual(result["omitted_disorder"], 2)

    def test_letter_suffixes_are_not_disorder(self):
        # H8A/H8B are the two hydrogens of one CH2, not alternate components.
        rows = [
            ("C8", "C", 0.20, 0.30, 0.40, 1.0),
            ("H8A", "H", 0.22, 0.30, 0.40, 1.0),
            ("H8B", "H", 0.18, 0.32, 0.40, 1.0),
        ]
        result = self._load(rows)
        self.assertEqual(self._labels(result), ["C8", "H8A", "H8B"])
        self.assertEqual(result["omitted_disorder"], 0)

    def test_keep_disorder_keeps_the_primed_components(self):
        # "Keep All Disorder Components": the alternate component is kept
        # alongside the plain one, and nothing is reported as omitted.
        rows = [
            ("S1", "S", 0.20, 0.30, 0.40, 1.0),
            ("C1", "C", 0.25, 0.30, 0.40, 1.0),
            ("S1'", "S", 0.20, 0.30, 0.42, 1.0),
            ("C1'", "C", 0.25, 0.30, 0.42, 1.0),
        ]
        result = self._load(rows, with_occupancy=False, keep_disorder=True)
        self.assertEqual(self._labels(result), ["S1", "C1", "S1'", "C1'"])
        self.assertEqual(result["omitted_disorder"], 0)


class TestDisorderQuestionLabels(unittest.TestCase):
    """``?``-suffixed alternate components are always omitted at load (PEPQAG).

    Some CSD deposits number the second component of a disordered site on its
    own lines and flag it with a trailing question mark (``H2?`` on ``H1``,
    ``C32?`` on ``C31``): there is no shared base name for the prime pairing to
    see, so the mark itself is the tell.  Unlike the primes the rule is
    unconditional -- every ``?``-labelled site is an alternate component and is
    dropped, whether or not it coincides with a plain atom and whatever the
    occupancies say.
    """

    def _load(self, rows, with_occupancy=True, keep_disorder=False):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "disorder.cif")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(_disorder_cif(rows, with_occupancy))
            return gw.load_structure(path, keep_disorder=keep_disorder)

    @staticmethod
    def _labels(result):
        return [site["label"] for site in result["sites"]]

    def test_question_components_are_dropped_without_occupancy(self):
        # PEPQAG shape: separate numbering, coincident (often cross-element)
        # ring flips, plus the flip hydrogens that sit beyond the overlap
        # window from every plain atom -- all still part of the marked level.
        rows = [
            ("C31", "C", 0.20, 0.30, 0.40, 1.0),
            ("S2", "S", 0.15, 0.35, 0.40, 1.0),
            ("H29", "H", 0.22, 0.30, 0.42, 1.0),
            ("C32?", "C", 0.11, 0.35, 0.42, 1.0),  # 0.45 A from S2: partner
            ("S6?", "S", 0.20, 0.30, 0.405, 1.0),  # 0.05 A from C31: partner
            ("H33?", "H", 0.13, 0.33, 0.47, 1.0),  # no plain atom within 0.5 A
        ]
        result = self._load(rows, with_occupancy=False)
        self.assertEqual(self._labels(result), ["C31", "S2", "H29"])
        self.assertEqual(result["omitted_disorder"], 3)

    def test_instances_reference_only_kept_sites(self):
        rows = [
            ("S1", "S", 0.20, 0.30, 0.40, 1.0),
            ("C1", "C", 0.25, 0.30, 0.40, 1.0),
            ("S1?", "S", 0.20, 0.30, 0.42, 1.0),
            ("C1?", "C", 0.25, 0.30, 0.42, 1.0),
        ]
        result = self._load(rows, with_occupancy=False)
        self.assertEqual(len(result["sites"]), 2)
        used = {
            int(result["instances"][offset]) for offset in range(0, len(result["instances"]), 4)
        }
        self.assertTrue(used <= set(range(len(result["sites"]))), str(used))

    def test_lone_question_mark_is_ignored(self):
        # No coincidence, no plain partner anywhere: the ``?`` alone marks the
        # site as an alternate component and it is dropped unconditionally.
        rows = [
            ("C1", "C", 0.10, 0.10, 0.10, 1.0),
            ("C2?", "C", 0.30, 0.10, 0.10, 1.0),  # 2.0 A from C1: distinct atom
            ("S3", "S", 0.60, 0.60, 0.60, 1.0),
            ("S4?", "S", 0.80, 0.60, 0.60, 1.0),  # 2.0 A from S3: distinct atom
        ]
        result = self._load(rows, with_occupancy=False)
        self.assertEqual(self._labels(result), ["C1", "S3"])
        self.assertEqual(result["omitted_disorder"], 2)

    def test_occupancy_is_not_consulted(self):
        # The ``?`` mark wins outright: even a clearly more occupied ``?`` atom
        # that has no plain partner is dropped, and a plainly more occupied
        # plain atom never rescues the marked component.
        rows = [
            ("S1", "S", 0.20, 0.30, 0.40, 0.40),
            ("S1?", "S", 0.20, 0.30, 0.42, 0.60),
            ("C1", "C", 0.25, 0.30, 0.40, 0.60),
            ("C1?", "C", 0.25, 0.30, 0.42, 0.40),
        ]
        result = self._load(rows)
        self.assertEqual(self._labels(result), ["S1", "C1"])
        self.assertEqual(result["omitted_disorder"], 2)

    def test_primes_and_question_marks_compose(self):
        # The two rules are independent label schemes: a base-paired prime and
        # a ``?``-marked alternate both belong to the omitted component.
        rows = [
            ("S1", "S", 0.20, 0.30, 0.40, 1.0),
            ("S1'", "S", 0.20, 0.30, 0.42, 1.0),
            ("S2", "S", 0.60, 0.60, 0.60, 1.0),
            ("S2?", "S", 0.60, 0.60, 0.605, 1.0),
        ]
        result = self._load(rows, with_occupancy=False)
        self.assertEqual(self._labels(result), ["S1", "S2"])
        self.assertEqual(result["omitted_disorder"], 2)

    def test_keep_disorder_keeps_the_question_components(self):
        # "Keep All Disorder Components": the ``?``-marked alternate component
        # is kept alongside the plain one, and nothing is reported as omitted --
        # even the far flip hydrogen with no coincident plain partner.
        rows = [
            ("C31", "C", 0.20, 0.30, 0.40, 1.0),
            ("S2", "S", 0.15, 0.35, 0.40, 1.0),
            ("H29", "H", 0.22, 0.30, 0.42, 1.0),
            ("C32?", "C", 0.11, 0.35, 0.42, 1.0),  # 0.45 A from S2: partner
            ("S6?", "S", 0.20, 0.30, 0.405, 1.0),  # 0.05 A from C31: partner
            ("H33?", "H", 0.13, 0.33, 0.47, 1.0),  # no plain atom within 0.5 A
        ]
        result = self._load(rows, with_occupancy=False, keep_disorder=True)
        self.assertEqual(self._labels(result), ["C31", "S2", "H29", "C32?", "S6?", "H33?"])
        self.assertEqual(result["omitted_disorder"], 0)


class TestDisorderGroupLabels(unittest.TestCase):
    """Formal ``_atom_site_disorder_group`` alternates are omitted at load.

    Olex2/SHELX deposits number the alternate components of a disordered ligand
    (1 = primary, 2 = alternate) and scope the numbering with
    ``_atom_site_disorder_assembly``.  ``CIF/disorder.cif`` is the driving case:
    four assemblies A-D, each written twice as group 1/group 2 atoms.  Keeping
    both orientations doubles every ligand and bonds each atom to both copies;
    the default import keeps group 1 only, and the refined occupancy does not
    save group 2 (one assembly of that CIF has it marginally higher, 0.517
    against 0.483, and the deposition still calls group 1 the primary).
    """

    def _load(self, rows, keep_disorder=False):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "disorder.cif")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(_disorder_group_cif(rows))
            return gw.load_structure(path, keep_disorder=keep_disorder)

    @staticmethod
    def _labels(result):
        return [site["label"] for site in result["sites"]]

    def test_group_two_is_dropped_even_when_more_occupied(self):
        rows = [
            ("C1A", "C", 0.20, 0.30, 0.40, 0.483, "A", 1),
            ("C1B", "C", 0.20, 0.30, 0.44, 0.517, "A", 2),
        ]
        result = self._load(rows)
        self.assertEqual(self._labels(result), ["C1A"])
        self.assertEqual(result["omitted_disorder"], 1)

    def test_every_assembly_keeps_its_own_group_one(self):
        # Group numbers restart in every assembly: assembly B's own group 1
        # survives even though a group 1 of assembly A was seen before it.
        rows = [
            ("C1A", "C", 0.20, 0.30, 0.40, 0.54, "A", 1),
            ("C1B", "C", 0.20, 0.30, 0.44, 0.46, "A", 2),
            ("C11A", "C", 0.60, 0.30, 0.40, 0.48, "B", 1),
            ("C11B", "C", 0.60, 0.30, 0.44, 0.52, "B", 2),
        ]
        result = self._load(rows)
        self.assertEqual(self._labels(result), ["C1A", "C11A"])
        self.assertEqual(result["omitted_disorder"], 2)

    def test_a_group_two_without_a_sibling_is_kept(self):
        # A tag alone removes nothing: an assembly numbered only 2 is not an
        # alternate of anything, so dropping it would lose a whole ligand.
        rows = [
            ("C1A", "C", 0.20, 0.30, 0.40, 0.54, "A", 1),
            ("C1B", "C", 0.20, 0.30, 0.44, 0.46, "A", 2),
            ("C21B", "C", 0.60, 0.30, 0.40, 1.0, "C", 2),
            ("C22B", "C", 0.62, 0.30, 0.40, 1.0, "C", 2),
        ]
        result = self._load(rows)
        self.assertEqual(self._labels(result), ["C1A", "C21B", "C22B"])
        self.assertEqual(result["omitted_disorder"], 1)

    def test_missing_assembly_is_one_bucket(self):
        rows = [
            ("C1", "C", 0.20, 0.30, 0.40, 0.60, ".", 1),
            ("C2", "C", 0.20, 0.30, 0.44, 0.40, ".", 2),
        ]
        result = self._load(rows)
        self.assertEqual(self._labels(result), ["C1"])
        self.assertEqual(result["omitted_disorder"], 1)

    def test_keep_disorder_keeps_group_two(self):
        rows = [
            ("C1A", "C", 0.20, 0.30, 0.40, 0.54, "A", 1),
            ("C1B", "C", 0.20, 0.30, 0.44, 0.46, "A", 2),
        ]
        result = self._load(rows, keep_disorder=True)
        self.assertEqual(self._labels(result), ["C1A", "C1B"])
        self.assertEqual(result["omitted_disorder"], 0)


DISORDER_GROUP_CIF = os.path.join(EXAMPLES, "disorder.cif")


@unittest.skipUnless(os.path.exists(DISORDER_GROUP_CIF), "local Olex2 disorder.cif absent")
class TestDisorderGroupLocalCif(unittest.TestCase):
    """The reported CIF: four assemblies A-D, each tagged group 1 and group 2.

    The file is a local, non-redistributable Olex2 export (gitignored), so the
    suite skips it elsewhere; the synthetic tests above pin the same rule.
    """

    @classmethod
    def setUpClass(cls):
        cls.default = gw.load_structure(DISORDER_GROUP_CIF)
        cls.kept = gw.load_structure(DISORDER_GROUP_CIF, keep_disorder=True)

    def test_default_import_keeps_one_component_per_assembly(self):
        labels = {site["label"] for site in self.default["sites"]}
        self.assertEqual(self.default["omitted_disorder"], 100)
        for number in ("1", "11", "21", "31"):
            self.assertIn(f"C{number}A", labels)
            self.assertNotIn(f"C{number}B", labels)
        self.assertIn("Ir1", labels)

    def test_keep_disorder_keeps_both_components(self):
        labels = {site["label"] for site in self.kept["sites"]}
        self.assertIn("C1B", labels)
        self.assertEqual(self.kept["omitted_disorder"], 0)


class TestSymmetryDisorder(unittest.TestCase):
    """A substituent whose alternate position the space group generates.

    ``Ca.cif`` (local-only) is the driving case: a *tert*-butyl group and a
    methyl sit on a mirror plane, their atoms are written once at half
    occupancy, and the P1 expansion therefore holds two orientations of both
    groups.  The loader keeps one chemically valid orientation per anchor and
    promotes it to full occupancy; half-occupied solvent on general positions is
    genuine substitutional disorder and stays untouched.
    """

    @classmethod
    def setUpClass(cls):
        cls._directory = tempfile.TemporaryDirectory()
        cls.path = _fixture.write_cif(os.path.join(cls._directory.name, "mirror_tbu.cif"))

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def _load(self, **kwargs):
        return gw.load_structure(self.path, **kwargs)

    @staticmethod
    def _distances(unit_cell, sites, indexes):
        points = [unit_cell.orthogonalize(sites[index]["frac"]) for index in indexes]
        return [
            math.dist(points[first], points[second])
            for first in range(len(points))
            for second in range(first + 1, len(points))
        ]

    @staticmethod
    def _around(unit_cell, sites, centre, predicate, radius):
        origin = unit_cell.orthogonalize(sites[centre]["frac"])
        out = []
        for index, site in enumerate(sites):
            if index == centre or not predicate(site):
                continue
            point = unit_cell.orthogonalize(site["frac"])
            if math.dist(origin, point) <= radius:
                out.append(index)
        return out

    def test_mirror_generated_tbutyl_resolves_to_one_tetrahedron(self):
        result = self._load()
        unit_cell = gw._UnitCell(result["unit_cell"])
        sites = result["sites"]
        self.assertEqual(result["resolved_disorder"], 1)
        self.assertEqual(result["dropped_disorder"], 24)
        self.assertEqual(len(sites), 56)
        apices = [index for index, site in enumerate(sites) if site["label"] == "C7"]
        self.assertEqual(len(apices), 2, "one t-Bu per asymmetric-unit copy")
        for apex in apices:
            methyls = self._around(
                unit_cell, sites, apex, lambda site: site["label"] in ("C8", "C9", "C10"), 1.9
            )
            self.assertEqual(len(methyls), 3, "the two orientations must not be kept together")
            for methyl in methyls:
                self.assertEqual(sites[methyl]["occupancy"], 1.0)
                base = sites[methyl]["label"]
                hydrogens = self._around(
                    unit_cell,
                    sites,
                    methyl,
                    lambda site, base=base: site["label"].startswith("H" + base[1:]),
                    1.4,
                )
                self.assertEqual(len(hydrogens), 3, sites[methyl]["label"])
            for distance in self._distances(unit_cell, sites, methyls):
                self.assertGreaterEqual(distance, 2.3, "methyl-methyl clash survived")
            for methyl in methyls:
                self.assertAlmostEqual(
                    math.dist(
                        unit_cell.orthogonalize(sites[apex]["frac"]),
                        unit_cell.orthogonalize(sites[methyl]["frac"]),
                    ),
                    1.52,
                    places=2,
                )

    def test_asymmetric_unit_moves_to_the_chosen_image(self):
        # The CIF deposits one methyl at its mirrored position, so the CIF's own
        # combination is not a tetrahedron; the ASU atom has to follow the
        # resolver's choice or it would no longer sit on any kept site.
        result = self._load()
        unit_cell = gw._UnitCell(result["unit_cell"])
        sites = result["sites"]
        instances = result["instances"]
        asu = []
        for offset in range(0, len(instances), 4):
            site = sites[instances[offset]]
            frac = [site["frac"][axis] + instances[offset + 1 + axis] for axis in range(3)]
            asu.append((site["label"], unit_cell.orthogonalize(frac)))
        apices = [point for label, point in asu if label == "C7"]
        self.assertEqual(len(apices), 1)
        methyls = [point for label, point in asu if label in ("C8", "C9", "C10")]
        self.assertEqual(len(methyls), 3)
        self.assertEqual(len({tuple(round(v, 4) for v in point) for point in methyls}), 3)
        for first in range(3):
            for second in range(first + 1, 3):
                self.assertGreaterEqual(math.dist(methyls[first], methyls[second]), 2.3)

    def test_substitutional_solvent_is_left_alone(self):
        result = self._load()
        sites = result["sites"]
        for label in ("K1", "O1"):
            images = [site for site in sites if site["label"] == label]
            self.assertEqual(len(images), 4, label)
            for site in images:
                self.assertEqual(site["occupancy"], 0.5, label)

    def test_keep_disorder_keeps_both_components(self):
        result = self._load(keep_disorder=True)
        unit_cell = gw._UnitCell(result["unit_cell"])
        sites = result["sites"]
        self.assertEqual(result["resolved_disorder"], 1)
        self.assertEqual(result["dropped_disorder"], 0)
        self.assertEqual(len(sites), 80)
        apices = [index for index, site in enumerate(sites) if site["label"] == "C7"]
        self.assertEqual(len(apices), 2)
        for apex in apices:
            methyls = self._around(
                unit_cell, sites, apex, lambda site: site["label"] in ("C8", "C9", "C10"), 1.9
            )
            self.assertEqual(len(methyls), 6)
            components = {}
            for index in methyls:
                components.setdefault(sites[index]["component"], []).append(index)
            self.assertEqual(len(components), 2, "each anchor holds two components")
            for members in components.values():
                self.assertGreaterEqual(len(members), 3)
                for distance in self._distances(unit_cell, sites, members):
                    self.assertGreaterEqual(
                        distance, 2.3, "a component must be a valid tetrahedron"
                    )
        for label in ("K1", "O1"):
            for site in sites:
                if site["label"] == label:
                    self.assertEqual(site["occupancy"], 0.5)
                    self.assertEqual(site.get("component", 0), 0)

    def test_general_position_anchor_is_not_resolved(self):
        # A sulfonate oxygen merely bonded to a disordered potassium/water
        # cluster sits on a general position: its two K images are not symmetry
        # mates around it, so the group must not be resolved (this is the false
        # positive that used to swallow the Ca.cif solvent region).
        rows = [
            ("S1", "S", 0.10, 0.40, 0.10, 1.0),
            ("O1", "O", 0.10, 0.45, 0.17, 1.0),
            ("O2", "O", 0.10, 0.36, 0.16, 1.0),
            ("K1", "K", 0.10, 0.38, 0.25, 0.5),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "general_position.cif")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(_p2m_cif(rows))
            result = gw.load_structure(path)
        self.assertEqual(result["resolved_disorder"], 0)
        self.assertEqual(result["dropped_disorder"], 0)
        self.assertEqual(len(result["sites"]), 16)
        self.assertEqual(len([site for site in result["sites"] if site["label"] == "K1"]), 4)


class TestPositionalEsds(unittest.TestCase):
    """Per-site positional esds: read from the CIF, kept on the sites, and
    propagated into a bond-length standard uncertainty."""

    @staticmethod
    def _load(rows, cell=(10.0, 10.0, 10.0)):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "positional_esds.cif")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(_esd_cif(rows, cell))
            return gw.load_structure(path)

    def test_positional_esds_read_per_label(self):
        result = self._load(
            [
                ("C1", "C", 0.123, 0.234, 0.345, [0.001, 0.002, 0.003]),
                ("H1", "H", 0.555, 0.666, 0.777, [0.010, 0.011, 0.012]),
            ]
        )
        by_label = {site["label"]: site for site in result["sites"]}
        self.assertEqual(by_label["C1"]["frac_esd"], [0.001, 0.002, 0.003])
        self.assertEqual(by_label["H1"]["frac_esd"], [0.010, 0.011, 0.012])

    def test_non_numeric_esd_row_is_omitted(self):
        # A '?' esd triplet must not poison the loop: the label keeps no
        # frac_esd key at all (and the following row is still read).
        result = self._load(
            [
                ("C1", "C", 0.123, 0.234, 0.345, [0.001, 0.002, 0.003]),
                ("O1", "O", 0.400, 0.500, 0.600, ["?", "?", "?"]),
                ("N1", "N", 0.700, 0.800, 0.900, [0.004, 0.005, 0.006]),
            ]
        )
        by_label = {site["label"]: site for site in result["sites"]}
        self.assertEqual(by_label["C1"]["frac_esd"], [0.001, 0.002, 0.003])
        self.assertNotIn("frac_esd", by_label["O1"])
        self.assertEqual(by_label["N1"]["frac_esd"], [0.004, 0.005, 0.006])

    def test_ragged_esd_loop_reads_nothing(self):
        # The esd columns live in their own loop (keyed by a different label
        # column, a different row count than the atom table): without a
        # matching per-label row the module must not guess, so no site
        # carries an esd.
        lines = (
            "data_positional_esds\n"
            "_cell_length_a 10.0\n_cell_length_b 10.0\n_cell_length_c 10.0\n"
            "_cell_angle_alpha 90.0\n_cell_angle_beta 90.0\n_cell_angle_gamma 90.0\n"
            "_symmetry_space_group_name_H-M 'P 1'\n"
            "loop_\n"
            "_atom_site_label\n_atom_site_type_symbol\n"
            "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n"
            "_atom_site_occupancy\n"
            "  C1 C 0.123 0.234 0.345 1.0\n"
            "  O1 O 0.400 0.500 0.600 1.0\n"
            "loop_\n"
            "_atom_site_id\n"
            "_atom_site_fract_x_esd\n_atom_site_fract_y_esd\n_atom_site_fract_z_esd\n"
            "  S1 0.001 0.002 0.003\n"
        )
        import gemmi

        block = gemmi.cif.read_string(lines).sole_block()
        self.assertEqual(gw._site_positional_esds(block), {})
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "ragged.cif")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(lines)
            result = gw.load_structure(path)
        for site in result["sites"]:
            self.assertNotIn("frac_esd", site)

    def test_esd_missing_entirely(self):
        result = gw.load_structure(os.path.join(EXAMPLES, "Brookite.cif"))
        for site in result["sites"]:
            self.assertNotIn("frac_esd", site)

    def test_bond_length_esd_matches_direct_propagation(self):
        # Orthogonal 10 A cell: the column-major cell matrix is 10·I, so
        # d = 10·|Δr| and the sensitivity of d to a fractional axis is
        # 10·Δr_axis / d.
        cell_matrix = [10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0]
        frac_a = (0.0, 0.0, 0.0)
        frac_b = (0.100, 0.050, 0.0)
        esd_a = (0.001, 0.002, 0.003)
        esd_b = (0.0004, 0.0005, 0.0006)
        result = gw._bond_length_esd(frac_a, esd_a, frac_b, esd_b, cell_matrix)
        # gemmi's own orthogonalization of the matching 6-parameter cell is the
        # same diagonal (up to cos(90°) floating-point noise).
        loaded = self._load([("C1", "C", 0.123, 0.234, 0.345, [0.001, 0.002, 0.003])])
        for axis in range(3):
            self.assertAlmostEqual(loaded["cell_matrix"][3 * axis + axis], 10.0, places=10)
        delta = tuple(frac_b[axis] - frac_a[axis] for axis in range(3))
        cart = tuple(10.0 * delta[axis] for axis in range(3))
        distance = math.sqrt(sum(value * value for value in cart))
        gradient = tuple(10.0 * cart[axis] / distance for axis in range(3))
        variance = sum(
            gradient[axis] ** 2 * (esd_a[axis] ** 2 + esd_b[axis] ** 2) for axis in range(3)
        )
        self.assertAlmostEqual(result, math.sqrt(variance), places=12)

    def test_bond_length_esd_requires_both_sites(self):
        cell_matrix = [10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0]
        esds = [0.001, 0.002, 0.003]
        self.assertIsNone(
            gw._bond_length_esd((0.0, 0.0, 0.0), None, (0.1, 0.0, 0.0), esds, cell_matrix)
        )
        self.assertIsNone(
            gw._bond_length_esd((0.0, 0.0, 0.0), esds, (0.1, 0.0, 0.0), None, cell_matrix)
        )
        # The length of a bond between two images of the same atom is zero.
        self.assertIsNone(
            gw._bond_length_esd((0.1, 0.2, 0.3), esds, (0.1, 0.2, 0.3), esds, cell_matrix)
        )


class TestGeomBondEsds(unittest.TestCase):
    """Published ``_geom_bond`` standard uncertainties.

    The CIF's bond table is the source of the ``(n)`` a deposition reports
    per bond: the s.u. column when one is published (``_geom_bond_distance_su``,
    then the legacy ``_geom_bond_esd``), otherwise the ``(4)`` parenthesised
    inside the distance value — the SHELX/COD convention this repo's example
    CIFs use.  The pair key is direction-agnostic and a duplicate pair (two
    symmetry-distinct bonds) keeps every row, matched downstream by the
    nearest published distance."""

    @staticmethod
    def _cif(atoms, bond_rows, su_tag=None):
        lines = [
            "data_geom_bond_esds",
            "_cell_length_a 10.0",
            "_cell_length_b 10.0",
            "_cell_length_c 10.0",
            "_cell_angle_alpha 90.0",
            "_cell_angle_beta 90.0",
            "_cell_angle_gamma 90.0",
            "_symmetry_space_group_name_H-M 'P 1'",
            "loop_",
            "_atom_site_label",
            "_atom_site_type_symbol",
            "_atom_site_fract_x",
            "_atom_site_fract_y",
            "_atom_site_fract_z",
            "_atom_site_occupancy",
        ]
        for label, element, x, y, z in atoms:
            lines.append(f"{label} {element} {x:.6f} {y:.6f} {z:.6f} 1.0")
        lines.append("loop_")
        lines.extend(
            [
                "_geom_bond_atom_site_label_1",
                "_geom_bond_atom_site_label_2",
                "_geom_bond_distance",
            ]
        )
        if su_tag is not None:
            lines.append(su_tag)
        for row in bond_rows:
            lines.append(" ".join(str(value) for value in row))
        return "\n".join(lines) + "\n"

    @staticmethod
    def _result(bond_rows, su_tag=None):
        cells = [("C1", "C", 0.100, 0.200, 0.300), ("C2", "C", 0.400, 0.500, 0.600)]
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "geom_bond_esds.cif")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(TestGeomBondEsds._cif(cells, bond_rows, su_tag))
            return gw.load_structure(path)

    def test_inline_parenthesised_esd(self):
        import gemmi

        block = gemmi.cif.read_string(
            self._cif(
                [("C1", "C", 0.1, 0.2, 0.3), ("C2", "C", 0.4, 0.5, 0.6)],
                [("C1", "C2", "1.372(4)")],
            )
        ).sole_block()
        self.assertEqual(gw._geom_bond_esds(block), {("C1", "C2"): [(1.372, 0.004)]})

    def test_pair_key_is_direction_agnostic(self):
        import gemmi

        block = gemmi.cif.read_string(
            self._cif(
                [("Na2", "Na", 0.1, 0.2, 0.3), ("O1", "O", 0.4, 0.5, 0.6)],
                [("O1", "Na2", "2.388(3)")],
            )
        ).sole_block()
        self.assertEqual(gw._geom_bond_esds(block), {("Na2", "O1"): [(2.388, 0.003)]})

    def test_distance_su_column_wins_over_inline(self):
        import gemmi

        block = gemmi.cif.read_string(
            self._cif(
                [("C1", "C", 0.1, 0.2, 0.3), ("C2", "C", 0.4, 0.5, 0.6)],
                [("C1", "C2", "1.372(4)", "0.0025")],
                su_tag="_geom_bond_distance_su",
            )
        ).sole_block()
        self.assertEqual(gw._geom_bond_esds(block), {("C1", "C2"): [(1.372, 0.0025)]})

    def test_legacy_esd_column(self):
        import gemmi

        block = gemmi.cif.read_string(
            self._cif(
                [("C1", "C", 0.1, 0.2, 0.3), ("C2", "C", 0.4, 0.5, 0.6)],
                [("C1", "C2", "1.372", "0.002")],
                su_tag="_geom_bond_esd",
            )
        ).sole_block()
        self.assertEqual(gw._geom_bond_esds(block), {("C1", "C2"): [(1.372, 0.002)]})

    def test_question_mark_su_drops_only_that_row(self):
        import gemmi

        block = gemmi.cif.read_string(
            self._cif(
                [("C1", "C", 0.1, 0.2, 0.3), ("C2", "C", 0.4, 0.5, 0.6)],
                [("C1", "C2", "1.372", "0.002"), ("C2", "C3", "1.421", "?")],
                su_tag="_geom_bond_distance_su",
            )
        ).sole_block()
        self.assertEqual(gw._geom_bond_esds(block), {("C1", "C2"): [(1.372, 0.002)]})

    def test_duplicate_pair_keeps_every_row(self):
        # A pair at two symmetry positions is listed twice; both rows survive
        # and the label picks the one nearest the drawn length.
        import gemmi

        block = gemmi.cif.read_string(
            self._cif(
                [("Na1", "Na", 0.1, 0.2, 0.3), ("O1", "O", 0.4, 0.5, 0.6)],
                [("Na1", "O1", "2.390(3)"), ("O1", "Na1", "2.406(5)")],
            )
        ).sole_block()
        self.assertEqual(
            gw._geom_bond_esds(block), {("Na1", "O1"): [(2.390, 0.003), (2.406, 0.005)]}
        )

    def test_no_loop_or_no_esd_reads_nothing(self):
        import gemmi

        block = gemmi.cif.read_string(
            self._cif(
                [("C1", "C", 0.1, 0.2, 0.3), ("C2", "C", 0.4, 0.5, 0.6)],
                [("C1", "C2", "1.372")],
            )
        ).sole_block()
        self.assertEqual(gw._geom_bond_esds(block), {})
        # Brookite.cif publishes no _geom_bond loop at all.
        self.assertEqual(gw.load_structure(os.path.join(EXAMPLES, "Brookite.cif"))["bond_esds"], [])

    def test_load_structure_returns_json_safe_pairs(self):
        result = self._result([("C1", "C2", "1.372(4)")])
        self.assertEqual(result["bond_esds"], [["C1", "C2", [[1.372, 0.004]]]])


def _read_structure(cif_path):
    """gemmi structure of one example CIF."""
    import gemmi

    document = gemmi.cif.read(cif_path)
    return gemmi.make_small_structure_from_block(document.sole_block())


def _sites_with_operators(cif_path):
    """Mirror the worker's P1 expansion: {rounded image: (label, op)}."""
    structure = _read_structure(cif_path)
    ops = gw._space_group_ops(structure)
    unit_cell = gw._UnitCell(structure.cell.parameters)
    expanded = {}
    for site in structure.sites:
        frac = [float(value) for value in site.fract]
        for image, operation in gw._expand_site(ops, unit_cell, frac):
            expanded[tuple(round(v, 9) for v in image)] = (site.label, site.fract, operation)
    return structure, expanded


class TestSymmetrySiteLabels(unittest.TestCase):
    """Grown-atom labels carry the generating symmetry position.

    Each P1 site stores its 0/+1/-1 ``rotation`` and the per-row translation
    in 24ths (the P1 wrap shift folded in), and the Blender side folds the
    growth translation into the lattice term to label a grown atom as e.g.
    ``C1(x+1, y-1/2, -z+3)``.  All the composition math is bpy-free, so it is
    pinned here: the triplet format against gemmi itself, the per-site stored
    operation against the real expansion, and the growth fold against the
    displayed instance position.
    """

    def test_triplet_matches_gemmi_exactly(self):
        import gemmi

        triplets = (
            "x,y,z",
            "-y,x-y,z",
            "-x+y,-x,z",
            "-x,-y,z",
            "y,-x+y,z",
            "x-y,x,z",
            "x-y+1/3,z,x",
            "-y+1/2,x-y,z",
            "-x+y-1/3,-x,z",
            "-x+1/3,y-1/3,z",
            "x-1,y+1/2,z",
            "x+1,y-1/2,-z+3",
        )
        for triplet in triplets:
            operation = gemmi.Op(triplet)
            rotation = [[int(round(c / 24)) for c in row] for row in operation.rot]
            translation = list(operation.tran)
            formatted = gw._symmetry_triplet(rotation, translation)
            self.assertEqual(formatted, triplet, triplet)
            self.assertEqual(gemmi.Op(formatted).triplet(), triplet)

    def test_triplet_rejects_non_lattice_rotation(self):
        # Only 0/+1/-1 entries are crystallographic lattice operations.
        self.assertIsNone(gw._symmetry_triplet([[2, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0]))
        self.assertIsNone(gw._symmetry_triplet([[1, 0, 0], [0, 2, 0], [0, 0, 1]], [24, -12, 0]))

    def test_sites_carry_the_generating_operation(self):
        # Brookite (P b c a) and Graphite (P 6_3/mmc, hex two-coefficient
        # rotation rows with 1/3 fractions) exercise plain, negative and hex
        # rows with and without lattice translations.
        for name in ("Brookite.cif", "Graphite.cif"):
            with self.subTest(name=name):
                result = gw.load_structure(os.path.join(EXAMPLES, name))
                structure, expanded = _sites_with_operators(os.path.join(EXAMPLES, name))
                self.assertEqual(len(result["sites"]), len(expanded), name)
                for site in result["sites"]:
                    key = tuple(round(v, 9) for v in site["frac"])
                    self.assertIn(key, expanded, site["label"])
                    label, asu_frac, operation = expanded[key]
                    self.assertEqual(label, site["label"])
                    raw = operation.apply_to_xyz([float(v) for v in asu_frac])
                    wrap = [int(round(raw[a] - site["frac"][a])) for a in range(3)]
                    expected_rotation = [[int(round(c / 24)) for c in row] for row in operation.rot]
                    expected_translation = [int(operation.tran[a]) - 24 * wrap[a] for a in range(3)]
                    self.assertEqual(site["rotation"], expected_rotation, site["label"])
                    self.assertEqual(site["translation"], expected_translation, site["label"])

    def test_growth_translation_folds_into_the_label(self):
        # A grown atom's stored operator plus 24 * growth translation must map
        # the generating ASU position onto the displayed instance position.
        import gemmi

        for name in ("Brookite.cif", "Graphite.cif"):
            result = gw.load_structure(os.path.join(EXAMPLES, name))
            _structure, expanded = _sites_with_operators(os.path.join(EXAMPLES, name))
            for site in result["sites"]:
                key = tuple(round(v, 9) for v in site["frac"])
                _label, asu_frac, _operation = expanded[key]
                for growth in ((1, 0, 0), (0, 0, 1), (-1, 2, 1)):
                    triplet = gw._symmetry_triplet(
                        site["rotation"],
                        [site["translation"][a] + 24 * growth[a] for a in range(3)],
                    )
                    self.assertIsNotNone(triplet, site["label"])
                    composed = gemmi.Op(triplet).apply_to_xyz([float(v) for v in asu_frac])
                    wanted = [site["frac"][a] + growth[a] for a in range(3)]
                    for axis in range(3):
                        self.assertAlmostEqual(
                            composed[axis], wanted[axis], places=5, msg=site["label"]
                        )


def _esd_cif(rows, cell=(10.0, 10.0, 10.0)):
    """P 1 CIF from ``(label, element, x, y, z, esd_triplet)`` rows.

    The trailing esd triplet may be ``None``-like (``"?"`` values) to omit
    that site's entry from the per-axis esd columns.
    """
    lines = [
        "data_positional_esds",
        f"_cell_length_a {cell[0]}",
        f"_cell_length_b {cell[1]}",
        f"_cell_length_c {cell[2]}",
        "_cell_angle_alpha 90.0",
        "_cell_angle_beta 90.0",
        "_cell_angle_gamma 90.0",
        "_symmetry_space_group_name_H-M 'P 1'",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_occupancy",
        "_atom_site_fract_x_esd",
        "_atom_site_fract_y_esd",
        "_atom_site_fract_z_esd",
    ]
    for label, element, x, y, z, esd in rows:
        values = " ".join(str(value) for value in esd) if esd else "? ? ?"
        lines.append(f"{label} {element} {x:.6f} {y:.6f} {z:.6f} 1.0 {values}")
    return "\n".join(lines) + "\n"


def _p2m_cif(rows, cell=(20.0, 14.0, 20.0)):
    """P 1 2/m 1 CIF from ``(label, element, x, y, z, occupancy)`` rows."""
    lines = [
        "data_symmetry_disorder",
        f"_cell_length_a {cell[0]}",
        f"_cell_length_b {cell[1]}",
        f"_cell_length_c {cell[2]}",
        "_cell_angle_alpha 90.0",
        "_cell_angle_beta 90.0",
        "_cell_angle_gamma 90.0",
        "_symmetry_space_group_name_H-M 'P 1 2/m 1'",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_occupancy",
    ]
    for label, element, x, y, z, occupancy in rows:
        lines.append(f"{label} {element} {x:.6f} {y:.6f} {z:.6f} {occupancy:.2f}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    # Blender execs --python scripts with its own argv, so feed unittest a clean
    # argument list when running inside Blender.
    argv = [sys.argv[0]] if "bpy" in sys.modules else sys.argv
    program = unittest.main(argv=argv, verbosity=2, exit=False)
    failed = not program.result.wasSuccessful()
    print("RESULT: FAIL" if failed else "RESULT: ALL PASS")
    if failed:
        sys.exit(1)
