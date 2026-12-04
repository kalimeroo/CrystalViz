"""Display labels: the tile in the CrystalViz panel + the passive hover label.

The "Display labels" checkbox (scene boolean ``cgn_display_labels``) drives a
single ``WindowManager.draw_cursor_add`` handler, so the hovered atom's label
is drawn with the 3D cursor without a modal operator: autosave keeps running
and the grow/delete selection modals are untouched.  This suite pins the
property lifecycle (register/unregister, toggle on/off, idempotence) and the
pure picking core ``_hover_text``: nearest-atom within the pixel radius, the
label formats (grown ``label``, initial ``source_label``, element fallback),
hidden atoms never picked, the frontmost atom winning at equal pixels, the
behind-the-camera rows filtered out before the pick, the draw-cursor callback
accepting its mouse tuple positionally (a keyword-only parameter would raise
on every draw and Blender swallows the exception), and the window-to-region
point conversion the callback feeds the pick with.

Run headless:
  blender --background --factory-startup --python test_display_labels.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json

import _env  # noqa: F401  (gemmi + repo root on sys.path)
import bpy
import numpy as np

import crystalviz

crystalviz.register()

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


# ---- 1: the scene boolean exists and toggles the draw-cursor handler --------
print("=== display-labels property lifecycle ===")
check(
    "cgn_display_labels scene property registered",
    hasattr(bpy.types.Scene, "cgn_display_labels"),
)
check(
    "default is off",
    bpy.context.scene.cgn_display_labels is False,
    str(bpy.context.scene.cgn_display_labels),
)

scene = bpy.context.scene
scene.cgn_display_labels = True
check(
    "enabling registers the draw-cursor handler",
    crystalviz.labels._LABELS_HANDLE is not None,
)
first_handle = crystalviz.labels._LABELS_HANDLE
scene.cgn_display_labels = True  # idempotent re-toggle
check(
    "re-setting True does not double-register",
    crystalviz.labels._LABELS_HANDLE is first_handle,
)
scene.cgn_display_labels = False
check(
    "disabling removes the handler",
    crystalviz.labels._LABELS_HANDLE is None,
)
scene.cgn_display_labels = True
check(
    "re-enabling hands out a fresh handler",
    crystalviz.labels._LABELS_HANDLE is not None
    and crystalviz.labels._LABELS_HANDLE != first_handle,
)
scene.cgn_display_labels = False

# ---- 2: unregister tears the handler and the property down ------------------
print("=== unregister round-trip ===")
scene.cgn_display_labels = True
check("handler registered before unregister", crystalviz.labels._LABELS_HANDLE is not None)
crystalviz.unregister()
check(
    "unregister removes the draw-cursor handler",
    crystalviz.labels._LABELS_HANDLE is None,
)
check(
    "unregister removes the scene property",
    not hasattr(bpy.types.Scene, "cgn_display_labels"),
)
crystalviz.register()
# The value stored on the data-block persists across unregister/register, so a
# reinstated property is functional again rather than reset to the default.
check(
    "re-register reinstates the scene property",
    hasattr(bpy.types.Scene, "cgn_display_labels"),
)
scene.cgn_display_labels = False
check("the reinstated property starts the handler off", crystalviz.labels._LABELS_HANDLE is None)
scene.cgn_display_labels = True
check(
    "the reinstated property re-registers on demand",
    crystalviz.labels._LABELS_HANDLE is not None,
)
scene.cgn_display_labels = False
check("and stops it again", crystalviz.labels._LABELS_HANDLE is None)

# ---- 3: the pure hover pick core (no Blender data needed) -------------------
print("\n=== hover pick core ===")
atoms = [
    {"cart": (0.0, 0.0, 0.0), "label": "C2(x+1, y, z)"},
    {"cart": (0.5, 0.0, 0.0), "label": "", "element": "N"},
    {"cart": (-0.4, 0.0, 0.0), "source_label": "O1"},
]


def display_coords(atoms):
    return np.asarray(
        [[*crystalviz._display_point(a["cart"]), 1.0] for a in atoms],
        dtype=np.float64,
    )


def identity():
    return np.identity(4, dtype=np.float64)


coords = display_coords(atoms)
width = height = 100
# With the identity matrix, pixel x = width * 0.5 * (x + 1): atom0 -> (50, 50),
# atom1 -> (52.5, 50), atom2 -> (48, 50).
hover = crystalviz._hover_text
picked = hover((50.0, 50.0), atoms, coords, identity(), width, height)
check(
    "grew-instance label round-trips verbatim",
    picked == "C2(x+1, y, z)",
    repr(picked),
)
picked = hover((52.5, 50.0), atoms, coords, identity(), width, height)
check("empty label falls back to the element", picked == "N", repr(picked))
picked = hover((48.0, 50.0), atoms, coords, identity(), width, height)
check("initial atoms fall back to source_label", picked == "O1", repr(picked))
picked = hover((60.0, 50.0), atoms, coords, identity(), width, height, max_distance=2.0)
check("cursor beyond the pixel radius picks nothing", picked is None, repr(picked))

hidden = np.asarray([True, True, False])
picked = hover((48.0, 50.0), atoms, coords, identity(), width, height, visible=hidden)
check("an atom under the cursor that is hidden is skipped", picked == "C2(x+1, y, z)", repr(picked))
# Same cursor as the plain pick above, but the nearest atom (N) is now hidden:
# the pick must fall to the next visible atom instead.
hidden2 = np.asarray([True, False, True])
picked = hover((52.5, 50.0), atoms, coords, identity(), width, height, visible=hidden2)
check("a hidden near atom leaves the next visible one", picked == "C2(x+1, y, z)", repr(picked))

# Equal pixels at different depths: the frontmost (smallest depth) wins.
depth_atoms = [
    {"cart": (0.5, 0.5, 0.8), "label": "D"},
    {"cart": (0.5, 0.5, 0.0), "label": "E"},
]
picked = hover((52.5, 52.5), depth_atoms, display_coords(depth_atoms), identity(), width, height)
check("the frontmost atom wins at equal pixels", picked == "E", repr(picked))

# A homogeneous row behind the camera (w <= 0) is filtered before the pick.
behind = np.asarray([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, -1.0]], dtype=np.float64)
tagged = [{"cart": (0.0, 0.0, 0.0), "label": "A"}, {"cart": (0.0, 0.0, 0.0), "label": "H"}]
picked = hover((5.0, 5.0), tagged, behind, identity(), width, height, max_distance=0.5)
check("behind-the-camera rows are never picked", picked is None, repr(picked))
picked = hover((50.0, 50.0), tagged, behind, identity(), width, height)
check("the front row still picks normally", picked == "A", repr(picked))

bad = np.empty((0, 4), dtype=np.float64)
picked = hover((50.0, 50.0), [], bad, identity(), width, height)
check("an empty projection yields no label", picked is None, repr(picked))

# ---- 4: _atom_label fallback rules directly --------------------------------
print("\n=== label fallback rules ===")
check(
    "grown label kept verbatim",
    crystalviz._atom_label({"label": "Fe1(x+1, y+2, z+3)"}) == "Fe1(x+1, y+2, z+3)",
)
check(
    "empty label falls back to source_label",
    crystalviz._atom_label({"label": "", "source_label": "C7"}) == "C7",
)
check(
    "missing label falls back to source_label",
    crystalviz._atom_label({"source_label": "O2"}) == "O2",
)
check(
    "element is the last resort",
    crystalviz._atom_label({"element": "Fe"}) == "Fe",
    repr(crystalviz._atom_label({"element": "Fe"})),
)

# ---- 5: the draw-cursor callback accepts the mouse positionally -------------
print("\n=== draw-cursor callback signature ===")
# ``WindowManager.draw_cursor_add`` appends the mouse tuple ``(x, y)`` as a
# positional final argument (bpy_rna_draw.cc ``cb_wm_cursor_draw``), so a
# keyword-only ``xy`` parameter raises ``TypeError`` on every draw — and Blender
# swallows draw-callback exceptions, so nothing is ever painted.  Pin the
# positional contract here; the headless run cannot fire the draw loop itself.
try:
    crystalviz.labels._draw_cursor_cb((10, 10))
    raises = None
except TypeError as exc:
    raises = str(exc)
check(
    "positional mouse tuple is accepted",
    raises is None,
    raises,
)
try:
    crystalviz.labels._draw_cursor_cb()
    raises = None
except TypeError as exc:
    raises = str(exc)
check("a bare call (no mouse) is tolerated", raises is None, raises)

# The window-to-region point conversion the callback feeds the pick with.
# ``draw_cursor_add`` hands over window coordinates, so the region-relative
# point is xy minus the region's window origin — the selection modal's
# ``_region_mouse`` conversion — with out-of-region positions rejected.
region_stub = __import__("types").SimpleNamespace(x=100, y=50, width=640, height=480)
point = crystalviz.labels._cursor_region_point((150, 60), region_stub)
check("window coordinates map to the region point", point == (50.0, 10.0), repr(point))
point = crystalviz.labels._cursor_region_point((150, 45), region_stub)
check("an out-of-region position is rejected", point is None, repr(point))

# ---- 6: the IUCr bond-length formatter --------------------------------------
print("\n=== bond-length formatter (IUCr esd notation) ===")
fmt = crystalviz._format_length_with_esd
cases = [
    ((1.430, 0.003), "1.430(3)", "three-decimal esd"),
    ((1.4289, 0.0012), "1.4289(12)", "esd spans one more decimal"),
    ((1.23, 0.010), "1.230(10)", "two-figure esd rounds the value up"),
    ((1.8432, 0.0018), "1.843(2)", "esd mantissa >= 1.5 takes one figure"),
    ((1.430, None), "1.430", "no esd is the bare three-decimal length"),
    ((1.430, "n/a"), "1.430", "non-numeric esd is ignored"),
    ((1.430, 0.0), "1.430", "a zero esd is ignored"),
    ((1.430, -0.003), "1.430", "a negative esd is ignored"),
]
for (value, esd), expected, label in cases:
    check(f"formatter: {label}", fmt(value, esd) == expected, repr(fmt(value, esd)))

print("\n=== bond label text (atom names, no symmetry code) ===")
label = crystalviz._bond_label_text
check(
    "atom names sorted for the readout",
    label(1.430, 0.003, "O1", "Na2") == "Na2–O1 1.430(3) Å",
    repr(label(1.430, 0.003, "O1", "Na2")),
)
check(
    "atom names keep their case",
    label(1.430, 0.003, "Na2", "o1") == "Na2–o1 1.430(3) Å",
    repr(label(1.430, 0.003, "Na2", "o1")),
)
check(
    "bare length when the CIF publishes no esd",
    label(1.430, None, "C2", "O1") == "C2–O1 1.430 Å",
    repr(label(1.430, None, "C2", "O1")),
)
check(
    "single known name drops the prefix",
    label(1.430, 0.003, "C2", "") == "1.430(3) Å",
    repr(label(1.430, 0.003, "C2", "")),
)
check(
    "unknown names drop the prefix",
    label(1.430, 0.003, None, None) == "1.430(3) Å",
    repr(label(1.430, 0.003, None, None)),
)

print("\n=== atom bond name strips the symmetry code ===")
atom_bond_name = crystalviz._atom_bond_name
check(
    "grown label keeps only the plain site name",
    atom_bond_name({"label": "Na2(x+1, y-1/2, -z+3)", "source_label": "Na2"}) == "Na2",
    repr(atom_bond_name({"label": "Na2(x+1, y-1/2, -z+3)", "source_label": "Na2"})),
)
check(
    "a plain label passes through untouched",
    atom_bond_name({"label": "O1", "source_label": "O1"}) == "O1",
    repr(atom_bond_name({"label": "O1", "source_label": "O1"})),
)
check(
    "element fallback without any label",
    atom_bond_name({"element": "Fe"}) == "Fe",
    repr(atom_bond_name({"element": "Fe"})),
)
check(
    "an old structure label without source_label strips the triplet",
    atom_bond_name({"label": "C7(x, y, z)"}) == "C7",
    repr(atom_bond_name({"label": "C7(x, y, z)"})),
)

print("\n=== published pair esd lookup ===")
pair_esd = crystalviz._pair_bond_esd
table = {("Na2", "O1"): [(2.390, 0.003), (2.406, 0.005)]}
check(
    "the published row nearest the drawn length wins",
    pair_esd(table, "O1", "Na2", 2.395) == 0.003,
    repr(pair_esd(table, "O1", "Na2", 2.395)),
)
check(
    "a drawn length matching the second row picks it",
    pair_esd(table, "Na2", "O1", 2.407) == 0.005,
    repr(pair_esd(table, "Na2", "O1", 2.407)),
)
check(
    "a pair absent from the table yields no esd",
    pair_esd(table, "C1", "C2", 1.500) is None,
    repr(pair_esd(table, "C1", "C2", 1.500)),
)
check(
    "a single row is returned whatever the length",
    pair_esd({("C2", "O1"): [(1.430, 0.004)]}, "C2", "O1", 99.0) == 0.004,
    repr(pair_esd({("C2", "O1"): [(1.430, 0.004)]}, "C2", "O1", 99.0)),
)
check(
    "the pair key is direction-agnostic",
    pair_esd(table, "Na2", "O1", 2.390) == 0.003,
    repr(pair_esd(table, "Na2", "O1", 2.390)),
)

print("\n=== stored bond esds reload ===")
stored = crystalviz._stored_bond_esds
root_stub = {"cgn_bond_esds": json.dumps([["O1", "Na2", [[2.388, 0.003], [2.405, 0.004]]]])}
check(
    "the stored rows reload keyed by the sorted pair",
    stored(root_stub) == {("Na2", "O1"): [(2.388, 0.003), (2.405, 0.004)]},
    repr(stored(root_stub)),
)
check(
    "an older structure without the property yields no esds",
    stored({}) == {},
    repr(stored({})),
)
check(
    "an unparseable blob is ignored",
    stored({"cgn_bond_esds": "not json"}) == {},
    repr(stored({"cgn_bond_esds": "not json"})),
)

# ---- 7: vectorised vs scalar bond-esd propagation ---------------------------
print("\n=== bond measurement batch vs scalar propagation ===")
import math as _math

gw = crystalviz.backends._gemmi_worker()
# A genuine monoclinic cell (a = 8, b = 9, c = 7, beta = 105°) in the
# column-major 9-float form: c contributes to two Cartesian axes, so the
# MᵀM coupling terms are exercised.
_beta = _math.radians(105.0)
_cx = 7.0 * _math.cos(_beta)
_cz = 7.0 * _math.sin(_beta)
cell_matrix = [8.0, 0.0, 0.0, 0.0, 9.0, 0.0, _cx, 0.0, _cz]
rng = np.random.default_rng(0)
row_count = 40
frac_a = rng.uniform(0.0, 1.0, (row_count, 3))
frac_b = rng.uniform(0.0, 1.0, (row_count, 3))
esd_a = rng.uniform(0.001, 0.01, (row_count, 3))
esd_b = rng.uniform(0.001, 0.01, (row_count, 3))
lengths, esds = crystalviz._bond_measurement_batch(frac_a, frac_b, esd_a, esd_b, cell_matrix)
batch_mismatches = []
for index in range(row_count):
    scalar_esd = gw._bond_length_esd(
        tuple(frac_a[index]),
        list(esd_a[index]),
        tuple(frac_b[index]),
        list(esd_b[index]),
        cell_matrix,
    )
    delta = frac_b[index] - frac_a[index]
    cart = delta.reshape(1, 3) @ np.asarray(cell_matrix, dtype=np.float64).reshape((3, 3))
    if abs(lengths[index] - float(_math.sqrt((cart * cart).sum()))) > 1e-10:
        batch_mismatches.append(("length", index))
    if scalar_esd is None or abs(esds[index] - scalar_esd) > 1e-10:
        batch_mismatches.append(("esd", index))
check(
    "batch length equals the direct cartesian length",
    not any(kind == "length" for kind, _index in batch_mismatches),
    str(batch_mismatches),
)
check(
    "batch esd equals the scalar propagation on every row",
    not any(kind == "esd" for kind, _index in batch_mismatches),
    str(batch_mismatches),
)

# ---- 8: the pure bond hover pick core ---------------------------------------
print("\n=== bond hover pick core ===")
bond_hover = crystalviz._bond_hover_text
segments = [
    ((0.0, 0.0, 0.0), (0.0, 0.9, 0.0), "C–N 1.400(2) Å"),
    ((3.0, 0.0, 0.0), (3.0, 1.0, 0.0), "C–C 1.500 Å"),
]
# Identity matrix: pixel x = 50*(x+1), pixel y = 50*(y+1).  Segment 0 runs
# from (50, 50) to (50, 95); the cursor sits on it.
picked = bond_hover((50.0, 60.0), segments, identity(), width, height)
check("cursor on a segment picks its bond", picked == "C–N 1.400(2) Å", repr(picked))
# A cursor 3 px off the segment: inside the default radius (12 px) it picks,
# outside a tight radius it does not.
picked = bond_hover((53.0, 60.0), segments, identity(), width, height, max_distance=1.0)
check("cursor beyond the pixel radius picks nothing", picked is None, repr(picked))
picked = bond_hover((53.0, 60.0), segments, identity(), width, height)
check("a cursor within the radius picks the same bond", picked == "C–N 1.400(2) Å", repr(picked))
# A hover over the far segment (at pixel x = 200) is off-region: its endpoints
# never project, so the pick must return nothing rather than a band at 0.
picked = bond_hover((50.0, 60.0), segments, identity(), width, height, max_distance=500.0)
check(
    "an off-region segment never picks from a projection miss",
    picked == "C–N 1.400(2) Å",
    repr(picked),
)
picked = bond_hover((200.0, 60.0), segments, identity(), width, height)
check("hovering the off-region bond picks nothing", picked is None, repr(picked))
# Two coincident strokes at different depths: the one nearer the camera wins.
depth_segments = [
    ((0.5, 0.5, 0.8), (0.5, 0.7, 0.8), "far stroke"),
    ((0.5, 0.5, 0.0), (0.5, 0.7, 0.0), "near stroke"),
]
picked = bond_hover((75.0, 80.0), depth_segments, identity(), width, height)
check("the nearer stroke wins at equal pixels", picked == "near stroke", repr(picked))
picked = bond_hover((50.0, 60.0), [], identity(), width, height)
check("no segments yields no label", picked is None, repr(picked))

# ---- 9: mesh fallback end-to-end (structure import + bond build) ------------
print("\n=== mesh fallback end-to-end ===")
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.cgn_bond_style = "SINGLE_COLOR"
bpy.ops.cgn.import_cif(filepath=_env.cif("multiple_bonds.cif"))
root = bpy.data.collections.get(scene.cgn_active_structure)
atoms = crystalviz._structure_atoms(root)
crystalviz._default_connectivity_pairs(scene, atoms)
# Import displays atoms only; build the bond objects like the grow path does.
crystalviz._bond_objects(root, atoms, scene.cgn_connectivity_pairs)
bpy.context.view_layer.update()
root_id = root.get("cgn_instance_id", root.name)
cached = crystalviz._drawn_segments_for(root_id)
check("bond build records the drawn segments", bool(cached), str(len(cached)))
from_meshes = crystalviz._segments_from_meshes(root, atoms)
check(
    "mesh fallback matches the recorded segment count for single colour",
    len(from_meshes) == len(cached),
    f"{len(cached)} cached vs {len(from_meshes)} from meshes",
)
# The spatial cache is global and any other structure build overwrites it,
# so the hot path must recover the exact same segments from the meshes.
crystalviz.structure.bonds._BOND_SPATIAL_CACHE = None
recovered = crystalviz._hover_segments(root, atoms)


def segment_keys(segments):
    return {crystalviz._bond_edge_key(s[0], s[1]) for s in segments}


check(
    "cold-cache hover segments match the recorded ones",
    segment_keys(recovered) == segment_keys(cached),
    f"{len(cached)} cached vs {len(recovered)} recovered",
)
coords = crystalviz._labels_bond_coords(root, atoms)
check("cold-cache bond coords still produce labels", bool(coords), str(len(coords)))
sample_text = coords[0][2]
import re

check(
    "bond labels carry the IUCr length (units included)",
    bool(re.match(r"^(\S+–\S+ )?\d+\.\d{3}(\(\d+\))? Å$", sample_text)),
    repr(sample_text),
)
# multiple_bonds.cif publishes its s.u. parenthesised in the _geom_bond
# distance column (1.372(4) ...), so at least one drawn bond must read back
# with an esd: "C5–N1 1.372(4) Å" rather than the bare length.
published = [text for _a, _b, text in coords if "(" in text and text.endswith(" Å")]
check(
    "a published _geom_bond su reaches the bond label",
    bool(published),
    repr(sorted(published)[:4]),
)
check(
    "the su is IUCr parenthesised integers",
    bool(re.search(r"\(\d+\) Å$", sample_text))
    or any(re.search(r"\(\d+\) Å$", text) for text in published),
    repr(sorted(published)[:4]),
)
# Atom hovers keep precedence: hovering a nucleus must not show a bond label
# (which always ends in the Å unit).  Pick the first atom that projects inside
# the stub region and hover exactly on its projected pixel.
types = __import__("types")
pixel = None
for world in crystalviz._labels_world_coords(root, atoms)[0]:
    candidate = (640.0 * 0.5 * (world[0] + 1.0), 480.0 * 0.5 * (world[1] + 1.0))
    if 0.0 <= candidate[0] < 640.0 and 0.0 <= candidate[1] < 480.0:
        pixel = candidate
        break
if pixel is not None:
    region_data = types.SimpleNamespace(perspective_matrix=np.identity(4, dtype=np.float64))
    hover = crystalviz._hover_for_region(root, region_stub, region_data, pixel)
    check(
        "atom under the cursor wins over a bond (bond labels end in Å)",
        hover is not None and not hover.endswith(" Å"),
        repr(hover),
    )

# ---- 10: fill→regrow bond-hover freshness (stale label-cache regression) ----
print("\n=== bond label cache refreshes when bonds are rebuilt without a revision bump ===")
# A fill clears the bonds and bumps the structure revision, so the bond-label
# cache legitimately stores an empty set under the new key.  A regrow that
# adds no new atoms (a finite molecule that does not pack again) then rebuilds
# the bond objects *in place* -- `_bond_objects` full build -- without bumping
# the revision, so the old key must still refresh on the spatial-cache
# identity alone (it is replaced on every full build and nulled by
# `_clear_bonds`).  Otherwise the stale [] hides the freshly drawn bonds until
# the user re-toggles Display labels, which clears `_LABELS_CACHE`.
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.cgn_bond_style = "SINGLE_COLOR"
bpy.ops.cgn.import_cif(filepath=_env.cif("multiple_bonds.cif"))
root = bpy.data.collections.get(scene.cgn_active_structure)
atoms = crystalviz._structure_atoms(root)
crystalviz._default_connectivity_pairs(scene, atoms)
revision_before = int(root.get("cgn_revision", 0))
# Poison the cache exactly like the user session: `_labels_bond_coords` runs
# while the structure is bond-less (import/fill state) and stores (key, []).
poisoned = crystalviz._labels_bond_coords(root, atoms)
check(
    "bond-less structure yields no bond coords (cache poisoned)",
    not poisoned,
    str(len(poisoned)),
)
# The grow-with-no-new-atoms fallback builds the full bond set via
# `_bond_objects` without `_set_instances` (no revision bump) and without any
# labels-state change — the exact repair that used to require re-toggling.
crystalviz._bond_objects(root, atoms, scene.cgn_connectivity_pairs)
bpy.context.view_layer.update()
check(
    "bond build under the same revision still refreshes the label cache",
    bool(crystalviz._labels_bond_coords(root, atoms)),
    "bond coords stayed empty",
)
check(
    "the structure revision was not bumped by the bond build",
    int(root.get("cgn_revision", 0)) == revision_before,
    f"rev {revision_before} -> {root.get('cgn_revision', 0)}",
)
# And clearing the bonds (the fill side) makes the cache drop them again:
crystalviz._clear_bonds(root)
check(
    "cleared bonds drop the cached bond coords",
    not crystalviz._labels_bond_coords(root, atoms),
    "stale segments survived the clear",
)
print("TOTAL FAILURES:", len(FAILURES))
print("RESULT:", "FAIL" if FAILURES else "ALL PASS")
sys.exit(1 if FAILURES else 0)
