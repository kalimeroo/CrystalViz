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
    {"cart": (0.0, 0.0, 0.0), "label": "C2 [P1:1; 0,0,0]"},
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
    picked == "C2 [P1:1; 0,0,0]",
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
check(
    "an atom under the cursor that is hidden is skipped", picked == "C2 [P1:1; 0,0,0]", repr(picked)
)
# Same cursor as the plain pick above, but the nearest atom (N) is now hidden:
# the pick must fall to the next visible atom instead.
hidden2 = np.asarray([True, False, True])
picked = hover((52.5, 50.0), atoms, coords, identity(), width, height, visible=hidden2)
check("a hidden near atom leaves the next visible one", picked == "C2 [P1:1; 0,0,0]", repr(picked))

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
    crystalviz._atom_label({"label": "Fe1 [P1:0; 1,2,3]"}) == "Fe1 [P1:0; 1,2,3]",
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

print()
print("TOTAL FAILURES:", len(FAILURES))
print("RESULT:", "FAIL" if FAILURES else "ALL PASS")
sys.exit(1 if FAILURES else 0)
