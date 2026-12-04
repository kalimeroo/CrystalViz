"""Fill labels: completed cells label every atom with its generating symmetry
position, while the asymmetric-unit redraw keeps the plain site labels.

Grown atoms are labelled ``C1(x+1, y-1/2, -z+3)`` by ``_materialize_atoms``
when their index lies at or above ``initial_count``.  A Fill Asymmetric Unit
redraws the base site set, so its atoms stay plain.  A Fill Unit-Cell / Pack
Unit-Cells however creates nothing but symmetry images of base sites, so every
atom must carry its generating symmetry position -- and that must survive a
later read: the hover-label overlay re-materialises through
``_structure_atoms``, which uses the *stored* ``cgn_initial_count``, so the
fill stores 0 for cell/pack modes.  A grow after such a fill therefore keeps
the coded labels on every atom too.

Run headless:
  blender --background --factory-startup --python test_fill_symmetry_labels.py
"""

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: F401  (gemmi + repo root on sys.path)
import bpy

import crystalviz

crystalviz.register()

CIF = _env.CIF_DIR
PAIRS = (("Ti", "O", 0.1, 3.0), ("O", "O", 0.5, 3.0))

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


CODED = re.compile(r"^.+\(.+\)$")


def import_fresh():
    scene = bpy.context.scene
    crystalviz._cancel_all_debounce()
    scene.cgn_model = "BALL_STICK"
    scene.cgn_chemdraw = False
    scene.cgn_connectivity_pairs.clear()
    bpy.ops.cgn.import_cif(filepath=os.path.join(CIF, "Brookite.cif"))
    scene = bpy.context.scene
    for element_a, element_b, low, high in PAIRS:
        pair = scene.cgn_connectivity_pairs.add()
        pair.element_a = element_a
        pair.element_b = element_b
        pair.enabled = True
        pair.min_distance = low
        pair.max_distance = high
    return bpy.data.collections.get(scene.cgn_active_structure)


def run_fill(mode):
    if mode == "ASU":
        return bpy.ops.cgn.fill_asu("INVOKE_DEFAULT")
    if mode == "CELL":
        return bpy.ops.cgn.fill_cell("INVOKE_DEFAULT")
    return bpy.ops.cgn.fill_pack(repeat_a=2, repeat_b=2, repeat_c=2)


def all_labels(root):
    return [str(atom.get("label") or "") for atom in crystalviz._structure_atoms(root)]


def all_source_labels(root):
    return [
        str(atom.get("source_label") or atom.get("label") or "")
        for atom in crystalviz._structure_atoms(root)
    ]


# ---- 1: an import builds the base set with plain labels --------------------
print("\n=== import: base set is plain ===")
root = import_fresh()
labels = all_labels(root)
sources = all_source_labels(root)
check("import control: structure exists", len(labels) > 0, f"atoms={len(labels)}")
check(
    "import: every atom label is plain",
    all("(" not in label for label in labels),
    f"plain={sum(1 for label in labels if '(' not in label)}/{len(labels)}",
)
check(
    "import: labels match the stored initial count",
    int(root.get("cgn_initial_count", -1)) == len(labels),
    f"{root.get('cgn_initial_count')} vs {len(labels)}",
)

# ---- 2: Fill Asymmetric Unit redraws the base set, plain again ------------
print("\n=== fill ASU: plain labels ===")
result = run_fill("ASU")
bpy.context.view_layer.update()
root = bpy.data.collections.get(bpy.context.scene.cgn_active_structure)
labels = all_labels(root)
check("ASU: fill finished", result == {"FINISHED"}, str(result))
check(
    "ASU: every atom label is plain",
    labels and all("(" not in label for label in labels),
    f"plain={sum(1 for label in labels if '(' not in label)}/{len(labels)}",
)
check(
    "ASU: initial count is the full atom count (base set)",
    int(root.get("cgn_initial_count", -1)) == len(labels),
    f"{root.get('cgn_initial_count')} vs {len(labels)}",
)

# ---- 3: Fill Unit-Cell labels every atom with its symmetry position --------
print("\n=== fill CELL: coded labels ===")
root = import_fresh()
asu_count = len(all_labels(root))
result = run_fill("CELL")
bpy.context.view_layer.update()
root = bpy.data.collections.get(bpy.context.scene.cgn_active_structure)
labels = all_labels(root)
sources = all_source_labels(root)
coded = [label for label in labels if CODED.match(label)]
check("CELL: fill finished", result == {"FINISHED"}, str(result))
check(
    "CELL: every atom label carries a symmetry position",
    labels and len(coded) == len(labels),
    f"coded={len(coded)}/{len(labels)}",
)
check(
    "CELL: at least one label actually extends the source label",
    any(label != source for label, source in zip(labels, sources, strict=False)),
)
check(
    "CELL: initial count is 0 so later reads keep the codes",
    int(root.get("cgn_initial_count", -1)) == 0,
    str(root.get("cgn_initial_count")),
)
check(
    "CELL: fill completed the unit cell",
    len(labels) > asu_count,
    f"{asu_count} -> {len(labels)}",
)

# ---- 4: Fill Pack labels every atom too ------------------------------------
print("\n=== fill PACK: coded labels ===")
root = import_fresh()
result = run_fill("PACK")
bpy.context.view_layer.update()
root = bpy.data.collections.get(bpy.context.scene.cgn_active_structure)
labels = all_labels(root)
coded = [label for label in labels if CODED.match(label)]
check("PACK: fill finished", result == {"FINISHED"}, str(result))
check(
    "PACK: every atom label carries a symmetry position",
    labels and len(coded) == len(labels),
    f"coded={len(coded)}/{len(labels)}",
)
check(
    "PACK: initial count is 0",
    int(root.get("cgn_initial_count", -1)) == 0,
    str(root.get("cgn_initial_count")),
)

# ---- 5: growing after a fill keeps every label coded -----------------------
print("\n=== grow after fill CELL: labels stay coded ===")
root = import_fresh()
run_fill("CELL")
bpy.context.view_layer.update()
root = bpy.data.collections.get(bpy.context.scene.cgn_active_structure)
labels = all_labels(root)
initial_count = len(labels)
root["cgn_selected_indices"] = json.dumps(list(range(min(3, initial_count))))
bpy.ops.cgn.grow_further("INVOKE_DEFAULT", all_atoms=False)
bpy.context.view_layer.update()
root = bpy.data.collections.get(bpy.context.scene.cgn_active_structure)
labels = all_labels(root)
coded = [label for label in labels if CODED.match(label)]
check(
    "grow-after-fill: the structure grew",
    len(labels) > initial_count,
    f"{initial_count} -> {len(labels)}",
)
check(
    "grow-after-fill: every atom (base + shell) stays coded",
    len(coded) == len(labels),
    f"coded={len(coded)}/{len(labels)}",
)

crystalviz.unregister()
print()
print("TOTAL FAILURES:", len(FAILURES))
print("RESULT:", "FAIL" if FAILURES else "ALL PASS")
sys.exit(1 if FAILURES else 0)
