"""Centre on Centre of Gravity: the gizmo pivot lands on the COG of the drawing.

The operator (`cgn.center_structure_cog`) never moves the atoms: the displayed
coordinates stay in the crystallographic frame.  The centre of gravity (the
mean of the displayed atom cart positions, Ångström) is stored as
``cgn_origin_offset`` on the structure collection, and every displayed object
is re-homed by ``-display_point(offset)`` through its location at the single
``_link_structure_object`` seam.  The controller Empty's pivot (the gizmo),
which the children are welded to by the identity parent inverse, therefore
sits on the centre of gravity without touching any atom coordinate.

Fill/Grow/Delete recreate objects through ``_link_structure_object``, so the
centring survives a rebuild; Reset Transform clears the offset and the child
locations.  Two world-space consumers agree with the re-homed drawing:
``_structure_view_center`` and the selection modal's projection coordinates
both subtract the display offset before applying the Empty's matrix.

Run headless:
  blender --background --factory-startup --python test_center_cog.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: F401  (gemmi + repo root on sys.path)
import bpy
from mathutils import Vector

import crystalviz

crystalviz.register()

CIF = _env.CIF_DIR
FAILURES = []
EPS = 1e-5


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def close(first, second, eps=EPS):
    return all(abs(float(first[axis]) - float(second[axis])) <= eps for axis in range(3))


def import_cif(name):
    scene = bpy.context.scene
    crystalviz._cancel_all_debounce()
    scene.cgn_model = "BALL_STICK"
    scene.cgn_connectivity_pairs.clear()
    bpy.ops.cgn.import_cif(filepath=os.path.join(CIF, name))
    bpy.context.view_layer.update()
    return bpy.data.collections.get(bpy.context.scene.cgn_active_structure)


def displayed_objects(root, empty):
    return [obj for obj in root.objects if obj is not empty and obj.get("cgn_role") is not None]


def stored_offset_angstrom(root):
    return json.loads(root.get("cgn_origin_offset", "null"))


def mean_display(root):
    """Mean of the displayed atom positions in display units (structure frame)."""
    atoms = crystalviz._structure_atoms(root)
    return Vector(
        tuple(
            sum(crystalviz._display_point(atom["cart"])[axis] for atom in atoms) / len(atoms)
            for axis in range(3)
        )
    )


def mean_cart(root):
    """Mean of the displayed atom cart positions in Ångström."""
    atoms = crystalviz._structure_atoms(root)
    return Vector(
        tuple(sum(atom["cart"][axis] for atom in atoms) / len(atoms) for axis in range(3))
    )


def offscreen_display_local_center(root):
    """Bounding-box centre of the re-homed drawing (view-centre reference)."""
    offset = crystalviz._structure_origin_offset_display(root)
    atoms = crystalviz._structure_atoms(root)
    minimum = [None, None, None]
    maximum = [None, None, None]
    for atom in atoms:
        point = [value for value in crystalviz._display_point(atom["cart"])]
        if offset is not None:
            point = [point[axis] - offset[axis] for axis in range(3)]
        for axis in range(3):
            if minimum[axis] is None or point[axis] < minimum[axis]:
                minimum[axis] = point[axis]
            if maximum[axis] is None or point[axis] > maximum[axis]:
                maximum[axis] = point[axis]
    return Vector(tuple((minimum[axis] + maximum[axis]) * 0.5 for axis in range(3)))


# ---- 1: a fresh import has no offset and unshifted objects -----------------
print("=== a fresh import is not centred ===")
root = import_cif("multiple_bonds.cif")
empty = crystalviz._structure_root_object(root)
check("the root Empty exists", empty is not None)
check(
    "no offset stored by default",
    root.get("cgn_origin_offset") is None,
    str(root.get("cgn_origin_offset")),
)
offsets = {tuple(obj.location) for obj in displayed_objects(root, empty)}
check(
    "every object starts at the unshifted placement",
    all(close(tuple(loc), (0.0, 0.0, 0.0)) for loc in offsets),
    f"{sorted(offsets)[:6]}",
)


# ---- 2: centring stores the COG and re-homes every object ------------------
print("\n=== centre on the centre of gravity ===")
check("centring finished", bpy.ops.cgn.center_structure_cog() == {"FINISHED"})
bpy.context.view_layer.update()
root = bpy.data.collections.get(bpy.context.scene.cgn_active_structure)
empty = crystalviz._structure_root_object(root)
offset = stored_offset_angstrom(root)
check("the COG offset is stored", offset is not None and len(offset) == 3, str(offset))
check(
    "the offset is the mean of the atom cart positions",
    close(mean_cart(root), Vector(offset)),
    f"{tuple(mean_cart(root))} vs {tuple(offset)}",
)
offset_display = Vector(crystalviz._display_point(offset))
locs = {tuple(obj.location) for obj in displayed_objects(root, empty)}
check(
    "every displayed object is re-homed by -offset",
    all(close(tuple(loc), tuple(-offset_display)) for loc in locs),
    f"{sorted(locs)[:6]}",
)
check(
    "the controller Empty itself does not move",
    close(empty.location, (0.0, 0.0, 0.0)),
)
check(
    "the gizmo pivot sits on the centre of gravity",
    close(mean_display(root) - offset_display, (0.0, 0.0, 0.0), 1e-4),
    f"cog={tuple(mean_display(root))} offset={tuple(offset_display)}",
)
check(
    "the view centre matches the re-homed drawing",
    close(
        crystalviz._structure_view_center(root),
        offscreen_display_local_center(root),
        1e-4,
    ),
    f"{tuple(crystalviz._structure_view_center(root))} vs "
    f"{tuple(offscreen_display_local_center(root))}",
)


# ---- 3: the centred pivot survives a Fill rebuild --------------------------
print("\n=== the centring survives Fill ===")
check("fill finished", bpy.ops.cgn.fill_asu("INVOKE_DEFAULT") == {"FINISHED"})
bpy.context.view_layer.update()
root = bpy.data.collections.get(bpy.context.scene.cgn_active_structure)
empty = crystalviz._structure_root_object(root)
check("the rebuild keeps the same Empty", empty is not None)
check(
    "the stored COG offset survives the rebuild",
    close(stored_offset_angstrom(root), offset),
)
locs = {tuple(obj.location) for obj in displayed_objects(root, empty)}
check(
    "the recreated objects are re-homed too",
    all(close(tuple(loc), tuple(-offset_display)) for loc in locs),
    f"{sorted(locs)[:6]}",
)


# ---- 4: grow appends on the same offset ------------------------------------
print("\n=== the centring survives Grow ===")
root["cgn_selected_indices"] = "[]"
check(
    "grow finished",
    bpy.ops.cgn.grow_further("INVOKE_DEFAULT", all_atoms=True) == {"FINISHED"},
)
bpy.context.view_layer.update()
root = bpy.data.collections.get(bpy.context.scene.cgn_active_structure)
empty = crystalviz._structure_root_object(root)
check(
    "grow keeps the stored COG offset",
    close(stored_offset_angstrom(root), offset),
)
locs = {tuple(obj.location) for obj in displayed_objects(root, empty)}
check(
    "grow keeps every object re-homed",
    all(close(tuple(loc), tuple(-offset_display)) for loc in locs),
    f"{sorted(locs)[:6]}",
)


# ---- 5: Reset Transform undoes the centring --------------------------------
print("\n=== Reset undoes the centring ===")
check(
    "reset finished",
    bpy.ops.cgn.reset_structure_transform() == {"FINISHED"},
)
bpy.context.view_layer.update()
root = bpy.data.collections.get(bpy.context.scene.cgn_active_structure)
empty = crystalviz._structure_root_object(root)
check("reset clears the COG offset", root.get("cgn_origin_offset") is None)
locs = {tuple(obj.location) for obj in displayed_objects(root, empty)}
check(
    "reset clears every object location",
    all(close(tuple(loc), (0.0, 0.0, 0.0)) for loc in locs),
    f"{sorted(locs)[:6]}",
)


crystalviz.unregister()
print()
print("TOTAL FAILURES:", len(FAILURES))
print("RESULT:", "FAIL" if FAILURES else "ALL PASS")
sys.exit(1 if FAILURES else 0)
