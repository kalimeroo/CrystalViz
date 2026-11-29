"""The structure root Empty: move, rotate and uniformly scale the whole drawing.

Every displayed object of a structure (atoms, bonds, growth highlight, unit cell
and polyhedron scaffolds) hangs on one ``CGN_Structure_Root`` Empty inside the
structure collection.  Fill/Grow/Delete keep re-deriving the objects from the
collection's JSON tables, so the Empty is what makes a user placement survive a
rebuild.

Run headless:
  blender --background --factory-startup --python test_structure_root.py
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: F401  (gemmi + add-on parent on sys.path)
import bpy
import CrystalViz
from mathutils import Vector

CrystalViz.register()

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


def identity(matrix, eps=EPS):
    return all(
        abs(float(matrix[row][column]) - (1.0 if row == column else 0.0)) <= eps
        for row in range(4)
        for column in range(4)
    )


def import_cif(name):
    scene = bpy.context.scene
    CrystalViz._cancel_all_debounce()
    scene.cgn_model = "BALL_STICK"
    scene.cgn_connectivity_pairs.clear()
    bpy.ops.cgn.import_cif(filepath=os.path.join(CIF, name))
    bpy.context.view_layer.update()
    return bpy.data.collections.get(bpy.context.scene.cgn_active_structure)


def structure_objects(root, role):
    return [obj for obj in root.objects if obj.get("cgn_role") == role]


def view3d():
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D" and area.spaces.active.region_3d is not None:
            return area.spaces.active.region_3d
    raise RuntimeError("no 3D viewport on the active screen")


def local_center(root):
    """Bounding-box centre of the displayed atoms in the structure frame."""
    atoms = CrystalViz._structure_atoms(root)
    minimum = [None, None, None]
    maximum = [None, None, None]
    for atom in atoms:
        point = CrystalViz._display_point(atom["cart"])
        for axis in range(3):
            if minimum[axis] is None or point[axis] < minimum[axis]:
                minimum[axis] = point[axis]
            if maximum[axis] is None or point[axis] > maximum[axis]:
                maximum[axis] = point[axis]
    return Vector(tuple((minimum[axis] + maximum[axis]) * 0.5 for axis in range(3)))


# ---- 1: the Empty exists and every structure object hangs on it -----------
print("=== import creates the root Empty ===")
root = import_cif("multiple_bonds.cif")
empty = CrystalViz._structure_root_object(root)
check("root Empty exists", empty is not None)
check("root Empty is an Empty", empty is not None and empty.type == "EMPTY", str(empty.type))
check(
    "root Empty is tagged",
    empty is not None and empty.get("cgn_role") == "structure_root",
)
check(
    "root Empty is displayable as axes",
    empty is not None and empty.empty_display_type == "PLAIN_AXES",
)

children = [obj for obj in root.objects if obj is not empty]
check("the structure has displayed objects", len(children) > 0, f"objects={len(children)}")
check(
    "every structure object is parented to the root Empty",
    all(obj.parent is empty for obj in children),
    ", ".join(
        f"{obj.name}->{getattr(obj.parent, 'name', None)}"
        for obj in children
        if obj.parent is not empty
    ),
)
check(
    "the parent inverse is the identity (mesh stays in the structure frame)",
    all(identity(obj.matrix_parent_inverse) for obj in children),
)

# ---- 2: moving the Empty moves every object -------------------------------
print("\n=== move ===")
atom_objects = structure_objects(root, "atoms")
check("atom objects exist", len(atom_objects) > 0, f"atoms={len(atom_objects)}")
atom = atom_objects[0]
local_point = atom.data.vertices[0].co.copy()
before = atom.matrix_world @ local_point
empty.location = (1.0, 2.0, 3.0)
bpy.context.view_layer.update()
after = atom.matrix_world @ local_point
check(
    "an atom follows the Empty translation",
    close(after - before, Vector((1.0, 2.0, 3.0))),
    f"{tuple(before)} -> {tuple(after)}",
)
check(
    "the object's world matrix is the Empty's",
    all(
        abs(atom.matrix_world[row][column] - empty.matrix_world[row][column]) <= EPS
        for row in range(4)
        for column in range(4)
    ),
)

# ---- 3: the view centre follows the transform -----------------------------
print("\n=== view centre ===")
center = CrystalViz._structure_view_center(root)
check(
    "the view centre is the transformed local centre",
    close(center, empty.matrix_world @ local_center(root)),
    f"{tuple(center)} vs {tuple(empty.matrix_world @ local_center(root))}",
)

# ---- 4: rotation ----------------------------------------------------------
print("\n=== rotate ===")
empty.rotation_euler = (0.0, 0.0, math.pi / 2.0)
bpy.context.view_layer.update()
check(
    "an atom follows the Empty rotation",
    close(atom.matrix_world @ local_point, empty.matrix_world @ local_point),
)
center = CrystalViz._structure_view_center(root)
check(
    "the view centre is rotated with the structure",
    close(center, empty.matrix_world @ local_center(root)),
)

# ---- 5: a single uniform scale factor -------------------------------------
print("\n=== uniform scale ===")
scene = bpy.context.scene
scene.cgn_structure_scale = 2.0
bpy.context.view_layer.update()
check(
    "the panel scale writes one factor on X, Y and Z",
    close(empty.scale, Vector((2.0, 2.0, 2.0))),
    f"scale={tuple(empty.scale)}",
)
check("the panel scale reads back", abs(scene.cgn_structure_scale - 2.0) <= EPS)
check(
    "the scaled atom follows the Empty",
    close(atom.matrix_world @ local_point, empty.matrix_world @ local_point),
)

check(
    "the uniform-scale handler is registered",
    CrystalViz._enforce_uniform_structure_scale in bpy.app.handlers.depsgraph_update_post,
)
empty.scale = (3.0, 1.0, 1.0)
bpy.context.view_layer.update()
check(
    "a non-uniform scale is snapped to the mean factor",
    close(empty.scale, Vector((5.0 / 3.0, 5.0 / 3.0, 5.0 / 3.0))),
    f"scale={tuple(empty.scale)}",
)
check(
    "the snapped scale reads back through the panel",
    abs(scene.cgn_structure_scale - 5.0 / 3.0) <= EPS,
    f"{scene.cgn_structure_scale}",
)

# ---- 6: reset -------------------------------------------------------------
print("\n=== reset ===")
check("reset finished", bpy.ops.cgn.reset_structure_transform() == {"FINISHED"})
bpy.context.view_layer.update()
check("reset clears the translation", close(empty.location, Vector((0.0, 0.0, 0.0))))
check("reset clears the rotation", close(empty.rotation_euler, Vector((0.0, 0.0, 0.0))))
check("reset clears the scale", close(empty.scale, Vector((1.0, 1.0, 1.0))))
check(
    "the view centre is back to the structure frame",
    close(CrystalViz._structure_view_center(root), local_center(root)),
)

# ---- 7: a rebuild keeps the placement -------------------------------------
print("\n=== rebuild (Fill) keeps the placement ===")
empty.location = (4.0, -2.0, 0.5)
empty.rotation_euler = (0.0, 0.0, math.pi / 2.0)
bpy.context.view_layer.update()
center_before = Vector(CrystalViz._structure_view_center(root))
check("fill finished", bpy.ops.cgn.fill_asu("INVOKE_DEFAULT") == {"FINISHED"})
bpy.context.view_layer.update()
root = bpy.data.collections.get(bpy.context.scene.cgn_active_structure)
empty = CrystalViz._structure_root_object(root)
check("the rebuild keeps the same root Empty", empty is not None)
check(
    "the rebuild keeps the translation",
    close(empty.location, Vector((4.0, -2.0, 0.5))),
)
rebuilt = structure_objects(root, "atoms")
check("the rebuild recreated the atom objects", len(rebuilt) > 0, f"atoms={len(rebuilt)}")
check(
    "the recreated atoms hang on the same Empty",
    all(obj.parent is empty and identity(obj.matrix_parent_inverse) for obj in rebuilt),
)
check(
    "the recreated structure sits where the user put it",
    close(CrystalViz._structure_view_center(root), center_before),
    f"{tuple(center_before)} vs {tuple(CrystalViz._structure_view_center(root))}",
)

# ---- 8: grow appends objects on the same Empty ----------------------------
print("\n=== grow appends on the same Empty ===")
root["cgn_selected_indices"] = "[]"
count_before = len(structure_objects(root, "atoms"))
check("grow finished", bpy.ops.cgn.grow_further("INVOKE_DEFAULT", all_atoms=True) == {"FINISHED"})
bpy.context.view_layer.update()
root = bpy.data.collections.get(bpy.context.scene.cgn_active_structure)
empty = CrystalViz._structure_root_object(root)
grown = [obj for obj in root.objects if obj.get("cgn_role") in {"atoms", "bonds"}]
check("grow produced objects", len(grown) > 0, f"objects={len(grown)}")
check(
    "every grown object hangs on the same Empty",
    all(obj.parent is empty and identity(obj.matrix_parent_inverse) for obj in grown),
)
check(
    "grow keeps the user placement",
    close(empty.location, Vector((4.0, -2.0, 0.5))),
    f"location={tuple(empty.location)}",
)
check(
    "grow keeps the atom set or adds to it", len(structure_objects(root, "atoms")) >= count_before
)

# ---- 9: polyhedra follow the Empty, prototypes stay in their own frame ----
print("\n=== polyhedra ===")
root = import_cif("Brookite.cif")
empty = CrystalViz._structure_root_object(root)
scene = bpy.context.scene
for element_a, element_b, low, high in (("Ti", "O", 0.1, 3.0), ("O", "O", 0.5, 3.0)):
    pair = scene.cgn_connectivity_pairs.add()
    pair.element_a = element_a
    pair.element_b = element_b
    pair.enabled = True
    pair.min_distance = low
    pair.max_distance = high
scene.cgn_polyhedron_settings.element = "TI"
check(
    "polyhedra finished",
    bpy.ops.cgn.create_polyhedra() == {"FINISHED"},
)
bpy.context.view_layer.update()
root = bpy.data.collections.get(bpy.context.scene.cgn_active_structure)
empty = CrystalViz._structure_root_object(root)
polyhedra = structure_objects(root, "polyhedron")
prototypes = [obj for obj in root.all_objects if obj.get("cgn_role") == "polyhedron_prototype"]
check("polyhedra were created", len(polyhedra) > 0, f"polyhedra={len(polyhedra)}")
check("prototypes were created", len(prototypes) > 0, f"prototypes={len(prototypes)}")
check(
    "polyhedron scaffolds hang on the root Empty",
    all(obj.parent is empty and identity(obj.matrix_parent_inverse) for obj in polyhedra),
)
check(
    "polyhedron prototypes stay unparented (they are instanced in local space)",
    all(obj.parent is None for obj in prototypes),
)
if polyhedra:
    point = polyhedra[0].data.vertices[0].co.copy()
    before = polyhedra[0].matrix_world @ point
    empty.location = (0.0, 0.0, 5.0)
    bpy.context.view_layer.update()
    check(
        "moving the Empty moves the polyhedra",
        close(polyhedra[0].matrix_world @ point - before, Vector((0.0, 0.0, 5.0))),
    )

# ---- 10: the View projections follow the rotated structure ----------------
print("\n=== view projections follow the rotation ===")
root = import_cif("multiple_bonds.cif")
empty = CrystalViz._structure_root_object(root)
empty.location = (0.0, 0.0, 0.0)
empty.rotation_euler = (0.0, 0.0, math.pi / 2.0)
bpy.context.view_layer.update()
cell_matrix = CrystalViz._stored_cell_matrix(root)
rotation = empty.matrix_world.to_quaternion().to_matrix()
a_axis = (rotation @ CrystalViz._cell_column(cell_matrix, 0)).normalized()
rv3d = view3d()
check("view along a finished", bpy.ops.cgn.view_along(direction="A") == {"FINISHED"})
forward = rv3d.view_rotation @ Vector((0.0, 0.0, -1.0))
check(
    "along a follows the rotated a axis",
    abs(forward.normalized().dot(a_axis)) > 1.0 - 1e-4,
    f"forward={tuple(forward)} a={tuple(a_axis)}",
)
check(
    "the viewport is centred on the rotated structure",
    close(rv3d.view_location, empty.matrix_world @ local_center(root), 1e-4),
    f"{tuple(rv3d.view_location)} vs {tuple(empty.matrix_world @ local_center(root))}",
)

CrystalViz.unregister()
print()
print("TOTAL FAILURES:", len(FAILURES))
print("RESULT:", "FAIL" if FAILURES else "ALL PASS")
sys.exit(1 if FAILURES else 0)
