"""Haptic (metal -> ring centroid) dotted bonds.

A pi-coordinated ring -- the eta5-cyclopentadienyl of a metallocene, an
eta6-arene, an eta7-tropylium or an eta8-COT ligand -- is bonded to its metal
through every ring atom at once.  ``chemistry.aromatic_rings`` reports such
rings with a ``haptic_metal``; with the "Haptic Bonds" toggle on, each one is
drawn as a dotted bond from the metal atom to the ring's centre of gravity
(GR-1.7.2's coordination to the centroid), distinct from the solid
centre->ligand spokes of a coordination polyhedron.

This suite covers the pure helper (``_haptic_bonds`` picks the metal and the
centroid and the suppressed M-C pairs; ``_haptic_edge_geometry`` emits one
mesh edge per metal->centroid bond) and the end-to-end path on
``Ferrocene.cif``: the toggle gates the object, the ring's metal->ring-atom
sigma bonds disappear while the haptic bond is shown, the haptic Geometry-
Nodes group instances the dotted cylinder run (the NGON caps are baked into
the cylinder primitive, and the Dash Length / Dash Gap inputs follow the
scene sliders), the radius updater rescales it without a rebuild, the dots
borrow the normal bond colouring (single-colour style -> the bond colour,
two-colour style -> the metal's element material) unless a custom Haptic
Color overrides them in both styles, and the dots never leak into the
spatial cache (so a later grow reclassifies without mistaking a dot for a
metal-metal bond) while the suppressed M-C bonds stay in it (the hover
overlay filters them against the stored mask).

Run:
  blender --background --factory-startup --python test_chemdraw_haptic.py
"""

import json
import math
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: F401  (gemmi + repo root on sys.path)

import crystalviz

crystalviz.register()

FAILURES = []

# Covalent radii (Angstrom) of the hand-built fragments.
RADII = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "FE": 1.32}


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def bond_objects(root):
    return [o for o in root.objects if o.get("cgn_role") == "bonds"]


def haptic_objects(root):
    return [o for o in bond_objects(root) if o.get("cgn_haptic_bond")]


def fe_c_objects(root):
    return [o for o in bond_objects(root) if str(o.get("cgn_pair")) == "C|FE"]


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


def ring_points(count, radius=1.2):
    """Regular planar polygon in Angstrom, first atom on +x."""
    return [
        (
            radius * math.cos(2.0 * math.pi * index / count),
            radius * math.sin(2.0 * math.pi * index / count),
            0.0,
        )
        for index in range(count)
    ]


def haptic_of(elements, points, bonds):
    """Run the ChemDraw perception plus the haptic-bond extraction.

    Segments are passed in Angstrom cart-space exactly like the bond builder
    does (``_bond_objects`` sources them from ``atom["cart"]``), so the
    returned metal and centroid coords are Angstrom too.
    """
    segments = []
    for first, second in bonds:
        segments.append(
            (
                points[first],
                points[second],
                elements[first],
                elements[second],
            )
        )
    radii = {
        crystalviz._bond_point_key(point): RADII[elements[label]] for label, point in points.items()
    }
    orders = crystalviz._chemdraw_bond_orders(segments, radii)
    return crystalviz._haptic_bonds(segments, radii, orders)


def near(first, second, tolerance=1e-6):
    return all(abs(a - b) <= tolerance for a, b in zip(first, second, strict=True))


# ------------------------------------------------------------ Fe-Cp fragment
# A synthetic metallocene half: five ring carbons (each with one hydrogen) all
# bonded to one iron above the ring centre.  The haptic path must yield exactly
# one metal->centroid bond, with the metal at the iron and the centroid at the
# ring's centre of gravity.
ring = ring_points(5)
points = {}
elements = {}
for index in range(5):
    points[f"C{index}"] = ring[index]
    points[f"H{index}"] = (
        ring[index][0] * 1.7 / 1.2,
        ring[index][1] * 1.7 / 1.2,
        0.0,
    )
    elements[f"C{index}"] = "C"
    elements[f"H{index}"] = "H"
points["FE0"] = (0.0, 0.0, 1.65)
elements["FE0"] = "FE"
bonds = [(f"C{index}", f"C{(index + 1) % 5}") for index in range(5)]
bonds += [(f"C{index}", f"H{index}") for index in range(5)]
bonds += [(f"C{index}", "FE0") for index in range(5)]
haptic = haptic_of(elements, points, bonds)
check("Fe-Cp yields one haptic bond", len(haptic) == 1, str(len(haptic)))
if haptic:
    metal, centroid, metal_element, ring_element, hidden = haptic[0]
    check("haptic metal is the iron", metal_element == "FE", str(metal_element))
    check("haptic metal sits on the Fe atom", near(metal, points["FE0"]), str(metal))
    check("haptic ring is carbon", ring_element == "C", str(ring_element))
    check("centroid is the ring centre", near(centroid, (0.0, 0.0, 0.0)), str(centroid))
    check(
        "the five M-C sigma bonds are hidden",
        len(hidden) == 5,
        str(len(hidden)),
    )
    if len(hidden) == 5:
        fe_display = crystalviz._bond_point_key(crystalviz._display_point(points["FE0"]))
        carbon_displays = {
            crystalviz._bond_point_key(crystalviz._display_point(point))
            for point in (points[f"C{index}"] for index in range(5))
        }
        pairs = {frozenset(pair) for pair in hidden}
        check(
            "every hidden pair joins the Fe with one ring carbon",
            all(fe_display in pair and not pair.isdisjoint(carbon_displays) for pair in pairs),
            str(pairs),
        )
        check(
            "hidden pairs are distinct per ring atom",
            len(pairs) == 5,
            str(len(pairs)),
        )

# ------------------------------------------------------ plain benzene control
# No metal anywhere: a carbocycle must not produce any haptic bond.
points = {f"C{index}": point for index, point in enumerate(ring_points(6, 1.4))}
elements = {label: "C" for label in points}
bonds = [(f"C{index}", f"C{(index + 1) % 6}") for index in range(6)]
haptic = haptic_of(elements, points, bonds)
check("benzene yields no haptic bond", not haptic, str(len(haptic)))

# ------------------------------------------- metal bridging a plain ring bond
# A metal bonded to a single ring atom (a plain sigma organometallic bond, not
# a pi ligand) is not haptic: the rest of the ring atoms do not bond it.
points = {f"C{index}": point for index, point in enumerate(ring_points(6, 1.4))}
points["FE0"] = (
    points["C0"][0] + 2.0,
    points["C0"][1],
    points["C0"][2],
)
elements = {label: "C" for label in points}
elements["FE0"] = "FE"
bonds = [(f"C{index}", f"C{(index + 1) % 6}") for index in range(6)]
bonds.append(("C0", "FE0"))
haptic = haptic_of(elements, points, bonds)
check("a sigma-bonded metal is not haptic", not haptic, str(len(haptic)))

# ----------------------------------------------------------- _haptic_edge_geometry
# The mesh carries one edge per stored metal->centroid pair; the haptic
# Geometry-Nodes graph tiles each edge into dots at render time.
vertices, edges = crystalviz._haptic_edge_geometry([[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), "FE", "C"]])
check("one stored bond -> one mesh edge", len(vertices) == 2 and edges == [(0, 1)])
vertices, edges = crystalviz._haptic_edge_geometry(
    [
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), "FE", "C"],
        [(0.0, 1.0, 0.0), (2.0, 1.0, 0.0), "FE", "C"],
    ]
)
check("two stored bonds -> two mesh edges", len(vertices) == 4 and len(edges) == 2)
vertices, edges = crystalviz._haptic_edge_geometry([[(1.0, 1.0, 1.0), (1.0, 1.0, 1.0), "FE", "C"]])
check("a degenerate zero-length bond draws no edge", not edges, str(len(edges)))

# -------------------------------------------------------------- Ferrocene.cif
scene = bpy.context.scene
scene.cgn_connectivity_pairs.clear()
scene.cgn_chemdraw = True
bpy.ops.cgn.import_cif(filepath=_env.cif("Ferrocene.cif"))
root = bpy.data.collections.get(scene.cgn_active_structure)
crystalviz._default_connectivity_pairs(scene, crystalviz._structure_atoms(root))
crystalviz._rebuild_bonds(scene)

check("haptic bonds off: no haptic object", not haptic_objects(root))
check(
    "haptic bonds off: M-C sigma bonds are drawn",
    len(fe_c_objects(root)) >= 1,
    str(len(fe_c_objects(root))),
)
check(
    "haptic bonds off: plain bond tubes keep open caps",
    all(modifier_input(obj, "Fill Caps") in (None, False) for obj in fe_c_objects(root)),
    str([modifier_input(obj, "Fill Caps") for obj in fe_c_objects(root)]),
)

scene.cgn_haptic_bonds = True
crystalviz._rebuild_bonds(scene)
objects = haptic_objects(root)
check("haptic bonds on: one haptic object", len(objects) == 1, str(len(objects)))
check(
    "haptic bonds on: M-C sigma bonds are suppressed",
    not fe_c_objects(root),
    str(len(fe_c_objects(root))),
)
if objects:
    obj = objects[0]
    check(
        "haptic object has an empty pair (never a scene bond)",
        not obj.get("cgn_pair"),
        str(obj.get("cgn_pair")),
    )
    check("haptic object draws dots", len(obj.data.edges) == 2, str(len(obj.data.edges)))
    check(
        "dash graph input follows the Dash Length slider",
        abs(
            modifier_input(obj, "Dash Length")
            - scene.cgn_haptic_dash_length * crystalviz._DISPLAY_SCALE
        )
        < 1e-6,
        str(modifier_input(obj, "Dash Length")),
    )
    check(
        "dash graph input follows the Dash Gap slider",
        abs(modifier_input(obj, "Dash Gap") - scene.cgn_haptic_dash_gap * crystalviz._DISPLAY_SCALE)
        < 1e-6,
        str(modifier_input(obj, "Dash Gap")),
    )
    # The dash sliders are live modifier inputs: the update fires the style
    # updater, which refreshes them without any mesh rewrite.
    scene.cgn_haptic_dash_length = 0.5
    scene.cgn_haptic_dash_gap = 0.75
    check(
        "dash sliders refresh the modifier inputs",
        abs(modifier_input(obj, "Dash Length") - 0.5 * crystalviz._DISPLAY_SCALE) < 1e-6
        and abs(modifier_input(obj, "Dash Gap") - 0.75 * crystalviz._DISPLAY_SCALE) < 1e-6,
        f"{modifier_input(obj, 'Dash Length')}, {modifier_input(obj, 'Dash Gap')}",
    )
    scene.cgn_haptic_dash_length = crystalviz._HAPTIC_DASH_LENGTH
    scene.cgn_haptic_dash_gap = crystalviz._HAPTIC_DASH_GAP
    # The dot fragments must be shade-smoothed round tubes, and their
    # orientation must come from the 5.3-safe Align Rotation to Vector node
    # (the Align Euler to Vector variant is deprecated upstream).
    node_group = obj.modifiers[0].node_group
    align_rotation = [
        node for node in node_group.nodes if node.bl_idname == "FunctionNodeAlignRotationToVector"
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
        not any(node.bl_idname == "FunctionNodeAlignEulerToVector" for node in node_group.nodes),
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
        angle = smooth[0].inputs["Angle"].default_value
        check(
            "smooth-by-angle threshold is 89 degrees",
            abs(angle - math.radians(crystalviz._HAPTIC_SHADE_SMOOTH_ANGLE)) < 1e-6,
            str(angle),
        )
        check(
            "smooth-by-angle ignore sharpness is checked",
            bool(smooth[0].inputs["Ignore Sharpness"].default_value),
            str(smooth[0].inputs["Ignore Sharpness"].default_value),
        )
    smooth_group = bpy.data.node_groups.get(crystalviz._NODE_GROUP_SMOOTH_BY_ANGLE)
    check("smooth-by-angle group replica exists", smooth_group is not None)
    if smooth_group is not None:
        shade = [n for n in smooth_group.nodes if n.bl_idname == "GeometryNodeSetShadeSmooth"]
        check(
            "smooth-by-angle marks edges then smooths the faces",
            len(shade) == 2 and sorted(n.domain for n in shade) == ["EDGE", "FACE"],
            str([(n.name, n.domain) for n in shade]),
        )
        compare = [n for n in smooth_group.nodes if n.bl_idname == "FunctionNodeCompare"]
        check(
            "smooth-by-angle threshold test is less-or-equal",
            len(compare) == 1
            and compare[0].operation == "LESS_EQUAL"
            and compare[0].mode == "ELEMENT",
            str([(n.operation, n.mode) for n in compare]),
        )
        check(
            "smooth-by-angle reads the mesh's own smooth edges",
            any(n.bl_idname == "GeometryNodeInputEdgeSmooth" for n in smooth_group.nodes),
        )
        check(
            "smooth-by-angle honours pre-existing shade smooth",
            any(n.bl_idname == "GeometryNodeInputShadeSmooth" for n in smooth_group.nodes),
        )
    try:
        pairs = json.loads(obj.get("cgn_haptic_bonds", "[]"))
    except (TypeError, ValueError):
        pairs = []
    check("two Cp rings -> two stored bonds", len(pairs) == 2, str(len(pairs)))
    check(
        "both stored bonds are Fe to a carbon ring",
        all(len(entry) == 4 and entry[2] == "FE" and entry[3] == "C" for entry in pairs),
        str(pairs),
    )
    try:
        hidden = json.loads(obj.get("cgn_haptic_hidden", "[]"))
    except (TypeError, ValueError):
        hidden = []
    check(
        "the two rings' ten M-C bonds are the stored mask",
        len(hidden) == 10,
        str(len(hidden)),
    )
    mask = crystalviz._haptic_hidden_keys(root)
    check(
        "hover mask reads back ten display pairs",
        len(mask) == 10,
        str(len(mask)),
    )
    base = float(obj["cgn_haptic_base_bond_radius"])
    # The radius updater rescales without a rebuild: the stored pairs plus the
    # scale reproduce the modifier radius exactly.
    scene.cgn_haptic_bond_radius = 1.5
    check(
        "radius updater rescales the haptic object",
        abs(float(obj["cgn_base_radius"]) - base * 1.5) < 1e-6,
        f"{obj['cgn_base_radius']} vs {base * 1.5}",
    )
    scene.cgn_haptic_bond_radius = 1.0
    crystalviz._update_haptic_bond_style(scene, bpy.context)
    check(
        "radius updater round-trips at 1.0",
        abs(float(obj["cgn_base_radius"]) - base) < 1e-6,
        f"{obj['cgn_base_radius']} vs {base}",
    )
    # The haptic dots borrow the normal bond colouring: the scene bond colour
    # in single-colour style, the metal's element material in two-colour style.
    crystalviz._update_haptic_bond_style(scene, bpy.context)
    material = crystalviz._haptic_bond_material(scene, pairs)
    check(
        "single-colour style: haptic material is the bond material",
        material.name == "CGN_Haptic_Bond_Mat",
        material.name,
    )
    scene.cgn_bond_style = "TWO_COLOR"
    material = crystalviz._haptic_bond_material(scene, pairs)
    check(
        "two-colour style: haptic material is the metal's element material",
        material.name == "CGN_Mat_FE",
        material.name,
    )
    scene.cgn_bond_style = "SINGLE_COLOR"

    # A user Haptic Color overrides the bond style in both modes; back at the
    # default the dots match the scene bond colour again.
    scene.cgn_haptic_bond_color = (1.0, 0.2, 0.2, 1.0)
    crystalviz._update_haptic_bond_style(scene, bpy.context)
    material = crystalviz._haptic_bond_material(scene, pairs)
    check(
        "custom haptic colour paints the dots in single-colour style",
        material.name == "CGN_Haptic_Bond_Mat"
        and all(
            abs(float(a) - float(b)) < 1e-6
            for a, b in zip(material.diffuse_color, (1.0, 0.2, 0.2, 1.0), strict=False)
        ),
        f"{material.name} {tuple(material.diffuse_color)}",
    )
    scene.cgn_bond_style = "TWO_COLOR"
    material = crystalviz._haptic_bond_material(scene, pairs)
    check(
        "custom haptic colour overrides the element material too",
        material.name == "CGN_Haptic_Bond_Mat" and abs(material.diffuse_color[0] - 1.0) < 1e-6,
        f"{material.name} {tuple(material.diffuse_color)}",
    )
    scene.cgn_bond_style = "SINGLE_COLOR"
    scene.cgn_haptic_bond_color = (0.16, 0.16, 0.18, 1.0)
    crystalviz._update_haptic_bond_style(scene, bpy.context)
    material = crystalviz._haptic_bond_material(scene, pairs)
    check(
        "default haptic colour matches the scene bond colour again",
        material.name == "CGN_Haptic_Bond_Mat"
        and all(
            abs(float(a) - float(b)) < 1e-6
            for a, b in zip(material.diffuse_color, (0.16, 0.16, 0.18, 1.0), strict=False)
        ),
        f"{material.name} {tuple(material.diffuse_color)}",
    )


# The retrofit upgrade: a haptic graph saved by an earlier build splices a
# plain Set Shade Smooth (or nothing) between Realize Instances and Set
# Material; ``_ensure_haptic_shade_smooth`` must replace it with the Smooth by
# Angle replica in place, wired exactly like a fresh build and idempotently.
def legacy_haptic_graph(with_shade_smooth):
    graph = bpy.data.node_groups.new("CGN_GN_HapticDashProbe", "GeometryNodeTree")
    legacy_nodes = graph.nodes
    realize = legacy_nodes.new("GeometryNodeRealizeInstances")
    set_material = legacy_nodes.new("GeometryNodeSetMaterial")
    if with_shade_smooth:
        stale = legacy_nodes.new("GeometryNodeSetShadeSmooth")
        graph.links.new(realize.outputs["Geometry"], stale.inputs["Geometry"])
        graph.links.new(stale.outputs["Geometry"], set_material.inputs["Geometry"])
    else:
        graph.links.new(realize.outputs["Geometry"], set_material.inputs["Geometry"])
    return graph


for with_shade_smooth in (True, False):
    probe = legacy_haptic_graph(with_shade_smooth)
    crystalviz._ensure_haptic_shade_smooth(probe)
    upgraded = [
        node
        for node in probe.nodes
        if node.bl_idname == "GeometryNodeGroup"
        and node.node_tree is not None
        and node.node_tree.name == crystalviz._NODE_GROUP_SMOOTH_BY_ANGLE
    ]
    check(
        f"retrofit (stale node={with_shade_smooth}): Smooth by Angle spliced in",
        len(upgraded) == 1
        and not any(node.bl_idname == "GeometryNodeSetShadeSmooth" for node in probe.nodes),
        str(
            [
                (node.bl_idname, getattr(getattr(node, "node_tree", None), "name", None))
                for node in probe.nodes
            ]
        ),
    )
    if upgraded:
        check(
            f"retrofit (stale node={with_shade_smooth}): 89 degrees preset",
            abs(
                upgraded[0].inputs["Angle"].default_value
                - math.radians(crystalviz._HAPTIC_SHADE_SMOOTH_ANGLE)
            )
            < 1e-6,
            str(upgraded[0].inputs["Angle"].default_value),
        )
        check(
            f"retrofit (stale node={with_shade_smooth}): ignore sharpness checked",
            bool(upgraded[0].inputs["Ignore Sharpness"].default_value),
        )
    realize = next(node for node in probe.nodes if node.bl_idname == "GeometryNodeRealizeInstances")
    set_material = next(node for node in probe.nodes if node.bl_idname == "GeometryNodeSetMaterial")
    check(
        f"retrofit (stale node={with_shade_smooth}): chain preserves order",
        any(
            link.from_node == realize and link.to_node.bl_idname == "GeometryNodeGroup"
            for link in probe.links
        )
        and any(
            link.from_node.bl_idname == "GeometryNodeGroup" and link.to_node == set_material
            for link in probe.links
        ),
    )
    bpy.data.node_groups.remove(probe)
probe = legacy_haptic_graph(True)
crystalviz._ensure_haptic_shade_smooth(probe)
before = {link.to_socket.identifier: link.from_node.name for link in probe.links}
crystalviz._ensure_haptic_shade_smooth(probe)
after = {link.to_socket.identifier: link.from_node.name for link in probe.links}
check("retrofit is idempotent", before == after, f"{before} vs {after}")
bpy.data.node_groups.remove(probe)

# The dot segments must never enter the spatial cache: they are display-only,
# so a later grow reclassifies the union graph with no Fe-Fe dot edges in it.
drawn = crystalviz._drawn_segments_for(root.get("cgn_instance_id", root.name))
check(
    "haptic dots never leak into the spatial cache",
    all(str(segment[2]).upper() != "FE" or str(segment[3]).upper() != "FE" for segment in drawn),
    str(len(drawn)),
)
# The cache still holds the (unfiltered) M-C bonds: the hover overlay filters
# them against the mask, and the drawn objects are the source of truth.
check(
    "spatial cache keeps the M-C bonds (labels apply the mask)",
    any({str(segment[2]).upper(), str(segment[3]).upper()} == {"FE", "C"} for segment in drawn),
    str(len(drawn)),
)

scene.cgn_haptic_bonds = False
crystalviz._rebuild_bonds(scene)
check("haptic bonds off again: object removed", not haptic_objects(root))
check(
    "haptic bonds off again: M-C bonds are drawn again",
    len(fe_c_objects(root)) >= 1,
    str(len(fe_c_objects(root))),
)

print("TOTAL FAILURES:", len(FAILURES))
print("RESULT:", "ALL PASS" if not FAILURES else "FAIL")
