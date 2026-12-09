"""Non-covalent interaction dashes: end-to-end headless coverage.

The four interaction kinds (hydrogen bonds, pi-stacking, C-H...pi and van der
Waals short contacts) are drawn as one dashed Geometry-Nodes object per kind
on top of the bond build.  The pure detectors live in ``interactions.py`` and
are unit-tested standalone; here the drawing path -- the adapter
``structure/interactions.py`` hooked at the end of ``_bond_objects`` -- is
driven on ``Ferrocene.cif`` with the four detectors rebound to deterministic
records whose keys come from the real drawn graph, so every kind fires:

  * the master toggle creates the four dash objects with ``cgn_role`` /
    ``cgn_interaction_type`` and the stored cart-space [first, second,
    element_a, element_b] JSON lines; turning it off removes them;
  * the per-kind toggles add and remove their own object only, and a
    threshold change re-detects (a detector that now returns nothing takes
    its kind's object down);
  * the style updater rewrites only the modifier inputs (radius, dash length,
    dash gap, colour) with no mesh rewrite, like the haptic/delocalised dash
    styles;
  * switching the model to space-filling clears bonds *and* the interaction
    dashes (``_clear_bonds`` owns both), and the dashed strokes never leak
    into the bond spatial cache -- ``_drawn_segments_for`` is byte-identical
    with and without the interactions enabled.

Run:
  blender --background --factory-startup --python test_interactions_ui.py
"""

import json
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: F401  (gemmi + repo root on sys.path)

import crystalviz
import crystalviz.structure.interactions as interaction_adapter

crystalviz.register()

FAILURES = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def near(first, second, tolerance=1e-6):
    return all(abs(a - b) <= tolerance for a, b in zip(first, second, strict=False))


def interaction_objects(root):
    return [o for o in root.all_objects if o.get("cgn_role") == crystalviz._INTERACTION_ROLE]


def object_of_kind(root, kind):
    matches = [o for o in interaction_objects(root) if o.get("cgn_interaction_type") == kind]
    return matches[0] if matches else None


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


def stored_entries(obj):
    try:
        return json.loads(obj.get("cgn_interactions", "[]"))
    except (TypeError, ValueError):
        return []


def ring_element(elements, nodes):
    symbols = [elements[node] for node in nodes]
    return min(
        set(symbols),
        key=lambda element: (-symbols.count(element), element != "C", element),
    )


# ------------------------------------------------------------------ Ferrocene
scene = bpy.context.scene
scene.cgn_model = "BALL_STICK"
scene.cgn_chemdraw = True
scene.cgn_connectivity_pairs.clear()
scene.cgn_show_interactions = False
bpy.ops.cgn.import_cif(filepath=_env.cif("Ferrocene.cif"))
root = bpy.data.collections.get(scene.cgn_active_structure)
crystalviz._default_connectivity_pairs(scene, crystalviz._structure_atoms(root))
crystalviz._rebuild_bonds(scene)
root_id = root.get("cgn_instance_id", root.name)

check("interactions off by default, nothing is drawn", not interaction_objects(root))
check(
    "master toggle defaults to off",
    not scene.cgn_show_interactions,
    str(scene.cgn_show_interactions),
)

# The bond spatial cache's drawn segments are exactly the cart-space graph the
# detection hook sees: fingerprint them now, before any interaction is shown.
segments = crystalviz._drawn_segments_for(root_id)
graph_elements, _edges, _lengths, graph_points = crystalviz._chemdraw_graph(segments, {})
keys = sorted(graph_points, key=repr)
check("drawn ferrocene graph is rich enough", len(keys) >= 6, str(len(keys)))
if len(keys) >= 6:
    # Heart of the adapter-level coverage: the four pure detectors rebound to
    # deterministic records on *real* graph keys, so the adapter path (graph
    # -> detector -> stored line -> dash mesh) is exercised end to end.
    base_radius = 0.3 * crystalviz._DEFAULT_VDW_RADIUS * crystalviz._DISPLAY_SCALE

    def _fake_h_bonds(atoms, bonded_pairs, **kwargs):
        return [(keys[0], keys[1], keys[2], 2.0)]

    def _fake_pi_stacks(atoms, rings, bonded_pairs, **kwargs):
        return [
            (
                frozenset(keys[:3]),
                frozenset(keys[3:6]),
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 3.5),
                3.5,
                5.0,
            )
        ]

    def _fake_ch_pi(atoms, rings, bonded_pairs, **kwargs):
        return [(keys[0], keys[1], frozenset(keys[3:6]), (0.0, 0.0, 0.0), 2.5)]

    def _fake_short_contacts(atoms, bonded_pairs, **kwargs):
        return [(keys[4], keys[5], 2.5, 0.4)]

    interaction_adapter._h_bonds = _fake_h_bonds
    interaction_adapter._pi_stacks = _fake_pi_stacks
    interaction_adapter._ch_pi = _fake_ch_pi
    interaction_adapter._short_contacts = _fake_short_contacts

    kinds = ("HBOND", "PI_STACK", "CH_PI", "SHORT_CONTACT")

    # -------------------------------------------- master toggle creates the set
    scene.cgn_show_interactions = True
    crystalviz._flush_debounce()
    objects = interaction_objects(root)
    check("master on: four dash objects drawn", len(objects) == 4, str(len(objects)))
    check(
        "each object carries the interaction role",
        all(obj.get("cgn_role") == crystalviz._INTERACTION_ROLE for obj in objects),
        str([obj.get("cgn_role") for obj in objects]),
    )
    check(
        "each object has a distinct kind",
        sorted(obj.get("cgn_interaction_type") for obj in objects) == sorted(kinds),
        str(sorted(obj.get("cgn_interaction_type") for obj in objects)),
    )
    check(
        "the interactions node group powers every dash",
        all(
            obj.modifiers[0].node_group is not None
            and obj.modifiers[0].node_group.name == crystalviz._NODE_GROUP_INTERACTIONS
            for obj in objects
        ),
        str([obj.modifiers[0].node_group.name for obj in objects]),
    )

    hbond = object_of_kind(root, "HBOND")
    pi_stack = object_of_kind(root, "PI_STACK")
    ch_pi = object_of_kind(root, "CH_PI")
    short = object_of_kind(root, "SHORT_CONTACT")
    if hbond and pi_stack and ch_pi and short:
        # H-bond line: H...A with the donor/acceptor elements of the graph.
        entries = stored_entries(hbond)
        check("one stored h-bond line", len(entries) == 1, str(entries))
        if entries:
            entry = entries[0]
            check(
                "h-bond line runs hydrogen -> acceptor with elements",
                len(entry) == 4
                and near(entry[0], graph_points[keys[1]])
                and near(entry[1], graph_points[keys[2]])
                and entry[2] == graph_elements[keys[0]]
                and entry[3] == graph_elements[keys[2]],
                str(entry),
            )
        # Pi-stack line: centroid A -> centroid B with the two ring elements.
        entries = stored_entries(pi_stack)
        check("one stored pi-stack line", len(entries) == 1, str(entries))
        if entries:
            entry = entries[0]
            check(
                "pi-stack line runs centroid to centroid with ring elements",
                len(entry) == 4
                and near(entry[0], (0.0, 0.0, 0.0))
                and near(entry[1], (0.0, 0.0, 3.5))
                and entry[2] == ring_element(graph_elements, keys[:3])
                and entry[3] == ring_element(graph_elements, keys[3:6]),
                str(entry),
            )
        # C-H...pi line: hydrogen -> ring centroid, donor carbon element.
        entries = stored_entries(ch_pi)
        check("one stored C-H...pi line", len(entries) == 1, str(entries))
        if entries:
            entry = entries[0]
            check(
                "C-H...pi line runs hydrogen -> centroid with carbon element",
                len(entry) == 4
                and near(entry[0], graph_points[keys[1]])
                and near(entry[1], (0.0, 0.0, 0.0))
                and entry[2] == graph_elements[keys[0]]
                and entry[3] == ring_element(graph_elements, keys[3:6]),
                str(entry),
            )
        # Short contact: first -> second with both elements.
        entries = stored_entries(short)
        check("one stored short-contact line", len(entries) == 1, str(entries))
        if entries:
            entry = entries[0]
            check(
                "short-contact line carries both elements",
                len(entry) == 4
                and near(entry[0], graph_points[keys[4]])
                and near(entry[1], graph_points[keys[5]])
                and entry[2] == graph_elements[keys[4]]
                and entry[3] == graph_elements[keys[5]],
                str(entry),
            )
        # One stored line -> one mesh edge; the base radius is the constant
        # 0.3 * vdw * display scale and the modifier radius follows it.
        for obj, check_name in (
            (hbond, "h-bond"),
            (pi_stack, "pi-stack"),
            (ch_pi, "C-H...pi"),
            (short, "short contact"),
        ):
            check(
                f"{check_name} dash object carries one mesh edge",
                len(obj.data.edges) == 1,
                str(len(obj.data.edges)),
            )
            check(
                f"{check_name} dash base radius is the shared constant",
                abs(float(obj.get("cgn_interaction_base_radius", 0.0)) - base_radius) < 1e-9,
                str(obj.get("cgn_interaction_base_radius")),
            )
            check(
                f"{check_name} dash modifier radius is base times the slider (1.0)",
                abs(float(modifier_input(obj, "Radius")) - base_radius) < 1e-6,
                str(modifier_input(obj, "Radius")),
            )

        check(
            "interaction strokes never enter the bond spatial cache",
            crystalviz._drawn_segments_for(root_id) == segments,
            str(len(crystalviz._drawn_segments_for(root_id))),
        )

        # --------------------------------------------------- master toggle off
        scene.cgn_show_interactions = False
        crystalviz._flush_debounce()
        check("master off: every interaction object removed", not interaction_objects(root))
        check(
            "master off: the bond objects survive",
            len([o for o in root.all_objects if o.get("cgn_role") == "bonds"]) >= 1,
            str(len([o for o in root.all_objects if o.get("cgn_role") == "bonds"])),
        )

        # ----------------------------------------------------- per-kind toggles
        scene.cgn_show_interactions = True
        scene.cgn_interactions_hbonds = False
        crystalviz._flush_debounce()
        remaining = {o.get("cgn_interaction_type") for o in interaction_objects(root)}
        check(
            "disabling hydrogen bonds drops only that object",
            remaining == {"PI_STACK", "CH_PI", "SHORT_CONTACT"},
            str(remaining),
        )
        scene.cgn_interactions_hbonds = True
        crystalviz._flush_debounce()
        check(
            "re-enabling hydrogen bonds restores the object",
            object_of_kind(root, "HBOND") is not None,
            str(len(interaction_objects(root))),
        )

        # ----------------------------------------- threshold change re-detects
        interaction_adapter._h_bonds = lambda atoms, bonded_pairs, **kwargs: []
        scene.cgn_interaction_hbond_h_max = 3.0
        crystalviz._flush_debounce()
        check(
            "a threshold change re-runs detection (empty detector -> no object)",
            object_of_kind(root, "HBOND") is None,
            str([o.get("cgn_interaction_type") for o in interaction_objects(root)]),
        )
        interaction_adapter._h_bonds = _fake_h_bonds
        scene.cgn_interaction_hbond_h_max = crystalviz._INTERACTION_HBOND_H_MAX
        crystalviz._flush_debounce()
        check(
            "restored detector + threshold bring the object back",
            object_of_kind(root, "HBOND") is not None,
            str(len(interaction_objects(root))),
        )

        # ------------------------------------------------------- style updater
        scene.cgn_interaction_radius = 1.5
        check(
            "radius slider rescales every base radius",
            all(
                abs(float(obj["cgn_base_radius"]) - base_radius * 1.5) < 1e-9
                and abs(float(modifier_input(obj, "Radius")) - base_radius * 1.5) < 1e-6
                for obj in interaction_objects(root)
            ),
            str([float(obj["cgn_base_radius"]) for obj in interaction_objects(root)]),
        )
        scene.cgn_interaction_dash_length = 0.5
        scene.cgn_interaction_dash_gap = 0.75
        check(
            "dash sliders refresh the modifier inputs",
            all(
                abs(float(modifier_input(obj, "Dash Length")) - 0.5 * crystalviz._DISPLAY_SCALE)
                < 1e-6
                and abs(float(modifier_input(obj, "Dash Gap")) - 0.75 * crystalviz._DISPLAY_SCALE)
                < 1e-6
                for obj in interaction_objects(root)
            ),
            str(
                [
                    (modifier_input(obj, "Dash Length"), modifier_input(obj, "Dash Gap"))
                    for obj in interaction_objects(root)
                ]
            ),
        )
        scene.cgn_interaction_hbond_color = (1.0, 0.2, 0.2, 1.0)
        # The dash objects are torn down and re-created by every rebuild, so the
        # reference captured at master-on is stale by now: look the live object up.
        hbond_now = object_of_kind(root, "HBOND")
        material = modifier_input(hbond_now, "Material") if hbond_now else None
        check(
            "the h-bond colour repaints its dash material",
            material is not None
            and material.name == "CGN_Interaction_HBOND_Mat"
            and all(
                abs(float(channel) - float(expected)) < 1e-6
                for channel, expected in zip(
                    material.diffuse_color, (1.0, 0.2, 0.2, 1.0), strict=False
                )
            ),
            f"{material.name if material else None} "
            f"{tuple(material.diffuse_color) if material else None}",
        )
        scene.cgn_interaction_radius = crystalviz._INTERACTION_RADIUS_DEFAULT
        scene.cgn_interaction_dash_length = crystalviz._INTERACTION_DASH_LENGTH
        scene.cgn_interaction_dash_gap = crystalviz._INTERACTION_DASH_GAP
        scene.cgn_interaction_hbond_color = crystalviz._INTERACTION_HBOND_COLOR
        crystalviz._flush_debounce()

        # ---------------------------------------------- space-filling clears all
        scene.cgn_model = "SPACE_FILLING"
        crystalviz._rebuild_bonds(scene)
        check(
            "space-filling clears bonds and interaction dashes together",
            not interaction_objects(root)
            and not [o for o in root.all_objects if o.get("cgn_role") == "bonds"],
            f"{len(interaction_objects(root))} interactions, "
            f"{len([o for o in root.all_objects if o.get('cgn_role') == 'bonds'])} bonds",
        )
        scene.cgn_model = "BALL_STICK"
        crystalviz._rebuild_bonds(scene)
        check(
            "back to ball-and-stick the interaction dashes are redrawn",
            len(interaction_objects(root)) == 4,
            str(len(interaction_objects(root))),
        )

        # ------------------------------------------------------- _clear_bonds
        crystalviz._clear_bonds(root)
        check(
            "_clear_bonds removes the interaction dashes too",
            not interaction_objects(root)
            and not [o for o in root.all_objects if o.get("cgn_role") == "bonds"],
            f"{len(interaction_objects(root))} interactions, "
            f"{len([o for o in root.all_objects if o.get('cgn_role') == 'bonds'])} bonds",
        )

    # Rebuild the scene for the helper block below (objects were cleared).
    crystalviz._rebuild_bonds(scene)


# ---------------------------------------------------------- edge geometry helper
vertices, edges = interaction_adapter._interaction_edge_geometry(
    [[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), "O", "N"]]
)
check(
    "one stored interaction line -> one mesh edge in display space",
    len(vertices) == 2 and edges == [(0, 1)],
    str((len(vertices), edges)),
)
if vertices:
    check(
        "edge vertices are display-scaled",
        near(vertices[0], (0.0, 0.0, 0.0))
        and near(vertices[1], (1.0 * crystalviz._DISPLAY_SCALE, 0.0, 0.0)),
        str(vertices),
    )
vertices, edges = interaction_adapter._interaction_edge_geometry(
    [
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), "O", "N"],
        [(0.0, 1.0, 0.0), (3.0, 1.0, 0.0), "C", "C"],
    ]
)
check("two stored lines -> two mesh edges", len(vertices) == 4 and len(edges) == 2)
vertices, edges = interaction_adapter._interaction_edge_geometry(
    [[(1.0, 1.0, 1.0), (1.0, 1.0, 1.0), "O", "N"]]
)
check("a degenerate zero-length line draws no edge", not edges, str(len(edges)))

# The dash graph is the haptic/delocalised twin: it must resample the mesh
# edge into a dash run, so it needs Dash Length / Dash Gap inputs.
node_group = bpy.data.node_groups.get(crystalviz._NODE_GROUP_INTERACTIONS)
check("interactions node group exists", node_group is not None)
if node_group is not None:
    inputs = {
        item.name
        for item in node_group.interface.items_tree
        if item.item_type == "SOCKET" and item.in_out == "INPUT"
    }
    check(
        "dash graph exposes Radius / Material / Dash Length / Dash Gap",
        {"Radius", "Material", "Dash Length", "Dash Gap"} <= inputs,
        str(inputs),
    )

print("TOTAL FAILURES:", len(FAILURES))
print("RESULT:", "ALL PASS" if not FAILURES else "FAIL")
