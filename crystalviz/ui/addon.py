"""Class registry and ``register()`` / ``unregister()``."""

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from ..constants import (
    _AROMATIC_TORUS_SIZE_DEFAULT,
    _AROMATIC_TORUS_WIDTH_DEFAULT,
    _BOND_COLOR_DEFAULT,
    _BOND_RADIUS_SCALE_DEFAULT,
    _CHEMDRAW_BOND_SPACING_DEFAULT,
    _ELEMENT_COLORS,
    _HAPTIC_BOND_COLOR_DEFAULT,
    _HAPTIC_BOND_RADIUS_SCALE_DEFAULT,
    _HAPTIC_DASH_GAP,
    _HAPTIC_DASH_GAP_MAX,
    _HAPTIC_DASH_GAP_MIN,
    _HAPTIC_DASH_LENGTH,
    _HAPTIC_DASH_LENGTH_MAX,
    _HAPTIC_DASH_LENGTH_MIN,
    _INTERACTION_CH_PI_COLOR,
    _INTERACTION_CH_PI_MAX,
    _INTERACTION_DASH_GAP,
    _INTERACTION_DASH_GAP_MAX,
    _INTERACTION_DASH_GAP_MIN,
    _INTERACTION_DASH_LENGTH,
    _INTERACTION_DASH_LENGTH_MAX,
    _INTERACTION_DASH_LENGTH_MIN,
    _INTERACTION_HBOND_ANGLE_MIN,
    _INTERACTION_HBOND_COLOR,
    _INTERACTION_HBOND_H_MAX,
    _INTERACTION_PI_COLOR,
    _INTERACTION_PI_STACK_ANGLE_MAX,
    _INTERACTION_PI_STACK_MAX,
    _INTERACTION_PI_STACK_MIN,
    _INTERACTION_RADIUS_DEFAULT,
    _INTERACTION_SHORT_COLOR,
    _INTERACTION_SHORT_CONTACT_OVERLAP,
    _MODEL_ITEMS,
    _MULTIPLE_BOND_RADIUS_SCALE_DEFAULT,
    _ORTEP_ELLIPSE_COLOR,
    _ORTEP_ELLIPSE_THICKNESS,
    _ORTEP_INNER_COLOR,
    _WIRE_RADIUS_DEFAULT,
)
from ..debounce import _cancel_all_debounce
from ..handlers import (
    _enforce_uniform_structure_scale,
    _orient_ortep_for_render,
    _sync_ortep_view_timer_after_load,
)
from ..labels import _remove_labels_handler, _update_display_labels
from ..ortep import (
    _stop_ortep_view_timer,
    _sync_ortep_view_timer,
    _update_ortep_ellipse_thickness,
    _update_ortep_materials,
)
from ..structure.atoms import (
    _update_ellipsoid_probability,
    _update_hydrogen_scale,
    _update_show_hydrogens,
    _update_wire_sticks_radius,
)
from ..structure.bond_style import (
    _update_bond_color,
    _update_bond_radius_scale,
    _update_bond_style,
    _update_haptic_bonds,
    _update_hide_polyhedron_bonds,
    _update_multiple_bond_radius_scale,
)
from ..structure.bonds import _update_aromatic_torus_style, _update_haptic_bond_style
from ..structure.interactions import _update_interaction_style, _update_interactions
from ..structure.state import _invalidate_structure_cache
from .ops import (
    CGN_OT_add_structure_root,
    CGN_OT_center_structure_cog,
    CGN_OT_clear_polyhedra,
    CGN_OT_create_polyhedra,
    CGN_OT_create_polyhedra_selected,
    CGN_OT_delete_atoms,
    CGN_OT_fill_asu,
    CGN_OT_fill_cell,
    CGN_OT_fill_pack,
    CGN_OT_grow_further,
    CGN_OT_import_cif,
    CGN_OT_pack_cell_boxes,
    CGN_OT_rebuild_connectivity,
    CGN_OT_reset_structure_transform,
    CGN_OT_select_growth_atoms,
    CGN_OT_update_connectivity,
    CGN_OT_view_along,
)
from .panel import (
    CGN_MT_fill,
    CGN_MT_viewport,
    CGN_PT_bond_style,
    CGN_PT_build,
    CGN_PT_connectivity,
    CGN_PT_interactions,
    CGN_PT_model_style,
    CGN_PT_panel,
    CGN_PT_polyhedra,
    CGN_PT_quality,
    CGN_PT_transform,
    CGN_PT_unit_cell,
    CGN_PT_view,
    _draw_file_import,
    _draw_viewport_menu,
    _structure_scale_get,
    _structure_scale_set,
)
from .pref import CGN_AddonPreferences
from .props import (
    CGN_AtomStyle,
    CGN_ConnectivityPair,
    CGN_PolyhedronSettings,
    CGN_PolyhedronStyle,
    CGN_UnitCellSettings,
    _update_model,
    _update_quality_manual,
    _update_quality_preset,
)

_CLASSES = (
    CGN_AddonPreferences,
    CGN_ConnectivityPair,
    CGN_AtomStyle,
    CGN_UnitCellSettings,
    CGN_PolyhedronSettings,
    CGN_PolyhedronStyle,
    CGN_OT_import_cif,
    CGN_OT_rebuild_connectivity,
    CGN_OT_update_connectivity,
    CGN_OT_fill_asu,
    CGN_OT_fill_cell,
    CGN_OT_fill_pack,
    CGN_OT_pack_cell_boxes,
    CGN_OT_select_growth_atoms,
    CGN_OT_delete_atoms,
    CGN_OT_grow_further,
    CGN_OT_create_polyhedra,
    CGN_OT_create_polyhedra_selected,
    CGN_OT_clear_polyhedra,
    CGN_OT_view_along,
    CGN_OT_add_structure_root,
    CGN_OT_center_structure_cog,
    CGN_OT_reset_structure_transform,
    CGN_MT_fill,
    CGN_MT_viewport,
    CGN_PT_panel,
    CGN_PT_view,
    CGN_PT_unit_cell,
    CGN_PT_connectivity,
    CGN_PT_build,
    CGN_PT_model_style,
    CGN_PT_bond_style,
    CGN_PT_interactions,
    CGN_PT_polyhedra,
    CGN_PT_transform,
    CGN_PT_quality,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.cgn_connectivity_pairs = CollectionProperty(type=CGN_ConnectivityPair)
    bpy.types.Scene.cgn_atom_styles = CollectionProperty(type=CGN_AtomStyle)
    bpy.types.Scene.cgn_active_structure = StringProperty(options={"HIDDEN"})
    bpy.types.Scene.cgn_structure_scale = FloatProperty(
        name="Scale",
        description="Uniform scale factor of the whole structure",
        default=1.0,
        min=0.001,
        max=1000.0,
        precision=3,
        get=_structure_scale_get,
        set=_structure_scale_set,
    )
    bpy.types.Scene.cgn_view_h = FloatProperty(
        name="h",
        description="Miller index h of the projection direction",
        default=0.0,
    )
    bpy.types.Scene.cgn_view_k = FloatProperty(
        name="k",
        description="Miller index k of the projection direction",
        default=0.0,
    )
    bpy.types.Scene.cgn_view_l = FloatProperty(
        name="l",
        description="Miller index l of the projection direction",
        default=1.0,
    )
    bpy.types.Scene.cgn_view_kind = EnumProperty(
        name="View",
        description=(
            "Interpret the three values below as a [u v w] direction to look "
            "along, or the Miller indices of an (h k l) plane to look towards"
        ),
        items=(
            ("HKL", "View along [u v w]", "Look along the user-defined u v w direction"),
            ("PLANE", "View towards (h k l)", "Look towards the user-defined (h k l) plane"),
        ),
        default="PLANE",
    )
    bpy.types.Scene.cgn_show_hydrogens = BoolProperty(
        name="Show Hydrogens",
        description="Show hydrogen atoms and their bonds",
        default=True,
        update=_update_show_hydrogens,
    )
    bpy.types.Scene.cgn_display_labels = BoolProperty(
        name="Display Labels",
        description="Show the label of the hovered atom in the 3D Viewport",
        default=False,
        update=_update_display_labels,
    )
    bpy.types.Scene.cgn_hide_polyhedron_bonds = BoolProperty(
        name="Hide Bonds Inside Polyhedra",
        description=(
            "Hide the bonds that radiate from a polyhedron centre to its "
            "ligands, so the faces read as the coordination"
        ),
        default=False,
        update=_update_hide_polyhedron_bonds,
    )
    bpy.types.Scene.cgn_unit_cell_settings = PointerProperty(type=CGN_UnitCellSettings)
    bpy.types.Scene.cgn_polyhedron_settings = PointerProperty(type=CGN_PolyhedronSettings)
    bpy.types.Scene.cgn_polyhedron_styles = CollectionProperty(type=CGN_PolyhedronStyle)
    bpy.types.Scene.cgn_quality_preset = EnumProperty(
        name="Quality",
        description="Sphere and bond tube resolution preset",
        items=(
            ("LOW", "Low", "Icosphere 2, bond circle 8"),
            ("MEDIUM", "Medium", "Icosphere 3, bond circle 12"),
            ("HIGH", "High", "Icosphere 4, bond circle 16"),
            ("CUSTOM", "Custom", "Use the manual values below"),
        ),
        default="MEDIUM",
        update=_update_quality_preset,
    )
    bpy.types.Scene.cgn_atom_subdivisions = IntProperty(
        name="Atom Subdivisions",
        description="Icosphere subdivisions for atom spheres",
        default=3,
        min=1,
        max=6,
        update=_update_quality_manual,
    )
    bpy.types.Scene.cgn_bond_resolution = IntProperty(
        name="Bond Resolution",
        description="Circle resolution for bond tubes",
        default=12,
        min=4,
        max=32,
        update=_update_quality_manual,
    )
    bpy.types.Scene.cgn_model = EnumProperty(
        name="Model",
        description="Rendering model for atoms and bonds",
        items=_MODEL_ITEMS,
        default="BALL_STICK",
        update=_update_model,
    )
    bpy.types.Scene.cgn_bond_style = EnumProperty(
        name="Bond Style",
        description="Use one shared color or color each half by its bonded atom",
        items=(
            ("SINGLE_COLOR", "Single Color", "Use one color for every bond"),
            ("TWO_COLOR", "Two Colors", "Color each bond half by its atom"),
        ),
        default="SINGLE_COLOR",
        update=_update_bond_style,
    )
    bpy.types.Scene.cgn_chemdraw = BoolProperty(
        name="ChemDraw",
        description=("Show localized multiple bonds and delocalized aromatic rings"),
        default=False,
        update=_update_bond_style,
    )
    bpy.types.Scene.cgn_delocalised_bonds = BoolProperty(
        name="Delocalised Bonds",
        description=(
            "Draw resonance oxo groups (carboxylate, carbonate, nitrate, "
            "phosphate, sulfate, sulfonate) as a 1.5 bond: one solid and one "
            "dashed stroke"
        ),
        default=True,
        update=_update_bond_style,
    )
    bpy.types.Scene.cgn_aromatic_torus_size = FloatProperty(
        name="Torus Size",
        description="Inner torus radius relative to the ring atom radius",
        default=_AROMATIC_TORUS_SIZE_DEFAULT,
        min=0.25,
        max=0.9,
        precision=2,
        update=_update_aromatic_torus_style,
    )
    bpy.types.Scene.cgn_aromatic_torus_width = FloatProperty(
        name="Torus Width",
        description="Torus tube radius relative to a normal bond radius",
        default=_AROMATIC_TORUS_WIDTH_DEFAULT,
        min=0.1,
        max=1.5,
        precision=2,
        update=_update_aromatic_torus_style,
    )
    bpy.types.Scene.cgn_aromatic_torus_color = FloatVectorProperty(
        name="Torus Color",
        description="Color for aromatic inner tori",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=_ELEMENT_COLORS["C"],
        update=_update_aromatic_torus_style,
    )
    bpy.types.Scene.cgn_haptic_bonds = BoolProperty(
        name="Haptic Bonds",
        description=(
            "Draw a dotted bond from every haptically coordinated metal "
            "(eta5-Cp, eta6-arene, eta8-COT) to its ring's centre of gravity"
        ),
        default=False,
        update=_update_haptic_bonds,
    )
    bpy.types.Scene.cgn_haptic_bond_color = FloatVectorProperty(
        name="Haptic Color",
        description=(
            "Color of the dotted haptic bonds; at the default they match the "
            "scene bond color (or the metal's element color in two-color style)"
        ),
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=_HAPTIC_BOND_COLOR_DEFAULT,
        update=_update_haptic_bond_style,
    )
    bpy.types.Scene.cgn_haptic_bond_radius = FloatProperty(
        name="Haptic Radius",
        description="Scale the radius of the dotted haptic bonds",
        default=_HAPTIC_BOND_RADIUS_SCALE_DEFAULT,
        min=0.1,
        max=2.0,
        precision=2,
        update=_update_haptic_bond_style,
    )
    bpy.types.Scene.cgn_haptic_dash_length = FloatProperty(
        name="Haptic Dash Length",
        description="Length of each dot of the dotted haptic bonds, in Angstrom",
        default=_HAPTIC_DASH_LENGTH,
        min=_HAPTIC_DASH_LENGTH_MIN,
        max=_HAPTIC_DASH_LENGTH_MAX,
        precision=2,
        update=_update_haptic_bond_style,
    )
    bpy.types.Scene.cgn_haptic_dash_gap = FloatProperty(
        name="Haptic Dash Gap",
        description="Gap between the dots of the dotted haptic bonds, in Angstrom",
        default=_HAPTIC_DASH_GAP,
        min=_HAPTIC_DASH_GAP_MIN,
        max=_HAPTIC_DASH_GAP_MAX,
        precision=2,
        update=_update_haptic_bond_style,
    )
    bpy.types.Scene.cgn_show_interactions = BoolProperty(
        name="Interactions",
        description=(
            "Draw the non-covalent interaction strokes: hydrogen bonds, "
            "pi-stacking, C-H...pi contacts and van der Waals short contacts"
        ),
        default=False,
        update=_update_interactions,
    )
    bpy.types.Scene.cgn_interactions_hbonds = BoolProperty(
        name="Hydrogen Bonds",
        description="Draw D-H...A hydrogen bonds between drawn donor and acceptor atoms",
        default=True,
        update=_update_interactions,
    )
    bpy.types.Scene.cgn_interactions_pi_stack = BoolProperty(
        name="Pi Stacking",
        description="Draw dashed lines between stacked aromatic ring centroids",
        default=True,
        update=_update_interactions,
    )
    bpy.types.Scene.cgn_interactions_ch_pi = BoolProperty(
        name="C-H...Pi",
        description="Draw C-H...aromatic-ring contacts",
        default=True,
        update=_update_interactions,
    )
    bpy.types.Scene.cgn_interactions_short_contacts = BoolProperty(
        name="Short Contacts",
        description="Draw van der Waals short contacts between any two drawn atoms",
        default=True,
        update=_update_interactions,
    )
    bpy.types.Scene.cgn_interaction_hbond_color = FloatVectorProperty(
        name="H-Bond Color",
        description="Color of the hydrogen-bond dashes",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=_INTERACTION_HBOND_COLOR,
        update=_update_interaction_style,
    )
    bpy.types.Scene.cgn_interaction_pi_stack_color = FloatVectorProperty(
        name="Pi-Stacking Color",
        description="Color of the pi-stacking dashes",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=_INTERACTION_PI_COLOR,
        update=_update_interaction_style,
    )
    bpy.types.Scene.cgn_interaction_ch_pi_color = FloatVectorProperty(
        name="C-H...Pi Color",
        description="Color of the C-H...pi dashes",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=_INTERACTION_CH_PI_COLOR,
        update=_update_interaction_style,
    )
    bpy.types.Scene.cgn_interaction_short_contact_color = FloatVectorProperty(
        name="Short Contact Color",
        description="Color of the van der Waals short-contact dashes",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=_INTERACTION_SHORT_COLOR,
        update=_update_interaction_style,
    )
    bpy.types.Scene.cgn_interaction_hbond_h_max = FloatProperty(
        name="H...A Max",
        description="Maximum hydrogen-to-acceptor distance of a hydrogen bond, in Angstrom",
        default=_INTERACTION_HBOND_H_MAX,
        min=1.0,
        max=4.0,
        precision=2,
        update=_update_interactions,
    )
    bpy.types.Scene.cgn_interaction_hbond_angle_min = FloatProperty(
        name="D-H...A Min",
        description="Minimum donor-hydrogen-acceptor angle of a hydrogen bond, in degrees",
        default=_INTERACTION_HBOND_ANGLE_MIN,
        min=90.0,
        max=180.0,
        precision=1,
        update=_update_interactions,
    )
    bpy.types.Scene.cgn_interaction_pi_stack_min = FloatProperty(
        name="Pi Centroid Min",
        description="Minimum ring centroid distance of a pi-stacking contact, in Angstrom",
        default=_INTERACTION_PI_STACK_MIN,
        min=2.5,
        max=5.0,
        precision=2,
        update=_update_interactions,
    )
    bpy.types.Scene.cgn_interaction_pi_stack_max = FloatProperty(
        name="Pi Centroid Max",
        description="Maximum ring centroid distance of a pi-stacking contact, in Angstrom",
        default=_INTERACTION_PI_STACK_MAX,
        min=2.5,
        max=6.0,
        precision=2,
        update=_update_interactions,
    )
    bpy.types.Scene.cgn_interaction_pi_stack_angle_max = FloatProperty(
        name="Pi Plane Angle Max",
        description="Maximum angle between the ring planes of a pi-stacking contact, in degrees",
        default=_INTERACTION_PI_STACK_ANGLE_MAX,
        min=0.0,
        max=60.0,
        precision=1,
        update=_update_interactions,
    )
    bpy.types.Scene.cgn_interaction_ch_pi_max = FloatProperty(
        name="H...Pi Max",
        description="Maximum hydrogen-to-ring-centroid distance of a C-H...pi contact, in Angstrom",
        default=_INTERACTION_CH_PI_MAX,
        min=1.5,
        max=5.0,
        precision=2,
        update=_update_interactions,
    )
    bpy.types.Scene.cgn_interaction_short_contact_overlap = FloatProperty(
        name="Short Contact Overlap",
        description="Van der Waals overlap below which a short contact is drawn, in Angstrom",
        default=_INTERACTION_SHORT_CONTACT_OVERLAP,
        min=0.0,
        max=1.0,
        precision=2,
        update=_update_interactions,
    )
    bpy.types.Scene.cgn_interaction_radius = FloatProperty(
        name="Interaction Radius",
        description="Scale the radius of the four interaction dashes",
        default=_INTERACTION_RADIUS_DEFAULT,
        min=0.1,
        max=2.0,
        precision=2,
        update=_update_interaction_style,
    )
    bpy.types.Scene.cgn_interaction_dash_length = FloatProperty(
        name="Interaction Dash Length",
        description="Length of each dash of the interaction strokes, in Angstrom",
        default=_INTERACTION_DASH_LENGTH,
        min=_INTERACTION_DASH_LENGTH_MIN,
        max=_INTERACTION_DASH_LENGTH_MAX,
        precision=2,
        update=_update_interaction_style,
    )
    bpy.types.Scene.cgn_interaction_dash_gap = FloatProperty(
        name="Interaction Dash Gap",
        description="Gap between the dashes of the interaction strokes, in Angstrom",
        default=_INTERACTION_DASH_GAP,
        min=_INTERACTION_DASH_GAP_MIN,
        max=_INTERACTION_DASH_GAP_MAX,
        precision=2,
        update=_update_interaction_style,
    )
    bpy.types.Scene.cgn_bond_color = FloatVectorProperty(
        name="Bond Color",
        description="Color for bonds when using the single-color style",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=_BOND_COLOR_DEFAULT,
        update=_update_bond_color,
    )
    bpy.types.Scene.cgn_bond_radius_scale = FloatProperty(
        name="Bond Radius",
        description="Scale single-bond radii without changing multiple bonds",
        default=_BOND_RADIUS_SCALE_DEFAULT,
        min=0.1,
        max=2.0,
        precision=2,
        update=_update_bond_radius_scale,
    )
    bpy.types.Scene.cgn_multiple_bond_radius_scale = FloatProperty(
        name="Multiple Bond Radius",
        description="Scale the radius of double and triple bonds",
        default=_MULTIPLE_BOND_RADIUS_SCALE_DEFAULT,
        min=0.1,
        max=2.0,
        precision=2,
        update=_update_multiple_bond_radius_scale,
    )
    bpy.types.Scene.cgn_bond_spacing = FloatProperty(
        name="Bond Spacing",
        description="Distance between parallel strokes in multiple bonds",
        default=_CHEMDRAW_BOND_SPACING_DEFAULT,
        min=0.05,
        max=1.0,
        precision=2,
        update=_update_bond_style,
    )
    bpy.types.Scene.cgn_ellipsoid_probability = FloatProperty(
        name="Probability",
        description="Ellipsoid probability level in percent",
        default=50.0,
        min=0.0,
        max=100.0,
        update=_update_ellipsoid_probability,
    )
    bpy.types.Scene.cgn_hydrogen_scale = FloatProperty(
        name="Hydrogen Size",
        description=(
            "Scale hydrogen atoms in the ORTEP/ellipsoid model; "
            "space-filling always uses the full van der Waals radius"
        ),
        default=1.0,
        min=0.1,
        max=3.0,
        update=_update_hydrogen_scale,
    )
    bpy.types.Scene.cgn_wire_sticks_radius = FloatProperty(
        name="Atom & Bond Radius",
        description="Shared atom and bond radius in Wire-sticks mode",
        default=_WIRE_RADIUS_DEFAULT,
        min=0.01,
        max=0.5,
        precision=2,
        update=_update_wire_sticks_radius,
    )
    bpy.types.Scene.cgn_ortep_ellipse_thickness = FloatProperty(
        name="Ellipse Thickness",
        description="Tube thickness of the three ORTEP ellipses",
        default=_ORTEP_ELLIPSE_THICKNESS,
        min=0.003,
        max=0.1,
        precision=3,
        update=_update_ortep_ellipse_thickness,
    )
    bpy.types.Scene.cgn_ortep_inner_color = FloatVectorProperty(
        name="Inner Face Color",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=_ORTEP_INNER_COLOR,
        update=_update_ortep_materials,
    )
    bpy.types.Scene.cgn_ortep_inner_roughness = FloatProperty(
        name="Inner Face Roughness",
        default=0.25,
        min=0.0,
        max=1.0,
        update=_update_ortep_materials,
    )
    bpy.types.Scene.cgn_ortep_ellipse_color = FloatVectorProperty(
        name="Ellipse Color",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=_ORTEP_ELLIPSE_COLOR,
        update=_update_ortep_materials,
    )
    bpy.types.Scene.cgn_ortep_ellipse_roughness = FloatProperty(
        name="Ellipse Roughness",
        default=0.25,
        min=0.0,
        max=1.0,
        update=_update_ortep_materials,
    )
    bpy.types.VIEW3D_MT_editor_menus.append(_draw_viewport_menu)
    bpy.types.TOPBAR_MT_file_import.append(_draw_file_import)
    if _orient_ortep_for_render not in bpy.app.handlers.render_pre:
        bpy.app.handlers.render_pre.append(_orient_ortep_for_render)
    if _sync_ortep_view_timer_after_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_sync_ortep_view_timer_after_load)
    if _enforce_uniform_structure_scale not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_enforce_uniform_structure_scale)
    _sync_ortep_view_timer()


def unregister():
    _cancel_all_debounce()
    _invalidate_structure_cache()
    _remove_labels_handler()
    _stop_ortep_view_timer()
    if _orient_ortep_for_render in bpy.app.handlers.render_pre:
        bpy.app.handlers.render_pre.remove(_orient_ortep_for_render)
    if _sync_ortep_view_timer_after_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_sync_ortep_view_timer_after_load)
    if _enforce_uniform_structure_scale in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_enforce_uniform_structure_scale)
    bpy.types.TOPBAR_MT_file_import.remove(_draw_file_import)
    bpy.types.VIEW3D_MT_editor_menus.remove(_draw_viewport_menu)
    del bpy.types.Scene.cgn_ortep_ellipse_thickness
    del bpy.types.Scene.cgn_wire_sticks_radius
    del bpy.types.Scene.cgn_bond_radius_scale
    del bpy.types.Scene.cgn_multiple_bond_radius_scale
    del bpy.types.Scene.cgn_bond_spacing
    del bpy.types.Scene.cgn_bond_color
    del bpy.types.Scene.cgn_aromatic_torus_color
    del bpy.types.Scene.cgn_aromatic_torus_width
    del bpy.types.Scene.cgn_aromatic_torus_size
    del bpy.types.Scene.cgn_haptic_bonds
    del bpy.types.Scene.cgn_haptic_bond_color
    del bpy.types.Scene.cgn_haptic_bond_radius
    del bpy.types.Scene.cgn_haptic_dash_length
    del bpy.types.Scene.cgn_haptic_dash_gap
    del bpy.types.Scene.cgn_show_interactions
    del bpy.types.Scene.cgn_interactions_hbonds
    del bpy.types.Scene.cgn_interactions_pi_stack
    del bpy.types.Scene.cgn_interactions_ch_pi
    del bpy.types.Scene.cgn_interactions_short_contacts
    del bpy.types.Scene.cgn_interaction_hbond_color
    del bpy.types.Scene.cgn_interaction_pi_stack_color
    del bpy.types.Scene.cgn_interaction_ch_pi_color
    del bpy.types.Scene.cgn_interaction_short_contact_color
    del bpy.types.Scene.cgn_interaction_hbond_h_max
    del bpy.types.Scene.cgn_interaction_hbond_angle_min
    del bpy.types.Scene.cgn_interaction_pi_stack_min
    del bpy.types.Scene.cgn_interaction_pi_stack_max
    del bpy.types.Scene.cgn_interaction_pi_stack_angle_max
    del bpy.types.Scene.cgn_interaction_ch_pi_max
    del bpy.types.Scene.cgn_interaction_short_contact_overlap
    del bpy.types.Scene.cgn_interaction_radius
    del bpy.types.Scene.cgn_interaction_dash_length
    del bpy.types.Scene.cgn_interaction_dash_gap
    del bpy.types.Scene.cgn_chemdraw
    del bpy.types.Scene.cgn_delocalised_bonds
    del bpy.types.Scene.cgn_bond_style
    del bpy.types.Scene.cgn_hydrogen_scale
    del bpy.types.Scene.cgn_ortep_ellipse_roughness
    del bpy.types.Scene.cgn_ortep_ellipse_color
    del bpy.types.Scene.cgn_ortep_inner_roughness
    del bpy.types.Scene.cgn_ortep_inner_color
    del bpy.types.Scene.cgn_ellipsoid_probability
    del bpy.types.Scene.cgn_model
    del bpy.types.Scene.cgn_unit_cell_settings
    del bpy.types.Scene.cgn_polyhedron_settings
    del bpy.types.Scene.cgn_polyhedron_styles
    del bpy.types.Scene.cgn_quality_preset
    del bpy.types.Scene.cgn_atom_subdivisions
    del bpy.types.Scene.cgn_bond_resolution
    del bpy.types.Scene.cgn_show_hydrogens
    del bpy.types.Scene.cgn_display_labels
    del bpy.types.Scene.cgn_hide_polyhedron_bonds
    del bpy.types.Scene.cgn_active_structure
    del bpy.types.Scene.cgn_structure_scale
    del bpy.types.Scene.cgn_view_l
    del bpy.types.Scene.cgn_view_k
    del bpy.types.Scene.cgn_view_h
    del bpy.types.Scene.cgn_view_kind
    del bpy.types.Scene.cgn_atom_styles
    del bpy.types.Scene.cgn_connectivity_pairs
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
