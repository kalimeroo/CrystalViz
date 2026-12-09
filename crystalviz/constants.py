"""Colours, default radii, tolerances and the names of Blender data blocks."""

import re


def _srgb_to_linear(value):
    value /= 255.0
    if value <= 0.04045:
        return value / 12.92
    return ((value + 0.055) / 1.055) ** 2.4


def _cpk_color(hex_value):
    """Convert a Jmol CPK hex colour to linear RGBA for Blender."""
    rgb = tuple(int(hex_value[index : index + 2], 16) for index in (0, 2, 4))
    return tuple(_srgb_to_linear(channel) for channel in rgb) + (1.0,)


# Jmol CPK colours (sRGB hex) from the Science Notes JMOL CPK table.
_JMOL_CPK_HEX = {
    "H": "FFFFFF",
    "D": "FFFFC0",
    "T": "FFFFA0",
    "HE": "D9FFFF",
    "LI": "CC80FF",
    "BE": "C2FF00",
    "B": "FFB5B5",
    "C": "909090",
    "N": "3050F8",
    "O": "FF0D0D",
    "F": "90E050",
    "NE": "B3E3F5",
    "NA": "AB5CF2",
    "MG": "8AFF00",
    "AL": "BFA6A6",
    "SI": "F0C8A0",
    "P": "FF8000",
    "S": "FFFF30",
    "CL": "1FF01F",
    "AR": "80D1E3",
    "K": "8F40D4",
    "CA": "3DFF00",
    "SC": "E6E6E6",
    "TI": "BFC2C7",
    "V": "A6A6AB",
    "CR": "8A99C7",
    "MN": "9C7AC7",
    "FE": "E06633",
    "CO": "F090A0",
    "NI": "50D050",
    "CU": "C88033",
    "ZN": "7D80B0",
    "GA": "C28F8F",
    "GE": "668F8F",
    "AS": "BD80E3",
    "SE": "FFA100",
    "BR": "A62929",
    "KR": "5CB8D1",
    "RB": "702EB0",
    "SR": "00FF00",
    "Y": "94FFFF",
    "ZR": "94E0E0",
    "NB": "73C2C9",
    "MO": "54B5B5",
    "TC": "3B9E9E",
    "RU": "248F8F",
    "RH": "0A7D8C",
    "PD": "006985",
    "AG": "C0C0C0",
    "CD": "FFD98F",
    "IN": "A67573",
    "SN": "668080",
    "SB": "9E63B5",
    "TE": "D47A00",
    "I": "940094",
    "XE": "429EB0",
    "CS": "57178F",
    "BA": "00C900",
    "LA": "70D4FF",
    "CE": "FFFFC7",
    "PR": "D9FFC7",
    "ND": "C7FFC7",
    "PM": "A3FFC7",
    "SM": "8FFFC7",
    "EU": "61FFC7",
    "GD": "45FFC7",
    "TB": "30FFC7",
    "DY": "1FFFC7",
    "HO": "00FF9C",
    "ER": "00E675",
    "TM": "00D452",
    "YB": "00BF38",
    "LU": "00AB24",
    "HF": "4DC2FF",
    "TA": "4DA6FF",
    "W": "2194D6",
    "RE": "267DAB",
    "OS": "266696",
    "IR": "175487",
    "PT": "D0D0E0",
    "AU": "FFD123",
    "HG": "B8B8D0",
    "TL": "A6544D",
    "PB": "575961",
    "BI": "9E4FB5",
    "PO": "AB5C00",
    "AT": "754F45",
    "RN": "428296",
    "FR": "420066",
    "RA": "007D00",
    "AC": "70ABFA",
    "TH": "00BAFF",
    "PA": "00A1FF",
    "U": "008FFF",
    "NP": "0080FF",
    "PU": "006BFF",
    "AM": "545CF2",
    "CM": "785CE3",
    "BK": "8A4FE3",
    "CF": "A136D4",
    "ES": "B31FD4",
    "FM": "B31FBA",
    "MD": "B30DA6",
    "NO": "BD0D87",
    "LR": "C70066",
    "RF": "CC0059",
    "DB": "D1004F",
    "SG": "D90045",
    "BH": "E00038",
    "HS": "E6002E",
    "MT": "EB0026",
}


_ELEMENT_COLORS = {element: _cpk_color(value) for element, value in _JMOL_CPK_HEX.items()}


_DEFAULT_COLOR = _cpk_color("FF1493")


_DISPLAY_SCALE = 0.1


_BOND_VDW_FACTOR = 0.1


_BALL_ATOM_VDW_FACTOR = 0.25


_SPACE_FILLING_ATOM_VDW_FACTOR = 1.0


_ELLIPSOID_BOND_VDW_FACTOR = 0.05


_WIRE_RADIUS_DEFAULT = 0.1


_BOND_RADIUS_SCALE_DEFAULT = 1.0


_MULTIPLE_BOND_RADIUS_SCALE_DEFAULT = 1.0


_CHEMDRAW_BOND_SPACING_DEFAULT = 0.32


# Dash pattern of the second stroke of a delocalised (1.5) bond, in Angstrom:
# the stroke is a run of short collinear edges, each one its own tube.  The
# dash and gap are half of their first implementation so a bond shows twice as
# many dash segments (a ChemDraw 1.5 bond reads as a finer, denser hatch).
_CHEMDRAW_DASH_LENGTH = 0.15


_CHEMDRAW_DASH_GAP = 0.10


# Dotted run of a haptic (metal -> ring centroid) bond, in Angstrom.  Each dot
# is barely shorter than the gap so the bond reads as a clear dotted line --
# distinct from the dense hatch of a delocalised bond.
_HAPTIC_DASH_LENGTH = 0.24


_HAPTIC_DASH_GAP = 0.26


# UI bounds of the haptic dash sliders, in Angstrom.  The defaults live in
# ``_HAPTIC_DASH_LENGTH`` / ``_HAPTIC_DASH_GAP`` above (0.24 A dash barely
# shorter than the 0.26 A gap, so the bond reads as a dotted line).
_HAPTIC_DASH_LENGTH_MIN = 0.05

_HAPTIC_DASH_LENGTH_MAX = 0.8

_HAPTIC_DASH_GAP_MIN = 0.05

_HAPTIC_DASH_GAP_MAX = 1.0


_BOND_COLOR_DEFAULT = (0.16, 0.16, 0.18, 1.0)


# Default haptic colour, equal to the scene bond colour: at the default the
# dots match the normal bonds and follow a scene bond-colour edit; any other
# value is a user override that paints the dots in both bond styles.
_HAPTIC_BOND_COLOR_DEFAULT = (0.16, 0.16, 0.18, 1.0)


_HAPTIC_BOND_RADIUS_SCALE_DEFAULT = 1.0


# ---------------------------------------------------------------------------
# Non-covalent interactions (v1.3.0): H-bonds, pi-stacking, C-H...pi and vdW
# short contacts.
# ---------------------------------------------------------------------------

# Role tag of every interaction object, read by ``_clear_bonds`` (an
# interaction rebuild goes through the same remove-and-redraw path).
_INTERACTION_ROLE = "interactions"


# Per-kind colour defaults (linear RGBA): hydrogen bonds blue/cyan, pi-stacking
# red-orange, C-H...pi a distinct orange, van der Waals short contacts yellow.
_INTERACTION_HBOND_COLOR = _cpk_color("0095FF")
_INTERACTION_PI_COLOR = _cpk_color("FF4500")
_INTERACTION_CH_PI_COLOR = _cpk_color("FF7F24")
_INTERACTION_SHORT_COLOR = _cpk_color("FFD700")


_INTERACTION_RADIUS_DEFAULT = 1.0


# Detection thresholds (Angstrom / degrees).  The pure core
# (``crystalviz/interactions.py``) carries the same defaults as its keyword
# literals; the UI sliders start from these and the adapter passes the scene
# values down explicitly.
_INTERACTION_HBOND_H_MAX = 2.5

_INTERACTION_HBOND_ANGLE_MIN = 120.0

_INTERACTION_PI_STACK_MIN = 3.0

_INTERACTION_PI_STACK_MAX = 3.9

_INTERACTION_PI_STACK_ANGLE_MAX = 30.0

_INTERACTION_CH_PI_MAX = 3.5

_INTERACTION_SHORT_CONTACT_OVERLAP = 0.2


# Dash pattern of the four interaction strokes, in Angstrom.  A dash run whose
# length and gap are close halves a bond's tube into clear strokes -- distinct
# from the dense hatch of a delocalised bond and the tight dots of a haptic
# bond, so every interaction band reads at a glance.
_INTERACTION_DASH_LENGTH = 0.30

_INTERACTION_DASH_GAP = 0.25

# UI bounds of the interaction dash sliders, in Angstrom.
_INTERACTION_DASH_LENGTH_MIN = 0.05

_INTERACTION_DASH_LENGTH_MAX = 1.0

_INTERACTION_DASH_GAP_MIN = 0.05

_INTERACTION_DASH_GAP_MAX = 1.5


# Atom-count guard for the interaction pass: past this many displayed atoms the
# detection (and the four Geometry-Nodes dash objects) is skipped, mirroring
# ``_MAX_FILL_ATOMS``.  The detection only sees the drawn bond graph, so in
# practice a packed supercell far larger than this still works -- the guard
# bounds the pure core's grid pass.
_MAX_INTERACTION_ATOMS = 50000


_AROMATIC_TORUS_SIZE_DEFAULT = 0.55


_AROMATIC_TORUS_WIDTH_DEFAULT = 0.5


# Maximum out-of-plane deviation (Angstrom per ring atom) still drawn as an
# aromatic torus: a puckered ring is not aromatic in the depiction sense.  A
# ring up to ~0.15 A RMS out of plane is visually flat (the thiabenzene 1-oxide
# boat of ATBOXM sits at 0.127 A and draws its torus like the planar
# thiopyrylium); a genuine boat reads as non-planar and keeps the localized
# Kekule strokes.
_AROMATIC_PLANARITY_MAX = 0.15


_CHEMDRAW_MULTIPLE_BOND_RADIUS_SCALE = {2: 0.9, 3: 0.85}


# Chi-square quantile with 3 degrees of freedom at 50 % probability.
_ELLIPSOID_CHI2_50 = 2.3659738843753377


_DEFAULT_VDW_RADIUS = 1.5


_DEFAULT_BOND_RADIUS = _BOND_VDW_FACTOR * _DEFAULT_VDW_RADIUS * _DISPLAY_SCALE


# Default connectivity window, as a fraction of (r_a + r_b) with the covalent
# radii of the two elements.
# The lower bound rejects collapsed contacts (for example a symmetry-generated
# K-K pair at ~1.2 A) that would otherwise be drawn as bonds.
_BOND_MIN_SCALE = 0.6


_BOND_MAX_SCALE = 1.2


_BOND_MAX_SLACK = 0.4


# Cap applied to metal-metal pairs (for example Ti(IV)-Ti(IV) in an oxide, or
# Cu(I)-Cu(I) in Cu2O): only contacts shorter than this fraction of the
# covalent radius sum survive, which keeps genuine cluster bonds
# (Rh2(OAc)4, Re2Cl8(2-)) while dropping cation-cation contacts.  Applies to
# compounds whether or not the CIF declares the oxidation numbers; an elemental
# metal keeps the full window.
_BOND_METAL_CAP_SCALE = 0.85


# Hard ceiling for a connectivity window (A).  Anything wider than this is not
# a chemical bond; it only multiplies the periodic image bank, so the UI caps
# both bounds here and the computed defaults are clamped to the same value.
_MAX_BOND_WINDOW = 10.0


_MAX_FILL_REPEATS = 20


_MAX_FILL_ATOMS = 200000


_UNIT_CELL_EDGE_COLOR = (0.0, 0.0, 0.0, 1.0)


_UNIT_CELL_FACE_COLOR = (0.45, 0.65, 0.95, 1.0)


_UNIT_CELL_FACE_ALPHA = 0.08


_UNIT_CELL_EDGE_THICKNESS = 0.05


_POLY_FACE_ALPHA = 0.25


_POLY_EDGE_COLOR = (0.0, 0.0, 0.0, 1.0)


_POLY_EDGE_THICKNESS = 0.04


_POLY_MIN_LIGANDS = 4


_NODE_GROUP_ATOMS = "CGN_GN_AtomSpheres"


_NODE_GROUP_BONDS = "CGN_GN_BondTubes"


# Dotted haptic bonds: resamples each metal->centroid edge into an
# arc-length dotted run of instanced capped cylinders.
_NODE_GROUP_HAPTIC = "CGN_GN_HapticDash"


# Dashed delocalised 1.5 bonds: resamples each inside-offset line of a
# resonance oxo group into the ChemDraw dash run (Dash Length / Dash Gap
# mirror ``_CHEMDRAW_DASH_*`` in display units).
_NODE_GROUP_DELOCALISED_DASH = "CGN_GN_DelocalisedDash"


# Non-covalent interaction strokes: the haptic-dash graph twin that resamples
# every stored interaction edge (D-H...A, ring centroid pair, H...centroid,
# vdW contact) into a dashed cylinder run (Dash Length / Dash Gap mirror
# ``_INTERACTION_DASH_*`` in display units).
_NODE_GROUP_INTERACTIONS = "CGN_GN_Interactions"


# Shading of the haptic dot fragments: the instanced dash cylinders pass
# through a replica of Blender's bundled "Smooth by Angle" Essentials asset
# (there is no native node for it).  The 89-degree threshold keeps the NGON
# caps' rim crisp while the twelve-sided tube reads as a round dot.
_HAPTIC_SHADE_SMOOTH_ANGLE = 89.0


# In-graph replica of the "Smooth by Angle" node-group asset (Edge Angle with
# a Less-Equal Compare, an EDGE-domain Set Shade Smooth honouring pre-existing
# smooth edges unless Ignore Sharpness is set, then a FACE-domain Set Shade
# Smooth).  Shared by every haptic dash graph.
_NODE_GROUP_SMOOTH_BY_ANGLE = "CGN_GN_SmoothByAngle"


_NODE_GROUP_ELLIPSOIDS = "CGN_GN_AtomEllipsoids_ORTEP"


_LEGACY_NODE_GROUP_ELLIPSOIDS = "CGN_GN_AtomEllipsoids"


_NODE_GROUP_POLYHEDRA = "CGN_GN_Polyhedra"


_POLY_PROTOTYPE_COLLECTION = "CGN_Polyhedron_Prototypes"


_ORTEP_TEMPLATE_OBJECT = "CGN_ORTEP_Template"


_ORTEP_INNER_COLOR = (0.12, 0.12, 0.16, 1.0)


_ORTEP_ELLIPSE_COLOR = (0.015, 0.015, 0.02, 1.0)


_ORTEP_ELLIPSE_THICKNESS = 0.018


_MODEL_ITEMS = (
    ("BALL_STICK", "Ball & Stick", "Spheres at quarter van der Waals radius"),
    ("ELLIPSOID", "ORTEP", "ORTEP anisotropic displacement ellipsoids"),
    (
        "SPACE_FILLING",
        "Space-filling",
        "Spheres at full van der Waals radius, without bonds",
    ),
    ("WIRE_STICKS", "Wire-sticks", "Thin atoms and thin bonds"),
)


_CIF_CELL_VALUE_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:\(\d+\))?(?:[eE][+-]?\d+)?$")


# Every displayed object of a structure hangs on one Empty inside its
# collection.  The collection's JSON tables stay the source of truth for the
# atoms (Fill/Grow/Delete re-derive them), while the Empty carries the display
# transform: moving, rotating or scaling it moves the whole drawing and a
# rebuild cannot lose the placement.
_STRUCTURE_ROOT_NAME = "CGN_Structure_Root"


_STRUCTURE_ROOT_ROLE = "structure_root"


_LEGACY_STRUCTURE_ERROR = (
    "This structure was imported by an older version of the add-on and has no "
    "site table. Re-import the CIF to grow or rebuild it."
)


def _display_point(cart):
    """Convert an Ångström-space position to Blender display units."""
    return tuple(float(value) * _DISPLAY_SCALE for value in cart)


_POLY_ROLE_ROLES = ("polyhedron",)


_POLY_DELETE_ROLES = ("polyhedron", "polyhedron_prototype")
