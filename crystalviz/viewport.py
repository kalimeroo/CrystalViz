"""View framing, view centre and axis-aligned projections."""

from mathutils import Matrix, Vector

from .blender.objects import _structure_origin_offset_display, _structure_world_matrix
from .constants import _display_point
from .structure.tables import _structure_atoms
from .structure.unit_cell import _cell_column, _cell_corner


def _view3d_target(context):
    """Return the (RegionView3D, area) of the 3D viewport to orient.

    Prefers the area the operator was invoked from, then falls back to the
    first VIEW_3D area of the active screen.  ``(None, None)`` when no 3D
    viewport exists (headless scripts still open the default Layout screen).
    """
    area = getattr(context, "area", None)
    if area is not None and area.type == "VIEW_3D":
        rv3d = getattr(area.spaces.active, "region_3d", None)
        if rv3d is not None:
            return rv3d, area
    screen = getattr(context, "screen", None)
    if screen is not None:
        for candidate in screen.areas:
            if candidate.type != "VIEW_3D":
                continue
            rv3d = getattr(candidate.spaces.active, "region_3d", None)
            if rv3d is not None:
                return rv3d, candidate
    return None, None


def _structure_view_center(root):
    """Bounding-box centre of the displayed atoms in world units, or None."""
    try:
        atoms = _structure_atoms(root)
    except (ValueError, TypeError):
        return None
    if not atoms:
        return None
    matrix = _structure_world_matrix(root)
    offset = _structure_origin_offset_display(root)
    minimum = [None, None, None]
    maximum = [None, None, None]
    for atom in atoms:
        cart = atom.get("cart")
        if not cart:
            continue
        point = _display_point(cart)
        if offset is not None:
            point = tuple(point[axis] - offset[axis] for axis in range(3))
        if matrix is not None:
            point = matrix @ Vector(point)
        for axis in range(3):
            value = point[axis]
            if minimum[axis] is None or value < minimum[axis]:
                minimum[axis] = value
            if maximum[axis] is None or value > maximum[axis]:
                maximum[axis] = value
    if any(value is None for value in minimum):
        return None
    return tuple((minimum[axis] + maximum[axis]) * 0.5 for axis in range(3))


def _axis_parallel(vec, direction, tol=1e-4):
    """True when *vec* is (anti)parallel to the unit *direction*.

    A (near-)zero vector counts as parallel so a degenerate cell axis is
    skipped rather than used as a reference.
    """
    if vec.length <= 1e-9:
        return True
    return abs(vec.normalized().dot(direction)) > 1.0 - tol


_AXIS_OFFSETS = {"A": 0, "B": 3, "C": 6}


def _view_reference_axes(cell_matrix, kind, direction):
    """Reference axes for a projection.

    Returns ``(primary, secondary)`` as raw cell-matrix columns, the primary
    projected exactly horizontal in the viewport.  The a/b/c buttons use the
    conventional ORTEP-style pair (table below); the [h k l] and (h k l)
    plane cases reuse the button of any axis the direction is parallel to (so
    [1 0 0], [0 1 0] and [0 0 1] reproduce the buttons exactly, and a plane
    whose normal matches an axis does the same), and for a general direction
    falls back to the first two of (a, b, c) that are not parallel to
    *direction*, horizontal first:

        along a : b horizontal, c vertical
        along b : a horizontal, c vertical
        along c : a horizontal, b vertical

    Returns None when fewer than two usable axes exist.
    """

    layouts = {
        "A": (3, 6),  # b horizontal, c vertical
        "B": (0, 6),  # a horizontal, c vertical
        "C": (0, 3),  # a horizontal, b vertical
    }
    if kind in ("HKL", "PLANE"):
        columns = {
            button: _cell_column(cell_matrix, offset) for button, offset in _AXIS_OFFSETS.items()
        }
        for button, column in columns.items():
            if _axis_parallel(column, direction):
                primary, secondary = layouts[button]
                return _cell_column(cell_matrix, primary), _cell_column(cell_matrix, secondary)
        usable = [column for column in columns.values() if not _axis_parallel(column, direction)]
        if len(usable) < 2:
            return None
        return usable[0], usable[1]
    primary, secondary = layouts[kind]
    return _cell_column(cell_matrix, primary), _cell_column(cell_matrix, secondary)


def _view_basis(direction, primary, secondary, fix_sense=False):
    """Camera axes (right, up, backward) looking down *direction*.

    The *primary* cell vector is projected onto the plane perpendicular to
    *direction* and becomes the viewport's +X axis, keeping its positive end
    pointing right.  By default the sense of the view direction is then chosen
    so the *secondary* cell vector's positive end lands on +Y, so the drawing
    is not mirrored (e.g. along a: b to the right, c up).  With *fix_sense*
    the sense is kept instead, so the view looks exactly along *direction*:
    the (h k l) plane projection then looks from the origin towards the signed
    plane normal, positive indices one way and negated indices the other.
    Returns None when the primary axis is parallel to the direction.
    """
    projected = primary - primary.dot(direction) * direction
    if projected.length <= 1e-9:
        return None
    projected.normalize()
    best = None
    best_score = None
    for sense in (1.0,) if fix_sense else (1.0, -1.0):
        backward = -direction * sense  # camera +Z, opposite to the look axis
        right = projected
        up = backward.cross(right)
        score = up.dot(secondary)
        if best_score is None or score > best_score:
            best_score = score
            best = (right, up, backward)
    return best


def _align_view(rv3d, basis):
    """Point the 3D view down a direction with a fixed in-plane roll.

    *basis* is the (right, up, backward) camera-axis triple returned by
    ``_view_basis``; those vectors are the columns of the view rotation, so
    the viewport looks down its local -Z.  The view location and distance are
    kept, only the orientation and projection mode (always orthographic)
    change.
    """
    right, up, backward = basis
    rv3d.view_rotation = Matrix((right, up, backward)).transposed().to_quaternion()
    rv3d.view_perspective = "ORTHO"


def _structure_direction(cell_matrix, direction, h_idx, k_idx, l_idx):
    """World-space (unscaled) unit vector for a projection direction.

    The a/b/c buttons use the corresponding column of the stored orthogonalised
    cell matrix; the [h k l] case combines them the same way (zone-axis
    convention, so [1 0 0] == "along a").  Returns None for a zero vector.
    """
    if direction == "HKL":
        vector = Vector(_cell_corner(cell_matrix, h_idx, k_idx, l_idx))
    else:
        vector = _cell_column(cell_matrix, _AXIS_OFFSETS[direction])
    if vector.length <= 1e-9:
        return None
    return vector.normalized()


def _plane_normal(cell_matrix, h_idx, k_idx, l_idx):
    """World-space (unscaled) unit normal to the (h k l) plane.

    The normal of the (h k l) plane is the reciprocal-lattice vector
    ``g = h a* + k b* + l c*``, built from the stored orthogonalised
    cell-matrix columns a, b, c (a* = b×c/V etc., V the cell volume).  The
    projection direction is that normal, so the view looks straight at the
    plane.  Returns None for a zero vector (h = k = l = 0) or a degenerate
    cell.
    """

    a = _cell_column(cell_matrix, 0)
    b = _cell_column(cell_matrix, 3)
    c = _cell_column(cell_matrix, 6)
    volume = a.dot(b.cross(c))
    if abs(volume) <= 1e-12:
        return None
    vector = (h_idx * b.cross(c) + k_idx * c.cross(a) + l_idx * a.cross(b)) / volume
    if vector.length <= 1e-9:
        return None
    return vector.normalized()
