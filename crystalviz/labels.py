"""Passive hover-atom labels drawn with the 3D cursor.

The "Display labels" checkbox in the sidebar panel (scene boolean
``cgn_display_labels``) drives a single ``WindowManager.draw_cursor_add``
handler.  The handler is called every time the VIEW_3D window region's cursor
is drawn, so it tracks the mouse without a modal operator: autosave keeps
running and the grow/delete selection modals stay untouched.

Each draw resolves the mouse position to a region-relative point from the
window-space coordinates, re-uses the structure's world-space atom points from
a small cache (keyed on the structure identity + world transform + COG offset
— the camera-independent part), and projects them against the *live*
`context.region_data.perspective_matrix` of the region Blender is actually
drawing for the cursor, so a viewport move can never reuse a stale camera.
``_click_candidate`` then picks the frontmost visible atom within a pixel
radius, and that atom's label (already stored on grown instances, or the
site's source label for the initial import) is drawn next to the cursor with
``blf`` over a translucent quad.

The picking core (``_hover_text``) is pure NumPy and unit-testable headless.
"""

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from .blender.collections import _active_root
from .blender.objects import _structure_origin_offset_display, _structure_world_matrix
from .constants import _display_point
from .structure.selection import _click_candidate, _project_points, _visible_atom_mask
from .structure.tables import _structure_atoms, _structure_cache_key

_HOVER_MAX_PIXEL_DISTANCE = 20.0
_LABELS_FONT_SIZE = 14
_LABELS_PADDING = 6.0
_LABELS_CURSOR_OFFSET = 14.0
_LABELS_BG_COLOR = (0.04, 0.04, 0.06, 0.62)
_LABELS_TEXT_COLOR = (1.0, 1.0, 1.0, 1.0)

# Runtime state: the registered draw-cursor handle and the world-coords cache.
# These are rebound at runtime and deliberately never re-exported on the
# facade (see the MUTABLE set in tests/test_package_layout.py).
_LABELS_HANDLE = None
_LABELS_CACHE = {}


def _atom_label(atom):
    """User-facing label of one atom dict, for the hover overlay."""
    return str(atom.get("label") or atom.get("source_label") or atom.get("element", "X"))


def _hover_text(
    origin,
    atoms,
    coords,
    matrix,
    width,
    height,
    visible=None,
    max_distance=_HOVER_MAX_PIXEL_DISTANCE,
    project=_project_points,
):
    """Return the label of the frontmost visible atom near *origin*, or None.

    Pure projection/pick core: *coords* are the display-space homogeneous
    points, *matrix* the view-projection matrix, *width*/*height* the region
    size in pixels and *visible* an optional boolean mask aligned with
    *atoms* (hidden elements are never picked).  *project* mirrors the
    point-projection step so the hot path can substitute its cache.
    """
    indices, points, depths = project(coords, matrix, width, height)
    if len(indices) == 0:
        return None
    mask = np.ones(len(indices), dtype=bool) if visible is None else np.asarray(visible)[indices]
    candidate = _click_candidate(indices, points, depths, mask, origin, max_distance)
    if candidate is None:
        return None
    return _atom_label(atoms[candidate])


def _matrix_key(matrix):
    """Hashable fingerprint of a 4x4 matrix (or None)."""
    return None if matrix is None else tuple(matrix)


def _labels_world_coords(root, atoms):
    """Cached homogeneous display-space points for the pick.

    The cache follows the selection modal's projection coordinates: each atom
    is re-homed by the origin offset and world-transformed by the structure
    root Empty.  The key covers the structure identity/revision, the Empty's
    current matrix and the offset, so a rebuild or a user transform recomputes
    the points while idle draws reuse them.  The projection itself is never
    cached: it depends on the camera, whose matrix is only refreshed by a
    real 3D-view update, so a cached projection can outlive a viewport move
    (a stale camera picks neighbour atoms under the cursor).
    """
    matrix = _structure_world_matrix(root)
    offset = _structure_origin_offset_display(root)
    key = (
        _structure_cache_key(root),
        _matrix_key(matrix),
        None if offset is None else tuple(offset),
    )
    cached = _LABELS_CACHE.get("coords")
    if cached is not None and cached[0] == key:
        return cached[1], key
    projected = []
    for atom in atoms:
        point = Vector(_display_point(atom["cart"]))
        if offset is not None:
            point -= Vector(offset)
        if matrix is not None:
            point = matrix @ point
        projected.append((point[0], point[1], point[2], 1.0))
    coords = np.asarray(projected, dtype=np.float64).reshape((-1, 4))
    _LABELS_CACHE["coords"] = (key, coords)
    return coords, key


def _cursor_region_point(xy, region):
    """Resolve the cursor draw-callback position to a region-relative point.

    ``draw_cursor_add`` callbacks receive the mouse position in the window
    coordinate space of an event (the same space as ``event.mouse_x`` /
    ``event.mouse_y``) and Blender runs them for the region under the cursor
    (the active region, with ``bpy.context.area``/``region``/``region_data``
    set to it), so the region-relative point is ``xy`` minus the region's
    window origin — exactly the conversion the selection modal uses in
    ``_region_mouse``.  Returns ``(x, y)`` when the point lies inside the
    region, else ``None``.
    """
    point = (float(xy[0]) - float(region.x), float(xy[1]) - float(region.y))
    if 0 <= point[0] < region.width and 0 <= point[1] < region.height:
        return point
    return None


def _hover_for_region(root, region, region_data, point):
    """The hovered atom label for a region-relative cursor position, or None.

    The camera comes from ``region_data`` (the live ``RegionView3D`` of the
    region being drawn — read from ``bpy.context.region_data`` in the draw
    callback), so the projection always matches the frame the user sees.
    """
    try:
        atoms = _structure_atoms(root)
    except (ValueError, TypeError):
        return None
    if not atoms:
        return None
    coords, _coords_key = _labels_world_coords(root, atoms)
    matrix = getattr(region_data, "perspective_matrix", None)
    if matrix is None:
        return None
    visible = _visible_atom_mask(atoms, root)
    return _hover_text(
        point,
        atoms,
        coords,
        matrix,
        region.width,
        region.height,
        visible=visible,
    )


def _draw_label(text, point, region):
    """Draw the hover label next to the cursor, clamped into the region."""
    font_id = 0
    blf.size(font_id, _LABELS_FONT_SIZE)
    width, height = blf.dimensions(font_id, text)
    pad = _LABELS_PADDING
    size_x = width + 2 * pad
    size_y = height + 2 * pad
    offset = _LABELS_CURSOR_OFFSET
    x = point[0] + offset
    y = point[1] + offset
    if x + size_x > region.width:
        x = point[0] - size_x - offset
    if y + size_y > region.height:
        y = point[1] - size_y - offset
    x = min(max(x, 0.0), max(region.width - size_x, 0.0))
    y = min(max(y, 0.0), max(region.height - size_y, 0.0))
    if _LABELS_BG_COLOR[3] > 0.0:
        corners = ((x, y), (x + size_x, y), (x + size_x, y + size_y), (x, y + size_y))
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        batch = batch_for_shader(shader, "TRI_FAN", {"pos": corners})
        gpu.state.blend_set("ALPHA")
        try:
            shader.bind()
            shader.uniform_float("color", _LABELS_BG_COLOR)
            batch.draw(shader)
        finally:
            gpu.state.blend_set("NONE")
    blf.color(font_id, *_LABELS_TEXT_COLOR)
    blf.position(font_id, x + pad, y + pad, 0)
    blf.draw(font_id, text)


def _draw_cursor_cb(*args):
    """Draw-cursor callback: show the hovered atom's label when ticked on.

    ``WindowManager.draw_cursor_add`` invokes the callback with the registered
    positional ``args`` followed by the mouse position tuple ``(x, y)`` in
    window coordinates (bpy_rna_draw.cc ``cb_wm_cursor_draw`` appends it
    positionally), so ``*args`` is the correct shape — a keyword-only
    parameter would raise ``TypeError`` on every draw.

    The callback only fires for the region under the cursor (Blender guards
    ``region == screen->active_region`` in wm_draw.cc), and it sets
    ``bpy.context.area``/``region``/``region_data`` to that region before the
    call, so the camera read here is the one the viewport just drew — a
    viewport move can never leave the projection against an old camera.
    """
    if not args:
        return
    xy = args[-1]
    # ``bpy.context`` attribute access can itself raise in transient states
    # (window teardown, no active scene), and this callback's exceptions are
    # swallowed by Blender's draw bridge — so guard every attribute read.
    context = getattr(bpy, "context", None)
    scene = getattr(context, "scene", None) if context is not None else None
    if scene is None:
        return
    if not getattr(scene, "cgn_display_labels", False):
        return
    root = _active_root(scene)
    if root is None:
        return
    area = getattr(context, "area", None)
    region = getattr(context, "region", None)
    region_data = getattr(context, "region_data", None)
    if area is None or region is None or region_data is None:
        return
    if getattr(area, "type", "") != "VIEW_3D" or getattr(region, "type", "") != "WINDOW":
        return
    point = _cursor_region_point(xy, region)
    if point is None:
        return
    text = _hover_for_region(root, region, region_data, point)
    if not text:
        return
    _draw_label(text, point, region)


def _update_display_labels(scene, context):
    """Start or stop the passive draw-cursor hover handler."""
    global _LABELS_HANDLE
    if getattr(scene, "cgn_display_labels", False):
        if _LABELS_HANDLE is None:
            wm = getattr(context, "window_manager", None) or getattr(
                bpy.context, "window_manager", None
            )
            if wm is not None:
                _LABELS_HANDLE = wm.draw_cursor_add(_draw_cursor_cb, (), "VIEW_3D", "WINDOW")
    else:
        _remove_labels_handler()


def _remove_labels_handler():
    """Drop the draw-cursor handler and the cached pick data."""
    global _LABELS_HANDLE
    handle = _LABELS_HANDLE
    _LABELS_HANDLE = None
    _LABELS_CACHE.clear()
    if handle is None:
        return
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    try:
        wm.draw_cursor_remove(handle)
    except (AttributeError, RuntimeError):
        # The window manager may already be torn down during unregister.
        pass
