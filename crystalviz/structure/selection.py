"""Viewport picking and the growth-highlight mask."""

import numpy as np


def _visible_atom_mask(atoms, root):
    """Return a mask of atoms whose element object is visible in the viewport."""
    count = len(atoms)
    if count == 0:
        return np.empty(0, dtype=bool)
    if root is None or root.hide_viewport:
        return np.zeros(count, dtype=bool)

    hidden_elements = set()
    for obj in root.objects:
        if obj.get("cgn_role") != "atoms":
            continue
        try:
            hidden = obj.hide_viewport or obj.hide_get()
        except RuntimeError:
            hidden = obj.hide_viewport
        if hidden:
            hidden_elements.add(str(obj.get("cgn_element", "")).upper())
    if not hidden_elements:
        return np.ones(count, dtype=bool)
    return np.fromiter(
        (str(atom.get("element", "X")).upper() not in hidden_elements for atom in atoms),
        dtype=bool,
        count=count,
    )


def _project_points(coords, matrix, width, height):
    """Project homogeneous points to region pixels with NumPy.

    Returns atom indices, pixel positions and NDC depth values for points in
    front of the camera and inside the region. Smaller depth values are
    nearer to the camera.
    """
    if len(coords) == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty((0, 2), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    clip = coords @ np.asarray(matrix, dtype=np.float64).T
    w = clip[:, 3]
    front = np.nonzero(w > 0.0)[0]
    if front.size == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty((0, 2), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    ndc = clip[front, :3] / w[front, None]
    x = width * 0.5 * (ndc[:, 0] + 1.0)
    y = height * 0.5 * (ndc[:, 1] + 1.0)
    inside = (x >= 0.0) & (x < width) & (y >= 0.0) & (y < height)
    selected = front[inside]
    points = np.column_stack((x[inside], y[inside]))
    return selected, points, ndc[inside, 2]


def _click_candidate(indices, points, depths, visible, origin, max_distance):
    """Return the frontmost visible atom within *max_distance* pixels."""
    if len(indices) == 0:
        return None
    distance = np.hypot(
        points[:, 0] - float(origin[0]),
        points[:, 1] - float(origin[1]),
    )
    candidates = np.nonzero(visible & (distance <= max_distance))[0]
    if candidates.size == 0:
        return None
    # lexsort uses the last key first: depth, then pixel distance.
    best = candidates[np.lexsort((distance[candidates], depths[candidates]))[0]]
    return int(indices[best])


def _select_click(selected, candidate, additive):
    """Apply one click to *selected*: toggle the atom or replace/add."""
    if candidate is not None and candidate in selected:
        # Clicking an already selected atom toggles it off without
        # disturbing the rest of the selection.
        selected.discard(candidate)
    else:
        if not additive:
            selected.clear()
        if candidate is not None:
            selected.add(candidate)
