"""Scene settings to plain style values, shared by the material factories."""

from .constants import (
    _UNIT_CELL_EDGE_COLOR,
    _UNIT_CELL_EDGE_THICKNESS,
    _UNIT_CELL_FACE_ALPHA,
    _UNIT_CELL_FACE_COLOR,
)


def _unit_cell_values(settings=None):
    """Return (face_rgba, face_alpha, edge_rgba, edge_thickness)."""
    if settings is None:
        return (
            tuple(_UNIT_CELL_FACE_COLOR),
            _UNIT_CELL_FACE_ALPHA,
            tuple(_UNIT_CELL_EDGE_COLOR),
            _UNIT_CELL_EDGE_THICKNESS,
        )
    face = tuple(float(channel) for channel in settings.face_color)
    alpha = max(0.0, min(1.0, 1.0 - float(settings.face_transparency)))
    edge = tuple(float(channel) for channel in settings.edge_color)
    thickness = max(0.0, min(1.0, float(settings.edge_thickness)))
    return face, alpha, edge, thickness


def _polyhedron_style_values(style):
    """Return (face_rgba, edge_rgba, thickness) from a per-element style."""
    face_color = tuple(float(channel) for channel in style.face_color)
    face_alpha = max(0.0, min(1.0, 1.0 - float(style.face_transparency)))
    face_rgba = (*face_color[:3], face_alpha)
    edge_color = tuple(float(channel) for channel in style.edge_color)
    edge_alpha = max(0.0, min(1.0, 1.0 - float(style.edge_transparency)))
    edge_rgba = (*edge_color[:3], edge_alpha)
    thickness = max(0.0, min(0.25, float(style.edge_width)))
    return face_rgba, edge_rgba, thickness
