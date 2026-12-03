"""Blender application handlers (registered by :mod:`crystalviz.ui.addon`)."""

import bpy
from bpy.app.handlers import persistent

from .constants import _STRUCTURE_ROOT_ROLE
from .debounce import _flush_debounce
from .ortep import _ORTEP_VIEW_SIGNATURES, _orient_ortep_to_camera, _sync_ortep_view_timer


@persistent
def _orient_ortep_for_render(scene):
    # Slider changes are debounced; apply any pending one now so the rendered
    # frame never shows stale ellipsoid thickness or bonds.
    _flush_debounce()
    if scene.camera is not None:
        _orient_ortep_to_camera(scene, scene.camera)
    _ORTEP_VIEW_SIGNATURES.pop(scene.as_pointer(), None)


@persistent
def _sync_ortep_view_timer_after_load(_unused=None):
    """Re-evaluate the ELLIPSOID-only timer after a .blend is loaded."""
    _sync_ortep_view_timer()


@persistent
def _enforce_uniform_structure_scale(_scene=None, _depsgraph=None):
    """Keep the root Empty's scale uniform: one factor for X, Y and Z.

    The whole structure hangs on that Empty, so a non-uniform scale would
    squash the atoms instead of resizing the drawing.  The panel exposes a
    single factor, but the viewport transform tools can still write an
    axis-constrained scale; snapping it back keeps the invariant whichever way
    the user scales.
    """
    for obj in bpy.data.objects:
        if obj.get("cgn_role") != _STRUCTURE_ROOT_ROLE:
            continue
        scale = obj.scale
        factor = (scale[0] + scale[1] + scale[2]) / 3.0
        if (
            abs(scale[0] - factor) <= 1e-6
            and abs(scale[1] - factor) <= 1e-6
            and abs(scale[2] - factor) <= 1e-6
        ):
            continue
        obj.scale = (factor, factor, factor)
