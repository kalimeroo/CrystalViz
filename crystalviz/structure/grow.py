"""Connectivity-shell growth."""

import bpy

from ..blender.collections import _active_root
from .atoms import _update_growth_selection
from .tables import _structure_atoms


def _grow_from_selection():
    """Run the grow operator after the selection modal has fully finished."""
    try:
        bpy.ops.cgn.grow_further("INVOKE_DEFAULT", all_atoms=False)
    except RuntimeError as exc:
        print(f"CrystalViz: grow failed: {exc}")
    # grow_further clears the seed sphere on its success and "grew_by == 0"
    # paths, but its CANCELLED early returns leave the seed selection sphere
    # on screen.  Drop any leftover sphere so nothing lingers regardless of
    # what the grow reported.
    try:
        root = _active_root(bpy.context.scene)
        if root is not None and root.get("cgn_selected_indices") not in ("[]", ""):
            _update_growth_selection(root, _structure_atoms(root), [])
    except (ValueError, TypeError):
        pass
    return None
