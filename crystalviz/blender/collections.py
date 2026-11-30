"""Collection lookup, cleanup and structure roots."""

import bpy


def _active_root(scene):
    """Return the active structure collection if this scene actually shows it.

    ``scene.cgn_active_structure`` holds only a name, so it still resolves after
    the user unlinks the collection from the scene (or moves it to another
    scene) while the datablock survives in ``bpy.data.collections``.  A plain
    lookup would let operators and panels act on invisible data, so check that
    the collection really is under this scene's collection tree.
    """
    name = scene.cgn_active_structure
    root = bpy.data.collections.get(name) if name else None
    if root is None or root.get("cgn_role") != "structure":
        return None
    if not _collection_in_scene(scene, root):
        return None
    return root


def _collection_in_scene(scene, collection):
    """True when *collection* is linked somewhere under *scene* (any depth)."""
    target = collection.name
    return any(child.name == target for child in scene.collection.children_recursive)


def _unlinked_active_structure(scene):
    """The active structure datablock, but only when *scene* does not show it."""
    name = scene.cgn_active_structure
    root = bpy.data.collections.get(name) if name else None
    if root is None or root.get("cgn_role") != "structure":
        return None
    return None if _collection_in_scene(scene, root) else root


def _no_structure_message(scene, action):
    """Error text for an operator that needs an active structure in *scene*.

    Saying "import a CIF" is wrong when the structure exists but was unlinked
    from the scene, so name that case explicitly.
    """
    unlinked = _unlinked_active_structure(scene)
    if unlinked is not None:
        return (
            f"The active structure '{unlinked.name}' is not linked to this "
            f"scene; link it in the Outliner before {action}."
        )
    return f"Import a CIF before {action}."


def _remove_object(obj):
    """Delete an object and the mesh/curve datablock it leaves orphaned.

    Removing an object never frees its data; without this the session keeps
    every atom, bond and unit-cell mesh that was ever generated.
    """
    data = getattr(obj, "data", None)
    bpy.data.objects.remove(obj, do_unlink=True)
    if data is None or data.users != 0:
        return
    if isinstance(data, bpy.types.Curve):
        bpy.data.curves.remove(data)
    elif isinstance(data, bpy.types.Mesh):
        bpy.data.meshes.remove(data)


def _clear_collection(collection):
    """Delete a structure collection and all of its object datablocks.

    Children are cleared recursively *before* being unlinked, so their own
    meshes/curves are purged as well instead of being left behind in
    ``bpy.data``.
    """
    for child in list(collection.children):
        _clear_collection(child)
        bpy.data.collections.remove(child, do_unlink=True)
    for obj in list(collection.objects):
        _remove_object(obj)


def _purge_structure_roots(scene=None, keep=None):
    """Delete every structure collection except *keep*.

    The add-on drives a single active structure, but an import only removed
    the collection referenced by ``scene.cgn_active_structure``.  Any older
    structure that had lost that pointer (renamed collection, stale scene
    property, import that failed after creating its collection) therefore
    stayed in the file with all of its meshes.  Purging by ``cgn_role``
    instead of by that pointer removes those leftovers.
    """
    removed = 0
    for collection in list(bpy.data.collections):
        if collection is keep or collection.get("cgn_role") != "structure":
            continue
        _clear_collection(collection)
        bpy.data.collections.remove(collection, do_unlink=True)
        removed += 1
    if scene is not None:
        active = scene.cgn_active_structure
        if active and bpy.data.collections.get(active) is None:
            scene.cgn_active_structure = keep.name if keep is not None else ""
    return removed
