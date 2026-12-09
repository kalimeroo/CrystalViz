"""Lazy access to the bundled gemmi worker and the chemistry perception."""


def _gemmi_status():
    """Return (version, error) for the gemmi module in Blender's Python."""
    try:
        import gemmi
    except Exception as exc:  # ImportError, or a broken wheel
        return None, str(exc)
    return getattr(gemmi, "__version__", "unknown"), None


def _gemmi_install_hint():
    """Diagnostic text when the bundled gemmi wheel cannot be imported.

    gemmi is now bundled with the extension, so end users never install it
    manually. A missing/broken gemmi usually means the extension was installed
    for the wrong platform or into an unsupported Blender version.
    """
    return (
        "gemmi should already be bundled with this extension. If it is "
        "missing, reinstall the extension archive that matches your platform "
        "(Windows, Linux or macOS) and make sure it was downloaded/installed "
        "from the release for your operating system."
    )


def _gemmi_worker():
    """Import the in-process gemmi worker, with an install hint if missing."""
    try:
        from . import gemmi_worker
    except ImportError as exc:
        raise RuntimeError(
            "The bundled gemmi library could not be loaded.\n" + _gemmi_install_hint()
        ) from exc
    return gemmi_worker


def _chemistry():
    """Import the pure-Python bond-order/aromaticity perception module.

    Kept lazy and separate from ``gemmi_worker``: it is standard library only,
    unit tested outside Blender, and holds no crystallography.
    """
    from . import chemistry

    return chemistry
