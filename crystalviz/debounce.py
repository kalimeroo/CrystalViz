"""One-shot timers that coalesce repeated property changes."""

import traceback

import bpy

_DEBOUNCE_DELAY = 0.15


_DEBOUNCE_TIMERS = {}


def _debounce(name, callback):
    """Coalesce repeated property changes into one scheduled run.

    Property update callbacks fire for every tick of a slider (and every step
    of a colour picker).  The first change schedules ``callback`` roughly
    0.15 s out; further changes before it runs replace the stored callback and
    reuse the same timer, so a drag costs at most one heavy rebuild per window
    instead of one per tick.  The callback is kept in ``_DEBOUNCE_TIMERS`` so
    :func:`_flush_debounce` can apply a pending change immediately (render,
    export, headless tests).
    """
    _DEBOUNCE_TIMERS[name] = callback
    if not bpy.app.timers.is_registered(_debounce_timer):
        bpy.app.timers.register(_debounce_timer, first_interval=_DEBOUNCE_DELAY)


def _debounce_timer():
    _flush_debounce()
    return None


def _flush_debounce():
    """Apply every pending debounced callback now (used by render/tests)."""
    pending = list(_DEBOUNCE_TIMERS.values())
    _DEBOUNCE_TIMERS.clear()
    for callback in pending:
        try:
            callback()
        except Exception:
            traceback.print_exc()


def _cancel_all_debounce():
    _DEBOUNCE_TIMERS.clear()
    if bpy.app.timers.is_registered(_debounce_timer):
        bpy.app.timers.unregister(_debounce_timer)
