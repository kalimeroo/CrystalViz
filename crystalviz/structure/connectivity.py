"""Element-pair windows, pair keys and stored connectivity records."""

import json

from ..constants import (
    _BOND_MAX_SCALE,
    _BOND_MAX_SLACK,
    _BOND_METAL_CAP_SCALE,
    _BOND_MIN_SCALE,
    _MAX_BOND_WINDOW,
)


def _pairs_from_records(records):
    """Rebuild a list of minimal connectivity-pair objects from captured
    records, or return ``[]`` when there are no records to restore from."""
    if not records:
        return []
    pairs = []
    for record in records:
        pair = _ConnectivityRecord()
        pair.element_a = record["element_a"]
        pair.element_b = record["element_b"]
        pair.enabled = record["enabled"]
        pair.min_distance = record["min_distance"]
        pair.max_distance = record["max_distance"]
        pairs.append(pair)
    return pairs


class _ConnectivityRecord:
    """Minimal stand-in for ``CGN_ConnectivityPair`` used to replay captured
    connectivity settings during rollback without touching Blender data."""

    __slots__ = ("element_a", "element_b", "enabled", "min_distance", "max_distance")

    def __init__(self):
        self.element_a = ""
        self.element_b = ""
        self.enabled = True
        self.min_distance = 0.1
        self.max_distance = 3.0


def _enabled_pair_windows(pair_settings):
    """Map sorted element-pair keys to enabled (min, max) distance windows."""
    windows = {}
    for setting in pair_settings:
        if setting.enabled and setting.max_distance >= setting.min_distance:
            windows[_pair_key(setting.element_a, setting.element_b)] = (
                float(setting.min_distance),
                float(setting.max_distance),
            )
    return windows


def _pair_key(element_a, element_b):
    return tuple(sorted((str(element_a).upper(), str(element_b).upper())))


def _default_pair_window(
    element_a, element_b, radii, charges, metals, ionic=None, elemental_metal=False
):
    """Default (min, max) connectivity distance for one element pair.

    *radii* maps uppercase element symbols to covalent radii, *charges* holds the
    oxidation numbers the CIF declares, *metals* is the set of metallic symbols
    and *ionic* maps the charged symbols to their Shannon radius.

    Cation-anion pairs use the Shannon radii and the plain ``[0.6, 1.2]``
    multiples (Diamond's model): Ag(I)-O in Ag2Cr2O7 needs 2.55 A as the
    reference, and the covalent sum (2.11 A) misses half the coordination
    sphere.  Every other pair keeps the covalent radii, with the upper bound
    capped at ``r_a + r_b + 0.4`` so it never exceeds the old additive default.
    Metal-metal pairs are capped at ``0.85 * (r_a + r_b)`` so cation-cation
    contacts are not drawn: this applies to same-sign non-zero formal charges
    and, because most inorganic COD entries omit the oxidation numbers, to any
    metal-metal pair in a compound.  Only an elemental metal
    (*elemental_metal*) keeps the wider window, where the close-packed
    contacts are the bonds.
    """
    ionic = ionic or {}
    charge_a = float(charges.get(element_a, 0.0))
    charge_b = float(charges.get(element_b, 0.0))
    if (
        charge_a
        and charge_b
        and (charge_a > 0.0) != (charge_b > 0.0)
        and element_a in ionic
        and element_b in ionic
    ):
        reference = ionic[element_a] + ionic[element_b]
        return _BOND_MIN_SCALE * reference, min(_MAX_BOND_WINDOW, _BOND_MAX_SCALE * reference)
    reference = radii[element_a] + radii[element_b]
    maximum = min(_BOND_MAX_SCALE * reference, reference + _BOND_MAX_SLACK)
    if element_a in metals and element_b in metals:
        same_sign_charged = charge_a and charge_b and (charge_a > 0.0) == (charge_b > 0.0)
        if same_sign_charged or not elemental_metal:
            maximum = _BOND_METAL_CAP_SCALE * reference
    minimum = min(_BOND_MIN_SCALE * reference, maximum)
    return minimum, max(minimum, min(_MAX_BOND_WINDOW, maximum))


def _bond_point_key(point):
    return tuple(round(float(value), 4) for value in point)


def _bond_edge_key(first, second):
    return tuple(sorted((_bond_point_key(first), _bond_point_key(second))))


def _connectivity_settings_signature(pair_settings):
    settings = [
        {
            "element_a": str(item.element_a).upper(),
            "element_b": str(item.element_b).upper(),
            "enabled": bool(item.enabled),
            "min_distance": float(item.min_distance),
            "max_distance": float(item.max_distance),
        }
        for item in pair_settings
    ]
    return json.dumps(settings, sort_keys=True, separators=(",", ":"))
