"""Geometry-Nodes modifier creation and input plumbing."""

from ..nodes import _socket_identifier


def _set_modifier_input(modifier, node_group, socket_name, value):
    identifier = _socket_identifier(node_group, socket_name)
    inputs = getattr(getattr(modifier, "properties", None), "inputs", None)
    input_value = getattr(inputs, identifier, None)
    if input_value is not None and hasattr(input_value, "value"):
        input_value.value = value
        return
    try:
        modifier[identifier] = value
    except TypeError:
        if input_value is None:
            raise RuntimeError(
                f"Geometry Nodes modifier input '{socket_name}' is unavailable."
            ) from None
        input_value.value = value


def _add_geometry_nodes_modifier(
    obj,
    node_group,
    radius=None,
    material=None,
    probability=None,
    inner_material=None,
    ellipse_material=None,
    fill_caps=None,
    dash_length=None,
    dash_gap=None,
):
    modifier = obj.modifiers.new("Geometry Nodes", "NODES")
    modifier.node_group = node_group
    if radius is not None:
        _set_modifier_input(modifier, node_group, "Radius", radius)
    if material is not None:
        _set_modifier_input(modifier, node_group, "Material", material)
    if probability is not None:
        _set_modifier_input(modifier, node_group, "Probability Scale", probability)
    if inner_material is not None:
        _set_modifier_input(modifier, node_group, "Inner Face Material", inner_material)
    if ellipse_material is not None:
        _set_modifier_input(modifier, node_group, "Ellipse Material", ellipse_material)
    if fill_caps is not None:
        _set_modifier_input(modifier, node_group, "Fill Caps", fill_caps)
    if dash_length is not None:
        _set_modifier_input(modifier, node_group, "Dash Length", dash_length)
    if dash_gap is not None:
        _set_modifier_input(modifier, node_group, "Dash Gap", dash_gap)
