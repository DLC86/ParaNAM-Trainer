"""A2 activation metadata shared by the Python and native trainers."""

A2_ACTIVATIONS = ("LeakyReLU", "Fasttanh")


def a2_activation(value):
    if isinstance(value, dict):
        value = value.get("type", value.get("name"))
    if value not in A2_ACTIVATIONS:
        raise ValueError(f"Unsupported A2 activation: {value!r}")
    return value


def acoustic_activation(config):
    """Read the activation from an A2 configuration in training or NAM format."""
    layers = config.get("layers", config.get("layers_configs"))
    if not layers:
        return a2_activation(config.get("activation", "LeakyReLU"))
    values = []
    for layer in layers:
        value = layer.get("activation", "LeakyReLU")
        values.extend(value if isinstance(value, list) else [value])
    names = {a2_activation(v) for v in values}
    if len(names) != 1:
        raise ValueError("The A2 training engine requires a uniform acoustic activation")
    return names.pop()


def set_acoustic_activation(config, activation):
    """Replace only the acoustic A2 activations (not the conditioner)."""
    activation = a2_activation(activation)
    for layer in config.get("layers", config.get("layers_configs", [])):
        layer["activation"] = activation
