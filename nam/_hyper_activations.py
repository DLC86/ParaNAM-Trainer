"""Fixed hidden conditioner activations. Output layers remain linear."""
HIDDEN_ACTIVATIONS = ("LeakyReLU", "ReLU", "SiLU", "Softplus", "GELU",
                      "Tanh", "Fasttanh", "Mish", "ELU", "Sine")


def resolve_activation(value, default):
    value = default if value == "default" else value
    if value not in HIDDEN_ACTIVATIONS:
        raise ValueError(f"Unsupported hypernetwork activation: {value!r}")
    return value
