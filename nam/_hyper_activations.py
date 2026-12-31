"""Hidden conditioner activations. Output layers remain linear."""
FIXED_ACTIVATIONS = ("LeakyReLU", "ReLU", "SiLU", "Softplus", "GELU",
                      "Tanh", "Fasttanh", "Mish", "ELU", "Sine")


# One shared coefficient vector per hidden layer, serialized after its bias.
LEARNABLE_ACTIVATIONS = ("LearnablePReLU", "ParametricSwish", "ParametricSoftplus", "AdaptiveTanh", "Rational", "Spline")
INITIAL_COEFFICIENTS = ((.25,), (.37816456,), (.37816456,), (1., .37816456), (1., 0., .25), (0., 0., 0., 0., 0.))
HIDDEN_ACTIVATIONS = FIXED_ACTIVATIONS + LEARNABLE_ACTIVATIONS

def resolve_activation(value, default):
    value = default if value == "default" else value
    if value not in HIDDEN_ACTIVATIONS:
        raise ValueError(f"Unsupported hypernetwork activation: {value!r}")
    return value
