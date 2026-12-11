"""A2 width selection shared by queueing, training and export."""

from copy import deepcopy


def flavor_for(spec):
    return spec.get("preferences", {}).get("advanced_training", {}).get("a2_flavor", "packed")


def select_export(payload, flavor, *, finalize=True):
    """Keep only trained widths; never ship an untrained sibling branch."""
    if flavor == "packed":
        return payload
    result = deepcopy(payload)
    children = result.get("config", {}).get("submodels", [])
    if result["architecture"] == "SlimmableContainer":
        child = children[0 if flavor == "lite" else -1]
        model = child["model"]
        child_metadata = model.get("metadata", {})
        # Root metadata describes Full for a packed container. Retain the
        # selected branch's measured loudness and compression instead.
        model["metadata"] = {**child_metadata, **result.get("metadata", {})}
        for key in ("loudness", "gain"):
            if key in child_metadata:
                model["metadata"][key] = child_metadata[key]
        result = model
    elif result["architecture"] in ("HyperA2", "ParametricSlimmableContainer"):
        child = next(c for c in children if c["name"] == flavor)
        start = child["weight_offset"]
        result["weights"] = result["weights"][start:start + child["weight_count"]]
        result["architecture"] = child["architecture"]
        result["config"] = child["config"]
        for key in ("loudness", "gain"):
            if key in child.get("metadata", {}):
                result.setdefault("metadata", {})[key] = child["metadata"][key]
    metadata = result.setdefault("metadata", {})
    key = "training" if isinstance(metadata.get("training", {}), dict) else "paranam_training"
    training = metadata.setdefault(key, {})
    training["a2_flavor"] = flavor
    if finalize:
        other = "full" if flavor == "lite" else "lite"
        for field in ("validation_esr_" + other, "train_esr_" + other, "epoch_" + other, "validation_esr_mean"):
            training.pop(field, None)
        if "validation_reference" in training:
            training["validation_reference"] = flavor
    return result
