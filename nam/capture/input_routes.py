"""Resolve virtual input selectors and simultaneous physical takes."""


def input_selector(project):
    return next((c for c in project.control_specs() if getattr(c, "input_channels", None)), None)


def entry_channel(project, entry):
    if entry.input_channel is not None:
        return entry.input_channel
    selector = input_selector(project)
    if selector is not None:
        value = entry.params[selector.name]
        index = selector.enum_names.index(value) if isinstance(value, str) else int(value)
        return selector.input_channels[index]
    return project.audio.input_channel


def physical_params(project, entry):
    selector = input_selector(project)
    return {k: v for k, v in entry.params.items() if selector is None or k != selector.name}


def display_takes(project, entries):
    if input_selector(project) is None:
        return list(entries)
    result, seen = [], set()
    for entry in entries:
        if entry.y_path in seen:
            continue
        take = simultaneous_entries(project, entry)
        seen.update(e.y_path for e in take)
        result.append(next((e for e in take if e.status != "captured"), entry))
    return result


def simultaneous_entries(project, entry):
    """Only existing, usable rows at the same physical setting and input signal."""
    selector = input_selector(project)
    if entry.synthetic_mute or project.classification_for_entry(entry) is not None:
        return [entry]
    if entry.take_group:
        matches = [e for e in project.entries if e.take_group == entry.take_group and e.split == entry.split]
    elif selector is not None:
        params = physical_params(project, entry)
        matches = [e for e in project.entries if e.split == entry.split
                   and physical_params(project, e) == params
                   and not e.synthetic_mute and project.classification_for_entry(e) is None]
    else:
        return [entry]
    # One recording per channel; duplicate AL rows must never trigger duplicate I/O.
    result, seen = [], set()
    for e in [entry, *matches]:
        channel = entry_channel(project, e)
        if channel not in seen:
            result.append(e)
            seen.add(channel)
    return result
