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
    return [next((e for e in take if e.status != "captured"), take[0])
            for take in display_take_groups(project, entries)]


def display_take_groups(project, entries):
    """Index takes once so large multi-input plans do not block table refresh."""
    selector = input_selector(project)
    if selector is None:
        return [[e] for e in entries]
    result, groups = [], {}
    for entry in entries:
        if entry.synthetic_mute or project.classification_for_entry(entry) is not None:
            result.append([entry])
            continue
        key = (entry.split, entry.input_path, bool(entry.user_metadata.get("drift_reference")), tuple(sorted((k, v) for k, v in entry.params.items() if k != selector.name)))
        channel = entry_channel(project, entry)
        buckets = groups.setdefault(key, [])
        take = next((take for channels, take in buckets if channel not in channels), None)
        if take is None:
            take, channels = [], set()
            buckets.append((channels, take))
            result.append(take)
        else:
            channels = next(channels for channels, bucket in buckets if bucket is take)
        take.append(entry)
        channels.add(channel)
    return result


def simultaneous_entries(project, entry):
    """Only existing, usable rows at the same physical setting and input signal."""
    selector = input_selector(project)
    if entry.synthetic_mute or project.classification_for_entry(entry) is not None:
        return [entry]
    if entry.take_group:
        matches = [e for e in project.entries if e.take_group == entry.take_group and e.split == entry.split]
    elif selector is not None:
        physical = lambda e: {k: v for k, v in e.params.items() if k != selector.name}
        params = physical(entry)
        matches = [e for e in project.entries if e.split == entry.split
                   and e.input_path == entry.input_path
                   and bool(e.user_metadata.get("drift_reference")) == bool(entry.user_metadata.get("drift_reference"))
                   and physical(e) == params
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
