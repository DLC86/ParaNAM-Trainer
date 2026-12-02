"""Physical return references and non-destructive dataset calibration gains."""

from .input_routes import entry_channel, input_selector


def channel_reference(project, channel):
    primary = project.output_level_dbu
    if channel == project.audio.input_channel:
        return primary
    source = next((s for s in project.audio.capture_inputs if s.channel == channel), None)
    if source is None or source.output_level_dbu is None:
        return None if project.capture_type == "static" else primary
    return source.output_level_dbu


def entry_reference(project, entry):
    if entry.return_calibration is not None:
        return entry.return_calibration.get("output_level_dbu")
    return channel_reference(project, entry_channel(project, entry))


def common_reference(project):
    """Use only attenuation for a selector; independent static models stay native."""
    if (project.capture_type != "parametric" or input_selector(project) is None
            or project.output_level_dbu is None):
        return project.output_level_dbu
    entries = [e for e in project.captured_entries() if e.split in ("train", "validation")]
    references = [entry_reference(project, e) for e in entries]
    if not entries:
        references = [channel_reference(project, c) for c in input_selector(project).input_channels]
    known = [value for value in references if value is not None]
    return max(known) if known else project.output_level_dbu


def dataset_gain(project, entry, reference):
    if project.capture_type != "parametric" or input_selector(project) is None:
        return 1.0
    source = entry_reference(project, entry)
    if source is None or reference is None or entry.synthetic_mute:
        return 1.0
    return 10.0 ** ((source - reference) / 20.0)


def clear_unset_output_calibration(model):
    """An explicitly uncalibrated static member must not inherit a batch value."""
    metadata = model.get("metadata", {})
    if metadata.get("output_level_dbu") is None:
        metadata.pop("output_level_dbu", None)
    for branch in model.get("config", {}).get("submodels", []):
        if isinstance(branch.get("model"), dict):
            clear_unset_output_calibration(branch["model"])
