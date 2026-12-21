"""Persistent per-member pause/stop requests for sequential static batches."""
from pathlib import Path
from .workspace import read_json, atomic_write_json


def holds(job):
    return read_json(Path(job) / "member-control.json", {})


def write_holds(job, values):
    atomic_write_json(Path(job) / "member-control.json", values)


def action(job, member):
    global_action = read_json(Path(job) / "command.json", {}).get("action")
    if global_action:
        return global_action
    return {"paused": "pause", "stopped": "stop"}.get(holds(job).get(str(member)))


def pending(job, spec, progress):
    target = read_json(Path(job) / "epoch-target.json", {}).get("epochs", spec["preferences"]["epochs"])
    done = set(progress.get("completed_members", []))
    return [i for i in range(len(spec.get("static_captures") or []))
            if i not in done or int(read_json(Path(job) / f"resume-{i}.json", {}).get("completed_epoch")
                                    or progress.get("member_results", {}).get(str(i), {}).get("completed_epoch")
                                    or target) < target]


def terminal_status(job, incomplete):
    states = [holds(job).get(str(i)) for i in incomplete]
    return "paused" if "paused" in states else "stopped" if "stopped" in states else "completed"
