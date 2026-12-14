"""CI-only checkpoint migration across real CPython interpreters and source trees."""
import json
from pathlib import Path
import sys

import pytest
import torch

from nam.capture.params import KnobSpec
from paranam import training
from paranam.workspace import Workspace, read_json
from tests.paranam.test_training import tiny_job


def create(root):
    assert sys.version_info[:2] == (3, 11)
    root.mkdir(parents=True, exist_ok=True)
    workspace = Workspace.create(root / "rig", "Migration rig")
    workspace.draft_controls = [KnobSpec("Gain", 0, 10).to_dict()]
    workspace.preferences.update(input_mode="standard", n_train=2, n_validation=1,
                                 corners=False, epochs=2, batch_size=1, device="cpu",
                                 advanced_parametric={})
    workspace.generate_plan()
    from nam.train.parametric import _ParametricLightningModule
    original = _ParametricLightningModule.training_step

    def stop_after_epoch(module, batch, index):
        if module.current_epoch == 1:
            raise RuntimeError("Python migration: intentional interruption after first epoch")
        return original(module, batch, index)

    with pytest.MonkeyPatch.context() as patch:
        job = tiny_job(workspace, patch)
        patch.setattr(_ParametricLightningModule, "training_step", stop_after_epoch)
        with pytest.raises(RuntimeError, match="intentional interruption"):
            training.run_job(job)
    progress = training.job_progress(job)
    assert progress["completed_epoch"] == 1 and progress["resume_available"], progress
    # This phase intentionally runs against the historical source tree.
    checkpoint = torch.load(job / "resume-0.ckpt", map_location="cpu", weights_only=True)
    assert checkpoint["optimizer_states"] and checkpoint["lr_schedulers"]
    (root / "instance.json").write_text(json.dumps({"job": str(job), "step": checkpoint["global_step"]}))


def resume(root):
    from paranam.safe_checkpoint import load_checkpoint
    assert sys.version_info[:2] == (3, 12)
    receipt = read_json(root / "instance.json")
    job = Path(receipt["job"])
    workspace = Workspace(Path(read_json(job / "spec.json")["project"]))
    assert training.job_can_resume(workspace, job)
    assert training.make_job(workspace, resume=True) == job
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("nam.models.base._Base._metadata_loudness", lambda *a, **kw: -20.0)
        patch.setattr("nam.models.base._Base._metadata_gain", lambda *a, **kw: 0.5)
        patch.chdir(workspace.directory)
        training.run_job(job)
    progress = training.job_progress(job)
    assert progress["status"] == "completed", progress
    checkpoint = load_checkpoint(job / "resume-0.ckpt", map_location="cpu", weights_only=True)
    assert checkpoint["global_step"] > receipt["step"]
    assert checkpoint["optimizer_states"] and checkpoint["lr_schedulers"]
    assert Path(progress["export"]).is_file()
    print("Real Python 3.11 → Python 3.12 checkpoint resume verified")


if __name__ == "__main__":
    {"create": create, "resume": resume}[sys.argv[1]](Path(sys.argv[2]).resolve())
