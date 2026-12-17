import collections
import zipfile

import pytest
import torch

from paranam.safe_checkpoint import load_checkpoint, save_checkpoint, MAGIC


def test_checkpoint_roundtrip_optimizer_scheduler_and_metadata(tmp_path, monkeypatch):
    parameter = torch.nn.Parameter(torch.tensor([1., 2.]))
    optimizer = torch.optim.AdamW([parameter])
    parameter.sum().backward()
    optimizer.step()
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.99)
    scheduler.step()
    state = {"state_dict": collections.OrderedDict(weight=parameter.detach()),
             "optimizer_states": [optimizer.state_dict()],
             "lr_schedulers": [scheduler.state_dict()],
             "callbacks": {"quality": {"best_esr": float("inf"), "history": [(1, 0.1)]}},
             "epoch": 1, "global_step": 1}
    path = tmp_path / "resume.ckpt"
    save_checkpoint(state, path)
    with zipfile.ZipFile(path) as archive:
        assert MAGIC in archive.namelist()
        assert not any(n.endswith(".pkl") for n in archive.namelist())
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("pickle path called"))
    loaded = load_checkpoint(path)
    assert torch.equal(loaded["state_dict"]["weight"], parameter)
    assert loaded["callbacks"] == state["callbacks"]
    assert loaded["lr_schedulers"] == state["lr_schedulers"]
    assert torch.equal(loaded["optimizer_states"][0]["state"][0]["exp_avg"],
                       state["optimizer_states"][0]["state"][0]["exp_avg"])


def test_checkpoint_rejects_non_data_objects(tmp_path):
    with pytest.raises(ValueError, match="Unsupported checkpoint"):
        save_checkpoint({"unexpected": object()}, tmp_path / "resume.ckpt")


def test_safe_checkpoint_works_without_legacy_torch_loader(tmp_path, monkeypatch):
    path = tmp_path / "resume.ckpt"
    save_checkpoint({"x": torch.ones(1)}, path)
    monkeypatch.setattr(torch, "__version__", "2.2.2")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("pickle path called"))
    assert load_checkpoint(path)["x"].item() == 1
