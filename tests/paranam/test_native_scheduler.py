import pytest
import torch

from nam.train._lr_scheduler import GroupUpdateCadenceLR, UpdateCadenceLR
from paranam.native_scheduler import capture_torch_clocks, restore_torch_clocks
from paranam.fast_cpu_loss import rates_for_update


def setup(kind):
    params = [torch.nn.Parameter(torch.ones(1)) for _ in range(2)]
    optimizer = torch.optim.AdamW([dict(params=[params[0]], lr=.004),
                                   dict(params=[params[1]], lr=.002)])
    if kind == "IndependentGroupLR":
        cfg = dict(audio=dict(interval="step", step_size=2.5, gamma=.9),
                   hypernetwork=dict(interval="epoch", step_size=2, gamma=.8))
        schedules = [GroupUpdateCadenceLR(optimizer, i, s["step_size"], s["gamma"])
                     for i, s in enumerate(cfg.values())]
        return optimizer, schedules, {"class": kind, "kwargs": cfg}, ["step", "epoch"]
    args = dict(gamma=.9)
    interval = "epoch" if kind == "ExponentialLR" else "step"
    if kind != "ExponentialLR":
        args["step_size"] = 2 if kind == "StepLR" else 2.5
    cls = UpdateCadenceLR if kind == "UpdateCadenceLR" else getattr(torch.optim.lr_scheduler, kind)
    return optimizer, [cls(optimizer, **args)], {"class": kind, "kwargs": args, "interval": interval}, [interval]


def advance(optimizer, schedules, intervals, epochs, updates):
    for _ in range(epochs):
        for _ in range(updates):
            optimizer.step()
            for s, interval in zip(schedules, intervals):
                if interval == "step":
                    s.step()
        for s, interval in zip(schedules, intervals):
            if interval == "epoch":
                s.step()


@pytest.mark.parametrize("kind", ["ExponentialLR", "StepLR", "UpdateCadenceLR", "IndependentGroupLR"])
def test_scheduler_roundtrip_and_future_rates(kind):
    original, schedulers, config, intervals = setup(kind)
    advance(original, schedulers, intervals, 3, 4)
    state = capture_torch_clocks(original, schedulers, config, completed_epoch=3,
                                global_step=12, adam_step=10)
    assert state == dict(epoch=3, schedule_step=12, step=10)
    restored, other, _, _ = setup(kind)
    restore_torch_clocks(restored, other, config, **state)
    assert [g["lr"] for g in restored.param_groups] == pytest.approx(
        rates_for_update(config, [.004, .002], 3, 12), rel=1e-12)
    assert [s.last_epoch for s in other] == [s.last_epoch for s in schedulers]
    for _ in range(5):
        advance(original, schedulers, intervals, 1, 4)
        advance(restored, other, intervals, 1, 4)
        assert [g["lr"] for g in restored.param_groups] == pytest.approx(
            [g["lr"] for g in original.param_groups], rel=1e-12)


def test_refuse_inconsistent_clocks_or_learning_rates():
    optimizer, schedulers, config, _ = setup("StepLR")
    with pytest.raises(ValueError, match="boundary"):
        capture_torch_clocks(optimizer, schedulers, config, completed_epoch=0,
                            global_step=5, adam_step=4)
    with pytest.raises(ValueError, match="Adam clock"):
        restore_torch_clocks(optimizer, schedulers, config, epoch=0, schedule_step=1, step=2)
    optimizer.param_groups[0]["lr"] *= 2
    with pytest.raises(ValueError, match="learning rate"):
        capture_torch_clocks(optimizer, schedulers, config, completed_epoch=0,
                            global_step=0, adam_step=0)
