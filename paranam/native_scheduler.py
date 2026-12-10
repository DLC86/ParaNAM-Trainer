"""Bridge native epoch/update clocks and the supported PyTorch LR schedulers.

Native Adam's successful-update counter is deliberately distinct from the
Lightning scheduler/global-step clock. The supported schedules are closed-form;
their next rates can be restored without replaying optimizer updates.
"""
import math
from copy import deepcopy


def _counter(value, name):
    if isinstance(value, bool) or not math.isfinite(float(value)) or int(value) != value or value < 0:
        raise ValueError(f"Invalid {name} clock")
    return int(value)


def _clocks(epoch, schedule_step, adam_step):
    epoch = _counter(epoch, "epoch")
    schedule_step = _counter(schedule_step, "scheduler")
    adam_step = _counter(adam_step, "Adam")
    if adam_step > schedule_step:
        raise ValueError("Adam clock exceeds scheduler clock")
    return epoch, schedule_step


def _expected(optimizer, schedulers, epoch, schedule_step, config):
    """Validate scheduler topology and return clocks and LR for each group."""
    from torch.optim.lr_scheduler import ExponentialLR, StepLR
    from nam.train._lr_scheduler import UpdateCadenceLR, GroupUpdateCadenceLR
    base = [float(g.get("initial_lr", g["lr"])) for g in optimizer.param_groups]
    if not base or any(not math.isfinite(x) or x <= 0 for x in base):
        raise ValueError("Invalid optimizer base learning rate")
    if config is None:
        if schedulers:
            raise ValueError("Unexpected scheduler")
        return [], base
    if config.get("warmup_epochs") or config.get("frequency", 1) != 1:
        raise ValueError("Native migration does not support warmup or scheduler frequency")
    kind = config["class"]
    if kind == "IndependentGroupLR":
        if len(base) != 2 or len(schedulers) != 2:
            raise ValueError("Independent native schedules require two optimizer groups")
        definitions = [(GroupUpdateCadenceLR, config["kwargs"][name], i)
                       for i, name in enumerate(("audio", "hypernetwork"))]
    else:
        classes = {"ExponentialLR": ExponentialLR, "StepLR": StepLR,
                   "UpdateCadenceLR": UpdateCadenceLR}
        if kind not in classes or len(schedulers) != 1:
            raise ValueError("Unsupported native scheduler")
        definitions = [(classes[kind], dict(interval=config.get("interval", "epoch"),
                                            **config["kwargs"]), None)]
    rates = list(base)
    clocks = []
    for scheduler, (cls, schedule, group) in zip(schedulers, definitions):
        if type(scheduler) is not cls or scheduler.optimizer is not optimizer:
            raise ValueError("Scheduler does not match frozen recipe")
        if schedule["interval"] not in ("epoch", "step"):
            raise ValueError("Unsupported scheduler interval")
        clock = schedule_step if schedule["interval"] == "step" else epoch
        step_size = float(schedule.get("step_size", 1))
        gamma = float(schedule["gamma"])
        if not math.isfinite(step_size) or step_size <= 0 or not math.isfinite(gamma) or not 0 <= gamma <= 1:
            raise ValueError("Invalid scheduler cadence")
        if (float(scheduler.gamma) != gamma
                or float(getattr(scheduler, "step_size", 1)) != step_size
                or list(scheduler.base_lrs) != base
                or (group is not None and scheduler.group_index != group)):
            raise ValueError("Scheduler settings do not match frozen recipe")
        for i in range(len(base)) if group is None else (group,):
            rates[i] = base[i] * gamma ** math.floor(clock / step_size)
        clocks.append(clock)
    return clocks, rates


def capture_torch_clocks(optimizer, schedulers, config, *, completed_epoch, global_step, adam_step):
    """Validate a restored PyTorch checkpoint at a complete epoch boundary."""
    epoch, schedule_step = _clocks(completed_epoch, global_step, adam_step)
    clocks, rates = _expected(optimizer, schedulers, epoch, schedule_step, config)
    if any(s.last_epoch != c for s, c in zip(schedulers, clocks)):
        raise ValueError("Scheduler checkpoint is not at the requested epoch/update boundary")
    if any(not math.isclose(float(g["lr"]), rate, rel_tol=1e-10, abs_tol=0.)
           for g, rate in zip(optimizer.param_groups, rates)):
        raise ValueError("Checkpoint learning rate does not match native schedule")
    return dict(epoch=epoch, schedule_step=schedule_step, step=int(adam_step))


def restore_torch_clocks(optimizer, schedulers, config, *, epoch, schedule_step, step):
    """Restore closed-form scheduler state into configured PyTorch objects.

    The caller must separately restore optimizer tensors and Lightning's loop
    progress. This function does not create a Lightning checkpoint.
    """
    epoch, schedule_step = _clocks(epoch, schedule_step, step)
    clocks, rates = _expected(optimizer, schedulers, epoch, schedule_step, config)
    states = []
    for scheduler, clock in zip(schedulers, clocks):
        state = deepcopy(scheduler.state_dict())
        state.update(last_epoch=clock, _step_count=clock + 1, _last_lr=list(rates))
        states.append(state)
    for scheduler, state in zip(schedulers, states):
        scheduler.load_state_dict(state)
    for group, rate in zip(optimizer.param_groups, rates):
        group["lr"] = rate
