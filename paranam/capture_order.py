"""Plan a short physical route through captures without changing their identity.

Control changes matter first, knob travel second, switch travel third. Distances
are fractions of each control's range, so printed scales cannot bias the route.
Nearest-neighbour construction is refined with bounded open-path 2-opt. Keeping
the original route as a candidate guarantees the chosen route is no worse under
that objective; this is a heuristic, not a claim of a global TSP optimum.
"""

import numpy as np

from nam.capture.params import SwitchSpec

_SCALE = 10**9


def _point(params, controls):
    point = []
    for control in controls:
        value = params.get(control.name, control.default)
        if isinstance(control, SwitchSpec):
            position = (
                control.enum_names.index(value)
                if isinstance(value, str)
                else int(value)
            )
            fraction = position / (len(control.enum_names) - 1)
        else:
            fraction = (float(value) - control.min) / (control.max - control.min)
        # Sub-nanofraction differences cannot be dialled on a physical control.
        point.append(round(fraction * _SCALE))
    return tuple(point)


def _edge(a, b, knob_mask):
    changes = knob_travel = switch_travel = 0
    for x, y, knob in zip(a, b, knob_mask):
        distance = abs(x - y)
        changes += distance != 0
        if knob:
            knob_travel += distance
        else:
            switch_travel += distance
    return changes, knob_travel, switch_travel


def _sweep(points, knobs, *, serpentine):
    """Nested sweeps: slow knobs first, switches cycle at each knob stop."""
    dimensions = [i for i, knob in enumerate(knobs) if knob]
    dimensions += [i for i, knob in enumerate(knobs) if not knob]

    def visit(indices, depth, reverse=False):
        if depth == len(dimensions):
            return indices
        dimension = dimensions[depth]
        values = sorted({points[i][dimension] for i in indices}, reverse=reverse)
        result = []
        for n, value in enumerate(values):
            group = [i for i in indices if points[i][dimension] == value]
            result.extend(visit(group, depth + 1, (reverse ^ bool(n % 2)) if serpentine else False))
        return result

    return visit(list(range(len(points))), 0)


def _route_cost(route, points, anchor, knob_mask):
    total = [0, 0, 0]
    previous = anchor
    for index in route:
        if previous is not None:
            cost = _edge(previous, points[index], knob_mask)
            total = [a + b for a, b in zip(total, cost)]
        previous = points[index]
    return tuple(total)


def _nearest(points, anchor, knob_mask):
    coordinates = np.asarray(points, dtype=np.int64)
    knob_mask = np.asarray(knob_mask, dtype=bool)
    remaining = np.arange(len(points))
    # Before the first recording the actual hardware state is unknown. Start at
    # an endpoint rather than favouring the software default in mid-rotation.
    current = np.asarray(anchor if anchor is not None else min(points), dtype=np.int64)
    route = []
    while remaining.size:
        distance = np.abs(coordinates[remaining] - current)
        costs = (
            np.count_nonzero(distance, axis=1),
            distance[:, knob_mask].sum(axis=1),
            distance[:, ~knob_mask].sum(axis=1),
        )
        candidates = np.arange(remaining.size)
        for cost in costs:
            candidates = candidates[cost[candidates] == cost[candidates].min()]
        chosen = int(candidates[0])  # Stable original-order tie break.
        index = int(remaining[chosen])
        route.append(index)
        current = coordinates[index]
        remaining = np.delete(remaining, chosen)
    return route


def _refine(route, points, anchor, knob_mask, budget=25000):
    """Reverse sections only when their boundary cost strictly improves the path."""
    route = list(route)
    for _ in range(3):
        improved = False
        for left in range(len(route) - 1):
            for right in range(left + 1, len(route)):
                budget -= 1
                if budget < 0:
                    return route
                a = anchor if left == 0 else points[route[left - 1]]
                b, c = points[route[left]], points[route[right]]
                old, new = (
                    (_edge(a, b, knob_mask), _edge(a, c, knob_mask))
                    if a is not None
                    else ((0, 0, 0), (0, 0, 0))
                )
                if right + 1 < len(route):
                    d = points[route[right + 1]]
                    old = tuple(x + y for x, y in zip(old, _edge(c, d, knob_mask)))
                    new = tuple(x + y for x, y in zip(new, _edge(b, d, knob_mask)))
                if new < old:
                    route[left : right + 1] = reversed(route[left : right + 1])
                    improved = True
        if not improved:
            break
    return route


def order_captures(entries, controls, mode="controls"):
    """Completed captures first; pending captures start at the last recorded state.

    Identical settings stay together even across train/validation or AL rounds.
    Return the original entry objects in display order. Never mutate project data,
    filenames, dataset ordering, checkpoints, or the caller's list.
    """
    if mode not in ("controls", "alternate", "knobs", "monotonic", "serpentine", "random"):
        raise ValueError("Unknown capture order")
    entries, controls = list(entries), tuple(controls)
    completed = sorted(
        (e for e in entries if e.status == "captured"),
        key=lambda e: e.captured_at or "",
    )
    pending = [e for e in entries if e.status != "captured"]
    references = [e for e in pending if e.user_metadata.get("drift_reference")]
    if references:
        return order_captures(completed + [e for e in pending if not e.user_metadata.get("drift_reference")], controls, mode) + references
    if not pending or not controls:
        return completed + pending
    gain = [e for e in pending if e.split == "gain"]
    normal = [e for e in pending if e.split != "gain"]
    screening = [
        e
        for e in gain
        if e.user_metadata.get("output_gain", {}).get("phase") == "screen"
    ]
    if screening and len(screening) < len(pending):
        paths = {e.y_path for e in screening}
        return order_captures(completed + screening, controls, mode) + order_captures(
            [e for e in pending if e.y_path not in paths], controls, mode
        )
    volume = next((c for c in controls if getattr(c, "clean_volume", False)), None)
    if volume is not None:
        references = [e for e in gain if e.params.get(volume.name) == volume.max]
        if references and len(references) < len(pending):
            reference_paths = {e.y_path for e in references}
            rest = [e for e in pending if e.y_path not in reference_paths]
            return order_captures(completed + references, controls, mode) + order_captures(
                rest, controls, mode
            )
    if gain and normal:
        return order_captures(completed + gain, controls, mode) + order_captures(
            normal, controls, mode
        )
    anchor = _point(completed[-1].params, controls) if completed else None
    knob_mask = tuple(not isinstance(c, SwitchSpec) for c in controls)
    groups = {}
    for entry in pending:
        groups.setdefault(_point(entry.params, controls), []).append(entry)
    points = list(groups)
    if mode in ("monotonic", "serpentine"):
        route = _sweep(points, knob_mask, serpentine=mode == "serpentine")
        return completed + [e for i in route for e in groups[points[i]]]
    if mode == "random":
        # Stable across refreshes and resumable without touching the planner RNG.
        import random
        route = list(range(len(points)))
        random.Random(0).shuffle(route)
        return completed + [e for i in route for e in groups[points[i]]]
    if mode == "knobs":
        # Knob moves cost ten switch flips; normalized travel breaks ties.
        remaining, route, previous = set(range(len(points))), [], anchor or min(points)
        while remaining:
            def cost(i):
                point = points[i]
                moves = sum((10 if knob else 1) for a, b, knob in zip(previous, point, knob_mask) if a != b)
                return moves, _edge(previous, point, knob_mask)[1:], i
            chosen = min(remaining, key=cost)
            route.append(chosen)
            remaining.remove(chosen)
            previous = points[chosen]
        return completed + [e for i in route for e in groups[points[i]]]
    level_controls = [c for c in controls if not isinstance(c, SwitchSpec) and (
        c.is_gain or getattr(c, "clean_volume", False)
        or any(word in c.name.casefold() for word in ("volume", "master", "gain", "drive"))
    )]
    if mode == "alternate" and level_controls and not gain:
        dimensions = [controls.index(c) for c in level_controls]
        levels = [sum(p[d] for d in dimensions) / len(dimensions) for p in points]
        remaining = set(range(len(points)))
        high = True
        if anchor is not None:
            high = sum(anchor[d] for d in dimensions) / len(dimensions) <= sum(levels) / len(levels)
        route, previous = [], anchor
        while remaining:
            extreme = (max if high else min)(levels[i] for i in remaining)
            tied = [i for i in sorted(remaining) if levels[i] == extreme]
            chosen = min(tied, key=lambda i: (_edge(previous, points[i], knob_mask) if previous is not None else (0, 0, 0), i))
            route.append(chosen)
            remaining.remove(chosen)
            previous, high = points[chosen], not high
        return completed + [e for i in route for e in groups[points[i]]]
    original = list(range(len(points)))
    nearest = _nearest(points, anchor, knob_mask)
    route = min(
        (original, nearest),
        key=lambda candidate: _route_cost(candidate, points, anchor, knob_mask),
    )
    route = _refine(route, points, anchor, knob_mask)
    return completed + [entry for index in route for entry in groups[points[index]]]

