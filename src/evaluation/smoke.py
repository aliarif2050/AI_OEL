"""Bounded Phase 1–2 development experiments on the official city and one fixture."""

from dataclasses import asdict, replace
from hashlib import sha256
import platform
from statistics import median
from time import perf_counter

import numpy as np

from src.planning.search import ALGORITHMS, DEFAULT_DEPTH_LIMITS, Limits, PlanOptions, plan, replay
from src.world.model import ROOT, TwistSettings, World, cost_map_numpy, cost_map_python


def input_hashes():
    names = ("instance.json", "grid_eb47ac61.npy")
    return {name: sha256((ROOT / "config" / name).read_bytes()).hexdigest() for name in names}


def time_batches(calls, repeats, iterations, warmups):
    """Alternate case order and retain each batch's mean time per call."""
    names = list(calls)
    samples = {name: [] for name in names}
    for _ in range(warmups):
        for call in calls.values():
            call()
    for batch in range(repeats):
        for name in names if batch % 2 == 0 else reversed(names):
            call = calls[name]
            started = perf_counter()
            for _ in range(iterations):
                call()
            samples[name].append((perf_counter() - started) / iterations)
    return {
        "batches": repeats, "iterations_per_batch": iterations, "warmups_per_case": warmups,
        "samples_seconds_per_call": samples,
        "medians_seconds_per_call": {name: median(values) for name, values in samples.items()},
    }


def benchmark_cost_maps(world):
    start = perf_counter()
    rows = world.grid.tolist()
    setup_seconds = perf_counter() - start
    costs = world.costs

    def vector():
        return cost_map_numpy(world.grid, costs)

    def loop():
        return cost_map_python(rows, costs)

    def loop_with_conversion():
        return cost_map_python(world.grid.tolist(), costs)

    np.testing.assert_array_equal(vector(), loop())
    np.testing.assert_array_equal(vector() == -1, world.grid == -1)
    native = time_batches({"numpy": vector, "python": loop}, 9, 400, 20)
    converted = time_batches({"numpy": vector, "python_from_ndarray": loop_with_conversion}, 9, 400, 20)
    medians = native["medians_seconds_per_call"]
    return {
        "native": native, "from_ndarray": converted, "equal": True,
        "python_setup_seconds": setup_seconds,
        "native_speedup_python_over_numpy": medians["python"] / medians["numpy"],
    }


def checked_record(world, result, options=PlanOptions()):
    record = asdict(result)
    record["route"] = [step._asdict() for step in result.route]
    record["replay_verified"] = False
    if result.cost is not None:
        route, state, cost = replay(world, result.start, (step.action for step in result.route), options)
        if (route, state[1], cost, len(route)) != (
            result.route, world.goal_mask, result.cost, result.actions
        ):
            raise AssertionError("Independent replay disagrees with the search result")
        record["replay_verified"] = True
    return record


def run_case(world, algorithm, heuristic="custom", limits=Limits(), *, weight=2):
    # Measure ordinary timing and traced memory in separate passes. An active
    # memory cap requires tracing during that pass and changes the timing.
    if algorithm in DEFAULT_DEPTH_LIMITS and limits.max_depth is None:
        limits = replace(limits, max_depth=DEFAULT_DEPTH_LIMITS[algorithm])
    kwargs = dict(limits=limits, heuristic=heuristic, weight=weight)
    primary = plan(world, algorithm, measure_memory=False, **kwargs)
    record = {
        "algorithm": algorithm, "heuristic": heuristic if algorithm in ("astar", "greedy") else None,
        "heuristic_weight": weight if heuristic == "weighted" else None,
        "limits": asdict(limits), "twists": twist_record(world),
        "run": checked_record(world, primary),
    }
    if limits.max_bytes is None:
        traced = plan(world, algorithm, measure_memory=True, **kwargs)
        record["traced_run"] = checked_record(world, traced)
        if primary.status == traced.status == "solved" and primary.route != traced.route:
            raise AssertionError("Tracing changed a deterministic solution")
    return record


def twist_record(world):
    return {**asdict(world.settings), "effective_tunnel_endpoints": world.endpoints}


def weighted_fixture():
    settings = TwistSettings(tunnel_enabled=False, wind_enabled=False, fragile_enabled=False)
    return World(np.array([[0, 1, 1], [0, 3, 0], [-1, -1, -1]]),
                 (1, 3, 5, 8), (1, 0), ((1, 2),), settings)


def benchmark_weighted():
    world = weighted_fixture()
    cases = [run_case(world, "astar", heuristic) for heuristic in ("custom", "weighted")]

    def optimal():
        return plan(world, "astar", measure_memory=False)

    def weighted():
        return plan(world, "astar", heuristic="weighted", measure_memory=False)

    timings = time_batches({"custom": optimal, "weighted": weighted}, 11, 200, 20)
    optimum, candidate = (row["run"]["cost"] for row in cases)
    if (optimum, candidate) != (8, 9):
        raise AssertionError("Weighted fixture failed to reproduce the expected cost gap")
    return {
        "grid": world.board, "terrain_costs": world.costs, "start": world.start,
        "stops": world.stops, "cases": cases, "absolute_gap": candidate - optimum,
        "percent_gap": 100 * (candidate - optimum) / optimum, "end_to_end_timing": timings,
    }


def smoke_benchmark(official, metadata):
    evidence = {
        "kind": "Phase 1 and 2 bounded smoke benchmark",
        "instance_id": metadata["instance_id"],
        "input_sha256": input_hashes(),
        "python": platform.python_version(), "numpy": np.__version__,
        "platform": platform.platform(), "processor": platform.processor(),
        "cost_map": benchmark_cost_maps(official), "official_runs": [],
        "weighted_fixture": benchmark_weighted(), "memory_check": [],
    }
    for enabled in (True, False):
        world = official if enabled else replace(
            official, settings=replace(official.settings, fragile_enabled=False)
        )
        cases = [run_case(world, name) for name in ALGORITHMS]
        cases.extend(run_case(world, "astar", name) for name in ("zero", "farthest"))
        runs = {row["algorithm"]: row["run"] for row in cases[:len(ALGORITHMS)]}
        if not (runs["ucs"]["status"] == runs["astar"]["status"] == "solved"
                and runs["ucs"]["cost"] == runs["astar"]["cost"]):
            raise AssertionError("Official UCS and A* did not return equal verified optima")
        evidence["official_runs"].extend(cases)

    # Keep default-run results above, then test the protocol caps and a smaller
    # diagnostic cap that can expose memory differences in this single city.
    for cap in (2 * 1024**2, 512 * 1024, 32 * 1024):
        for name in ("ids", "astar"):
            evidence["memory_check"].append(run_case(official, name, limits=Limits(max_bytes=cap)))
    return evidence
