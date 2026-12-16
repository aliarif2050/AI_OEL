"""Bounded classical experiments with per-scenario worker checkpoints."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from itertools import zip_longest
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from src.adversarial.game import DeliveryGame, GameState, WEIGHT_CANDIDATES
from src.evaluation.batch_store import BatchStore
from src.evaluation.phase3 import compare_root, game_metrics, pruning_pilot
from src.evaluation.scenarios import CANDIDATES, DEPTHS, MEMORY_CAPS, PROFILE, scenario_world
from src.evaluation.smoke import benchmark_cost_maps, benchmark_weighted, run_case
from src.planning.heuristic import consistency_audit
from src.planning.search import ALGORITHMS, Limits, replay
from src.simulation.episode import SimulationConfig, simulate
from src.world.model import ROOT, TwistSettings, World, load_official


HOLDOUT = ("default_slip", "selected_slip", "selected_zero", "control_slip", "control_zero")
VARIANTS = ("zero", "farthest", "nearest", "weighted_1.5", "weighted_2", "weighted_3")
SUPPLEMENT_STAGE = "memory_supplement"
SUPPLEMENT_CAPS = (4 * 1024, 8 * 1024)
MEMORY_ALGORITHMS = ("astar", "ids")


def search_batch(official, world, definition):
    track = definition["track"]
    cases = {algo: run_case(world, algo, limits=Limits(2, max_depth=DEPTHS[track].get(algo)))
             for algo in ALGORITHMS}
    evidence = {"searches": cases}
    if track == "full":
        for name in VARIANTS:
            heuristic, _, weight = name.partition("_")
            cases[name] = run_case(world, "astar", heuristic, Limits(2), weight=float(weight) if weight else 2)
        evidence["cost_map"] = benchmark_cost_maps(world)
        if definition["id"] == "official":
            evidence["adversarial"] = pruning_pilot(world)
            evidence["consistency"] = [
                {"fragile_enabled": flag, **consistency_audit(
                    world if flag else replace(official, settings=replace(official.settings, fragile_enabled=False)))}
                for flag in (True, False)
            ]
        else:
            game = DeliveryGame(world)
            root = GameState(world.start, tuple(definition["spawn"]), 0, True, 200)
            evidence["adversarial"] = [{"name": definition["id"], **compare_root(
                game, root, 5, WEIGHT_CANDIDATES["default"])}]
    baseline = cases["ucs"]["run"]
    if baseline["status"] == "solved":
        for variant in ("astar", "zero", "farthest", "nearest"):
            if variant in cases:
                run = cases[variant]["run"]
                if run["status"] == "solved" and run["cost"] != baseline["cost"]:
                    raise AssertionError(f"{variant} and UCS returned different optimal costs")
    return evidence


def fixtures():
    settings = TwistSettings(tunnel_enabled=False, wind_enabled=False, fragile_enabled=False)
    world = World(np.zeros((2, 4), dtype=int), (1, 3, 5, 8), (0, 0), ((0, 3),), settings)
    path, final, _ = replay(world, (world.start, 0), ("south", "east", "north", "west"))
    assert final == (world.start, 0)
    return {"weighted": benchmark_weighted(), "cycle": {
        "grid": world.board, "depot": world.start, "stops": world.stops,
        "cycle_start": (world.start, 0), "cycle": path, "cycle_end": final,
        "ids": run_case(world, "ids", limits=Limits(2, max_depth=24)),
        "astar": run_case(world, "astar"),
        "current_path_rule": "IDS/DLS skip a successor already on the current DFS path, including this return to the depot.",
    }}


def game_run(world, case, candidate, probability, blocker):
    config = SimulationConfig(seed=case["episode_seed"], player_weights=WEIGHT_CANDIDATES[candidate],
                              slip_probability=probability, blocker=blocker, planner_limits=Limits(2))
    result = simulate(world, config)
    slips = []
    replans = []
    attempts = 0
    for event in result["events"]:
        if event["kind"] == "player":
            attempts += event["intended_action"] not in ("wait", "teleport")
            if event["slip"]:
                slips.append(event["turn"])
        elif event["kind"] == "replan" and event["reason"] == "slip":
            replans.append(event["turn"])
    if slips != replans or len(slips) != result["slips"]:
        raise AssertionError("Slip/replan correspondence disagrees with the event log")
    return {**result, "metrics": {**game_metrics(result), "eligible_attempts": attempts,
                                 "verified_slip_replans": len(slips),
                                 "revisit_searches": sum(bool(e.get("revisit_penalty")) for e in result["events"])}}


def training_selection(rows):
    common = [row for row in rows if all(row[k]["status"] == "completed" and row[k]["outcome"] == "win"
                                        for k in CANDIDATES)]
    counts = {}
    for name in CANDIDATES:
        outcomes = Counter(row[name]["outcome"] for row in rows if row[name]["status"] == "completed")
        counts[name] = {"wins": outcomes["win"], "draws": outcomes["draw"], "losses": outcomes["loss"],
                        "failures": len(rows) - outcomes.total(),
                        "common_win_cost_sum": sum(row[name]["travel_cost"] for row in common)}
    order = sorted(CANDIDATES, key=lambda name: (-counts[name]["wins"], -counts[name]["draws"],
                                                counts[name]["common_win_cost_sum"], CANDIDATES.index(name)))
    return {"winner": order[0], "ranking": order, "counts": counts, "common_wins": len(common)}


def holdout_batch(world, case, selected):
    profiles = {"default_slip": ("default", .2, True), "selected_slip": (selected, .2, True),
                "selected_zero": (selected, 0, True), "control_slip": ("default", .2, False),
                "control_zero": ("default", 0, False)}
    measured, names = {}, {}
    for name, params in profiles.items():
        if params not in measured:
            measured[params] = name
            names[name] = game_run(world, case, *params)
        else:
            names[name] = {"same_run_as": measured[params]}
    return names


def game_result(row, profile):
    result = row[profile]
    return row[result["same_run_as"]] if "same_run_as" in result else result


def work(folder, stage, key):
    store = BatchStore(folder)
    manifest = store.load()
    official, _ = load_official()
    cases = {case["id"]: case for group in manifest["groups"].values() for case in group}
    world = official
    definition = {"id": "official", "track": "full"}
    if stage != "fixture" and key != "official":
        scenario_id = key.split("__")[0]
        definition = cases[scenario_id]
        world = scenario_world(official, definition)
    if stage == "search":
        value = search_batch(official, world, definition)
    elif stage == "fixture":
        value = fixtures()
    elif stage in ("capped", SUPPLEMENT_STAGE):
        _, algorithm, cap = key.split("__")
        allowed = MEMORY_CAPS if stage == "capped" else SUPPLEMENT_CAPS
        if definition["track"] != "compact" or algorithm not in MEMORY_ALGORITHMS or int(cap) not in allowed:
            raise ValueError("Invalid compact memory worker profile")
        value = run_case(world, algorithm, limits=Limits(2, int(cap), DEPTHS["compact"].get(algorithm)))
    elif stage == "tuning":
        value = {name: game_run(world, definition, name, .2, True) for name in CANDIDATES}
    elif stage == "holdout":
        value = holdout_batch(world, definition, store.get("selection", "training")["winner"])
    else:
        raise ValueError(f"Unknown CPU stage {stage}")
    store.save(stage, key, value)


def cpu_jobs(store, jobs, workers):
    def launch(job):
        stage, key = job
        if store.get(stage, key) is not None:
            return
        limit = PROFILE["watchdogs_seconds"].get("capped" if stage == SUPPLEMENT_STAGE else stage, 55)
        started = perf_counter()
        try:
            result = subprocess.run([sys.executable, "-B", "-m", "src.evaluation.batch_cpu",
                                     str(store.folder), stage, key], cwd=ROOT, capture_output=True,
                                    text=True, timeout=limit)
            if result.returncode != 0:
                store.save(stage, key, {"worker_failure": "worker_error", "returncode": result.returncode,
                                        "stderr": result.stderr[-3000:]})
        except subprocess.TimeoutExpired:
            store.save(stage, key, {"worker_failure": "worker_watchdog", "seconds": limit})
        print(f"CPU {stage}/{key} · {perf_counter() - started:.2f}s", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(launch, jobs))


def supplement_protocol(store):
    scenarios = [case["id"] for case in store.manifest["groups"]["compact"]]
    counts = {}
    for algorithm in MEMORY_ALGORITHMS:
        peaks = []
        for key in scenarios:
            original = store.get("capped", f"{key}__{algorithm}__{MEMORY_CAPS[0]}")
            if not original or "run" not in original or original["run"]["peak_bytes"] is None:
                raise ValueError(f"Original compact memory peak missing for {key}/{algorithm}")
            peaks.append(original["run"]["peak_bytes"])
        counts[algorithm] = {str(kib): sum(peak > kib * 1024 for peak in peaks) for kib in (4, 8, 16)}
    return {
        "scenarios": scenarios, "algorithms": list(MEMORY_ALGORITHMS), "cap_bytes": list(SUPPLEMENT_CAPS),
        "baseline_stage": "capped", "baseline_cap_bytes": MEMORY_CAPS[0],
        "historical_counts_above_candidate_KiB": counts,
        "rationale": "4 KiB targets tighter pressure, 8 KiB targets partial pressure, and 16 KiB is "
                     "omitted because it exceeded every peak in the original measured reference batch.",
        "search_seconds": 2, "max_depth": {"astar": None, "ids": DEPTHS["compact"]["ids"]},
        "expansion_limit": None, "worker_watchdog_seconds": PROFILE["watchdogs_seconds"]["capped"],
        "measurement": "Fresh-worker Python-traced search peak, using the original cooperative checkpoints",
    }


def run_memory_supplement(store, workers):
    protocol = supplement_protocol(store)
    saved = store.get(SUPPLEMENT_STAGE, "protocol")
    if saved is None:
        store.save(SUPPLEMENT_STAGE, "protocol", protocol)
    elif saved != protocol:
        raise ValueError("Supplemental memory protocol does not match frozen inputs")
    jobs = [(SUPPLEMENT_STAGE, f"{scenario}__{algorithm}__{cap}")
            for scenario in protocol["scenarios"] for algorithm in protocol["algorithms"] for cap in protocol["cap_bytes"]]
    cpu_jobs(store, jobs, workers)


def run_cpu(store, workers):
    groups = store.manifest["groups"]
    classical = [("search", "official"), ("fixture", "reference")]
    classical += [("search", case["id"]) for group in ("full", "compact") for case in groups[group]]
    training = [("tuning", case["id"]) for case in groups["train"]]
    # Interleave training and full-city searches while keeping the worker limit fixed.
    mixed = [job for pair in zip_longest(classical, training) for job in pair if job]
    cpu_jobs(store, mixed[:2 * len(training)], workers)
    rows = [store.get(*job) for job in training]
    if any("worker_failure" in row for row in rows):
        raise ValueError("A tuning worker failed; checkpoints retained. Cannot select weights.")
    selection = training_selection(rows)
    old = store.get("selection", "training")
    if old is None:
        store.save("selection", "training", selection)
    elif old != selection:
        raise ValueError("Frozen weight selection disagrees with training checkpoints")
    holdout = [("holdout", case["id"]) for case in groups["holdout"]]
    capped = [("capped", f"{case['id']}__{algorithm}__{limit}") for case in groups["compact"]
              for algorithm in ("astar", "ids") for limit in MEMORY_CAPS]
    cpu_jobs(store, holdout + mixed[2 * len(training):] + capped, workers)
    counts = Counter()
    for job in holdout:
        row = store.get(*job)
        if "worker_failure" not in row:
            counts.update(profile for profile in HOLDOUT[:3] if game_result(row, profile)["status"] == "completed")
    used = []
    for case in groups["reserve"]:
        if all(counts[profile] >= len(holdout) for profile in HOLDOUT[:3]):
            break
        job = ("holdout", case["id"])
        cpu_jobs(store, [job], workers)
        used.append(case["id"])
        row = store.get(*job)
        if "worker_failure" not in row:
            counts.update(profile for profile in HOLDOUT[:3] if game_result(row, profile)["status"] == "completed")
    store.save("selection", "holdout", {"primary": [key for _, key in holdout],
                                      "reserves_used": used, "completed_blocker_counts": dict(counts)})


if __name__ == "__main__":
    work(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
