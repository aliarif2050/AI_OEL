"""Reproducible Phase 3 comparisons and pilot scenarios."""

from dataclasses import asdict, replace
import platform
from time import perf_counter

import numpy as np

from src.adversarial.game import BLOCKER_WEIGHTS, DeliveryGame, GameState, WEIGHT_CANDIDATES
from src.adversarial.search import METHODS, search
from src.simulation.episode import SimulationConfig, simulate
from src.world.model import TwistSettings, World


def wind_fixture():
    grid = np.zeros((5, 7), dtype=int)
    grid[2, 2] = 1
    return World(grid, (1, 3, 5, 8), (2, 1), ((2, 4),),
                 TwistSettings(tunnel_enabled=False, fragile_enabled=False))


def compare_root(game, root, seconds, weights):
    started = perf_counter()
    deadline = started + seconds
    rules = game.encounter(root.player, weights)
    rows = []
    for depth in range(2, 6):
        runs = {method: asdict(search(root, depth, *rules, method=method, deadline=deadline))
                for method in METHODS}
        baseline = runs["minimax"]
        solved = all(run["status"] == "solved" for run in runs.values())
        for run in runs.values():
            if baseline["status"] == run["status"] == "solved":
                run["optimal_action_verified"] = (
                    run["action"] in baseline["root_action_values"]
                    and baseline["root_action_values"][run["action"]] == baseline["value"]
                )
                run["pruning_percent"] = 100 * (1 - run["visited"] / baseline["visited"])
            else:
                run["optimal_action_verified"] = run["pruning_percent"] = None
        rows.append({
            "depth": depth, "runs": runs,
            "root_values_agree": (all(run["value"] == baseline["value"] for run in runs.values())
                                  if solved else None),
        })
    return {"root": asdict(root), "rows": rows, "elapsed_seconds": perf_counter() - started,
            "weights": weights, "seconds_per_root": seconds}


def pruning_pilot(world, seconds=5):
    game = DeliveryGame(world)
    spawn = game.spawn(world.start)
    return [
        {"name": "official_max", **compare_root(
            game, GameState(world.start, spawn, 0, True, 200), seconds, WEIGHT_CANDIDATES["default"]
        )},
        {"name": "official_min", **compare_root(
            game, GameState(world.start, spawn, 0, False, 199), seconds, BLOCKER_WEIGHTS
        )},
    ]


def game_metrics(result):
    turns = result["player_turns"]
    replans = sum(result["replans"].values()) - result["replans"]["initial"]
    tactical = [event for event in result["events"] if event["kind"] == "tactical"]
    waits = streak = longest_streak = 0
    for event in result["events"]:
        if event["kind"] == "player":
            waiting = event["intended_action"] == "wait"
            waits += waiting
            streak = streak + 1 if waiting else 0
            longest_streak = max(longest_streak, streak)
    return {
        "replans_after_initial": replans,
        "replans_per_player_turn": replans / turns if turns else 0,
        "slip_replans_per_player_turn": result["replans"]["slip"] / turns if turns else 0,
        "waits": waits,
        "longest_wait_streak": longest_streak,
        "tactical_calls": len(tactical),
        "tactical_seconds": sum(event["elapsed_seconds"] for event in tactical),
        "rival_tactical_seconds": sum(event["elapsed_seconds"] for event in tactical
                                      if event["side"] == "rival"),
        "ordering_seconds": sum(event["ordering_seconds"] for event in tactical),
    }


def pilot_games(world, config):
    base = replace(config, blocker=True, player_weights=WEIGHT_CANDIDATES["default"],
                   protection="essential")
    cases = [
        ("control_no_slip", world, replace(base, blocker=False, slip_probability=0), None),
        ("control_slip", world, replace(base, blocker=False, slip_probability=.20), None),
        ("blocker_no_slip", world, replace(base, slip_probability=0), None),
        ("blocker_slip", world, replace(base, slip_probability=.20), None),
        ("tree_blocker_no_slip", world, replace(base, protection="tree", slip_probability=0), None),
        ("mobility_slip", world, replace(base, slip_probability=.20,
                                        player_weights=WEIGHT_CANDIDATES["mobility"]), None),
        ("cost_slip", world, replace(base, slip_probability=.20,
                                    player_weights=WEIGHT_CANDIDATES["cost"]), None),
    ]
    fixture = wind_fixture()
    fixture_config = replace(base, slip_probability=0, planner="astar", options=SimulationConfig().options)
    cases.extend([
        ("wind_control", fixture, replace(fixture_config, blocker=False), None),
        ("wind_blocker", fixture, fixture_config, (2, 3)),
    ])
    games = {}
    for name, scenario, settings, spawn in cases:
        result = simulate(scenario, settings, rival_spawn=spawn)
        games[name] = {**result, "metrics": game_metrics(result)}

    pairs = []
    for baseline, treatment in (
        ("control_no_slip", "control_slip"), ("blocker_no_slip", "blocker_slip"),
        ("control_no_slip", "blocker_no_slip"), ("control_slip", "blocker_slip"),
        ("wind_control", "wind_blocker"),
    ):
        a, b = games[baseline], games[treatment]
        comparable = a["status"] == b["status"] == "completed" and a["outcome"] == b["outcome"] == "win"
        pairs.append({"baseline": baseline, "treatment": treatment,
                      "completed_delivery_cost_delta": b["travel_cost"] - a["travel_cost"]
                      if comparable else None})
    return {"python": platform.python_version(), "numpy": np.__version__,
            "platform": platform.platform(), "games": games, "pairs": pairs,
            "wind_fixture": {"grid": fixture.board, "start": fixture.start, "stops": fixture.stops,
                             "costs": fixture.costs, "blocker_spawn": (2, 3)}}
