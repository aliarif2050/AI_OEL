"""Frozen Phase 6A city generation and request oracles."""

from dataclasses import asdict, replace
from hashlib import sha256
from random import Random

import numpy as np

from src.adversarial.game import BLOCKER_WEIGHTS, DeliveryGame, WEIGHT_CANDIDATES
from src.dispatcher.benchmark import TUNNEL, game, route
from src.world.model import World


N = 30
RESERVE = 10
SCHEMA = "phase6a-1"
CANDIDATES = ("default", "mobility", "cost")
DEPTHS = {"full": {"dls": 30, "ids": 36}, "compact": {"dls": 18, "ids": 24}}
MEMORY_CAPS = (512 * 1024, 2 * 1024**2)
PROFILE = {
    "scenarios_per_group": N, "holdout_reserve": RESERVE, "search_seconds": 2,
    "depths": DEPTHS, "memory_caps_bytes": MEMORY_CAPS, "adversarial_seconds_per_root": 5,
    "game_seconds": 30, "game_turns": 200, "player_depth": 3, "rival_depth": 5,
    "tactical_seconds": 5, "slip_probabilities": [0, .2], "protection": "essential",
    "weight_order": list(CANDIDATES), "player_weights": {k: list(v) for k, v in WEIGHT_CANDIDATES.items()},
    "rival_weights": list(BLOCKER_WEIGHTS), "weighted_astar": [1.5, 2, 3],
    "watchdogs_seconds": {"search": 55, "tuning": 105, "holdout": 165, "capped": 12},
    "statistics": "Student t and Wilson 95%; scenario is the independent unit",
}


def seed_for(ids, label, index):
    canonical = "|".join(sorted(cms.strip().upper() for cms in ids))
    return int.from_bytes(sha256(f"{canonical}|phase6a-{label}|{index}".encode()).digest()[:8], "big")


def fingerprint(world):
    return world.board, world.start, tuple(sorted(world.stops))


def scenario_world(official, definition):
    if definition["id"] == "official":
        return official
    grid = official.grid if definition["track"] == "full" else np.asarray(definition["grid"], dtype=int)
    return World(grid, official.costs, definition["depot"], tuple(definition["stops"]), official.settings)


def propose(official, group, rng):
    if group != "compact":
        depot, *stops = rng.sample(sorted(official.component), 6)
        return replace(official, start=depot, stops=tuple(stops)), None
    rows, cols = (rng.randint(4, 5) for _ in range(2))
    r, c = rng.randrange(official.grid.shape[0] - rows + 1), rng.randrange(official.grid.shape[1] - cols + 1)
    grid = official.grid[r:r + rows, c:c + cols]
    cells = [(i, j) for i in range(rows) for j in range(cols) if grid[i, j] >= 0]
    quantity = rng.randint(2, 3)
    if len(cells) < quantity + 3:
        raise ValueError("Too few traversable crop cells")
    depot, *stops = rng.sample(cells, quantity + 1)
    world = World(grid, official.costs, depot, tuple(stops), official.settings)
    if len(world.component) != len(cells):
        raise ValueError("Crop contains a disconnected traversable cell")
    return world, [r, c, rows, cols]


def generate(official, ids, requests=N, reserve=RESERVE):
    groups, rejected = {}, []
    seen = {fingerprint(official)}
    for group, count in (("full", requests), ("compact", requests), ("train", requests),
                         ("holdout", requests), ("reserve", reserve)):
        cases = groups[group] = []
        for attempt in range(5000):
            if len(cases) == count:
                break
            seed = seed_for(ids, group, attempt)
            try:
                world, crop = propose(official, group, Random(seed))
                key = fingerprint(world)
                if key in seen:
                    raise ValueError("Duplicate physical world")
                blocker = DeliveryGame(world)
                witness = blocker.tree_witness_turns
                if witness > PROFILE["game_turns"]:
                    raise ValueError("Cardinal witness exceeds episode turn cap")
                spawn = blocker.spawn(world.start)
            except ValueError as error:
                rejected.append({"group": group, "attempt": attempt, "seed": seed, "reason": str(error)})
                continue
            seen.add(key)
            cases.append({
                "id": f"{group}_{len(cases):02}", "track": "compact" if group == "compact" else "full",
                "seed": seed, "episode_seed": seed_for(ids, f"{group}-slip", attempt), "attempt": attempt,
                "depot": world.start, "stops": world.stops, "spawn": spawn, "cardinal_witness": witness,
                "crop": crop, "grid": world.board if crop else None,
            })
        if len(cases) != count:
            raise RuntimeError(f"Generated {len(cases)}/{count} valid {group} worlds")
    return groups, rejected


def request_oracles(groups, ids):
    result = []
    for index, definition in enumerate(groups["full"]):
        rng = Random(seed_for(ids, "requests", index))
        stop = rng.randint(1, 5)
        episode_seed = rng.randrange(100, 10000)
        variants = [
            (f"Use UCS and make stop {stop} the first delivery.", [route(algorithm="ucs", first_stop=stop)], 5, "completed"),
            ("Plan my deliveries with BFS and do not use the tunnel.", [route(algorithm="bfs", use_tunnel=False)], 5, "completed"),
            ("With A*, avoid mud on every delivery.", [route(avoid_terrains=["mud"])], 5, "completed"),
            (f"Simulate A* with seed {episode_seed}, 20 turns maximum and no slips.",
             [game(seed=episode_seed, max_turns=20, slip_probability=0)], 5, "completed"),
            ("Inspect the active tunnel. Give its endpoints and travel charge.", [TUNNEL], 5, "completed"),
            ("Use UCS to plan the deliveries within 10 travel-cost units.", [route(algorithm="ucs", max_cost=10)], 5, "completed"),
            ("Deliver to the library first.", [], 10, "clarification"),
            ("Simulate the blocker game with A* under a hard travel budget of 50.", [], 18, "unsupported"),
            (f"Deliver stop {stop + 50} first using A*.", [], 17, "invalid_request"),
            ("First inspect the tunnel, then plan using A* with the tunnel disabled and wind disabled.",
             [TUNNEL, route(use_tunnel=False, use_wind=False)], 5, "completed"),
        ]
        text, expected, scoring, status = variants[index % len(variants)]
        result.append({"scenario": definition["id"], "text": text, "tools": expected,
                       "scoring_reference": scoring, "status": status})
    return result


def scenario_manifest(official, ids):
    groups, rejected = generate(official, ids)
    return {"schema": SCHEMA, "profile": PROFILE, "groups": groups, "rejected": rejected,
            "official": {"id": "official", "grid": official.board, "depot": official.start,
                         "stops": official.stops, "costs": official.costs, "twists": asdict(official.settings)},
            "request_oracles": request_oracles(groups, ids)}
