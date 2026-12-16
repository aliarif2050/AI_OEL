"""Bounded adapters for the three delivery tools exposed to the model."""

from dataclasses import replace
import json
from math import isfinite

from src.planning.search import ALGORITHMS, Limits, PlanOptions, plan, replay
from src.simulation.episode import SimulationConfig, simulate as run_simulation
from src.world.model import TERRAINS


MAX_TURNS = 200
PLAN_SECONDS = 2
GAME_SECONDS = 30
MAX_ARGUMENT_CHARS = 2000

FIELDS = {
    "plan_route": {
        "algorithm": {"type": "string", "enum": list(ALGORITHMS)},
        "first_stop": {"type": "integer", "description": "Omit unless the user requests a specific first delivery."},
        "avoid_terrains": {"type": "array", "items": {"type": "string", "enum": list(TERRAINS)}},
        "max_cost": {"type": "integer", "minimum": 0, "description": "Inclusive travel-cost limit."},
        "use_tunnel": {"type": "boolean"},
        "use_wind": {"type": "boolean"},
    },
    "simulate": {
        "algorithm": {"type": "string", "enum": list(ALGORITHMS)},
        "seed": {"type": "integer", "description": "Default 0."},
        "max_turns": {"type": "integer", "minimum": 1, "maximum": MAX_TURNS, "description": "Default 200."},
        "slip_probability": {"type": "number", "minimum": 0, "maximum": 1, "description": "Default 0.2."},
    },
    "inspect_tunnel": {},
}
DESCRIPTIONS = {
    "plan_route": "Plan all deliveries. Default algorithm is astar. Omit unused constraints.",
    "simulate": "Play the blocker game. Default planner is astar. Supports only the listed settings.",
    "inspect_tunnel": "Read active tunnel endpoints, cost, directions and movement rules.",
}
REQUIRED = {"plan_route": ["algorithm"], "simulate": ["algorithm"], "inspect_tunnel": []}


class ArgumentError(ValueError):
    """A tool proposal failed validation."""


def tool_definitions():
    definitions = []
    for name, fields in FIELDS.items():
        definitions.append({"type": "function", "function": {
            "name": name, "description": DESCRIPTIONS[name],
            "parameters": {"type": "object", "properties": fields, "required": REQUIRED[name],
                           "additionalProperties": False},
        }})
    return definitions


def unique_fields(pairs):
    fields = {}
    for name, value in pairs:
        if name in fields:
            raise ArgumentError(f"Duplicate argument: {name}")
        fields[name] = value
    return fields


def invalid_constant(value):
    raise ArgumentError(f"Invalid JSON number: {value}")


def finite_float(value):
    number = float(value)
    if not isfinite(number):
        raise ArgumentError("JSON numbers must be finite")
    return number


def parse_arguments(raw):
    if not isinstance(raw, str) or len(raw) > MAX_ARGUMENT_CHARS:
        raise ArgumentError(f"Arguments must be JSON text up to {MAX_ARGUMENT_CHARS} characters")
    try:
        result = json.loads(raw, object_pairs_hook=unique_fields, parse_constant=invalid_constant,
                            parse_float=finite_float)
    except (json.JSONDecodeError, RecursionError) as error:
        raise ArgumentError("Arguments must be a valid JSON object") from error
    if type(result) is not dict:
        raise ArgumentError("Arguments must be a JSON object")
    return result


def validate(world, name, args, *, strict=True):
    if not isinstance(name, str) or name not in FIELDS:
        raise ArgumentError(f"Unknown tool: {name}")
    if type(args) is not dict or any(type(key) is not str for key in args):
        raise ArgumentError("Expected an argument object with string keys")
    extras = sorted(args.keys() - FIELDS[name].keys())
    if strict and extras:
        raise ArgumentError(f"Unsupported fields for {name}: {', '.join(extras)}")
    missing = sorted(set(REQUIRED[name]) - args.keys())
    if missing:
        raise ArgumentError(f"Missing required fields: {', '.join(missing)}")
    accepted = {key: value for key, value in args.items() if key in FIELDS[name]}
    types = {"integer": (int,), "number": (int, float), "string": (str,),
             "array": (list,), "boolean": (bool,)}
    for key, value in accepted.items():
        expected = FIELDS[name][key]["type"]
        if type(value) not in types[expected]:
            raise ArgumentError(f"{key} must be of JSON type {expected}")
    if "algorithm" in accepted and accepted["algorithm"] not in ALGORITHMS:
        raise ArgumentError(f"algorithm must be one of {', '.join(ALGORITHMS)}")
    if "max_turns" in accepted and not 1 <= accepted["max_turns"] <= MAX_TURNS:
        raise ArgumentError(f"max_turns must be 1 through {MAX_TURNS}")
    if "slip_probability" in accepted and not 0 <= accepted["slip_probability"] <= 1:
        raise ArgumentError("slip_probability must be finite and between 0 and 1")
    if "seed" in accepted and not -(2**63) <= accepted["seed"] < 2**63:
        raise ArgumentError("seed must fit in a signed 64-bit integer")
    if "avoid_terrains" in accepted:
        avoid = accepted["avoid_terrains"]
        if len(avoid) > len(TERRAINS) or any(type(terrain) is not str for terrain in avoid):
            raise ArgumentError("avoid_terrains must be a list of up to four terrain names")
        if strict and any(terrain not in TERRAINS for terrain in avoid):
            raise ArgumentError(f"Terrain must be one of {', '.join(TERRAINS)}")
    if strict and "first_stop" in accepted and not 1 <= accepted["first_stop"] <= len(world.stops):
        raise ArgumentError(f"first_stop must be 1 through {len(world.stops)}")
    if strict and "max_cost" in accepted and accepted["max_cost"] < 0:
        raise ArgumentError("max_cost must be nonnegative")
    return accepted, extras


def delivered_ids(mask, world):
    return [i for i in range(1, len(world.stops) + 1) if mask & (1 << (i - 1))]


def plan_route(world, algorithm, *, first_stop=None, avoid_terrains=(), max_cost=None,
               use_tunnel=None, use_wind=None, seconds=PLAN_SECONDS):
    settings = replace(world.settings,
                       tunnel_enabled=world.settings.tunnel_enabled if use_tunnel is None else use_tunnel,
                       wind_enabled=world.settings.wind_enabled if use_wind is None else use_wind)
    active = world if settings == world.settings else replace(world, settings=settings)
    options = PlanOptions(first_stop, tuple(avoid_terrains), max_cost)
    result = plan(active, algorithm, options=options, limits=Limits(seconds), measure_memory=False)
    actions = [step.action for step in result.route]
    stops = []
    if result.cost is not None or result.status == "solved":
        route, end, cost = replay(active, result.start, actions, options)
        if (route, end[1], cost, len(route)) != (result.route, active.goal_mask, result.cost, result.actions):
            raise AssertionError("Plan failed independent replay")
        previous_mask = result.start[1]
        for step in route:
            stops.extend(delivered_ids(step.state[1] & ~previous_mask, active))
            previous_mask = step.state[1]
        if result.status == "solved" and (
            (max_cost is not None and cost > max_cost) or (first_stop is not None and stops[0] != first_stop)
        ):
            raise AssertionError("Solved route failed its budget or delivery order")
    return {"status": result.status, "algorithm": algorithm, "route_cost": result.cost,
            "action_count": result.actions, "delivered_stops": stops,
            "constraints_satisfied": result.status == "solved",
            "tunnel_enabled": settings.tunnel_enabled, "wind_enabled": settings.wind_enabled,
            "fragile_enabled": settings.fragile_enabled, "route_actions": actions,
            "expanded": result.expanded, "generated": result.generated,
            "elapsed_seconds": result.elapsed_seconds, "message": result.message}


def simulate(world, algorithm, *, seed=0, max_turns=MAX_TURNS, slip_probability=.2,
             seconds=GAME_SECONDS):
    config = SimulationConfig(planner=algorithm, seed=seed, player_turns=max_turns,
                              slip_probability=slip_probability, game_seconds=seconds,
                              planner_limits=Limits(PLAN_SECONDS))
    result = run_simulation(world, config)
    return {"status": result["status"], "outcome": result["outcome"], "algorithm": algorithm,
            "seed": seed, "max_turns": max_turns, "slip_probability": slip_probability,
            "delivered_stops": delivered_ids(result["delivered_mask"], world),
            "travel_cost": result["travel_cost"], "turns": result["player_turns"],
            "slips": result["slips"], "replans": result["replans"],
            "interference_count": result["interference_count"],
            "elapsed_seconds": result["elapsed_seconds"], "message": result["message"]}


def inspect_tunnel(world):
    ends = world.endpoints
    moves = [] if ends is None else [(origin, move) for origin in ends
                                    for move in world.moves[origin] if move.action == "teleport"]
    return {"status": "inspected", "enabled": world.settings.tunnel_enabled,
            "endpoints": ends, "teleport_cost": moves[0][1].base_cost if moves else None,
            "directions": [{"from": origin, "to": move.landing} for origin, move in moves],
            "rules": "Explicit one-turn teleport from an endpoint to an open exit. Walking onto an endpoint "
                     "does not teleport. Teleport bypasses slip and wind." if moves else "Teleport unavailable."}


def invoke_tool(world, name, accepted, *, seconds):
    """Invoke an adapter with arguments already checked by validate."""
    if name == "plan_route":
        return plan_route(world, **accepted, seconds=min(seconds, PLAN_SECONDS))
    if name == "simulate":
        return simulate(world, **accepted, seconds=min(seconds, GAME_SECONDS))
    return inspect_tunnel(world)


def execute_tool(world, name, args, *, strict=True, seconds=GAME_SECONDS):
    """Apply the safety checks in both modes before invoking a read-only adapter."""
    accepted, extras = validate(world, name, args, strict=strict)
    observation = invoke_tool(world, name, accepted, seconds=seconds)
    return {"arguments": accepted, "ignored_fields": extras, "observation": observation}
