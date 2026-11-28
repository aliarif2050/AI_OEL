"""Execute complete deliveries with slips, a moving blocker and event records."""

from collections import Counter, deque
from dataclasses import asdict, dataclass
from math import isfinite
from random import Random
from time import perf_counter

from src.adversarial.game import BLOCKER_WEIGHTS, DeliveryGame, GameState, Weights, manhattan, outcome
from src.adversarial.search import search
from src.planning.search import Limits, PlanOptions, checked_request, plan
from src.world.model import CARDINAL, Transition


@dataclass(frozen=True)
class SimulationConfig:
    seed: int = 0
    slip_probability: float = 0.20
    blocker: bool = True
    player_depth: int = 3
    rival_depth: int = 5
    player_turns: int = 200
    game_seconds: float = 30
    search_seconds: float = 5
    planner: str = "astar"
    planner_limits: Limits = Limits()
    options: PlanOptions = PlanOptions()
    player_weights: Weights = Weights()
    protection: str = "essential"


def resolve_slip(game, state, expected, rival, probability, slip_draw, direction_draw):
    """Execute a perpendicular ordinary walk using the shared world rules."""
    directions = tuple(action for action, _ in CARDINAL)
    if expected.action in ("wait", "teleport") or slip_draw >= probability:
        return expected, False, expected.action
    intended = "east" if expected.action == "ride_wind" else expected.action
    index = directions.index(intended)
    slipped = directions[(index + (-1 if direction_draw < 0.5 else 1)) % 4]
    for step in game.player_moves(state, rival):
        if step.action == slipped:
            return step, True, slipped
    # Blocked, occupied, out-of-bounds and forbidden terrain all fail the attempt.
    return Transition(slipped, state, 1, ()), True, slipped


def by_action(steps):
    return {step.action: step for step in steps}


def simulate(world, config=SimulationConfig(), *, start=None, rival_spawn=None):
    started = perf_counter()
    log = []
    counts = {reason: 0 for reason in ("initial", "slip", "rival", "tactical_deviation", "other")}
    state = (world.start, 0)
    rival = None
    cost = turn = slips = mismatches = 0
    tactical_visits = Counter()
    replan_seconds = 0.0
    route = deque()
    final_outcome = None
    message = ""
    failed_replans = 0
    interference_count = 0
    game = None

    def event(kind, **details):
        log.append(dict(kind=kind, turn=turn, player=state[0], rival=rival,
                        delivered_mask=state[1], cumulative_cost=cost, **details))

    def time_left():
        return deadline - perf_counter()

    def replan(reason):
        nonlocal replan_seconds, failed_replans
        counts[reason] += 1
        route.clear()
        limits = config.planner_limits
        seconds = max(0.0, time_left())
        if limits.max_seconds is not None:
            seconds = min(seconds, limits.max_seconds)
        try:
            result = plan(world, config.planner, start=state, options=config.options,
                          limits=Limits(seconds, limits.max_bytes, limits.max_depth),
                          measure_memory=False)
        except MemoryError:
            failed_replans += 1
            event("replan", reason=reason, status="memory_failure")
            return "memory_failure"
        except (RuntimeError, KeyError, IndexError) as error:
            failed_replans += 1
            event("replan", reason=reason, status="infrastructure_failure", message=str(error))
            return "infrastructure_failure"
        replan_seconds += result.elapsed_seconds
        event("replan", reason=reason, status=result.status, elapsed_seconds=result.elapsed_seconds,
              planned_actions=result.actions, planned_cost=result.cost, message=result.message)
        if result.status == "solved":
            route.extend(result.route)
            return None
        failed_replans += 1
        if result.status == "timeout":
            return "simulation_timeout" if time_left() <= 0 else "search_timeout"
        if result.status == "memory_limit":
            return "memory_failure"
        return "invalid_configuration" if result.status == "invalid_input" else "planning_failure"

    def tactical(player_turn, root_preference=()):
        weights = config.player_weights if player_turn else BLOCKER_WEIGHTS
        root = GameState(state[0], rival, state[1], player_turn, config.player_turns - turn
                         + int(player_turn))
        depth = config.player_depth if player_turn else config.rival_depth
        use_revisit_penalty = False
        if player_turn:
            tactical_visits[state] += 1
            # Allow ordinary tactical decisions before treating a repeated position as stagnation.
            use_revisit_penalty = tactical_visits[state] >= 3
        rules = game.encounter(state[0], weights, player_visits=tactical_visits if use_revisit_penalty else None)
        result = search(root, depth, *rules,
                        deadline=min(deadline, perf_counter() + config.search_seconds),
                        root_preference=root_preference)
        event("tactical", side="player" if player_turn else "rival", depth=depth,
              revisit_penalty=use_revisit_penalty, **asdict(result))
        return result

    def record_interference(planned, occupied, selected):
        nonlocal interference_count
        interference_count += 1
        event("interference", action=planned.action, unoccupied_landing=planned.state[0],
              occupied_landing=occupied.state[0] if occupied else None,
              effect="redirected" if occupied else "removed", tactical_action=selected.action,
              tactical_landing=selected.state[0], tactical_cost=selected.cost)

    try:
        if (type(config.seed) is not int or type(config.blocker) is not bool
                or not 0 <= config.slip_probability <= 1
                or any(type(value) is not int or value < 1
                       for value in (config.player_depth, config.rival_depth, config.player_turns))
                or any(not isfinite(value) or value < 0
                       for value in (config.game_seconds, config.search_seconds))):
            raise ValueError("Invalid seed, blocker switch, slip probability, depth, turn cap or time limit")
        if config.options.max_cost is not None:
            raise ValueError("Simulation supports terrain and delivery-order restrictions")
        state, _ = checked_request(world, start, config.options, config.planner_limits,
                                   config.planner, "custom", 2)
        deadline = started + config.game_seconds
        game = DeliveryGame(world, config.options, protection=config.protection)
        game.encounter(state[0], config.player_weights)
        if config.blocker:
            rival = game.spawn(state[0]) if rival_spawn is None else rival_spawn
            if rival == state[0] or rival not in game.rival_cells:
                raise ValueError("Blocker spawn overlaps the player or is outside the legal rival graph")
        elif rival_spawn is not None:
            raise ValueError("A custom rival spawn requires an enabled blocker")
    except (ValueError, TypeError, OverflowError) as error:
        status, message = "invalid_configuration", str(error)
    except MemoryError:
        status = "memory_failure"
    else:
        event("start")
        random = Random(config.seed)
        try:
            status = replan("initial")
            if status is None:
                final_outcome = outcome(world.goal_mask, state[1], config.player_turns)
            while status is None and final_outcome is None:
                if time_left() <= 0:
                    status = "simulation_timeout"
                    break
                turn += 1
                # Draw twice every turn so paired policies share turn-indexed randomness.
                slip_draw, direction_draw = random.random(), random.random()
                legal = by_action(game.player_actions(state, rival))
                if not route:
                    status = replan("other")
                    if status is not None:
                        break
                planned = route[0]
                occupied = legal.get(planned.action)
                obstructed = occupied != planned
                if obstructed:
                    status = replan("rival")
                    if status is not None:
                        break
                candidate = route[0]
                expected = legal.get(candidate.action)
                encountered = rival is not None and (
                    manhattan(state[0], rival) <= 4 or obstructed or candidate != expected
                )
                if encountered:
                    remaining = game.heuristic.value(state)
                    preferred = [step.action for step in legal.values()
                                 if game.heuristic.value(step.state) < remaining]
                    if candidate == expected:
                        # Follow the legal plan first among equally good progress moves.
                        if candidate.action in preferred:
                            preferred.remove(candidate.action)
                            preferred.insert(0, candidate.action)
                        else:
                            preferred.append(candidate.action)
                    decision = tactical(True, preferred)
                    if decision.status != "solved":
                        status = ("simulation_timeout" if decision.status == "search_timeout"
                                  and time_left() <= 0 else decision.status)
                        break
                    expected = legal[decision.action]
                if obstructed:
                    record_interference(planned, occupied, expected)
                if candidate != planned and candidate != legal.get(candidate.action):
                    record_interference(candidate, legal.get(candidate.action), expected)

                before = state
                actual, slipped, actual_action = resolve_slip(
                    game, state, expected, rival, config.slip_probability, slip_draw, direction_draw
                )
                state = actual.state
                cost += actual.cost
                slips += slipped
                mismatches += actual.state[0] != expected.state[0]
                event("player", origin=before[0], planned_action=candidate.action,
                      planned_landing=candidate.state[0],
                      intended_action=expected.action, actual_action=actual_action,
                      expected_landing=expected.state[0], actual_landing=state[0],
                      expected_entered=expected.entered, entered=actual.entered,
                      expected_delivered_mask=expected.state[1],
                      expected_cost=expected.cost, action_cost=actual.cost, slip=slipped)
                if slipped:
                    # Includes failed slips and final-delivery slips. One invocation per slip.
                    status = replan("slip")
                elif actual == candidate:
                    route.popleft()
                elif (state != before
                      and outcome(world.goal_mask, state[1], config.player_turns - turn) is None):
                    # An unchanged wait leaves the route reusable. Recheck it after the rival moves.
                    status = replan("tactical_deviation")

                if status is not None:
                    break
                final_outcome = outcome(world.goal_mask, state[1], config.player_turns - turn)
                if final_outcome is None and rival is not None:
                    origin = rival
                    if manhattan(state[0], rival) <= 4:
                        decision = tactical(False)
                        if decision.status != "solved":
                            status = ("simulation_timeout" if decision.status == "search_timeout"
                                      and time_left() <= 0 else decision.status)
                            break
                        action = decision.action
                        rival = dict(game.rival_steps(rival, state[0])).get(action, rival)
                        policy = "alpha_beta"
                    else:
                        target = route[0].state[0] if route else state[0]
                        action, rival = game.guard(rival, state[0], target)
                        policy = "guard"
                    event("rival", origin=origin, action=action, policy=policy)
        except MemoryError:
            status = "memory_failure"
        except (RuntimeError, KeyError, IndexError) as error:
            status, message = "infrastructure_failure", str(error)
    status = status or "completed"
    return {
        "configuration": asdict(config), "twists": asdict(world.settings),
        "effective_tunnel_endpoints": world.endpoints, "status": status, "message": message,
        "outcome": final_outcome, "player_turns": sum(item["kind"] == "player" for item in log),
        "player": state[0], "rival": rival, "delivered_mask": state[1],
        "delivered": state[1].bit_count(), "total_parcels": len(world.stops), "travel_cost": cost,
        "slips": slips, "movement_mismatches": mismatches, "replans": counts,
        "replan_seconds": replan_seconds, "failed_replans": failed_replans,
        "interference_count": interference_count, "elapsed_seconds": perf_counter() - started,
        "protected_cells": sorted(game.protected) if game else [],
        "tree_witness_turns": game.tree_witness_turns if game else None, "events": log,
    }
