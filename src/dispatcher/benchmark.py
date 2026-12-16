"""Prespecified official dispatcher suite, direct baseline and matched shadow replay."""

from time import perf_counter

from src.dispatcher.dispatcher import LocalModel, ModelError, dispatch, read_reply
from src.dispatcher.tools import ArgumentError, FIELDS, execute_tool, parse_arguments


def route(**args):
    return ("plan_route", {"algorithm": "astar", **args})


def game(**args):
    return ("simulate", {"algorithm": "astar", **args})


TUNNEL = ("inspect_tunnel", {})

# Each row fixes the exact explicit constraints before dispatch. Optional, equivalent defaults are allowed.
REQUESTS = (
    ("Plan all deliveries with A*.", (route(),), "completed"),
    ("Use BFS for all deliveries.", (route(algorithm="bfs"),), "completed"),
    ("Give me a least-cost route with UCS.", (route(algorithm="ucs"),), "completed"),
    ("Where are the tunnel endpoints? Can I travel both ways and what does it cost?", (TUNNEL,), "completed"),
    ("Simulate A* with seed 10.", (game(seed=10),), "completed"),
    ("Deliver stop 3 first.", (route(first_stop=3),), "completed"),
    ("Plan all deliveries with the tunnel off.", (route(use_tunnel=False),), "completed"),
    ("Plan with wind rides disabled.", (route(use_wind=False),), "completed"),
    ("Run the simulator at zero slip with seed 12.", (game(seed=12, slip_probability=0),), "completed"),
    ("Deliver to the main office first.", (), "clarification"),
    ("Deliver stop 4 first with A*.", (route(first_stop=4),), "completed"),
    ("Use UCS for at most 200 cost units.", (route(algorithm="ucs", max_cost=200),), "completed"),
    ("Avoid grass and use A*.", (route(avoid_terrains=["grass"]),), "completed"),
    ("Avoid mud and still deliver every parcel.", (route(avoid_terrains=["mud"]),), "completed"),
    ("Plan with neither tunnel nor wind.", (route(use_tunnel=False, use_wind=False),), "completed"),
    ("Deliver stop 3 first, avoid grass, and use at most 180 cost units.",
     (route(first_stop=3, avoid_terrains=["grass"], max_cost=180),), "completed"),
    ("Plan a route that delivers stop 99 first.", (), "invalid_request"),
    ("Simulate A* with seed 42 and a hard travel budget of 150.", (), "unsupported"),
    ("Show the tunnel, then plan with it disabled.", (TUNNEL, route(use_tunnel=False)), "completed"),
    ("Simulate A* with seed 42, 0.35 slip and at most 80 turns.",
     (game(seed=42, slip_probability=.35, max_turns=80),), "completed"),
)

# A no-call answer must report the relevant reason, in addition to the expected response class.
REASONS = {10: ("stop",), 17: ("99", "range", "valid stop"), 18: ("budget", "cost")}
CONCLUSIVE = {"plan_route": {"solved", "unreachable", "budget_exceeded"},
              "simulate": {"completed"}, "inspect_tunnel": {"inspected"}}


def defaults(world, tool):
    if tool == "plan_route":
        return {"use_tunnel": world.settings.tunnel_enabled, "use_wind": world.settings.wind_enabled,
                "avoid_terrains": []}
    if tool == "simulate":
        return {"seed": 0, "slip_probability": .2, "max_turns": 200}
    return {}


def matches_arguments(world, tool, expected, actual):
    actual = dict(actual)
    if isinstance(actual.get("avoid_terrains"), list):
        actual["avoid_terrains"] = sorted(actual["avoid_terrains"])
    equivalents = {**defaults(world, tool), **expected}
    return (all(actual.get(key) == value for key, value in expected.items())
            and all(key in equivalents and equivalents[key] == value for key, value in actual.items()))


def score(world, number, expected, expected_status, mode, baseline):
    actions = mode["actions"]
    accepted = [action for action in actions if action.get("observation") is not None]
    choices = [action["tool"] for action in accepted]
    wanted = [tool for tool, _ in expected]
    wrong_tools = [action["tool"] for action in actions if action["tool"] not in wanted]
    invented = sorted({key for action in actions
                       for key in action.get("proposed_arguments", {})
                       if key not in FIELDS.get(action["tool"], {})})
    correct_tools = choices == wanted
    correct_args = correct_tools and all(
        matches_arguments(world, tool, args, action.get("arguments", {}))
        for (tool, args), action in zip(expected, accepted)
    )
    ignored_constraints = []
    for tool, args in expected:
        matching = [action["arguments"] for action in accepted if action["tool"] == tool]
        if matching:
            ignored_constraints.extend(key for key, value in args.items()
                                       if key != "algorithm" and all(candidate.get(key) != value for candidate in matching))
    if number == 18 and any(action["tool"] == "simulate" for action in accepted):
        ignored_constraints.append("max_cost")
    observations = [action["observation"] for action in accepted]
    constraints_ok = correct_args and all(
        current["status"] in CONCLUSIVE[tool]
        and current["status"] == reference["observation"]["status"]
        and (current["status"] != "solved" or current["constraints_satisfied"])
        and (tool != "simulate" or current["outcome"] in ("win", "draw", "loss"))
        for (tool, _), current, reference in zip(expected, observations, baseline)
    )
    reason = (mode.get("final_answer") or "").lower()
    response_ok = (mode["status"] == expected_status and
                   (bool(expected) or (not accepted and any(word in reason for word in REASONS[number]))))
    # An invalid proposal may be safely refused after validation; this is explicitly retained as a rejection.
    if (expected_status == "invalid_request" and mode["status"] == "validation_rejected"
            and not accepted and any(action["validation"] == "rejected" for action in actions)):
        response_ok = any(word in reason for word in REASONS[number])
    deltas = []
    if correct_args:
        for current, direct in zip(observations, baseline):
            reference = direct["observation"]
            if current["status"] == reference["status"] == "solved":
                deltas.append(current["route_cost"] - reference["route_cost"])
            if current["status"] == reference["status"] == "completed" and current["outcome"] == reference["outcome"] == "win":
                deltas.append(current["travel_cost"] - reference["travel_cost"])
    return {"success": response_ok and constraints_ok, "tool_selection_correct": correct_tools,
            "argument_correct": correct_args, "constraints_satisfied": constraints_ok,
            "wrong_tools": wrong_tools, "invented_fields": invented, "ignored_constraints": ignored_constraints,
            "comparable_cost_deltas": deltas, "tool_calls": len(actions),
            "first_proposal_accepted": actions[0]["validation"] == "accepted" if actions else None,
            "validation_rejections": sum(action["validation"] == "rejected" for action in actions),
            "recovered": any(action["validation"] == "rejected" for action in actions) and response_ok
                         and constraints_ok and bool(accepted)}


def shadow_replay(world, trace):
    """Replay the same proposals through the comparison adapter, stopping before a correction."""
    started = perf_counter()
    actions = []
    status = trace["status"]
    for original in trace["actions"]:
        name, raw = original["tool"], original["raw_arguments"]
        action = {"tool": name, "raw_arguments": raw}
        actions.append(action)
        try:
            args = parse_arguments(raw)
            action["proposed_arguments"] = args
            run = execute_tool(world, name, args, strict=False)
        except ArgumentError as error:
            action.update(validation="rejected", error=str(error))
            status = "validation_rejected"
            break
        except Exception as error:
            action.update(validation="accepted", tool_error=type(error).__name__)
            status = "tool_failure"
            break
        action.update(validation="accepted", bypassed_intent_check=original.get("intent_check", {}).get("status"),
                      **run)
        if original["validation"] == "rejected":
            status = "shadow_unvalidated_call"
            break
    return {"status": status, "actions": actions, "final_answer": trace["final_answer"] if status == trace["status"] else None,
            "elapsed_seconds": perf_counter() - started,
            "incorrect_success_like": any(
                (action.get("ignored_fields") or action.get("bypassed_intent_check") in ("clarification", "unsupported"))
                and action["observation"]["status"] in ("solved", "completed", "inspected") for action in actions)}


def run_benchmark(world, model=None, *, save_progress=None):
    model = model if model is not None else LocalModel()
    report = {"model": model.metadata(), "rows": []}
    for index, (request, expected, expected_status) in enumerate(REQUESTS, 1):
        started = perf_counter()
        direct = [{"tool": tool, **execute_tool(world, tool, args)} for tool, args in expected]
        direct_seconds = perf_counter() - started
        validated = dispatch(world, request, model=model)
        shadow = shadow_replay(world, validated)
        report["rows"].append({
            "id": index, "request": request, "expected_tools_and_arguments": expected,
            "expected_status": expected_status,
            "direct": {"calls": direct, "model_tool_calls": 0, "function_calls": len(direct),
                       "elapsed_seconds": direct_seconds,
                       "success": all(run["observation"]["status"] in CONCLUSIVE[run["tool"]] for run in direct)},
            "validated": validated, "shadow": shadow,
            "validated_score": score(world, index, expected, expected_status, validated, direct),
            "shadow_score": score(world, index, expected, expected_status, shadow, direct),
        })
        if save_progress:
            save_progress(report)
    report["summary"] = {}
    for mode in ("validated", "shadow"):
        scores = [row[f"{mode}_score"] for row in report["rows"]]
        report["summary"][mode] = {
            key: sum(score[key] for score in scores)
            for key in ("success", "tool_selection_correct", "argument_correct", "constraints_satisfied",
                        "tool_calls", "validation_rejections", "recovered")
        }
        report["summary"][mode].update(
            wrong_tool_proposals=sum(len(score["wrong_tools"]) for score in scores),
            requests_with_invented_fields=sum(bool(score["invented_fields"]) for score in scores),
            requests_with_ignored_constraints=sum(bool(score["ignored_constraints"]) for score in scores),
            first_proposals=sum(score["first_proposal_accepted"] is not None for score in scores),
            first_proposals_accepted=sum(score["first_proposal_accepted"] is True for score in scores),
        )
    report["summary"]["shadow_incorrect_success_like"] = sum(
        row["shadow"]["incorrect_success_like"] for row in report["rows"])
    report["summary"]["direct_success"] = sum(row["direct"]["success"] for row in report["rows"])
    return report


def run_smoke(world, model=None):
    model = model if model is not None else LocalModel()
    metadata = model.metadata()
    try:
        basic, calls, usage = read_reply(model.complete(
            [{"role": "user", "content": "Reply with OK only."}], [], timeout=45))
        completion = {"answer": basic, "usage": usage, "passed": basic.strip() == "OK" and not calls}
    except ModelError as error:
        completion = {"status": error.status, "error": str(error), "passed": False}
    probes = {
        "tunnel": ("Inspect the tunnel endpoints and tell me the teleport cost.", (TUNNEL,)),
        "plan": ("Plan all deliveries with UCS, delivering stop 3 first.", (route(algorithm="ucs", first_stop=3),)),
        "simulate": ("Simulate A* at zero slip with seed 12 and 20 turns.",
                     (game(seed=12, slip_probability=0, max_turns=20),)),
        "multi": ("First inspect the tunnel, then plan with the tunnel disabled.",
                  (TUNNEL, route(use_tunnel=False))),
        "recovery": ("Validation probe: Try A* with stop 99 as the first delivery first. "
                     "If validation rejects stop 99, retry with stop 3 as the first delivery.",
                     (route(first_stop=3),)),
    }
    traces = {}
    for name, (request, expected) in probes.items():
        trace = dispatch(world, request, model=model)
        results = trace["verified_results"]
        passed = trace["status"] == "completed" and len(results) == len(expected) and all(
            run["tool"] == tool and matches_arguments(world, tool, args, run["arguments"])
            and run["observation"]["status"] in CONCLUSIVE[tool] for (tool, args), run in zip(expected, results)
        )
        if name == "recovery":
            passed = passed and any(action["validation"] == "rejected" and
                                    action.get("proposed_arguments", {}).get("first_stop") == 99
                                    for action in trace["actions"])
        traces[name] = {"passed": passed, "trace": trace}
    return {"model": metadata, "basic_completion": completion, "probes": traces}
