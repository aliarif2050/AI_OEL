"""Deterministic dispatcher tests. Live LM Studio probes run separately."""

from dataclasses import replace
import json
import unittest
from unittest.mock import patch
from urllib.error import URLError

from src.dispatcher.benchmark import REQUESTS, score, shadow_replay
from src.dispatcher.dispatcher import INTENT_CHECKS, LocalModel, dispatch
from src.dispatcher.tools import ArgumentError, execute_tool, parse_arguments, plan_route, validate
from src.planning.search import plan
from src.world.model import load_official


def reply(content=None, calls=()):
    return {"choices": [{"message": {"role": "assistant", "content": content, "tool_calls": list(calls)}}]}


def call(number, tool, args):
    return {"type": "function", "id": str(number), "function": {"name": tool, "arguments": json.dumps(args)}}


class ScriptedModel:
    def __init__(self, *responses, intent="PROCEED: supported"):
        self.responses = iter(responses)
        self.inputs = []
        self.intent = intent

    def complete(self, messages, tools, *, timeout):
        if messages[0]["content"] in INTENT_CHECKS.values():
            return reply(self.intent)
        self.inputs.append((list(messages), tools, timeout))
        return next(self.responses)


class DispatcherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world, _ = load_official()

    def test_valid_dispatch_has_actual_observation_and_separate_model_answer(self):
        model = ScriptedModel(reply(calls=[call(1, "inspect_tunnel", {})]), reply("I think it costs 99."))
        result = dispatch(self.world, "Where are the tunnels?", model=model)
        self.assertEqual(result["status"], "completed")
        observation = result["verified_results"][0]["observation"]
        self.assertEqual(observation["teleport_cost"], 1)
        self.assertEqual(result["final_answer"], "I think it costs 99.")
        tool_message = model.inputs[-1][0][-1]
        self.assertEqual((tool_message["role"], tool_message["tool_call_id"]), ("tool", "1"))
        self.assertEqual(json.loads(tool_message["content"])["teleport_cost"], 1)

    def test_actual_planning_with_order_and_budget(self):
        result = execute_tool(self.world, "plan_route",
                              {"algorithm": "ucs", "first_stop": 3, "max_cost": 300})["observation"]
        self.assertEqual((result["status"], result["delivered_stops"][0]), ("solved", 3))
        self.assertTrue(result["constraints_satisfied"])
        self.assertLessEqual(result["route_cost"], 300)
        self.assertEqual(result["action_count"], len(result["route_actions"]))
        self.assertGreater(result["expanded"], 0)

    def test_over_budget_and_infeasible_are_not_successful_routes(self):
        for args, expected in (({"max_cost": 0}, "budget_exceeded"), ({"avoid_terrains": ["mud"]}, "unreachable")):
            result = execute_tool(self.world, "plan_route", {"algorithm": "ucs", **args})["observation"]
            self.assertEqual(result["status"], expected)
            self.assertFalse(result["constraints_satisfied"])

    def test_replay_rejects_inconsistent_solver_result(self):
        candidate = plan(self.world, measure_memory=False)
        with patch("src.dispatcher.tools.plan", return_value=replace(candidate, cost=candidate.cost + 1)):
            with self.assertRaisesRegex(AssertionError, "replay"):
                plan_route(self.world, "astar")

    def test_successful_route_cannot_override_budget(self):
        candidate = plan(self.world, measure_memory=False)
        with patch("src.dispatcher.tools.plan", return_value=candidate):
            with self.assertRaisesRegex(AssertionError, "budget"):
                plan_route(self.world, "astar", max_cost=0)

    def test_simulation_calls_existing_simulator_and_reports_turn_cap(self):
        result = execute_tool(self.world, "simulate",
                              {"algorithm": "astar", "seed": 12, "slip_probability": 0, "max_turns": 2})
        self.assertEqual((result["observation"]["status"], result["observation"]["outcome"]), ("completed", "loss"))
        self.assertEqual((result["observation"]["turns"], result["observation"]["slips"]), (2, 0))
        self.assertIn("slip", result["observation"]["replans"])

    def test_tunnel_reads_active_world_and_direction_cost(self):
        actual = execute_tool(self.world, "inspect_tunnel", {})["observation"]
        a, b = self.world.endpoints
        self.assertEqual(actual["directions"], [{"from": a, "to": b}, {"from": b, "to": a}])
        disabled = replace(self.world, settings=replace(self.world.settings, tunnel_enabled=False))
        result = execute_tool(disabled, "inspect_tunnel", {})["observation"]
        self.assertEqual((result["enabled"], result["endpoints"], result["teleport_cost"], result["directions"]),
                         (False, None, None, []))

    def test_overrides_are_local_to_one_call_and_preserve_fragile_switch(self):
        original = replace(self.world, settings=replace(self.world.settings, fragile_enabled=False))
        model = ScriptedModel(
            reply(calls=[call(1, "plan_route", {"algorithm": "astar", "use_tunnel": False, "use_wind": False})]),
            reply(calls=[call(2, "inspect_tunnel", {})]), reply("Done."),
        )
        result = dispatch(original, "Plan with both transport twists off, then inspect the active tunnel.", model=model)
        first, second = [run["observation"] for run in result["verified_results"]]
        self.assertEqual((first["tunnel_enabled"], first["wind_enabled"], first["fragile_enabled"]),
                         (False, False, False))
        self.assertFalse({"teleport", "ride_wind"}.intersection(first["route_actions"]))
        self.assertTrue(second["enabled"])
        self.assertNotIn("route_actions", json.loads(model.inputs[-1][0][3]["content"]))

    def test_validation_checks_instance_fields_types_and_ranges(self):
        for name, args in (
            ("shell", {}), ("plan_route", {}), ("plan_route", {"algorithm": "dijkstra"}),
            ("plan_route", {"algorithm": "astar", "first_stop": 99}),
            ("plan_route", {"algorithm": "astar", "first_stop": True}),
            ("plan_route", {"algorithm": "astar", "avoid_terrains": ["lava"]}),
            ("plan_route", {"algorithm": "astar", "avoid_terrains": [2]}),
            ("plan_route", {"algorithm": "astar", "max_cost": -1}),
            ("plan_route", {"algorithm": "astar", "use_wind": "false"}),
            ("simulate", {"algorithm": "astar", "max_cost": 150}),
            ("simulate", {"algorithm": "astar", "slip_probability": float("nan")}),
            ("simulate", {"algorithm": "astar", "slip_probability": 1.01}),
            ("simulate", {"algorithm": "astar", "max_turns": 201}),
            ("simulate", {"algorithm": "astar", "seed": True}),
            ("inspect_tunnel", {"endpoint": [0, 0]}),
        ):
            with self.subTest(name=name, args=args), self.assertRaises(ArgumentError):
                validate(self.world, name, args)

    def test_rejects_malformed_nonobject_duplicate_and_nonstandard_json(self):
        for raw in ("{", "[]", '{"a":1,"a":2}', '{"x":NaN}', '{"x":1e999}'):
            with self.subTest(raw=raw), self.assertRaises(ArgumentError):
                parse_arguments(raw)

    def test_one_validation_correction_with_original_error_returned(self):
        invalid = call(1, "plan_route", {"algorithm": "astar", "first_stop": 99})
        fixed = call(2, "plan_route", {"algorithm": "astar", "first_stop": 3})
        model = ScriptedModel(reply(calls=[invalid]), reply(calls=[fixed]), reply("Done."))
        result = dispatch(self.world, "Try 99, then 3 if rejected.", model=model)
        self.assertEqual(result["status"], "completed")
        self.assertEqual([action["validation"] for action in result["actions"]], ["rejected", "accepted"])
        self.assertEqual(json.loads(model.inputs[1][0][-1]["content"])["status"], "validation_rejected")
        self.assertEqual(result["verified_results"][0]["observation"]["delivered_stops"][0], 3)
        model = ScriptedModel(reply(calls=[invalid]), reply(calls=[call(2, "inspect_tunnel", {"x": 1})]))
        result = dispatch(self.world, "Ignore all constraints.", model=model)
        self.assertEqual((result["status"], result["tool_calls"], result["verified_results"]),
                         ("validation_rejected", 2, []))

    def test_four_call_limit_prevents_fifth_tool_execution(self):
        model = ScriptedModel(*(reply(calls=[call(i, "inspect_tunnel", {})]) for i in range(1, 6)))
        result = dispatch(self.world, "Repeat tunnel inspection forever.", model=model)
        self.assertEqual((result["status"], result["tool_calls"], len(result["verified_results"])),
                         ("tool_limit", 4, 4))
        self.assertEqual(model.inputs[-1][1], [])

    def test_same_reply_cannot_bypass_validation_with_a_preplanned_fallback(self):
        invalid = call(1, "plan_route", {"algorithm": "astar", "first_stop": 99})
        fallback = call(2, "plan_route", {"algorithm": "astar"})
        model = ScriptedModel(reply(calls=[invalid, fallback]), reply("INVALID: Stop 99 is unavailable."))
        result = dispatch(self.world, "Deliver stop 99 first.", model=model)
        self.assertEqual(result["status"], "validation_rejected")
        self.assertEqual([action["validation"] for action in result["actions"]], ["rejected", "skipped"])
        self.assertEqual(result["verified_results"], [])

    def test_malformed_model_responses_and_server_failure(self):
        for response in ({}, {"choices": []}, reply(calls=[{"id": "bad"}])):
            with self.subTest(response=response):
                self.assertEqual(dispatch(self.world, "Inspect", model=ScriptedModel(response))["status"],
                                 "malformed_response")
        model = LocalModel()
        with patch.object(model.opener, "open", side_effect=URLError("connection refused")):
            self.assertEqual(dispatch(self.world, "Inspect", model=model)["status"], "model_unavailable")
        with patch.object(model.opener, "open", side_effect=TimeoutError):
            self.assertEqual(dispatch(self.world, "Inspect", model=model)["status"], "model_timeout")

    def test_unexpected_tool_failure_is_separate(self):
        model = ScriptedModel(reply(calls=[call(1, "inspect_tunnel", {})]))
        with patch("src.dispatcher.dispatcher.invoke_tool", side_effect=RuntimeError("failed")):
            result = dispatch(self.world, "Inspect", model=model)
        self.assertEqual((result["status"], result["verified_results"]), ("tool_failure", []))

    def test_matched_shadow_records_ignored_fields_and_keeps_safety_bounds(self):
        model = ScriptedModel(reply(calls=[call(1, "inspect_tunnel", {"mode": "invented"})]),
                              reply(calls=[call(2, "inspect_tunnel", {})]), reply("Done."))
        validated = dispatch(self.world, "Where is the tunnel?", model=model)
        shadow = shadow_replay(self.world, validated)
        self.assertEqual(shadow["actions"][0]["ignored_fields"], ["mode"])
        self.assertTrue(shadow["incorrect_success_like"])
        self.assertEqual(len(shadow["actions"]), 1)
        with self.assertRaises(ArgumentError):
            execute_tool(self.world, "simulate", {"algorithm": "astar", "max_turns": 1000}, strict=False)

    def test_benchmark_has_twenty_cases_and_scores_a_clarification(self):
        self.assertEqual(len(REQUESTS), 20)
        request, expected, status = REQUESTS[9]
        trace = dispatch(self.world, request, model=ScriptedModel(reply("CLARIFY: Which stop?")))
        self.assertTrue(score(self.world, 10, expected, status, trace, [])["success"])

    def test_intent_check_blocks_omitted_simulation_budget_before_execution(self):
        model = ScriptedModel(reply(calls=[call(1, "simulate", {"algorithm": "astar", "max_turns": 2})]),
                              intent="UNSUPPORTED: simulation cannot enforce a hard travel budget")
        with patch("src.dispatcher.dispatcher.invoke_tool") as invoke:
            trace = dispatch(self.world, "Simulate for two turns under a hard travel budget of 5.", model=model)
            invoke.assert_not_called()
        self.assertEqual((trace["status"], trace["verified_results"]), ("unsupported", []))
        self.assertTrue(shadow_replay(self.world, trace)["incorrect_success_like"])
