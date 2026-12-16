"""UI integration checks without starting a browser or model server."""

import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.dispatcher.tools import execute_tool
from src.planning.search import Limits, plan
from src.simulation.episode import SimulationConfig, simulate
from src.ui.world_view import compact_world, delivery_order, dispatcher_route, edited_stops, move_segments, playback
from src.world.model import ROOT, load_official


class WorldViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world, _ = load_official()

    def test_stop_validation_and_session_edit(self):
        world = self.world
        blocked = next((r, c) for r, row in enumerate(world.board) for c, terrain in enumerate(row) if terrain < 0)
        isolated = next((r, c) for r, row in enumerate(world.board) for c, terrain in enumerate(row)
                        if terrain >= 0 and (r, c) not in world.component)
        nearby = next(p for p in sorted(world.component) if p != world.start and p not in world.stops)
        for position, reason in (((99, 99), "outside"), (blocked, "blocked"), (world.start, "depot"),
                                 (world.stops[1], "same cell"), (isolated, "unreachable")):
            with self.subTest(position=position), self.assertRaisesRegex(ValueError, reason):
                edited_stops(world, world.stops, 1, *position)
        updated = edited_stops(world, world.stops, 1, *nearby)
        self.assertEqual(updated[0], nearby)
        self.assertNotEqual(world.stops[0], nearby)

    def test_compact_fixture_solves_both_depth_searches(self):
        world = compact_world()
        for algorithm in ("dls", "ids"):
            result = plan(world, algorithm, limits=Limits(max_depth=5), measure_memory=False)
            self.assertEqual(result.status, "solved")
            self.assertEqual(set(delivery_order(result.route)), {1, 2})

    def test_trail_handles_wind_and_teleport_independently(self):
        self.assertEqual(move_segments((0, 0), [(0, 1), (0, 2)], "ride_wind"),
                         [((0, 0), (0, 1), False), ((0, 1), (0, 2), False)])
        self.assertEqual(move_segments((0, 0), [(10, 12)], "teleport"), [((0, 0), (10, 12), True)])
        self.assertEqual(move_segments((0, 0), [], "wait"), [])

    def test_playback_uses_saved_positions_cost_and_parcels(self):
        result = simulate(self.world, SimulationConfig(slip_probability=0))
        end = playback(result, result["player_turns"])
        first = playback(result, 0)
        self.assertEqual(first["player"], self.world.start)
        self.assertEqual(first["segments"], [])
        self.assertEqual((end["player"], end["delivered_mask"], end["cost"], end["interferences"]),
                         (result["player"], result["delivered_mask"], result["travel_cost"],
                          result["interference_count"]))

    def test_dispatch_replay_uses_effective_switches(self):
        run = execute_tool(self.world, "plan_route", {"algorithm": "astar", "use_tunnel": False})
        active, route = dispatcher_route(self.world, run["arguments"], run["observation"])
        self.assertFalse(active.settings.tunnel_enabled)
        self.assertTrue(self.world.settings.tunnel_enabled)
        self.assertEqual(sum(step.cost for step in route), run["observation"]["route_cost"])


class StreamlitSmokeTests(unittest.TestCase):
    def setUp(self):
        # Use a harmless placeholder only for internal tests, never for assessed output.
        stamper = patch("src.evaluation.stamping.output_label", return_value="UNIT TEST ONLY")
        stamper.start()
        self.addCleanup(stamper.stop)

    def start(self):
        return AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()

    def test_planner_runs_and_invalidates_after_algorithm_change(self):
        app = self.start()
        self.assertFalse(app.exception)
        self.assertEqual([tab.label for tab in app.tabs], ["Route Planner", "Rival Simulation", "AI Dispatcher"])
        self.assertEqual(len(app.selectbox(key="algorithm").options), 6)
        self.click(app, "Run planner")
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["planner_result"][1][0].cost, 184)
        app.selectbox(key="algorithm").set_value("ucs").run()
        self.assertNotIn("planner_result", app.session_state)
        self.click(app, "Run planner")
        self.assertEqual(app.session_state["planner_result"][1][0].cost, 184)

    def test_simulation_playback_and_stale_result_removal(self):
        app = self.start()
        app.number_input(key="turn_limit").set_value(15).run()
        self.click(app, "Run simulation")
        saved = app.session_state["simulation_result"][1]
        self.assertEqual(saved["player_turns"], 15)
        self.click(app, "Next turn")
        self.assertEqual(app.slider(key="play_turn").value, 1)
        self.assertEqual(app.session_state["simulation_result"][1]["events"], saved["events"])
        app.slider(key="slip").set_value(.6).run()
        self.assertNotIn("simulation_result", app.session_state)
        self.assertFalse(app.exception)

    def test_missing_member_configuration_has_clear_error(self):
        with patch("src.evaluation.stamping.output_label", side_effect=ValueError("No member file")):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("private member configuration" in error.value for error in app.error))

    def test_reset_returns_from_compact_fixture_to_official_map(self):
        app = self.start()
        app.selectbox(key="planning_map").set_value("Compact depth-search fixture").run()
        app.selectbox(key="algorithm").set_value("ids").run()
        self.click(app, "Run planner")
        self.assertEqual(app.session_state["planner_result"][1][0].status, "solved")
        self.click(app, "Reset to official defaults")
        self.assertEqual(app.selectbox(key="planning_map").value, "Active city")
        self.assertEqual(app.selectbox(key="algorithm").value, "astar")
        self.assertNotIn("planner_result", app.session_state)
        self.assertFalse(app.exception)

    @staticmethod
    def click(app, label):
        return next(button for button in app.button if button.label == label).click().run()
