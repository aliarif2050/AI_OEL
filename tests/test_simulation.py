from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from src.adversarial.game import BLOCKER_WEIGHTS, DeliveryGame, GameState, WEIGHT_CANDIDATES, manhattan
from src.adversarial.search import TacticalResult, search
from src.evaluation.phase3 import game_metrics, wind_fixture
from src.planning.search import Limits, PlanOptions, SearchResult, plan
from src.simulation.episode import SimulationConfig, resolve_slip, simulate
from src.world.model import Transition, TwistSettings, World, load_official


def fixture(*, grid=None, stops=((1, 3),), fragile=False, tunnel=False):
    if grid is None:
        grid = np.zeros((4, 5), dtype=int)
    settings = TwistSettings(tunnel_enabled=tunnel, fragile_enabled=fragile, fragile_stop=1,
                             tunnel_endpoints=((0, 0), (3, 4)) if tunnel else None)
    return World(grid, (1, 3, 5, 8), (1, 1), stops, settings)


def action(game, state, name):
    return next(step for step in game.player_actions(state) if step.action == name)


def without_timing(events):
    return [{key: value for key, value in event.items() if not key.endswith("_seconds")}
            for event in events]


class SimulationTests(unittest.TestCase):
    def test_zero_probability_follows_verified_route(self):
        world = fixture(stops=((1, 3), (3, 4)))
        config = SimulationConfig(blocker=False, slip_probability=0)
        result = simulate(world, config)
        baseline = plan(world)
        self.assertEqual((result["status"], result["outcome"], result["delivered_mask"]),
                         ("completed", "win", world.goal_mask))
        self.assertEqual((result["travel_cost"], result["player_turns"]),
                         (baseline.cost, baseline.actions))
        self.assertEqual((result["slips"], result["movement_mismatches"], result["replans"]["slip"]),
                         (0, 0, 0))

    def test_all_eligible_attempts_slip_and_replan_without_double_attribution(self):
        world = fixture()
        config = SimulationConfig(blocker=False, slip_probability=1, player_turns=12)
        result = simulate(world, config)
        players = [event for event in result["events"] if event["kind"] == "player"]
        self.assertTrue(players)
        self.assertTrue(all(event["slip"] for event in players))
        self.assertEqual((result["slips"], result["replans"]["slip"], result["movement_mismatches"]),
                         (len(players), len(players), len(players)))
        self.assertEqual(result["replans"]["tactical_deviation"], 0)
        for index, event in enumerate(result["events"]):
            if event["kind"] == "player":
                following = result["events"][index + 1]
                self.assertEqual((following["kind"], following["reason"], following["turn"]),
                                 ("replan", "slip", event["turn"]))

    def test_seed_reproduces_full_event_sequence(self):
        world = wind_fixture()
        config = SimulationConfig(seed=17, slip_probability=.20, player_turns=12)
        first = simulate(world, config, rival_spawn=(2, 3))
        second = simulate(world, config, rival_spawn=(2, 3))
        self.assertEqual(without_timing(first["events"]), without_timing(second["events"]))
        for key in ("delivered_mask", "travel_cost", "outcome", "slips", "replans"):
            self.assertEqual(first[key], second[key])

    def test_wind_slips_into_a_single_perpendicular_walk(self):
        game = DeliveryGame(wind_fixture())
        state = ((2, 1), 0)
        wind = action(game, state, "ride_wind")
        self.assertEqual(wind.entered, ((2, 2), (2, 3)))
        actual, slipped, name = resolve_slip(game, state, wind, None, 1, .8, .2)
        self.assertTrue(slipped)
        self.assertEqual((name, actual.state, actual.entered, actual.cost),
                         ("north", ((1, 1), 0), ((1, 1),), 1))

    def test_illegal_slips_fail_for_obstacles_bounds_occupancy_and_avoidance(self):
        grid = np.zeros((4, 5), dtype=int)
        grid[0, 1], grid[2, 1] = -1, 2
        game = DeliveryGame(fixture(grid=grid), PlanOptions(avoid_terrains=("mud",)))
        for position, rival, direction, expected_name in (
            ((1, 1), None, .2, "north"),
            ((0, 2), None, .2, "north"),
            ((1, 2), (2, 2), .8, "south"),
            ((1, 1), None, .8, "south"),
        ):
            with self.subTest(position=position, rival=rival, direction=direction):
                state = (position, 0)
                east = action(game, state, "east")
                actual, slipped, name = resolve_slip(game, state, east, rival, 1, .8, direction)
                self.assertTrue(slipped)
                self.assertEqual((name, actual), (expected_name, Transition(name, state, 1, ())))

    def test_slipped_delivery_uses_terrain_fragile_and_first_stop_rules(self):
        grid = np.zeros((4, 5), dtype=int)
        grid[2, 1] = 2
        state = ((1, 1), 0)
        for enabled, charge in ((True, 9), (False, 5)):
            world = fixture(grid=grid, stops=((2, 1), (3, 4)), fragile=enabled)
            for required, mask in ((None, 1), (2, 0)):
                game = DeliveryGame(world, PlanOptions(first_stop=required))
                actual, slipped, _ = resolve_slip(game, state, action(game, state, "east"),
                                                  None, 1, .8, .8)
                self.assertTrue(slipped)
                self.assertEqual((actual.state, actual.cost), (((2, 1), mask), charge))

    def test_tunnel_and_wait_do_not_slip(self):
        game = DeliveryGame(fixture(tunnel=True))
        state = ((0, 0), 0)
        for name in ("teleport", "wait"):
            expected = action(game, state, name)
            self.assertEqual(resolve_slip(game, state, expected, None, 1, 0, 0),
                             (expected, False, name))
        self.assertEqual(action(game, state, "teleport").state[0], (3, 4))

    def test_final_delivery_slip_replans_trivially_before_returning_win(self):
        world = fixture(stops=((2, 1),), fragile=True)
        start = (world.start, 0)
        east = action(DeliveryGame(world), start, "east")
        first = SearchResult("solved", start=start, route=[east], cost=1, actions=1)

        def first_then_real(*args, **kwargs):
            return first if kwargs["start"] == start else plan(*args, **kwargs)

        with patch("src.simulation.episode.plan", side_effect=first_then_real) as planner:
            result = simulate(world, SimulationConfig(blocker=False, slip_probability=1))
        self.assertEqual(planner.call_count, 2)
        self.assertEqual((result["outcome"], result["delivered_mask"], result["travel_cost"]),
                         ("win", 1, 1))
        event = result["events"][-1]
        self.assertEqual((event["kind"], event["reason"], event["status"], event["planned_actions"]),
                         ("replan", "slip", "solved", 0))

    def test_wind_blocker_causes_paired_tactical_detour_and_extra_cost(self):
        world = wind_fixture()
        config = SimulationConfig(slip_probability=0)
        control = simulate(world, replace(config, blocker=False))
        blocked = simulate(world, config, rival_spawn=(2, 3))
        self.assertEqual((control["outcome"], control["travel_cost"], control["player_turns"]),
                         ("win", 2, 2))
        self.assertEqual((blocked["outcome"], blocked["travel_cost"], blocked["player_turns"]),
                         ("win", 5, 3))
        events = blocked["events"]
        interference = next(event for event in events if event["kind"] == "interference")
        self.assertEqual((interference["effect"], interference["action"], interference["tactical_action"]),
                         ("redirected", "ride_wind", "east"))
        for event in events:
            self.assertNotEqual(event["player"], event["rival"])
            if event["kind"] == "rival":
                self.assertEqual(sum(abs(a - b) for a, b in zip(event["origin"], event["rival"])),
                                 int(event["action"] != "stay"))

    def test_outcomes_at_turn_cap(self):
        config = SimulationConfig(blocker=False, slip_probability=0, player_turns=1)
        for stops, expected, mask in (
            (((1, 2),), "win", 1),
            (((1, 2), (1, 3)), "draw", 1),
            (((1, 3),), "loss", 0),
        ):
            result = simulate(fixture(stops=stops), config)
            self.assertEqual((result["status"], result["outcome"], result["delivered_mask"]),
                             ("completed", expected, mask))

    def test_unchanged_wait_preserves_valid_route(self):
        world = wind_fixture()
        config = SimulationConfig(slip_probability=1, player_turns=2)
        decisions = [TacticalResult(action="wait"), TacticalResult(action="north"),
                     TacticalResult(action="wait")]
        with patch("src.simulation.episode.search", side_effect=decisions):
            result = simulate(world, config, rival_spawn=(1, 3))
        self.assertEqual((result["status"], result["outcome"], result["travel_cost"], result["slips"]),
                         ("completed", "loss", 2, 0))
        self.assertEqual(sum(result["replans"].values()), 1)

    def test_repeated_tactical_wait_enables_recovery_on_third_visit(self):
        world = wind_fixture()
        config = SimulationConfig(slip_probability=0, player_turns=4)

        def wait_or_nearby_rival_step(root, depth, children, evaluate, cutoff, **kwargs):
            if root.player_turn:
                return TacticalResult(action="wait")
            return TacticalResult(action="west" if root.rival == (1, 3) else "east")

        with patch("src.simulation.episode.search", side_effect=wait_or_nearby_rival_step):
            result = simulate(world, config, rival_spawn=(1, 3))
        decisions = [event for event in result["events"] if event["kind"] == "tactical"
                     and event["side"] == "player"]
        self.assertEqual([event["revisit_penalty"] for event in decisions], [False, False, True, True])
        self.assertEqual(game_metrics(result)["longest_wait_streak"], 4)

    def test_official_zero_slip_breaks_stagnation_and_delivers_more_parcels(self):
        world, _ = load_official()
        result = simulate(world, SimulationConfig(slip_probability=0))
        self.assertEqual(result["status"], "completed")
        self.assertGreater(result["delivered"], 2)
        self.assertLess(game_metrics(result)["longest_wait_streak"], 10)
        self.assertTrue(any(event.get("revisit_penalty") for event in result["events"]))
        self.assertEqual({event["policy"] for event in result["events"] if event["kind"] == "rival"},
                         {"alpha_beta", "guard"})

    def test_rival_uses_fixed_search_when_player_weights_vary(self):
        world, _ = load_official()
        game = DeliveryGame(world)
        self.assertEqual(BLOCKER_WEIGHTS, (80, -25, 8, -12, -6))
        for weights in WEIGHT_CANDIDATES.values():
            config = SimulationConfig(player_weights=weights, slip_probability=0, player_turns=12)
            result = simulate(world, config)
            self.assertEqual(result["status"], "completed")
            seen_tactical = False
            for event in result["events"]:
                if event["kind"] == "tactical" and event["side"] == "rival":
                    seen_tactical = True
                    root = GameState(event["player"], event["rival"], event["delivered_mask"], False,
                                     config.player_turns - event["turn"])
                    reference = search(root, config.rival_depth, *game.encounter(root.player, BLOCKER_WEIGHTS))
                    self.assertFalse(event["revisit_penalty"])
                    self.assertEqual(event["depth"], config.rival_depth)
                    self.assertEqual((event["action"], event["value"]), (reference.action, reference.value))
                if event["kind"] == "rival":
                    expected_policy = "alpha_beta" if manhattan(event["origin"], event["player"]) <= 4 else "guard"
                    self.assertEqual(event["policy"], expected_policy)
            self.assertTrue(seen_tactical)

    def test_resource_failures_are_not_outcomes(self):
        world = wind_fixture()
        base = SimulationConfig()
        for config, expected in (
            (replace(base, game_seconds=0), "simulation_timeout"),
            (replace(base, planner_limits=Limits(0)), "search_timeout"),
            (replace(base, search_seconds=0), "search_timeout"),
            (replace(base, slip_probability=1.01), "invalid_configuration"),
        ):
            result = simulate(world, config)
            self.assertEqual((result["status"], result["outcome"]), (expected, None))
        with patch("src.simulation.episode.plan", side_effect=MemoryError):
            result = simulate(world, base)
        self.assertEqual((result["status"], result["outcome"], result["failed_replans"]),
                         ("memory_failure", None, 1))

    def test_failed_slip_replan_is_logged_and_ends_episode(self):
        world = fixture()
        initial = plan(world)
        with patch("src.simulation.episode.plan", side_effect=[initial, SearchResult("timeout")]):
            result = simulate(world, SimulationConfig(blocker=False, slip_probability=1))
        self.assertEqual((result["status"], result["outcome"]), ("search_timeout", None))
        self.assertEqual((result["slips"], result["replans"]["slip"], result["failed_replans"]),
                         (1, 1, 1))
        self.assertEqual(result["events"][-1]["status"], "timeout")
