from dataclasses import replace
import unittest

from test_world import small_world
from src.planning.heuristic import RelaxedHeuristic
from src.planning.search import ALGORITHMS, Limits, PlanOptions, plan, replay
from src.world.model import load_official


class PlanningTests(unittest.TestCase):
    def setUp(self):
        # Direct route has 2 actions at cost 9.
        # The only alternative corridor has 4 actions at cost 8.
        self.world = small_world([[0, 1, 1], [0, 3, 0], [-1, -1, -1]],
                                 start=(1, 0), stops=((1, 2),),
                                 wind_enabled=False, fragile_enabled=False)

    def assert_replays(self, world, result, options=PlanOptions()):
        route, state, cost = replay(world, result.start, (t.action for t in result.route), options)
        self.assertEqual(route, result.route)
        self.assertEqual(state[1], world.goal_mask)
        self.assertEqual(cost, result.cost)
        self.assertEqual(len(route), result.actions)

    def test_bfs_minimizes_actions(self):
        result = plan(self.world, "bfs")
        self.assertEqual((result.status, result.actions, result.cost), ("solved", 2, 9))
        self.assert_replays(self.world, result)

    def test_ucs_and_admissible_astar_minimize_cost(self):
        ucs = plan(self.world, "ucs")
        self.assertEqual((ucs.status, ucs.actions, ucs.cost), ("solved", 4, 8))
        self.assert_replays(self.world, ucs)
        for name in ("zero", "farthest", "custom"):
            with self.subTest(heuristic=name):
                result = plan(self.world, "astar", heuristic=name)
                self.assertEqual((result.status, result.cost), ("solved", ucs.cost))
                self.assert_replays(self.world, result)
                if name == "zero":
                    self.assertEqual((result.expanded, result.generated, result.route),
                                     (ucs.expanded, ucs.generated, ucs.route))

    def test_weighted_fixture(self):
        weighted = plan(self.world, "astar", heuristic="weighted")
        self.assertEqual((weighted.status, weighted.cost, weighted.actions), ("solved", 9, 2))
        self.assertLess(weighted.expanded, plan(self.world, "astar").expanded)
        self.assert_replays(self.world, weighted)

    def test_depth_limited_and_iterative_deepening(self):
        cutoff = plan(self.world, "dls", limits=Limits(max_depth=1))
        self.assertEqual(cutoff.status, "depth_cutoff")
        for algorithm in ("dls", "ids"):
            result = plan(self.world, algorithm, limits=Limits(max_depth=2))
            self.assertEqual((result.status, result.actions), ("solved", 2))
            self.assert_replays(self.world, result)
        dls = plan(self.world, "dls", limits=Limits(max_depth=2))
        ids = plan(self.world, "ids", limits=Limits(max_depth=2))
        self.assertGreater(ids.generated, dls.generated)

    def test_depth_cutoff_differs_from_proven_failure(self):
        world = small_world([[0, 0, 3]], stops=((0, 2),), fragile_enabled=False)
        options = PlanOptions(avoid_terrains=("ford",))
        self.assertEqual(plan(world, "dls", options=options, limits=Limits(max_depth=0)).status,
                         "depth_cutoff")
        self.assertEqual(plan(world, "ids", options=options, limits=Limits(max_depth=1)).status,
                         "unreachable")

    def test_all_six_allow_full_state_revisit_fragile_on_and_off(self):
        for enabled in (True, False):
            world = small_world([[3, 0, 2]], start=(0, 1),
                                stops=((0, 2), (0, 0)), fragile_enabled=enabled)
            for algorithm in ALGORITHMS:
                with self.subTest(fragile_enabled=enabled, algorithm=algorithm):
                    result = plan(world, algorithm)
                    self.assertEqual(result.status, "solved")
                    self.assertEqual(result.route[1].state[0], world.start)
                    self.assertNotEqual(result.route[1].state[1], 0)
                    surcharge = 4 if result.route[0].state[1] == 2 else 8
                    self.assertEqual(result.cost, 14 + (surcharge if enabled else 0))
                    self.assert_replays(world, result)

    def test_first_delivery_can_follow_first_physical_visit(self):
        world = small_world([[0, 0, 0]], stops=((0, 1), (0, 2)))
        options = PlanOptions(first_stop=2)
        result = plan(world, options=options)
        self.assertEqual([t.state[1] for t in result.route], [0, 2, 3])
        self.assertEqual(result.route[0].state[0], world.stops[0])
        self.assert_replays(world, result, options)
        replanned = plan(world, start=(world.stops[1], 2), options=options)
        self.assertEqual((replanned.status, replanned.actions, replanned.cost), ("solved", 1, 1))

    def test_avoidance_checks_intermediate_wind_cell(self):
        world = small_world([[0, 1, 2], [0, 0, 0]], stops=((0, 2),), fragile_enabled=False)
        self.assertEqual(plan(world, "bfs").route[0].action, "ride_wind")
        options = PlanOptions(avoid_terrains=("grass",))
        result = plan(world, "bfs", options=options)
        self.assertEqual(result.actions, 4)
        self.assertTrue(all(p != (0, 1) for t in result.route for p in t.entered))
        self.assert_replays(world, result, options)
        with self.assertRaises(ValueError):
            replay(world, result.start, ["ride_wind"], options)

    def test_budget_preserves_selected_algorithm(self):
        options = PlanOptions(max_cost=8)
        result = plan(self.world, "bfs", options=options)
        self.assertEqual((result.status, result.cost), ("budget_unverified", 9))
        self.assertEqual(plan(self.world, "ucs", options=options).status, "solved")
        self.assertEqual(plan(self.world, "astar", options=PlanOptions(max_cost=7)).status,
                         "budget_exceeded")

    def test_reverse_distances_keep_forward_edge_cost_and_goal_is_zero(self):
        world = small_world([[0, 2, 3]], stops=((0, 1), (0, 2)), fragile_enabled=False)
        h = RelaxedHeuristic(world)
        self.assertEqual(h.distance((0, 0), 1), 13)
        self.assertEqual(h.distance((0, 2), 0), 5)
        self.assertEqual(h.value(((0, 2), world.goal_mask)), 0)
        self.assertEqual(h.value(((0, 0), 1)), 13)
        self.assertEqual(h.tree_cache[2], 0)

    def test_edited_world_builds_fresh_distances(self):
        world = small_world([[0, 1, 0], [0, 0, 0]], stops=((0, 2),), fragile_enabled=False)
        start = (world.start, 0)
        self.assertEqual(RelaxedHeuristic(world).value(start), 1)
        no_wind = replace(world, settings=replace(world.settings, wind_enabled=False))
        self.assertEqual(RelaxedHeuristic(no_wind).value(start), 4)
        edited = replace(no_wind, stops=((1, 2),), costs=(2, 3, 5, 8))
        self.assertEqual(RelaxedHeuristic(edited).value(start), 6)
        self.assertEqual(plan(edited).cost, 6)
        self.assertEqual(plan(world).cost, 1)

    def test_resource_limits_and_invalid_requests(self):
        for algorithm in ("ids", "astar"):
            with self.subTest(algorithm=algorithm):
                self.assertEqual(plan(self.world, algorithm, limits=Limits(max_seconds=0)).status,
                                 "timeout")
                result = plan(self.world, algorithm, limits=Limits(max_bytes=1))
                self.assertEqual(result.status, "memory_limit")
                self.assertGreater(result.peak_bytes, 1)
        self.assertEqual(plan(self.world, start=(self.world.start, 4)).status, "invalid_input")
        self.assertEqual(plan(self.world, options=PlanOptions(first_stop=99)).status, "invalid_input")

    def test_official_ucs_and_astar_replay_in_both_fragile_configurations(self):
        world, _ = load_official()
        for config in (world, replace(world, settings=replace(world.settings, fragile_enabled=False))):
            with self.subTest(fragile_enabled=config.settings.fragile_enabled):
                ucs = plan(config, "ucs", limits=Limits(max_seconds=8), measure_memory=False)
                astar = plan(config, "astar", limits=Limits(max_seconds=8), measure_memory=False)
                self.assertEqual((ucs.status, astar.status), ("solved", "solved"))
                self.assertEqual(ucs.cost, astar.cost)
                self.assert_replays(config, ucs)
                self.assert_replays(config, astar)
