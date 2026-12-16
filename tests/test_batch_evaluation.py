"""Focused Phase 6A scenario, statistics and replay validation tests."""

import unittest

from src.evaluation.batch_cpu import training_selection
from src.evaluation.batch_report import interval, memory_row, paired_cost, search_summary, wilson
from src.evaluation.batch_store import validate_manifest
from src.evaluation.scenarios import PROFILE, SCHEMA, fingerprint, generate, request_oracles, scenario_world, seed_for
from src.planning.heuristic import RelaxedHeuristic
from src.planning.search import Limits, plan
from src.world.model import load_official


class BatchEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world, _ = load_official()
        cls.ids = ["test-c", " TEST-a ", "test-b"]
        cls.groups, cls.rejected = generate(cls.world, cls.ids, requests=2, reserve=1)

    def test_seed_order_and_generated_definitions_are_deterministic(self):
        self.assertEqual(seed_for(self.ids, "full", 0), seed_for(["test-a", "test-b", "test-c"], "full", 0))
        self.assertNotEqual(seed_for(self.ids, "full", 0), seed_for(self.ids, "holdout", 0))
        self.assertEqual((self.groups, self.rejected), generate(self.world, self.ids, requests=2, reserve=1))

    def test_training_holdout_and_requests_use_frozen_pairs(self):
        groups = self.groups
        training = {fingerprint(scenario_world(self.world, case)) for case in groups["train"]}
        holdout = {fingerprint(scenario_world(self.world, case)) for case in groups["holdout"]}
        self.assertTrue(training.isdisjoint(holdout))
        self.assertEqual([row["scenario"] for row in request_oracles(groups, self.ids)],
                         [row["id"] for row in groups["full"]])
        self.assertTrue(all(case["cardinal_witness"] <= 200 for group in groups.values() for case in group))

    def test_nearest_only_shares_distances_and_preserves_optimal_cost(self):
        world = self.world
        heuristic = RelaxedHeuristic(world)
        state = world.start, 0
        nearest = heuristic.value(state, "nearest")
        self.assertEqual(nearest, min(heuristic.distance(world.start, i) for i in range(len(world.stops))))
        self.assertGreater(heuristic.value(state), nearest)
        self.assertEqual(heuristic.value((world.start, world.goal_mask), "nearest"), 0)
        self.assertEqual(plan(world, "astar", heuristic="nearest", measure_memory=False).cost,
                         plan(world, "ucs", measure_memory=False).cost)

    def test_t_and_wilson_intervals_handle_edges(self):
        self.assertEqual(interval([None])["n"], 0)
        self.assertIsNone(interval([3, None])["ci95"])
        self.assertAlmostEqual(interval([1, 2, 3])["ci95"][0], -0.4841377, places=5)
        self.assertIsNone(wilson(0, 0)["rate"])
        self.assertAlmostEqual(wilson(30, 30)["ci95"][0], .8864866, places=5)

    def test_failed_search_does_not_supply_a_solution_cost(self):
        good = {"status": "solved", "cost": 5, "replay_verified": True, "peak_bytes": 2048}
        bad = {"status": "timeout", "cost": None, "peak_bytes": 1024}
        result = search_summary([{"run": good}, {"run": bad}])
        self.assertEqual(result["cost_if_solved"], {"mean": 5, "n": 1, "ci95": None})
        self.assertEqual(result["trace_statuses"], {"solved": 1, "timeout": 1})

    def test_tight_memory_caps_force_tracing_for_both_algorithms(self):
        from src.ui.world_view import compact_world

        world = compact_world()
        for algorithm in ("astar", "ids"):
            with self.subTest(algorithm=algorithm):
                measured = plan(world, algorithm, limits=Limits(2, 512 * 1024), measure_memory=False)
                self.assertEqual(measured.status, "solved")
                self.assertGreater(measured.peak_bytes, 1)
                aborted = plan(world, algorithm, limits=Limits(2, 1), measure_memory=False)
                self.assertEqual(aborted.status, "memory_limit")
                self.assertGreater(aborted.peak_bytes, 1)
                self.assertEqual((aborted.cost, aborted.actions, aborted.route), (None, None, []))
        depth = plan(world, "ids", limits=Limits(2, 512 * 1024, 0), measure_memory=False)
        self.assertEqual(depth.status, "depth_cutoff")

    def test_memory_summary_preserves_failure_and_cost_denominators(self):
        solved = {"run": {"status": "solved", "peak_bytes": 2048, "cost": 7, "replay_verified": True}}
        limited = {"run": {"status": "memory_limit", "peak_bytes": 4352, "cost": None}}
        row = memory_row("astar", 4096, [solved, limited])
        self.assertEqual(row["statuses"], {"solved": 1, "memory_limit": 1})
        self.assertEqual(row["success"]["n"], 2)
        self.assertEqual(row["cost_if_solved"]["n"], 1)
        self.assertEqual((row["min_peak_KiB"], row["median_peak_KiB"], row["max_peak_KiB"]),
                         (2.0, 3.125, 4.25))

    def test_paired_cost_and_training_ranking(self):
        win = {"status": "completed", "outcome": "win", "travel_cost": 10}
        loss = {"status": "completed", "outcome": "loss", "travel_cost": 30}
        cheaper = {**win, "travel_cost": 8}
        rows = [{"default": win, "mobility": cheaper, "cost": win},
                {"default": loss, "mobility": loss, "cost": loss}]
        self.assertEqual(training_selection(rows)["winner"], "mobility")
        self.assertEqual(paired_cost(rows, "default", "mobility")["second_minus_first_cost_if_both_win"]["mean"], -2)

    def test_manifest_validation_rejects_missing_rows_and_wrong_hashes(self):
        manifest = {"schema": SCHEMA, "profile": PROFILE, "output_label": "fake test stamp",
                    "input_sha256": {"board": "hash"}, "groups": self.groups,
                    "request_oracles": request_oracles(self.groups, self.ids)}
        validate_manifest(manifest, "fake test stamp", {"board": "hash"}, n=2, reserve=1)
        with self.assertRaisesRegex(ValueError, "input hashes"):
            validate_manifest(manifest, "fake test stamp", {"board": "changed"}, n=2, reserve=1)
        changed = {**manifest, "groups": {**self.groups, "holdout": self.groups["holdout"][:1]}}
        with self.assertRaisesRegex(ValueError, "holdout"):
            validate_manifest(changed, "fake test stamp", {"board": "hash"}, n=2, reserve=1)
