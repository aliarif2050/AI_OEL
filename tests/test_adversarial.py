from collections import deque
from dataclasses import dataclass
from time import perf_counter
import unittest

import numpy as np

from src.adversarial.game import (
    BLOCKER_WEIGHTS, DeliveryGame, GameState, WEIGHT_CANDIDATES, cardinal_steps,
)
from src.adversarial.search import METHODS, search
from src.evaluation.phase3 import compare_root, wind_fixture
from src.world.model import TwistSettings, World, load_official


@dataclass(frozen=True)
class TreeNode:
    player_turn: bool
    estimate: float
    moves: tuple = ()


def toy_search(root, depth, method, **kwargs):
    return search(root, depth, lambda node: node.moves, lambda node: node.estimate,
                  lambda node: not node.moves, method=method, **kwargs)


class AdversarialTests(unittest.TestCase):
    def test_hand_tree_max_min_depth_and_pruning(self):
        high = TreeNode(False, 10, (("x", TreeNode(True, 8)), ("y", TreeNode(True, 7))))
        low = TreeNode(False, -10, (("x", TreeNode(True, 2)), ("y", TreeNode(True, 3))))
        root = TreeNode(True, 42, (("low", low), ("high", high)))
        static = toy_search(root, 0, "minimax")
        self.assertEqual((static.action, static.value, static.visited), (None, 42, 1))
        one = toy_search(root, 1, "minimax")
        self.assertEqual((one.action, one.value, one.visited), ("high", 10, 3))
        mini, fixed, ordered = [toy_search(root, 2, method) for method in METHODS]
        for result in (mini, fixed, ordered):
            self.assertEqual((result.action, result.value), ("high", 7))
        self.assertEqual(mini.root_action_values, {"low": 2, "high": 7})
        self.assertEqual((mini.visited, fixed.visited, ordered.visited), (7, 7, 6))
        self.assertEqual((fixed.ordering_evaluations, ordered.ordering_evaluations), (0, 6))
        for method in METHODS:
            decision = toy_search(high, 1, method)
            self.assertEqual((decision.action, decision.value), ("y", 7))

    def test_ordered_ties_preserve_order(self):
        child = TreeNode(False, 4)
        root = TreeNode(True, 0, (("second", child), ("first", child)))
        self.assertEqual(toy_search(root, 1, "ordered").action, "second")

    def test_root_preference_breaks_true_ties_and_preserves_strictly_better_wait(self):
        progress = TreeNode(False, 4)
        for wait_score, expected in ((4, "planned"), (5, "wait")):
            root = TreeNode(True, 0, (("wait", TreeNode(False, wait_score)),
                                     ("other_progress", progress), ("planned", progress)))
            for method in METHODS:
                with self.subTest(method=method, wait_score=wait_score):
                    result = toy_search(root, 1, method, root_preference=("planned", "other_progress"))
                    self.assertEqual((result.action, result.value), (expected, wait_score))

    def test_equal_cutoff_bound_cannot_displace_exact_incumbent(self):
        for maximize, sign in ((True, 1), (False, -1)):
            def branch(*values):
                moves = []
                for index, value in enumerate(values):
                    leaf = TreeNode(not maximize, sign * value)
                    moves.append((str(index), TreeNode(maximize, 0, (("leaf", leaf),))))
                return TreeNode(not maximize, sign * 4, tuple(moves))

            root = TreeNode(maximize, 0, (("tied", branch(4, 4)), ("inferior", branch(4, 2)),
                                        ("preferred", branch(4, 4))))
            exact = toy_search(root, 3, "minimax")
            self.assertEqual(exact.root_action_values["inferior"], sign * 2)
            for method in ("alpha_beta", "ordered"):
                with self.subTest(maximize=maximize, method=method):
                    result = toy_search(root, 3, method, root_preference=("preferred",))
                    self.assertLess(result.visited, exact.visited)
                    self.assertEqual(result.action, "preferred")
                    self.assertEqual(result.value, exact.root_action_values[result.action])

    def test_terminal_utility_precedes_features(self):
        game = DeliveryGame(wind_fixture())
        for node, utility in (
            (GameState((2, 4), (2, 3), 1, False, 0, 99), 1000),
            (GameState((2, 2), (2, 3), 0, True, 0, 0), -1000),
        ):
            decision = search(node, 4, *game.encounter((2, 1)))
            self.assertEqual((decision.action, decision.value, decision.visited), (None, utility, 1))
        world, _ = load_official()
        game = DeliveryGame(world)
        partial = GameState(world.start, game.spawn(world.start), 1, False, 0)
        self.assertEqual(search(partial, 5, *game.encounter(world.start)).value, 0)

    def test_revisit_penalty_is_bounded_and_leaves_terminal_values_intact(self):
        game = DeliveryGame(wind_fixture())
        center = (2, 1)
        visits = {(center, 0): 20, ((2, 4), 1): 20}
        base = game.encounter(center)[1]
        adjusted = game.encounter(center, player_visits=visits)[1]
        active = GameState(center, (2, 3), 0, True, 5)
        new_cell = GameState((2, 2), (2, 3), 0, True, 5)
        self.assertEqual(adjusted(active), base(active) - 6)
        self.assertEqual(adjusted(new_cell), base(new_cell))
        for terminal, value in ((GameState(center, (2, 3), 0, True, 0), -1000),
                                (GameState((2, 4), (2, 3), 1, False, 0), 1000)):
            self.assertEqual(adjusted(terminal), value)

    def test_teleport_out_of_fixed_window_is_evaluated(self):
        settings = TwistSettings(wind_enabled=False, fragile_enabled=False,
                                 tunnel_endpoints=((0, 1), (0, 8)))
        world = World(np.zeros((3, 10), dtype=int), (1, 3, 5, 8), (0, 0), ((0, 9),), settings)
        game = DeliveryGame(world)
        root = GameState((0, 1), (1, 2), 0, True, 5)
        rules = game.encounter(root.player)
        exit_node = dict(game.children(root))["teleport"]
        self.assertEqual(exit_node.player, (0, 8))
        self.assertTrue(rules[2](exit_node))
        result = search(exit_node, 4, *rules)
        self.assertEqual((result.visited, result.action, result.value), (1, None, rules[1](exit_node)))
        self.assertGreater(result.value, -1000)
        self.assertLess(result.value, 1000)

    def test_player_weights_do_not_mutate_opponent_weights(self):
        game = DeliveryGame(wind_fixture())
        root = GameState((2, 1), (2, 3), 0, False, 10)
        blocker_rules = game.encounter(root.player, BLOCKER_WEIGHTS)
        before = search(root, 3, *blocker_rules)
        player_eval = game.encounter(root.player, WEIGHT_CANDIDATES["mobility"])[1]
        self.assertNotEqual(player_eval(root), blocker_rules[1](root))
        after = search(root, 3, *blocker_rules)
        self.assertEqual((before.value, before.action), (after.value, after.action))

    def test_real_roots_have_equivalent_values_and_optimal_actions(self):
        game = DeliveryGame(wind_fixture())
        for is_max in (True, False):
            root = GameState((2, 1), (2, 3), 0, is_max, 10)
            rows = compare_root(game, root, 5, BLOCKER_WEIGHTS)["rows"]
            for row in rows:
                self.assertTrue(row["root_values_agree"])
                self.assertTrue(all(run["optimal_action_verified"] for run in row["runs"].values()))

    def test_expired_search_has_no_action_or_value(self):
        root = TreeNode(True, 0)
        result = search(root, 2, lambda node: (), lambda node: 0, lambda node: False,
                        deadline=perf_counter() - 1)
        self.assertEqual((result.status, result.action, result.value), ("search_timeout", None, None))


class BlockerTests(unittest.TestCase):
    def test_cardinal_legality_obstacle_player_protection_and_endpoints(self):
        grid = np.zeros((4, 5), dtype=int)
        grid[0, 2] = -1
        world = World(grid, (1, 3, 5, 8), (1, 1), ((1, 3),),
                      TwistSettings(fragile_enabled=False, tunnel_endpoints=((1, 2), (3, 4))))
        game = DeliveryGame(world)
        self.assertEqual(dict(game.rival_steps((1, 2), (2, 2))), {})
        self.assertEqual(dict(game.rival_steps((2, 2), (2, 1))),
                         {"east": (2, 3), "south": (3, 2)})
        self.assertNotIn((0, 2), dict(game.rival_steps((0, 1), (3, 3))).values())
        self.assertNotIn((1, 3), dict(game.rival_steps((2, 3), (3, 3))).values())

    def test_wind_removed_at_entry_and_redirected_at_landing(self):
        game = DeliveryGame(wind_fixture())
        state = ((2, 1), 0)
        free = {step.action: step for step in game.player_moves(state)}
        self.assertEqual(free["ride_wind"].state[0], (2, 3))
        self.assertLess(game.heuristic.value(free["ride_wind"].state), game.heuristic.value(state))
        entry = {step.action: step for step in game.player_moves(state, (2, 2))}
        blocked = {step.action: step for step in game.player_moves(state, (2, 3))}
        self.assertNotIn("east", entry)
        self.assertNotIn("ride_wind", entry)
        self.assertEqual((blocked["ride_wind"].state[0], blocked["ride_wind"].entered),
                         ((2, 2), ((2, 2),)))

    def test_official_spawn_guard_and_single_blocker_reachability(self):
        world, _ = load_official()
        game = DeliveryGame(world)
        self.assertEqual(game.spawn(world.start), (9, 3))
        self.assertEqual((len(game.tree), game.tree_witness_turns), (63, 168))
        self.assertEqual(len(game.protected), 11)
        action = game.guard((9, 3), world.start, world.stops[0])
        self.assertEqual(action, game.guard((9, 3), world.start, world.stops[0]))
        self.assertIn(action, list(game.rival_steps((9, 3), world.start)))
        for cell in game.rival_cells:
            reached = {world.start}
            frontier = deque(reached)
            while frontier:
                for _, landing in cardinal_steps(frontier.popleft()):
                    if landing not in reached and world.open_cell(landing, (cell,)):
                        reached.add(landing)
                        frontier.append(landing)
            self.assertTrue(reached.issuperset(world.stops), cell)
