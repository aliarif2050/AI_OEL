import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.evaluation.stamping import output_label
from src.world.model import (
    ROOT, TwistSettings, World, cost_map_numpy, cost_map_python,
    load_official, terrain_counts,
)


def small_world(grid, start=(0, 0), stops=((0, 2), (0, 3)), **switches):
    settings = TwistSettings(**({"tunnel_enabled": False} | switches))
    return World(np.array(grid), (1, 3, 5, 8), start, stops, settings)


def actions(world, position, mask=0, **options):
    return {t.action: t for t in world.successors((position, mask), **options)}


class WorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world, cls.metadata = load_official()

    def test_official_instance(self):
        self.assertEqual(self.world.grid.shape, (23, 23))
        self.assertEqual(terrain_counts(self.world.grid),
                         dict(blocked=128, road=166, grass=112, mud=86, ford=37))
        self.assertEqual(self.world.start, (10, 4))
        self.assertEqual(self.world.stops, ((8, 18), (13, 19), (3, 5), (16, 9), (7, 14)))
        self.assertEqual(len(self.world.component), 395)
        self.assertEqual(self.world.endpoints, ((1, 1), (19, 21)))
        self.assertEqual(self.metadata["obstacle_density"], 0.258)
        self.assertNotEqual(self.metadata["obstacle_density"], 128 / 529)

    def test_cost_map_equality(self):
        w = self.world
        vector = cost_map_numpy(w.grid, w.costs)
        np.testing.assert_array_equal(vector, cost_map_python(w.grid.tolist(), w.costs))
        np.testing.assert_array_equal(vector == -1, w.grid == -1)

    def test_validation(self):
        cases = [
            ([[0, 4, 0, 0]], {}),
            ([[0, -1, 0, 0]], {}),
            ([[0, 0, 0, 0]], {"stops": ((0, 2), (0, 2))}),
            ([[0, 0, 0, 0]], {"stops": ((0, 2), (0, 4))}),
            ([[0, 0, 0, 0]], {"fragile_stop": 3}),
            ([[0, 0, 0, 0]], {"fragile_surcharge": -1}),
        ]
        for cells, edits in cases:
            with self.subTest(cells=cells, edits=edits), self.assertRaises(ValueError):
                small_world(cells, **edits)
        with self.assertRaises(ValueError):
            World(np.array([[0, 0]]), (-1, 3, 5, 8), (0, 0), ((0, 1),))

    def test_walk_obstacles_and_boundaries(self):
        world = small_world([[0, 1, 2, 3], [-1, 0, 0, 0]])
        moves = actions(world, (0, 0))
        self.assertEqual(list(moves), ["east", "ride_wind"])
        self.assertEqual(moves["east"].state, ((0, 1), 0))
        self.assertEqual(moves["east"].cost, 3)
        self.assertEqual(actions(world, (0, 0), occupied={(0, 1)}), {})

    def test_teleport_bidirectional_occupied_and_disabled(self):
        a, b = self.world.endpoints
        for origin, exit_cell in ((a, b), (b, a)):
            t = actions(self.world, origin)["teleport"]
            self.assertEqual((t.state, t.cost, t.entered), ((exit_cell, 0), 1, (exit_cell,)))
            self.assertNotIn("teleport", actions(self.world, origin, occupied={exit_cell}))
        neighbor = next(m.landing for m in self.world.moves[a] if m.action != "teleport")
        self.assertTrue(any(t.state[0] == a and t.action != "teleport"
                            for t in self.world.successors((neighbor, 0))))
        disabled, _ = load_official(settings=TwistSettings(tunnel_enabled=False))
        self.assertIsNone(disabled.endpoints)
        self.assertNotIn("teleport", actions(disabled, a))

    def test_endpoint_selection_and_override(self):
        grid = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        args = dict(start=(1, 1), stops=((0, 1), (2, 1)), tunnel_enabled=True)
        self.assertEqual(small_world(grid, **args).endpoints, ((0, 0), (2, 2)))
        world = small_world(grid, **args, tunnel_endpoints=((1, 0), (1, 2)))
        self.assertEqual(world.endpoints, ((1, 0), (1, 2)))

    def test_wind_success_and_delivery_only_at_landing(self):
        world = small_world([[0, 1, 2, 3]], stops=((0, 1), (0, 2)))
        t = actions(world, (0, 0))["ride_wind"]
        self.assertEqual((t.state, t.cost, t.entered), (((0, 2), 2), 9, ((0, 1), (0, 2))))
        self.assertEqual(actions(world, (0, 0))["east"].state, ((0, 1), 1))

    def test_wind_fallback_and_disabled(self):
        open_grid = [[0, 1, 2, 3], [0, 0, 0, 0]]
        cases = [
            (small_world([[0, 1], [0, 0]], stops=((1, 0), (1, 1))), set()),
            (small_world([[0, 1, -1], [0, 0, 0]], stops=((1, 0), (1, 1))), set()),
            (small_world(open_grid), {(0, 2)}),
        ]
        for world, occupied in cases:
            with self.subTest(grid=world.board, occupied=occupied):
                t = actions(world, (0, 0), occupied=occupied)["ride_wind"]
                self.assertEqual((t.state, t.cost, t.entered), (((0, 1), 0), 3, ((0, 1),)))
        self.assertNotIn("ride_wind", actions(small_world(open_grid, wind_enabled=False), (0, 0)))

    def test_fragile_before_during_and_after_delivery(self):
        grid = [[0, 1, 2, 3]]
        world = small_world(grid)
        approach = actions(world, (0, 1))["east"]
        self.assertEqual((approach.state, approach.cost), (((0, 2), 1), 9))
        delivery = actions(world, *approach.state)["east"]
        self.assertEqual((delivery.state, delivery.cost), (((0, 3), 3), 12))
        self.assertEqual(actions(world, *delivery.state)["west"].cost, 5)
        self.assertEqual(actions(small_world(grid, fragile_enabled=False), (0, 2), 1)["east"].cost, 8)
        edited = small_world(grid, fragile_stop=1, fragile_surcharge=7)
        self.assertEqual(actions(edited, (0, 1))["east"].cost, 12)
        self.assertEqual(actions(edited, (0, 2), 1)["east"].cost, 8)

    def test_fragile_disabled_ignores_inactive_parameters(self):
        grid = [[0, 1, 2, 3]]
        off = small_world(grid, fragile_enabled=False, fragile_stop=99, fragile_surcharge=-1)
        zero = small_world(grid, fragile_surcharge=0)
        for p in off.moves:
            for mask in range(4):
                self.assertEqual(list(off.successors((p, mask))), list(zero.successors((p, mask))))

    def test_all_twists_on_one_route(self):
        w = small_world([[0, 0, -1, -1, -1], [0, 0, 1, 2, 3]],
                        stops=((1, 3), (1, 4)), tunnel_enabled=True,
                        tunnel_endpoints=((0, 1), (1, 1)))
        state, total = (w.start, 0), 0
        for action in ("east", "teleport", "ride_wind", "east", "west"):
            t = actions(w, *state)[action]
            state = t.state
            total += t.cost
        self.assertEqual((state, total), (((1, 3), 3), 28))

    def test_original_files_preserved(self):
        expected = {
        "instructor/CS-370 AI  Open Ended Lab (OEL) Autonomous Delivery Agent Fall 2026.pdf": "c9770bea37e661cbda9fb4646b17ba5efdfab0afbba889219a78b3c372527b2b",
        "instructor/Lab Manual till lab 8.docx": "3888a1a04bddedc043c8eac9dec3f8f31892853392b478d759528557de1b25ad",
        "instructor/oel_instance.py": "56a2dcdcff64ae5c7d9ebe138f70921360fa6b15904f3d562fd91c98f0c09d4b",
        "config/instance.json": "0791aa928789ae0d5eda202b53f064f84638a9d98701fbd556d27d1b6e39c4aa",
        "config/grid_eb47ac61.npy": "ed460721a03790be26918c8eace8e33f9556ed21d15619e3bfdb3dc84290be37",
        "AGENTS.md": "ed01f337971dd5ac75ed8724197bc5b079a0018fe985270d891175742f01048b"
        }
        for path, digest in expected.items():
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), digest, path)

    def test_stamping_requires_member_configuration(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "members.json"
            self.assertIn("UNSTAMPED", output_label(True, path))
            with self.assertRaisesRegex(ValueError, "Missing private"):
                output_label(False, path)
