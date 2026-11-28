"""The deterministic local delivery game and blocker movement."""

from collections import deque
from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

from src.planning.heuristic import RelaxedHeuristic
from src.planning.search import PlanOptions
from src.world.model import CARDINAL, Position, TERRAINS, Transition


class Weights(NamedTuple):
    delivered: float = 80
    remaining: float = -25
    mobility: float = 8
    interference: float = -12
    cost: float = -6


BLOCKER_WEIGHTS = Weights()
WEIGHT_CANDIDATES = {
    "default": Weights(),
    "mobility": Weights(mobility=12, interference=-18),
    "cost": Weights(remaining=-37.5, cost=-9),
}


@dataclass(frozen=True)
class GameState:
    player: Position
    rival: Position | None
    delivered: int
    player_turn: bool
    turns_left: int
    local_cost: int = 0


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def cardinal_steps(position):
    row, col = position
    for action, (dr, dc) in CARDINAL:
        yield action, (row + dr, col + dc)


def protection_network(world):
    """Recover the union of the depot-to-stop paths in one cardinal BFS tree."""
    parent = {world.start: None}
    queue = deque([world.start])
    while queue:
        origin = queue.popleft()
        for _, landing in cardinal_steps(origin):
            if landing not in parent and world.open_cell(landing):
                parent[landing] = origin
                queue.append(landing)
    protected = {world.start}
    witness_turns = 0
    for cell in world.stops:
        # Count full round trips for a simple conservative turn bound.
        while cell != world.start:
            protected.add(cell)
            cell = parent[cell]
            witness_turns += 2
    return frozenset(protected), witness_turns


def essential_cells(world, tree):
    """Protect stops, depot and cells whose occupation disconnects any stop."""
    protected = {world.start, *world.stops}
    # Cells off the BFS tree cannot break its existing depot-to-stop routes.
    for blocked in sorted(tree - protected):
        reached = {world.start}
        queue = deque([world.start])
        while queue and not reached.issuperset(world.stops):
            for _, landing in cardinal_steps(queue.popleft()):
                if landing not in reached and world.open_cell(landing, (blocked,)):
                    reached.add(landing)
                    queue.append(landing)
        if not reached.issuperset(world.stops):
            protected.add(blocked)
    return frozenset(protected)


def outcome(goal_mask, delivered, turns_left):
    if delivered == goal_mask:
        return "win"
    if turns_left == 0:
        return "draw" if delivered else "loss"
    return None


UTILITIES = {"win": 1000, "draw": 0, "loss": -1000}


class DeliveryGame:
    def __init__(self, world, options=PlanOptions(), *, protection="essential"):
        self.world = world
        self.first_stop = options.first_stop
        self.avoid = frozenset(TERRAINS.index(name) for name in options.avoid_terrains)
        self.heuristic = RelaxedHeuristic(world)
        self.tree, self.tree_witness_turns = protection_network(world)
        if protection not in ("essential", "tree"):
            raise ValueError("Unknown blocker protection rule")
        self.protected = essential_cells(world, self.tree) if protection == "essential" else self.tree
        self.rival_cells = world.component - self.protected - set(world.endpoints or ())

    def player_moves(self, state, rival=None):
        return self.world.successors(state, first_stop=self.first_stop, avoid=self.avoid,
                                     occupied=() if rival is None else (rival,))

    def player_actions(self, state, rival=None):
        yield from self.player_moves(state, rival)
        yield Transition("wait", state, 1, ())

    def rival_steps(self, rival, player):
        for action, landing in cardinal_steps(rival):
            if landing in self.rival_cells and landing != player:
                yield action, landing

    def spawn(self, player):
        eligible = [cell for cell in self.rival_cells
                    if cell != player and manhattan(cell, self.world.start) >= 2
                    and any(self.rival_steps(cell, player))]
        if not eligible:
            raise ValueError("No legal blocker spawn with an available cardinal step")
        # Retain the original off-tree spawn when the wider rival graph permits it.
        return min(eligible, key=lambda cell: (cell in self.tree,
                                              manhattan(cell, self.world.start), cell))

    def guard(self, rival, player, target):
        """BFS finds the best reachable guard cell and the first step toward it."""
        first_step = {rival: ("stay", rival)}
        distance = {rival: 0}
        queue = deque([rival])
        while queue:
            origin = queue.popleft()
            for action, landing in self.rival_steps(origin, player):
                if landing not in first_step:
                    first_step[landing] = ((action, landing) if origin == rival
                                           else first_step[origin])
                    distance[landing] = distance[origin] + 1
                    queue.append(landing)
        guard = min(distance, key=lambda cell: (manhattan(cell, target), distance[cell], cell))
        if guard == rival:
            return min(self.rival_steps(rival, player),
                       key=lambda step: (manhattan(step[1], target), step[1]),
                       default=("stay", rival))
        return first_step[guard]

    def evaluate(self, node, weights):
        result = outcome(self.world.goal_mask, node.delivered, node.turns_left)
        if result is not None:
            return UTILITIES[result]
        state = (node.player, node.delivered)
        baseline = tuple(self.player_moves(state))
        legal = ({step.action: step for step in self.player_moves(state, node.rival)}
                 if node.rival is not None else {step.action: step for step in baseline})
        remaining = self.heuristic.value(state)
        # Compare each improving intent with the same action under occupancy.
        improving = [step for step in baseline if self.heuristic.value(step.state) < remaining]
        interference = sum(legal.get(step.action) != step for step in improving)
        features = (
            node.delivered.bit_count() / len(self.world.stops),  # Delivered fraction.
            min(remaining, 120) / 120,  # Relaxed remaining route cost.
            len(legal) / 6,  # Cardinal, wind and tunnel actions, excluding wait.
            interference / len(improving) if improving else 0,
            min(node.local_cost, 60) / 60,  # Travel cost since this encounter root.
        )
        return sum(weight * feature for weight, feature in zip(weights, features))

    def encounter(self, center, weights=Weights(), *, player_visits=None):
        if (len(weights) != 5 or any(not isfinite(weight) for weight in weights)
                or sum(map(abs, weights)) >= 1000):
            raise ValueError("Use five finite weights with total magnitude below 1000")
        # Keep the adjusted heuristic within the terminal win/loss scores.
        penalty_cap = min(6, (1000 - sum(map(abs, weights))) / 2) if player_visits else 0

        def evaluate(node):
            value = self.evaluate(node, weights)
            if player_visits and outcome(self.world.goal_mask, node.delivered, node.turns_left) is None:
                # One point per visit to this position with the same delivered parcels.
                value -= min(penalty_cap, player_visits.get((node.player, node.delivered), 0))
            return value

        def cutoff(node):
            return (outcome(self.world.goal_mask, node.delivered, node.turns_left) is not None
                    or any(cell is not None and
                           max(abs(cell[0] - center[0]), abs(cell[1] - center[1])) > 4
                           for cell in (node.player, node.rival)))

        return self.children, evaluate, cutoff

    def children(self, node):
        if node.player_turn:
            for step in self.player_actions((node.player, node.delivered), node.rival):
                yield step.action, GameState(step.state[0], node.rival, step.state[1],
                                             False, node.turns_left - 1,
                                             node.local_cost + step.cost)
        else:
            steps = tuple(self.rival_steps(node.rival, node.player)) if node.rival else ()
            for action, landing in steps or (("stay", node.rival),):
                yield action, GameState(node.player, landing, node.delivered,
                                        True, node.turns_left, node.local_cost)
