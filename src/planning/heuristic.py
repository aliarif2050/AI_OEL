"""Relaxed directed distances and the delivery spanning-tree lower bound."""

from collections import deque
from heapq import heappop, heappush
from math import inf, isfinite


HEURISTICS = ("zero", "farthest", "custom", "weighted", "nearest")


def reverse_ucs(incoming, stop):
    distances = {stop: 0}
    frontier = [(0, stop)]
    while frontier:
        cost, position = heappop(frontier)
        if cost != distances[position]:
            continue
        for previous, forward_cost in incoming[position]:
            candidate = cost + forward_cost
            if candidate < distances.get(previous, inf):
                distances[previous] = candidate
                heappush(frontier, (candidate, previous))
    return distances


class RelaxedHeuristic:
    def __init__(self, world):
        # Per-world cache. An edited world gets fresh movement and distance tables.
        self.world = world
        incoming = {p: [] for p in world.moves}
        for origin, moves in world.moves.items():
            for move in moves:
                incoming[move.landing].append((origin, move.base_cost))
        self.distances = tuple(reverse_ucs(incoming, stop) for stop in world.stops)
        self.tree_cache = {0: 0}

    def distance(self, position, stop_index):
        return self.distances[stop_index].get(position, inf)

    def tree_cost(self, mask, remaining):
        if mask in self.tree_cache:
            return self.tree_cache[mask]
        # Prim: repeatedly attach the remaining stop with the cheapest link.
        world = self.world
        attached = remaining[0]
        cheapest = {index: inf for index in remaining[1:]}
        total = 0
        while cheapest:
            for index in cheapest:
                weight = min(self.distance(world.stops[attached], index),
                             self.distance(world.stops[index], attached))
                cheapest[index] = min(cheapest[index], weight)
            attached = min(cheapest, key=cheapest.get)
            total += cheapest.pop(attached)
        self.tree_cache[mask] = total
        return total

    def value(self, state, name="custom", weight=2):
        position, delivered = state
        mask = self.world.goal_mask & ~delivered
        if name == "zero" or not mask:
            return 0
        remaining = [i for i in range(len(self.distances)) if mask & (1 << i)]
        distances = [self.distance(position, i) for i in remaining]
        if name == "farthest":
            bound = max(distances)
        elif name == "nearest":
            bound = min(distances)
        else:
            bound = min(distances) + self.tree_cost(mask, remaining)
        if not isfinite(bound):
            return 0
        return bound * weight if name == "weighted" else bound


def consistency_audit(world):
    heuristic = RelaxedHeuristic(world)
    start = (world.start, 0)
    values = {start: heuristic.value(start)}
    queue = deque([start])
    edges = 0
    max_violation = 0
    counterexamples = []
    nonzero_goals = []
    while queue:
        state = queue.popleft()
        current = values[state]
        if state[1] == world.goal_mask and current != 0:
            nonzero_goals.append((state, current))
        for transition in world.successors(state):
            edges += 1
            child = transition.state
            if child not in values:
                values[child] = heuristic.value(child)
                queue.append(child)
            excess = current - transition.cost - values[child]
            if excess > 0:
                max_violation = max(max_violation, excess)
                counterexamples.append({
                    "state": state, "action": transition.action, "next_state": child,
                    "cost": transition.cost, "h": current, "next_h": values[child],
                    "excess": excess,
                })
    return {
        "states": len(values), "transitions": edges,
        "violations": len(counterexamples), "max_violation": max_violation,
        "counterexamples": counterexamples, "nonzero_goals": nonzero_goals,
    }
