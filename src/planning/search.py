"""Classical search over (position, delivered_mask) states."""

from collections import deque
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count
from math import inf, isfinite
from time import perf_counter
import tracemalloc

from src.planning.heuristic import HEURISTICS, RelaxedHeuristic
from src.world.model import State, TERRAINS, Transition, position_tuple


ALGORITHMS = ("bfs", "ucs", "dls", "ids", "greedy", "astar")
DEFAULT_DEPTH_LIMITS = {"dls": 30, "ids": 36}


@dataclass(frozen=True)
class PlanOptions:
    first_stop: int | None = None
    avoid_terrains: tuple[str, ...] = ()
    max_cost: int | None = None


@dataclass(frozen=True)
class Limits:
    max_seconds: float | None = 2.0
    max_bytes: int | None = None
    max_depth: int | None = None


@dataclass
class SearchResult:
    status: str
    start: State | None = None
    route: list[Transition] = field(default_factory=list)
    cost: int | None = None
    actions: int | None = None
    expanded: int = 0
    generated: int = 0
    max_depth: int = 0
    search_seconds: float = 0.0
    preprocessing_seconds: float = 0.0
    elapsed_seconds: float = 0.0
    peak_bytes: int | None = None
    message: str = ""


@dataclass(slots=True)
class Node:
    state: State
    cost: int = 0
    depth: int = 0
    parent: "Node | None" = None
    transition: Transition | None = None

    def child(self, transition):
        return Node(transition.state, self.cost + transition.cost,
                    self.depth + 1, self, transition)


class LimitReached(Exception):
    pass


class SearchRun:
    def __init__(self, world, options, avoid, limits, result, started):
        self.world = world
        self.options = options
        self.avoid = avoid
        self.limits = limits
        self.result = result
        self.deadline = inf if limits.max_seconds is None else started + limits.max_seconds

    def check_limits(self):
        if perf_counter() >= self.deadline:
            raise LimitReached("timeout")
        if (self.limits.max_bytes is not None
                and tracemalloc.get_traced_memory()[1] > self.limits.max_bytes):
            raise LimitReached("memory_limit")

    def visit(self, node):
        self.check_limits()
        self.result.max_depth = max(self.result.max_depth, node.depth)

    def children(self, node, *, expand=True):
        if expand:
            self.result.expanded += 1
        for transition in self.world.successors(
            node.state, first_stop=self.options.first_stop, avoid=self.avoid
        ):
            self.check_limits()
            self.result.generated += 1
            yield transition


def breadth_first(run, root):
    frontier = deque([root])
    seen = {root.state}
    while frontier:
        node = frontier.popleft()
        run.visit(node)
        if node.state[1] == run.world.goal_mask:
            return "solved", node
        for step in run.children(node):
            if step.state not in seen:
                seen.add(step.state)
                frontier.append(node.child(step))
    return "unreachable", None


def best_cost_search(run, root, estimate):
    """UCS with a zero estimate, or A* with the supplied estimate."""
    order = count()
    best = {root.state: 0}
    frontier = [(estimate(root.state), next(order), root)]
    while frontier:
        run.check_limits()
        _, _, node = heappop(frontier)
        if node.cost != best[node.state]:
            continue
        run.visit(node)
        if node.state[1] == run.world.goal_mask:
            return "solved", node
        for step in run.children(node):
            cost = node.cost + step.cost
            if cost < best.get(step.state, inf):
                best[step.state] = cost
                child = node.child(step)
                heappush(frontier, (cost + estimate(step.state), next(order), child))
    return "unreachable", None


def greedy_best_first(run, root, estimate):
    order = count()
    frontier = [(estimate(root.state), next(order), root)]
    seen = {root.state}
    while frontier:
        _, _, node = heappop(frontier)
        run.visit(node)
        if node.state[1] == run.world.goal_mask:
            return "solved", node
        for step in run.children(node):
            if step.state not in seen:
                seen.add(step.state)
                heappush(frontier, (estimate(step.state), next(order), node.child(step)))
    return "unreachable", None


def depth_limited(run, root, limit):
    """DFS with a stack of suspended successor iterators and a current-path set."""
    on_path = {root.state}
    stack = []
    node = root
    cutoff = False

    while True:
        run.visit(node)
        if node.state[1] == run.world.goal_mask:
            return "solved", node
        if node.depth == limit:
            # A leaf causes cutoff only if there is a continuation off the current path.
            for step in run.children(node, expand=False):
                if step.state not in on_path:
                    cutoff = True
                    break
            on_path.remove(node.state)
        else:
            stack.append((node, run.children(node)))

        while stack:
            parent, children = stack[-1]
            step = next(children, None)
            if step is None:
                stack.pop()
                on_path.remove(parent.state)
            elif step.state not in on_path:
                node = parent.child(step)
                on_path.add(node.state)
                break
        else:
            return ("depth_cutoff" if cutoff else "unreachable"), None


def iterative_deepening(run, root, limit):
    for depth in range(limit + 1):
        status, node = depth_limited(run, root, depth)
        if status != "depth_cutoff":
            return status, node
    return "depth_cutoff", None


def checked_request(world, start, options, limits, algorithm, heuristic, weight):
    if algorithm not in ALGORITHMS or heuristic not in HEURISTICS:
        raise ValueError("Unknown search algorithm or heuristic")
    if type(weight) not in (int, float) or not isfinite(weight) or weight < 1:
        raise ValueError("The heuristic weight must be finite and at least 1")
    if start is None:
        start = (world.start, 0)
    if not isinstance(start, (tuple, list)) or len(start) != 2:
        raise ValueError("Expected a position and delivered mask")
    position, mask = position_tuple(start[0]), start[1]
    if not world.open_cell(position) or type(mask) is not int or not 0 <= mask <= world.goal_mask:
        raise ValueError("Invalid start position or delivered mask")
    stop = options.first_stop
    if stop is not None and (type(stop) is not int or not 1 <= stop <= len(world.stops)):
        raise ValueError("First stop must be a valid one-based stop ID")
    if not isinstance(options.avoid_terrains, (tuple, list, set, frozenset)):
        raise ValueError("Avoided terrains must be a collection of terrain names")
    avoid = frozenset(TERRAINS.index(terrain) for terrain in options.avoid_terrains)
    for value in (options.max_cost, limits.max_depth, limits.max_bytes):
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError("Cost, depth and byte limits must be nonnegative integers")
    seconds = limits.max_seconds
    if seconds is not None and (
        type(seconds) not in (float, int) or not isfinite(seconds) or seconds < 0
    ):
        raise ValueError("Runtime limit must be finite and nonnegative")
    return (position, mask), avoid


def plan(world, algorithm="astar", *, start=None, options=PlanOptions(),
         limits=Limits(), heuristic="custom", weight=2, measure_memory=True):
    """Search one full delivery task under the requested algorithm and constraints."""
    started = perf_counter()
    result = SearchResult("invalid_input")
    try:
        result.start, avoid = checked_request(
            world, start, options, limits, algorithm, heuristic, weight
        )
    except (ValueError, OverflowError) as error:
        result.message = str(error)
        result.elapsed_seconds = perf_counter() - started
        return result

    run = SearchRun(world, options, avoid, limits, result, started)
    estimate = zero_heuristic
    root = Node(result.start)
    trace = measure_memory or limits.max_bytes is not None
    tracing_started = False
    node = None
    search_started = None
    try:
        if perf_counter() >= run.deadline:
            raise LimitReached("timeout")
        if algorithm in ("astar", "greedy") and heuristic != "zero" and root.state[1] != world.goal_mask:
            preprocess_started = perf_counter()
            relaxed = RelaxedHeuristic(world)
            result.preprocessing_seconds = perf_counter() - preprocess_started

            def estimate(state):
                return relaxed.value(state, heuristic, weight)

        if trace:
            if tracemalloc.is_tracing():
                raise RuntimeError("Measured search needs its own tracemalloc session")
            tracemalloc.start()
            tracing_started = True
        search_started = perf_counter()
        run.check_limits()

        if algorithm == "bfs":
            result.status, node = breadth_first(run, root)
        elif algorithm in ("ucs", "astar"):
            result.status, node = best_cost_search(run, root, estimate)
        elif algorithm == "greedy":
            result.status, node = greedy_best_first(run, root, estimate)
        elif algorithm == "dls":
            depth = DEFAULT_DEPTH_LIMITS["dls"] if limits.max_depth is None else limits.max_depth
            result.status, node = depth_limited(run, root, depth)
        else:
            depth = DEFAULT_DEPTH_LIMITS["ids"] if limits.max_depth is None else limits.max_depth
            result.status, node = iterative_deepening(run, root, depth)
        run.check_limits()
    except LimitReached as error:
        result.status = str(error)
        node = None
    finally:
        if search_started is not None:
            result.search_seconds = perf_counter() - search_started
        if tracing_started:
            result.peak_bytes = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()

    if node is not None:
        result.cost, result.actions = node.cost, node.depth
        while node.parent is not None:
            result.route.append(node.transition)
            node = node.parent
        result.route.reverse()
        if options.max_cost is not None and result.cost > options.max_cost:
            optimal = algorithm == "ucs" or (
                algorithm == "astar" and (heuristic != "weighted" or weight == 1)
            )
            result.status = "budget_exceeded" if optimal else "budget_unverified"
            if optimal:
                result.message = "The optimal route exceeds the budget."
            else:
                result.message = "The returned route exceeds the budget. Feasibility is unknown."
    result.elapsed_seconds = perf_counter() - started
    return result


def zero_heuristic(_state):
    return 0


def replay(world, start, actions, options=PlanOptions()):
    """Execute action names afresh, independent of search parent links and costs."""
    state = start
    avoid = frozenset(TERRAINS.index(name) for name in options.avoid_terrains)
    route = []
    for action in actions:
        for transition in world.successors(state, first_stop=options.first_stop, avoid=avoid):
            if transition.action == action:
                route.append(transition)
                state = transition.state
                break
        else:
            raise ValueError(f"Illegal replay action {action!r} at {state}")
    return route, state, sum(step.cost for step in route)
