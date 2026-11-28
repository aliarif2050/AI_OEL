"""Depth-limited Minimax and Alpha-Beta with deterministic action ordering."""

from dataclasses import dataclass, field
from math import inf
from time import perf_counter


METHODS = ("minimax", "alpha_beta", "ordered")


@dataclass
class TacticalResult:
    status: str = "solved"
    action: str | None = None
    value: float | None = None
    visited: int = 0
    ordering_evaluations: int = 0
    ordering_seconds: float = 0
    elapsed_seconds: float = 0
    # Only Minimax promises exact backed-up values for every root child.
    root_action_values: dict = field(default_factory=dict)


def search(root, depth, children, evaluate, cutoff, *, method="ordered", deadline=inf,
           root_preference=()):
    if type(depth) is not int or depth < 0 or method not in METHODS:
        raise ValueError("Expected a nonnegative depth and a known adversarial method")
    result = TacticalResult()
    started = perf_counter()

    def visit(node, plies, alpha, beta, is_root=False):
        if perf_counter() >= deadline:
            raise TimeoutError
        result.visited += 1
        if plies == 0 or cutoff(node):
            return evaluate(node), None

        moves = list(children(node))
        if not moves:
            return evaluate(node), None
        maximize = node.player_turn
        if method == "ordered":
            ordering_started = perf_counter()
            # Python's stable sort preserves the original action order on ties.
            moves.sort(key=lambda move: evaluate(move[1]), reverse=maximize)
            result.ordering_seconds += perf_counter() - ordering_started
            result.ordering_evaluations += len(moves)
        if is_root and root_preference:
            # Visit preferred actions first and keep the incumbent on equality.
            # A later Alpha-Beta bound equal to the incumbent cannot prove a tie.
            ordering_started = perf_counter()
            rank = {action: index for index, action in enumerate(root_preference)}
            moves.sort(key=lambda move: rank.get(move[0], len(rank)))
            result.ordering_seconds += perf_counter() - ordering_started

        best_value = -inf if maximize else inf
        best_action = None
        for action, child in moves:
            value, _ = visit(child, plies - 1, alpha, beta)
            if is_root and method == "minimax":
                result.root_action_values[action] = value
            if best_action is None or (value > best_value if maximize else value < best_value):
                best_value, best_action = value, action
            if method != "minimax":
                if maximize:
                    alpha = max(alpha, best_value)
                else:
                    beta = min(beta, best_value)
                if alpha >= beta:
                    break
        return best_value, best_action

    try:
        result.value, result.action = visit(root, depth, -inf, inf, is_root=True)
        if perf_counter() >= deadline:
            raise TimeoutError
    except TimeoutError:
        result.status = "search_timeout"
        result.value = result.action = None
    except MemoryError:
        result.status = "memory_failure"
    result.elapsed_seconds = perf_counter() - started
    return result
