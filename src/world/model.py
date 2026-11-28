"""Validated grid and shared deterministic movement and delivery rules."""

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TERRAINS = ("road", "grass", "mud", "ford")
BLOCKED, ROAD, GRASS, MUD, FORD = range(-1, 4)
CARDINAL = (("north", (-1, 0)), ("east", (0, 1)),
            ("south", (1, 0)), ("west", (0, -1)))
OFFICIAL_COUNTS = (128, 166, 112, 86, 37)

Position = tuple[int, int]
State = tuple[Position, int]


@dataclass(frozen=True)
class TwistSettings:
    tunnel_enabled: bool = True
    wind_enabled: bool = True
    fragile_enabled: bool = True
    fragile_stop: int = 2
    fragile_surcharge: int = 4
    tunnel_endpoints: tuple[Position, Position] | None = None


class Move(NamedTuple):
    action: str
    landing: Position
    entered: tuple[Position, ...]
    base_cost: int


class Transition(NamedTuple):
    action: str
    state: State
    cost: int
    entered: tuple[Position, ...]


def cost_map_numpy(grid, costs):
    """Use code + 1 to make blocked cells index zero."""
    return np.asarray((-1, *costs))[grid + 1]


def cost_map_python(grid, costs):
    lookup = (-1, *costs)
    return [[lookup[code + 1] for code in row] for row in grid]


def position_tuple(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(part) is not int for part in value)):
        raise ValueError("Expected a row and column as two integers")
    return tuple(value)


@dataclass(frozen=True, eq=False)
class World:
    grid: np.ndarray
    costs: tuple[int, ...]
    start: Position
    stops: tuple[Position, ...]
    settings: TwistSettings = TwistSettings()
    board: tuple = field(init=False, repr=False)
    entry_costs: tuple = field(init=False, repr=False)
    stop_bits: MappingProxyType = field(init=False, repr=False)
    goal_mask: int = field(init=False)
    endpoints: tuple[Position, Position] | None = field(init=False)
    component: frozenset[Position] = field(init=False, repr=False)
    moves: MappingProxyType = field(init=False, repr=False)

    def __post_init__(self):
        grid = np.asarray(self.grid)
        if (grid.ndim != 2 or not all(grid.shape)
                or not np.issubdtype(grid.dtype, np.integer)
                or not np.isin(grid, (-1, 0, 1, 2, 3)).all()):
            raise ValueError("Expected a nonempty 2D integer grid with terrain codes -1 through 3")
        costs = tuple(self.costs)
        if len(costs) != len(TERRAINS) or any(type(c) is not int or c < 0 for c in costs):
            raise ValueError("Expected four nonnegative integer terrain costs")
        start = position_tuple(self.start)
        stops = tuple(position_tuple(stop) for stop in self.stops)
        if not stops or len(set(stops)) != len(stops) or start in stops:
            raise ValueError("Delivery stops must be distinct and separate from the depot")

        # Fixed world data keeps precomputed movement and heuristic tables valid.
        grid = np.frombuffer(grid.tobytes(), dtype=grid.dtype).reshape(grid.shape)
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "costs", costs)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "stops", stops)
        object.__setattr__(self, "board", tuple(map(tuple, grid.tolist())))
        object.__setattr__(self, "entry_costs", tuple(map(tuple, cost_map_numpy(grid, costs).tolist())))
        if not all(self.open_cell(p) for p in (start, *stops)):
            raise ValueError("Depot and stops must be on traversable cells")
        component = self.cardinal_component()
        if not component.issuperset(stops):
            raise ValueError("All delivery stops must be reachable by cardinal walking")
        object.__setattr__(self, "component", frozenset(component))
        object.__setattr__(self, "stop_bits",
                           MappingProxyType({p: 1 << i for i, p in enumerate(stops)}))
        object.__setattr__(self, "goal_mask", (1 << len(stops)) - 1)

        settings = self.settings
        if any(type(flag) is not bool for flag in
               (settings.tunnel_enabled, settings.wind_enabled, settings.fragile_enabled)):
            raise ValueError("Twist switches must be booleans")
        if settings.fragile_enabled and (
            type(settings.fragile_stop) is not int or not 1 <= settings.fragile_stop <= len(stops)
            or type(settings.fragile_surcharge) is not int or settings.fragile_surcharge < 0
        ):
            raise ValueError("Enabled fragile handling needs a valid stop and nonnegative integer surcharge")
        object.__setattr__(self, "endpoints", self.select_endpoints() if settings.tunnel_enabled else None)
        moves = {}
        for row, cells in enumerate(self.board):
            for col, code in enumerate(cells):
                if code != BLOCKED:
                    p = (row, col)
                    moves[p] = tuple(self.resolve_moves(p))
        object.__setattr__(self, "moves", MappingProxyType(moves))

    def open_cell(self, position, occupied=()):
        row, col = position
        return (0 <= row < len(self.board) and 0 <= col < len(self.board[0])
                and self.board[row][col] != BLOCKED and position not in occupied)

    def cardinal_component(self):
        seen = {self.start}
        queue = deque([self.start])
        while queue:
            row, col = queue.popleft()
            for _, (dr, dc) in CARDINAL:
                p = (row + dr, col + dc)
                if p not in seen and self.open_cell(p):
                    seen.add(p)
                    queue.append(p)
        return seen

    def select_endpoints(self):
        roads = sorted((r, c) for r, c in self.component
                       if self.board[r][c] == ROAD and (r, c) != self.start
                       and (r, c) not in self.stop_bits)
        if len(roads) < 2:
            raise ValueError("Enabled tunnels require two eligible road cells")
        if self.settings.tunnel_endpoints is not None:
            a, b = map(position_tuple, self.settings.tunnel_endpoints)
            if a == b or a not in roads or b not in roads:
                raise ValueError("Tunnel endpoints must be distinct eligible road cells")
            return tuple(sorted((a, b)))

        # Visit lexicographically sorted pairs and keep the first maximum.
        best_distance = -1
        for i, a in enumerate(roads):
            for b in roads[i + 1:]:
                distance = abs(a[0] - b[0]) + abs(a[1] - b[1])
                if distance > best_distance:
                    best_distance = distance
                    best_pair = (a, b)
        return best_pair

    def resolve_moves(self, position, occupied=()):
        """Resolve base movement in N/E/S/W, wind, tunnel order."""
        row, col = position
        for action, (dr, dc) in CARDINAL:
            r, c = landing = (row + dr, col + dc)
            if self.open_cell(landing, occupied):
                yield Move(action, landing, (landing,), self.entry_costs[r][c])
        east = (row, col + 1)
        if (self.settings.wind_enabled and self.open_cell(east, occupied)
                and self.board[row][col + 1] == GRASS):
            beyond = (row, col + 2)
            if self.open_cell(beyond, occupied):
                yield Move("ride_wind", beyond, (east, beyond), self.entry_costs[row][col + 2])
            else:
                yield Move("ride_wind", east, (east,), self.entry_costs[row][col + 1])
        if self.endpoints and position in self.endpoints:
            a, b = self.endpoints
            exit_cell = b if position == a else a
            if self.open_cell(exit_cell, occupied):
                yield Move("teleport", exit_cell, (exit_cell,), 1)

    def fragile_landing_surcharge(self, landing, delivered_mask):
        settings = self.settings
        if settings.fragile_enabled and not delivered_mask & (1 << (settings.fragile_stop - 1)):
            r, c = landing
            if self.board[r][c] in (MUD, FORD):
                return settings.fragile_surcharge
        return 0

    def successors(self, state, *, first_stop=None, avoid=(), occupied=()):
        """Yield legal actions with full transition details and final landing delivery."""
        position, mask = state
        moves = self.resolve_moves(position, occupied) if occupied else self.moves[position]
        first_bit = 0 if first_stop is None else 1 << (first_stop - 1)
        for action, landing, entered, base_cost in moves:
            if avoid and any(self.board[r][c] in avoid for r, c in entered):
                continue
            # Tunnel exits are always road. Charge using the mask before delivery.
            cost = base_cost + self.fragile_landing_surcharge(landing, mask)
            bit = self.stop_bits.get(landing, 0)
            if first_bit and not mask & first_bit and bit != first_bit:
                bit = 0
            yield Transition(action, (landing, mask | bit), cost, entered)


def load_official(config=ROOT / "config", settings=TwistSettings()):
    """Load the original instance files without changing them."""
    config = Path(config)
    metadata = json.loads((config / "instance.json").read_text(encoding="utf-8-sig"))
    if not isinstance(metadata, dict) or metadata.get("instance_id") != "eb47ac61":
        raise ValueError("Expected instance eb47ac61")
    grid = np.load(config / f"grid_{metadata['instance_id']}.npy", allow_pickle=False)
    if metadata.get("grid_size") != 23 or grid.shape != (23, 23):
        raise ValueError("Official grid dimensions must be 23 x 23")
    terrain_cost = metadata.get("terrain_cost")
    if not isinstance(terrain_cost, dict) or set(terrain_cost) != set(TERRAINS):
        raise ValueError("Instance must specify each terrain cost")
    density = metadata.get("obstacle_density")
    if type(density) not in (int, float) or not 0 <= density <= 1:
        raise ValueError("Invalid configured obstacle density")
    world = World(grid, tuple(terrain_cost[t] for t in TERRAINS),
                  metadata["start"], tuple(metadata["delivery_stops"]), settings)
    counts = terrain_counts(world.grid)
    if tuple(counts.values()) != OFFICIAL_COUNTS:
        raise ValueError("Official grid terrain counts do not match the expected counts")
    if len(world.stops) != 5:
        raise ValueError("Official instance must contain five delivery stops")
    return world, metadata


def terrain_counts(grid):
    return {name: int(np.count_nonzero(grid == code))
            for code, name in enumerate(("blocked", *TERRAINS), start=-1)}
