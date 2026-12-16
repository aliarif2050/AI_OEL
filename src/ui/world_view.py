"""UI-only world editing, event playback and map rendering."""

from dataclasses import replace
from textwrap import fill

from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from src.planning.search import PlanOptions, replay
from src.world.model import TERRAINS, TwistSettings, World


TERRAIN_COLORS = ("#35475b", "#e9eff3", "#c8e1cc", "#dbc3a9", "#afcfe4")
PLAN_COLOR, ACTUAL_COLOR, RIVAL_COLOR = "#7457a1", "#087e76", "#af4838"
STAMP_COLOR = "#364c62"


def edited_stops(official, stops, stop_id, row, col):
    if type(stop_id) is not int or not 1 <= stop_id <= len(stops):
        raise ValueError("Choose an existing delivery stop")
    if type(row) is not int or type(col) is not int:
        raise ValueError("Use whole-number row and column coordinates")
    position = (row, col)
    if not 0 <= row < len(official.board) or not 0 <= col < len(official.board[0]):
        raise ValueError("Coordinates are outside the active grid")
    if not official.open_cell(position):
        raise ValueError("That cell is blocked")
    if position == official.start:
        raise ValueError("A delivery stop cannot overlap the depot")
    if any(stop == position for index, stop in enumerate(stops, 1) if index != stop_id):
        raise ValueError("Two delivery stops cannot occupy the same cell")
    if position not in official.component:
        raise ValueError("That cell is unreachable from the depot")
    result = list(stops)
    result[stop_id - 1] = position
    return tuple(result)


def compact_world():
    """A small teaching map with two parcels and shallow solutions."""
    grid = np.array([[0, 0, 0, 0, 0], [0, -1, 0, -1, 0],
                     [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]])
    return World(grid, (1, 3, 5, 8), (0, 0), ((0, 2), (2, 2)),
                 TwistSettings(tunnel_enabled=False, wind_enabled=False, fragile_enabled=False))


def delivery_order(route, start_mask=0):
    order = []
    for step in route:
        gained = step.state[1] & ~start_mask
        if gained:
            order.append(gained.bit_length())
        start_mask = step.state[1]
    return order


def route_segments(start, route):
    segments = []
    for step in route:
        segments.extend(move_segments(start, step.entered, step.action))
        start = step.state[0]
    return segments


def move_segments(origin, entered, action):
    if action == "teleport" and entered:
        return [(origin, entered[-1], True)]
    return [(a, b, False) for a, b in zip((origin, *entered), entered) if a != b]


def playback(result, turn):
    """Fold recorded events through the selected turn in their logged order."""
    visible = [event for event in result["events"] if event["turn"] <= turn]
    latest = visible[-1] if visible else None
    player_events = [event for event in visible if event["kind"] == "player"]
    return {
        "player": latest["player"] if latest else result["player"],
        "rival": latest["rival"] if latest else result["rival"],
        "delivered_mask": latest["delivered_mask"] if latest else result["delivered_mask"],
        "cost": latest["cumulative_cost"] if latest else result["travel_cost"],
        "slips": sum(event["slip"] for event in player_events),
        "replans": sum(event["kind"] == "replan" for event in visible),
        "interferences": sum(event["kind"] == "interference" for event in visible),
        "segments": [segment for event in player_events for segment in
                     move_segments(event["origin"], event["entered"], event["actual_action"])],
        "events": [event for event in visible if event["turn"] == turn],
    }


def dispatcher_route(world, arguments, result):
    """Rebuild and replay the observed route using the tool's effective settings."""
    settings = replace(world.settings, tunnel_enabled=result["tunnel_enabled"],
                       wind_enabled=result["wind_enabled"], fragile_enabled=result["fragile_enabled"])
    active = world if settings == world.settings else replace(world, settings=settings)
    options = PlanOptions(arguments.get("first_stop"), tuple(arguments.get("avoid_terrains", ())),
                          arguments.get("max_cost"))
    steps, end, cost = replay(active, (active.start, 0), result["route_actions"], options)
    if (cost, len(steps), end[1]) != (result["route_cost"], result["action_count"], active.goal_mask):
        raise ValueError("The route trace could not be verified")
    return active, steps


def map_figure(world, stamp, *, player=None, rival=None, delivered=0, segments=(),
               trail_label="Planned route", interference=()):
    rows, cols = world.grid.shape
    figure = Figure(figsize=(7.4, 6.35) if rows > 10 else (7.4, 4.65), facecolor="white")
    ax = figure.add_axes((.10, .23 if rows > 10 else .30, .80, .70 if rows > 10 else .60))
    ax.imshow(world.grid, cmap=ListedColormap(TERRAIN_COLORS), vmin=-1, vmax=3,
              interpolation="nearest")
    ax.set_xlabel("Column", labelpad=5, color=STAMP_COLOR)
    ax.set_ylabel("Row", labelpad=5, color=STAMP_COLOR)
    for axis, size in ((ax.xaxis, cols), (ax.yaxis, rows)):
        axis.set_ticks(range(0, size, 2 if size > 12 else 1))
        axis.set_ticks(np.arange(size + 1) - .5, minor=True)
    ax.grid(which="minor", color="white", alpha=.32, linewidth=.45)
    ax.tick_params(axis="both", which="both", length=0, labelsize=8, colors=STAMP_COLOR)
    for spine in ax.spines.values():
        spine.set_color("#cfdae4")
    color = ACTUAL_COLOR if trail_label == "Actual movement" else PLAN_COLOR
    jumped = set()
    for a, b, jump in segments:
        if jump:
            jumped.update((a, b))
        else:
            ax.plot((a[1], b[1]), (a[0], b[0]), color=color, lw=2.1,
                    solid_capstyle="round", zorder=3, alpha=.80)
    for row, col in sorted(jumped):
        ax.scatter(col, row, s=115, edgecolors=color, facecolors="none", linewidths=1.8, zorder=5)
    for row, col in world.endpoints or ():
        ax.scatter(col, row, s=51, marker="D", c="#dfc8ff", edgecolors="#583a86", zorder=6)
    if world.settings.wind_enabled:
        ax.text(.99, 1.025, "Wind east →", ha="right", transform=ax.transAxes,
                fontsize=9, color=ACTUAL_COLOR, weight="bold")
    ax.scatter(world.start[1], world.start[0], marker="s", s=55, c="#233c5c",
               edgecolors="white", linewidths=.75, zorder=7)
    for i, (row, col) in enumerate(world.stops, 1):
        complete = bool(delivered & (1 << (i - 1)))
        fragile = world.settings.fragile_enabled and i == world.settings.fragile_stop
        ax.scatter(col, row, s=105, c="#087e76" if complete else "#fefaf0",
                   edgecolors="#dd8326" if fragile else "#304d65", linewidths=1.55, zorder=8)
        ax.text(col, row, str(i), ha="center", va="center", weight="bold", fontsize=8,
                color="white" if complete else "#203851", zorder=9)
    for row, col in interference:
        ax.scatter(col, row, marker="x", s=124, c="#fb7534", linewidths=2.3, zorder=8)
    if player is not None:
        ax.scatter(player[1], player[0], s=180, facecolors="none", edgecolors="#087e76",
                   linewidths=2.1, zorder=10)
    if rival is not None:
        ax.scatter(rival[1], rival[0], s=86, marker="X", c=RIVAL_COLOR,
                   edgecolors="white", linewidths=.8, zorder=10)

    terrain = [Patch(facecolor=swatch, edgecolor="#d0dae3",
                     label=name if index == 0 else f"{name} · {world.costs[index - 1]}")
               for index, (swatch, name) in enumerate(zip(TERRAIN_COLORS, ("Blocked", *(t.title() for t in TERRAINS))))]
    markers = []
    for label, marker, face, edge in (
        ("Depot", "s", "#233c5c", "#233c5c"),
        ("Pending stop", "o", "#fefaf0", "#304d65"),
        ("Delivered", "o", "#087e76", "#087e76"),
        ("Player", "o", "none", "#087e76"),
        ("Rival", "X", RIVAL_COLOR, RIVAL_COLOR),
        ("Tunnel", "D", "#dfc8ff", "#583a86"),
        ("Fragile stop", "o", "none", "#dd8326"),
        ("Blocker interference", "x", "none", "#fb7534"),
        ("Teleport jump", "o", "none", color),
    ):
        if ((label == "Tunnel" and not world.endpoints)
                or (label == "Fragile stop" and not world.settings.fragile_enabled)
                or (label == "Blocker interference" and not interference)
                or (label == "Teleport jump" and not jumped)
                or (label == "Rival" and rival is None)
                or (label == "Player" and player is None)):
            continue
        markers.append(Line2D([], [], marker=marker, color=edge, markerfacecolor=face, linestyle="none",
                              markeredgewidth=1.4, markersize=6, label=label))
    if segments:
        markers.append(Line2D([], [], color=color, lw=2, label=trail_label))
    figure.legend(handles=terrain + markers, loc="lower center", bbox_to_anchor=(.5, .077),
                  frameon=False, ncol=5, fontsize=7.5, labelcolor=STAMP_COLOR)
    figure.text(.5, .025, fill(stamp, width=115), ha="center", va="center", fontsize=6.8,
                color=STAMP_COLOR)
    return figure
