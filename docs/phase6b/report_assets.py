"""Replay the report's numbered tables and figures from the accepted evidence."""

import json
from pathlib import Path
from shutil import copyfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAMES = {"astar": "A*", "bfs": "BFS", "ucs": "UCS", "greedy": "Greedy",
         "dls": "DLS", "ids": "IDS"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def mean(row, key, digits=1, scale=1):
    value = row[key]["mean"]
    return "—" if value is None else f"{value * scale:,.{digits}f}"


def estimate(row, key, digits=1, scale=1):
    lo, hi = row[key]["ci95"]
    return f"{mean(row, key, digits, scale)}\n[{lo * scale:,.{digits}f}, {hi * scale:,.{digits}f}]"


def proportion(row, key):
    x = row[key]
    lo, hi = x["ci95"]
    return f'{x["count"]}/{x["n"]}\n[{lo:.1%}, {hi:.1%}]'


def tables(batch):
    def summary(name):
        return read(batch / "report_ready" / "tables" / f"{name}.json")["rows"]

    result = {}

    def table(key, title, widths, headers, rows):
        result[key] = {"title": title, "widths": widths, "headers": headers, "rows": list(rows)}

    table("peas", "Performance, environment, actuators and sensors (PEAS)", [0.22, 0.78], ("Element", "Description"), [
        ("Performance", "All deliveries, low travel cost and timely completion despite slips and the blocker."),
        ("Environment", "Weighted grid, walls, depot, five stops, tunnel endpoints, eastward wind and moving blocker."),
        ("Actuators", "Cardinal moves, explicit teleport and wind ride, plus wait in the episode."),
        ("Sensors", "Terrain, coordinates, delivery mask, twist settings, blocker occupancy and observed landing."),
    ])
    official = [row for row in summary("classical") if row["track"] == "official"]
    table("classical", "Official planner results with fragile handling enabled", [.19, .21, .14, .15, .31],
          ("Planner", "Status", "Cost", "Moves", "Expanded"), (
        (NAMES[x["algorithm"]], next(iter(x["statuses"])), mean(x, "cost_if_solved", 0),
         mean(x, "actions_if_solved", 0), mean(x, "expanded", 0)) for x in official))

    table("heuristics", "A* across 30 full-city cases, means and 95% intervals", [.23, .25, .24, .28],
          ("Estimate", "Expanded", "Time (ms)", "Peak (KiB)"), (
        (x["heuristic"].title(), estimate(x, "expanded", 0),
         estimate(x, "runtime_s", 2, 1000), estimate(x, "traced_peak_KiB", 0))
        for x in summary("heuristics") if x["track"] == "full"))

    weighted = [x for x in summary("weighted") if x["track"] == "official"]
    rows = [("1", mean(weighted[0], "optimum_if_paired", 0), "0", "0.00",
             mean(weighted[0], "astar_expanded", 0), mean(weighted[0], "astar_runtime_s", 2, 1000))]
    rows += [(f'{x["weight"]:g}', mean(x, "weighted_cost_if_paired", 0), mean(x, "absolute_gap", 0),
              mean(x, "percent_gap", 2), mean(x, "weighted_expanded", 0),
              mean(x, "weighted_runtime_s", 2, 1000)) for x in weighted]
    table("weighted", "Weighted A* on the official city, fragile enabled", [.12, .13, .14, .17, .21, .23],
          ("w", "Cost", "Gap", "Gap %", "Expanded", "Time (ms)"), rows)

    table("memory", "Tight traced-memory caps on 30 compact cases per row", [.19, .25, .10, .22, .24],
          ("Cap / alg.", "Solved / Wilson", "Cap fails", "Expanded", "Cost if solved"), (
        (f'{x["cap_KiB"]:g} KiB\n{NAMES[x["algorithm"]]}', proportion(x, "success"),
         str(x["memory_limit_failures"]), estimate(x, "expanded", 1), estimate(x, "cost_if_solved", 1))
        for x in summary("memory_supplement")))

    game = {(x["depth"], x["method"]): x for x in summary("adversarial")
            if x["root_set"] == "generated_MAX"}
    table("pruning", "Mean visited nodes and milliseconds on 30 matched roots", [.11, .22, .22, .22, .23],
          ("Depth", "Minimax\nN / ms", "Fixed AB\nN / ms", "Ordered AB\nN / ms", "Pruned %\nFixed / ord."), (
        (str(d), *(f'{mean(game[d, method], "nodes")}\n{mean(game[d, method], "runtime_s", 2, 1000)}'
          for method in ("minimax", "alpha_beta", "ordered")),
         f'{mean(game[d, "alpha_beta"], "pruned_pct", 2)}\n{mean(game[d, "ordered"], "pruned_pct", 2)}')
        for d in range(2, 6)))

    profiles = {"default_slip": "Default\n0.20", "selected_slip": "Selected\n0.20",
                "selected_zero": "Selected\n0", "control_slip": "No blocker\n0.20",
                "control_zero": "No blocker\n0"}
    table("holdout", "Holdout outcomes, counts and Wilson 95% intervals", [.24, .26, .26, .24],
          ("Policy / slip", "Win", "Draw", "Loss"), (
        (profiles[x["profile"]], *(proportion(x, key) for key in ("win", "draw", "loss")))
        for x in summary("holdout") if x["set"] == "primary"))

    table("dispatcher", "Dispatcher task success, proposals and rejections", [.20, .22, .29, .14, .15],
          ("Suite", "Mode", "Success / Wilson", "Calls", "Rejects"), (
        ("Official" if x["suite"] == "official_retest" else "Generated", x["mode"].title(),
         proportion(x, "success"), str(x["tool_proposals"]), str(x["rejections"]))
        for x in summary("dispatcher") if x["suite"] in ("official_retest", "generated")))

    official_requests = read(batch / "inputs" / "dispatch_benchmark_assessed.json")["rows"]
    table("requests", "Twenty fixed official dispatcher requests", [.10, .90], ("ID", "Request"),
          ((str(row["id"]), row["request"]) for row in official_requests))

    manifest = read(batch / "scenario_manifest.json")
    g = manifest["groups"]
    table("configuration", "Frozen experimental scenario sets", [.31, .12, .57],
          ("Set", "n", "Use"), [
        ("Official", "1", "Instance checks, route and tactical baselines, consistency and fixed dispatcher suite"),
        ("Full city", str(len(g["full"])), "Six planners, heuristics, weights, tactical roots and generated dispatcher cases"),
        ("Compact", str(len(g["compact"])), "Six planners and both memory studies"),
        ("Training", str(len(g["train"])), "Three weight candidates at p = 0.20"),
        ("Holdout", str(len(g["holdout"])), "Five blocker/slip profiles"),
        ("Reserve", str(len(g["reserve"])), "Predeclared replacements; unused"),
    ])
    return result


def architecture(path, members):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(3.5, 2.24), dpi=300, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    boxes = {
        "Streamlit UI": (.24, .89), "Local LLM": (.76, .89),
        "Route planner": (.16, .45), "Dispatcher validator": (.73, .68),
        "Episode simulator": (.50, .45), "Tunnel inspection": (.84, .45),
        "Shared world rules": (.50, .22),
    }
    arrows = [
        ((.20, .84), (.16, .51)), ((.30, .84), (.48, .51)), ((.39, .89), (.62, .89)),
        ((.76, .84), (.73, .73)), ((.66, .64), (.25, .51)),
        ((.72, .63), (.54, .51)), ((.79, .63), (.83, .51)),
        ((.39, .45), (.26, .45)),
        ((.18, .39), (.40, .27)), ((.50, .39), (.50, .27)), ((.80, .39), (.59, .27)),
    ]
    for start, end in arrows:
        ax.annotate("", end, start, arrowprops={"arrowstyle": "->", "lw": .7, "color": "#23364a"})
    for label, (x, y) in boxes.items():
        ax.text(x, y, label, ha="center", va="center", fontsize=7.1, color="#111d2a",
                bbox={"boxstyle": "round,pad=.32", "facecolor": "#eef3f7",
                      "edgecolor": "#52667a", "linewidth": .6})
    for index, (name, cms) in enumerate(members):
        ax.text(.5, .115 - index * .043, f"{name} ({cms})", ha="center", fontsize=6.4)
    fig.savefig(path, dpi=300, metadata={"Software": "CS-370 report asset generator"})


def export_assets(batch):
    output = batch / "phase6b_assets"
    output.mkdir(exist_ok=True)
    members = read(ROOT / "config" / "members.json")
    stamp = " | ".join(f"{name} ({cms})" for name, cms in members)
    for name, data in tables(batch).items():
        data["output_label"] = stamp
        (output / f"{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    architecture(output / "architecture.png", members)
    copyfile(ROOT / "experiments" / "output" / "phase5_ui" / "02_rival_simulation.png",
             output / "screenshot.png")
    return output


if __name__ == "__main__":
    print(export_assets(ROOT / "experiments" / "output" / "phase6a"))
