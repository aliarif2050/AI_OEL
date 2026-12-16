"""Run world inspection, planning, adversarial search, simulation and dispatch."""

import argparse
from dataclasses import asdict
import json
from math import isfinite
import sys

from src.adversarial.game import BLOCKER_WEIGHTS, WEIGHT_CANDIDATES
from src.evaluation.phase3 import game_metrics, pilot_games, pruning_pilot
from src.evaluation.smoke import checked_record, input_hashes, smoke_benchmark, twist_record
from src.evaluation.stamping import output_label
from src.planning.heuristic import HEURISTICS, consistency_audit
from src.planning.search import ALGORITHMS, Limits, PlanOptions, plan
from src.simulation.episode import SimulationConfig, simulate
from src.world.model import ROOT, TERRAINS, TwistSettings, load_official, terrain_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true", help="allow unstamped output for diagnostics")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("world", "plan", "adversarial", "simulate", "pilots", "dispatch"):
        command = commands.add_parser(name)
        command.add_argument("--no-tunnel", action="store_true")
        command.add_argument("--no-wind", action="store_true")
        command.add_argument("--no-fragile", action="store_true")
        command.add_argument("--fragile-stop", type=int, default=2)
        command.add_argument("--fragile-surcharge", type=int, default=4)
    commands.add_parser("audit")
    commands.add_parser("benchmark")
    planner = commands.choices["plan"]
    planner.add_argument("--algorithm", choices=ALGORITHMS, default="astar")
    planner.add_argument("--heuristic", choices=HEURISTICS, default="custom")
    planner.add_argument("--weight", type=float, default=2)
    planner.add_argument("--first-stop", type=int)
    planner.add_argument("--avoid", choices=TERRAINS, action="append", default=[])
    planner.add_argument("--max-cost", type=int)
    planner.add_argument("--seconds", type=float, default=2)
    planner.add_argument("--max-bytes", type=int)
    planner.add_argument("--depth", type=int)
    commands.choices["adversarial"].add_argument("--seconds", type=float, default=5)
    for name in ("simulate", "pilots"):
        command = commands.choices[name]
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--player-depth", type=int, default=3)
        command.add_argument("--rival-depth", type=int, default=5)
        command.add_argument("--turns", type=int, default=200)
        command.add_argument("--game-seconds", type=float, default=30)
        command.add_argument("--search-seconds", type=float, default=5)
        command.add_argument("--planner-seconds", type=float, default=2)
        command.add_argument("--planner", choices=ALGORITHMS, default="astar")
        command.add_argument("--first-stop", type=int)
        command.add_argument("--avoid", choices=TERRAINS, action="append", default=[])
    simulation = commands.choices["simulate"]
    simulation.add_argument("--slip", type=float, default=.20)
    simulation.add_argument("--no-blocker", action="store_true")
    simulation.add_argument("--weights", choices=WEIGHT_CANDIDATES, default="default")
    dispatcher = commands.choices["dispatch"]
    dispatcher.add_argument("request", nargs="?")
    dispatch_mode = dispatcher.add_mutually_exclusive_group()
    dispatch_mode.add_argument("--smoke", action="store_true")
    dispatch_mode.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    try:
        label = output_label(args.development)
        if args.command in ("world", "plan", "adversarial", "simulate", "pilots", "dispatch"):
            settings = TwistSettings(
                tunnel_enabled=not args.no_tunnel, wind_enabled=not args.no_wind,
                fragile_enabled=not args.no_fragile, fragile_stop=args.fragile_stop,
                fragile_surcharge=args.fragile_surcharge,
            )
        else:
            settings = TwistSettings()
        world, metadata = load_official(settings=settings)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))

    if args.command == "dispatch":
        if (args.request is None) == (not (args.smoke or args.benchmark)):
            dispatcher.error("Provide one request, --smoke, or --benchmark")
        return run_dispatch_command(world, metadata, label, args)

    if args.command == "world":
        counts = terrain_counts(world.grid)
        report = {
            "instance": metadata, "dimensions": world.grid.shape, "terrain_counts": counts,
            "realized_obstacle_density": counts["blocked"] / world.grid.size,
            "depot_component_size": len(world.component), "twists": twist_record(world),
        }
    elif args.command == "plan":
        options = PlanOptions(args.first_stop, tuple(args.avoid), args.max_cost)
        limits = Limits(args.seconds, args.max_bytes, args.depth)
        result = plan(world, args.algorithm, options=options, limits=limits,
                      heuristic=args.heuristic, weight=args.weight)
        report = {
            "instance_id": metadata["instance_id"], "algorithm": args.algorithm,
            "heuristic": args.heuristic, "weight": args.weight, "options": asdict(options),
            "twists": twist_record(world), "limits": asdict(limits),
            "result": checked_record(world, result, options),
        }
    elif args.command == "audit":
        disabled, _ = load_official(settings=TwistSettings(fragile_enabled=False))
        report = {
            "instance_id": metadata["instance_id"], "input_sha256": input_hashes(),
            "audits": [{"twists": twist_record(w), **consistency_audit(w)} for w in (world, disabled)],
        }
    elif args.command == "benchmark":
        report = smoke_benchmark(world, metadata)
    else:
        report = {"instance_id": metadata["instance_id"], "input_sha256": input_hashes(),
                  "twists": twist_record(world), "blocker_weights": BLOCKER_WEIGHTS}
        if args.command == "adversarial":
            if not isfinite(args.seconds) or args.seconds < 0:
                parser.error("Adversarial seconds must be finite and nonnegative")
            report["roots"] = pruning_pilot(world, args.seconds)
        else:
            config = SimulationConfig(
                seed=args.seed, slip_probability=getattr(args, "slip", .20),
                blocker=not getattr(args, "no_blocker", False), player_depth=args.player_depth,
                rival_depth=args.rival_depth, player_turns=args.turns,
                game_seconds=args.game_seconds, search_seconds=args.search_seconds,
                planner=args.planner, planner_limits=Limits(args.planner_seconds),
                options=PlanOptions(args.first_stop, tuple(args.avoid)),
                player_weights=WEIGHT_CANDIDATES[getattr(args, "weights", "default")],
            )
            if args.command == "pilots":
                report.update(pilot_games(world, config))
            else:
                result = simulate(world, config)
                report.update(result=result, metrics=game_metrics(result))

    report = {"output_label": label, **report}
    if args.command in ("audit", "benchmark", "adversarial", "simulate", "pilots"):
        output = ROOT / "experiments" / "output"
        output.mkdir(parents=True, exist_ok=True)
        kind = "development" if args.development else "assessed"
        path = output / f"{args.command}_{kind}.json"
        path.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        summary = f"{label}\nEvidence: {path}"
        if args.command == "adversarial":
            print(summary)
            passed = True
            for root in report["roots"]:
                for row in root["rows"]:
                    runs = row["runs"]
                    print(root["name"], "depth", row["depth"], "agreement", row["root_values_agree"],
                          {name: (run["status"], run["visited"]) for name, run in runs.items()})
                    passed &= bool(row["root_values_agree"]) and all(
                        run["optimal_action_verified"] for run in runs.values())
            return int(not passed)
        if args.command in ("simulate", "pilots"):
            print(summary)
            games = report.get("games", {"simulation": report.get("result")})
            for name, result in games.items():
                print(f"{name}: {result['status']}, {result['outcome']}, "
                      f"delivered {result['delivered']}/{result['total_parcels']}, "
                      f"cost {result['travel_cost']}, turns {result['player_turns']}")
            return int(any(result["status"] != "completed" for result in games.values()))
        if args.command == "audit":
            print(summary)
            for row in report["audits"]:
                print(f"Fragile handling {row['twists']['fragile_enabled']}: {row['states']} states, "
                      f"{row['transitions']} transitions, {row['violations']} violations, "
                      f"maximum excess {row['max_violation']}")
            return int(any(row["violations"] or row["nonzero_goals"] for row in report["audits"]))
        print(summary)
        for row in report["official_runs"]:
            run = row["run"]
            print(f"Fragile handling {row['twists']['fragile_enabled']}, {row['algorithm']} "
                  f"{row['heuristic'] or ''}: {run['status']}, cost {run['cost']}, "
                  f"actions {run['actions']}, expanded {run['expanded']}")
    else:
        print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0


def run_dispatch_command(world, metadata, label, args):
    from src.dispatcher.benchmark import run_benchmark, run_smoke
    from src.dispatcher.dispatcher import LocalModel, ModelError, dispatch

    mode = "smoke" if args.smoke else "benchmark" if args.benchmark else "request"
    kind = "development" if args.development else "assessed"
    destination = ROOT / "experiments" / "output" / f"dispatch_{mode}_{kind}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    header = {"output_label": label, "instance_id": metadata["instance_id"],
              "input_sha256": input_hashes(), "twists": twist_record(world)}

    def save(result):
        destination.write_text(json.dumps({**header, **result}, indent=2) + "\n", encoding="utf-8")

    model = LocalModel()
    code = 0
    try:
        if args.smoke:
            report = run_smoke(world, model)
            summary = {"basic_completion": report["basic_completion"]["passed"],
                       **{name: probe["passed"] for name, probe in report["probes"].items()}}
            code = int(not all(summary.values()))
        elif args.benchmark:
            report = run_benchmark(world, model, save_progress=save)
            summary = report["summary"]
            code = int(any(row["validated"]["status"] in (
                "model_unavailable", "model_server_error", "model_timeout", "request_timeout",
                "malformed_response", "tool_failure") for row in report["rows"]))
        else:
            report = {"model": model.metadata(), "trace": dispatch(world, args.request, model=model)}
            trace = report["trace"]
            verified = [{"tool": run["tool"], "arguments": run["arguments"],
                         "observation": {key: value for key, value in run["observation"].items()
                                         if key != "route_actions"}}
                        for run in trace["verified_results"]]
            summary = {"status": trace["status"], "message": trace["message"],
                       "verified_results": verified, "model_summary": trace["final_answer"]}
            code = int(trace["status"] not in ("completed", "clarification", "unsupported", "invalid_request"))
    except ModelError as error:
        report = summary = {"status": error.status, "message": str(error)}
        code = 1
    save(report)
    print(label)
    print(f"Evidence: {destination}")
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    return code


if __name__ == "__main__":
    sys.exit(main())
