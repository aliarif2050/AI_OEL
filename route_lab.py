"""Run the world inspection, route planner, audit and bounded Phase 1–2 benchmark."""

import argparse
from dataclasses import asdict
import json
import sys

from src.evaluation.smoke import checked_record, input_hashes, smoke_benchmark, twist_record
from src.evaluation.stamping import output_label
from src.planning.heuristic import HEURISTICS, consistency_audit
from src.planning.search import ALGORITHMS, Limits, PlanOptions, plan
from src.world.model import ROOT, TERRAINS, TwistSettings, load_official, terrain_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true", help="allow unstamped output for diagnostics")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("world", "plan"):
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
    args = parser.parse_args()

    try:
        label = output_label(args.development)
        if args.command in ("world", "plan"):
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
    else:
        report = smoke_benchmark(world, metadata)

    report = {"output_label": label, **report}
    if args.command in ("audit", "benchmark"):
        output = ROOT / "experiments" / "output"
        output.mkdir(parents=True, exist_ok=True)
        kind = "development" if args.development else "assessed"
        path = output / f"{args.command}_{kind}.json"
        path.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        summary = f"{label}\nEvidence: {path}"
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


if __name__ == "__main__":
    sys.exit(main())
