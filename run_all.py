"""Measure a Phase 6A batch or reproduce the assessed evidence and report assets."""

import argparse
import re
from runpy import run_path
from time import perf_counter

from src.evaluation.batch_store import BatchStore
from src.world.model import ROOT, load_official


def cpu_pilot(store, official):
    from src.evaluation.batch_cpu import game_run
    from src.evaluation.scenarios import scenario_world
    from src.evaluation.smoke import run_case

    if store.get("pilot", "cpu") is not None:
        return
    started = perf_counter()
    rows = []
    for group in ("full", "compact"):
        case = store.manifest["groups"][group][0]
        world = scenario_world(official, case)
        solved = run_case(world, "astar")["run"]
        played = game_run(world, case, "default", .2, True)
        rows.append({"scenario": case["id"], "astar": solved["status"],
                     "astar_seconds": solved["elapsed_seconds"], "game": played["status"],
                     "game_seconds": played["elapsed_seconds"]})
    store.save("pilot", "cpu", {"cases": rows, "elapsed_seconds": perf_counter() - started, "scored": False})
    if any(row["astar"] != "solved" or row["game"] != "completed" for row in rows):
        raise ValueError("CPU feasibility pilot did not complete. See the pilot checkpoint.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", default="phase6a", help="batch directory name under experiments/output")
    parser.add_argument("--fresh-cpu", action="store_true", help="measure CPU records missing from this batch")
    parser.add_argument("--supplemental-memory", action="store_true",
                        help="measure only missing tight-cap records using the original compact scenarios")
    parser.add_argument("--live-model", action="store_true", help="measure missing LLM cases using local LM Studio")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.batch):
        parser.error("--batch needs a single directory name")
    from src.evaluation.batch_report import freeze_references, render
    from src.dispatcher.dispatcher import ModelError

    try:
        store = BatchStore(ROOT / "experiments" / "output" / args.batch)
        print(store.stamp, flush=True)
        if args.fresh_cpu or args.live_model or args.supplemental_memory:
            if args.fresh_cpu or args.live_model:
                official, _ = load_official()
                store.prepare(official)
                freeze_references(store)
            else:
                store.load()
            if args.fresh_cpu:
                from src.evaluation.batch_cpu import run_cpu
                cpu_pilot(store, official)
                started = perf_counter()
                run_cpu(store, args.workers)
                elapsed = perf_counter() - started
                if store.get("timing", "cpu") is None:
                    store.save("timing", "cpu", {"elapsed_seconds": elapsed, "workers": args.workers,
                                                "mode": "fresh measurement or checkpoint continuation"})
                print(f"CPU stage measured missing checkpoints in {elapsed:.2f}s.")
            if args.fresh_cpu or args.supplemental_memory:
                from src.evaluation.batch_cpu import run_memory_supplement
                started = perf_counter()
                run_memory_supplement(store, args.workers)
                elapsed = perf_counter() - started
                if store.get("timing", "memory_supplement") is None:
                    store.save("timing", "memory_supplement", {"elapsed_seconds": elapsed, "workers": args.workers})
                print(f"Supplemental memory stage processed missing checkpoints in {elapsed:.2f}s.")
            if args.live_model:
                from src.evaluation.batch_dispatch import run_live
                started = perf_counter()
                run_live(store, official)
                elapsed = perf_counter() - started
                if store.get("timing", "llm") is None:
                    store.save("timing", "llm", {"elapsed_seconds": elapsed,
                                                "mode": "fresh measurement or checkpoint continuation"})
                print(f"Local model stage measured missing checkpoints in {elapsed:.2f}s.")
            print("Run the same command without measurement flags to regenerate report assets.")
        else:
            started = perf_counter()
            store.load()
            manifest = render(store)
            print(f"Replayed preserved measurements into {len(manifest['assets'])} assets "
                  f"in {perf_counter() - started:.2f}s.")
            print(store.folder / "report_ready" / "output_manifest.json")
            report_assets = ROOT / "docs" / "phase6b" / "report_assets.py"
            if args.batch == "phase6a" and report_assets.is_file():
                # Keep the original Phase 6A output manifest and replay unchanged.
                export = run_path(str(report_assets))["export_assets"]
                print(export(store.folder))
    except (ValueError, KeyError, OSError, ModelError) as error:
        parser.exit(1, f"Phase 6A evidence error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
