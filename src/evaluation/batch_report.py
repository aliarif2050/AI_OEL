"""Aggregate independent scenarios and render the assessed report assets."""

from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from math import sqrt
from statistics import mean, median, stdev
from textwrap import fill

from matplotlib.figure import Figure
from scipy.stats import t

from src.evaluation.batch_cpu import (
    HOLDOUT, MEMORY_ALGORITHMS, SUPPLEMENT_STAGE, VARIANTS, game_result, supplement_protocol,
    training_selection,
)
from src.evaluation.batch_store import digest, read_json, write_json
from src.evaluation.scenarios import CANDIDATES, DEPTHS, MEMORY_CAPS, N
from src.planning.search import ALGORITHMS
from src.world.model import ROOT


def interval(values):
    values = [value for value in values if value is not None]
    n = len(values)
    average = mean(values) if n else None
    half = t.ppf(.975, n - 1) * stdev(values) / sqrt(n) if n > 1 else None
    return {"n": n, "mean": average,
            "ci95": None if half is None else [float(average - half), float(average + half)]}


def wilson(count, total):
    if not 0 <= count <= total:
        raise ValueError("Invalid proportion counts")
    if total == 0:
        return {"count": count, "n": total, "rate": None, "ci95": None}
    p = count / total
    z = 1.959963984540054
    divisor = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / divisor
    radius = z * sqrt((p * (1 - p) + z**2 / (4 * total)) / total) / divisor
    return {"count": count, "n": total, "rate": p, "ci95": [max(0., center - radius), min(1., center + radius)]}


def pick(rows, key):
    return interval(row.get(key) for row in rows)


def search_summary(cases):
    runs = [case.get("run", {"status": case.get("worker_failure")}) for case in cases]
    traced = [case.get("traced_run", run) for case, run in zip(cases, runs)]
    solved = [run for run in runs if run["status"] == "solved" and run["replay_verified"]]
    return {"attempts": len(runs), "success": wilson(len(solved), len(runs)),
            "statuses": dict(Counter(run["status"] for run in runs)),
            "trace_statuses": dict(Counter(run["status"] for run in traced)),
            "cost_if_solved": pick(solved, "cost"), "actions_if_solved": pick(solved, "actions"),
            "expanded": pick(runs, "expanded"), "generated": pick(runs, "generated"),
            "depth_reached": pick(runs, "max_depth"), "runtime_s": pick(runs, "elapsed_seconds"),
            "preprocessing_s": pick(runs, "preprocessing_seconds"),
            "traced_peak_KiB": interval(run["peak_bytes"] / 1024 for run in traced if run.get("peak_bytes") is not None)}


def memory_row(algorithm, cap, cases):
    measured = [case.get("traced_run", case.get("run", {})) for case in cases]
    peaks = [run["peak_bytes"] for run in measured if run.get("peak_bytes") is not None]
    return {
        "algorithm": algorithm, "cap_KiB": cap / 1024 if cap is not None else None,
        **search_summary(cases),
        "min_peak_KiB": min(peaks) / 1024 if peaks else None,
        "median_peak_KiB": median(peaks) / 1024 if peaks else None,
        "max_peak_KiB": max(peaks) / 1024 if peaks else None,
        "at_or_above_cap": sum(peak >= cap for peak in peaks) if cap is not None else None,
        "memory_limit_failures": sum(run.get("status") == "memory_limit" for run in measured),
        "depth_cutoffs": sum(run.get("status") == "depth_cutoff" for run in measured),
        "expansion_limit": "not configured",
        "search_runtime_s": pick([case.get("run", {}) for case in cases], "search_seconds"),
    }


def supplement_tables(store, search, original_capped):
    protocol = store.get(SUPPLEMENT_STAGE, "protocol")
    if protocol is None:
        previous = store.folder / "report_ready" / "output_manifest.json"
        had_supplement = previous.exists() and any(
            "memory_supplement" in entry["file"] for entry in read_json(previous)["assets"]
        )
        if had_supplement or (store.folder / "raw" / SUPPLEMENT_STAGE).exists():
            raise ValueError("Missing supplemental memory protocol")
        return {}
    if protocol != supplement_protocol(store):
        raise ValueError("Supplemental memory profile differs from the frozen compact inputs")
    original, supplemental = [], []
    for algorithm in MEMORY_ALGORITHMS:
        original.append(memory_row(algorithm, None, [row["searches"][algorithm] for row in search["compact"].values()]))
        for cap in MEMORY_CAPS:
            original.append(memory_row(algorithm, cap, original_capped[f"{algorithm}/{cap}"]))
    for cap in protocol["cap_bytes"]:
        for algorithm in protocol["algorithms"]:
            cases = [needed(store, SUPPLEMENT_STAGE, f"{key}__{algorithm}__{cap}") for key in protocol["scenarios"]]
            for case in cases:
                if "worker_failure" in case:
                    continue
                run = case["run"]
                if (case["algorithm"] != algorithm
                        or case["limits"] != {"max_seconds": protocol["search_seconds"], "max_bytes": cap,
                                             "max_depth": protocol["max_depth"][algorithm]}
                        or run["peak_bytes"] is None
                        or (run["status"] == "memory_limit" and run["peak_bytes"] <= cap)):
                    raise ValueError(f"Invalid supplemental memory record for {algorithm}/{cap}")
            supplemental.append(memory_row(algorithm, cap, cases))
    return {"memory_original_audit": original, "memory_supplement": supplemental}


def game_summary(rows):
    completed = [row for row in rows if row["status"] == "completed"]
    wins = [row for row in completed if row["outcome"] == "win"]
    other = [row for row in completed if row["outcome"] != "win"]
    return {
        "attempts": len(rows), "completed": len(completed),
        **{outcome: wilson(sum(row["outcome"] == outcome for row in completed), len(completed))
           for outcome in ("win", "draw", "loss")},
        "failures": dict(Counter(row["status"] for row in rows if row["status"] != "completed")),
        "cost_if_win": pick(wins, "travel_cost"), "cost_if_draw_or_loss": pick(other, "travel_cost"),
        "delivered": pick(completed, "delivered"), "turns": pick(completed, "player_turns"),
        "runtime_s": pick(rows, "elapsed_seconds"),
    }


def game_work(rows):
    games = [row for row in rows if row.get("metrics")]
    metrics = [g["metrics"] for g in games]
    return {**{key: pick(metrics, key) for key in ("eligible_attempts", "waits", "longest_wait_streak",
                                                  "revisit_searches", "verified_slip_replans",
                                                  "replans_after_initial")},
            **{key: pick(games, key) for key in ("slips", "interference_count", "replan_seconds", "movement_mismatches")},
            "other_replans_after_initial": interval(g["metrics"]["replans_after_initial"] - g["replans"]["slip"]
                                                    for g in games),
            "slip_rate": interval(g["slips"] / g["metrics"]["eligible_attempts"] for g in games
                                  if g["metrics"]["eligible_attempts"]),
            "replans_per_slip_if_any": interval(g["metrics"]["replans_after_initial"] / g["slips"]
                                               for g in games if g["slips"])}


def paired_cost(rows, first, second):
    pairs = [(game_result(row, first), game_result(row, second)) for row in rows
             if "worker_failure" not in row]
    return {"available_pairs": len(pairs),
            "second_minus_first_cost_if_both_win": interval(
                b["travel_cost"] - a["travel_cost"] for a, b in pairs
                if a["status"] == b["status"] == "completed" and a["outcome"] == b["outcome"] == "win")}


def needed(store, stage, key):
    row = store.get(stage, key)
    if row is None:
        raise ValueError(f"Missing mandatory checkpoint {stage}/{key}")
    return row


def freeze_references(store):
    names = ("dispatch_benchmark_assessed.json", "dispatch_benchmark_initial_assessed.json")
    folder = store.folder / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        target = folder / name
        if not target.exists():
            source = ROOT / "experiments" / "output" / name
            if not source.exists():
                raise ValueError(f"Missing preserved official dispatcher evidence {name}")
            target.write_bytes(source.read_bytes())


def reference_rows(store):
    result = {}
    for name, source in (("official_retest", "dispatch_benchmark_assessed.json"),
                         ("official_initial", "dispatch_benchmark_initial_assessed.json")):
        path = store.folder / "inputs" / source
        if not path.exists():
            raise ValueError(f"Missing frozen official model evidence {source}")
        data = read_json(path)
        if (data["output_label"] != store.stamp or data["input_sha256"] != store.hashes
                or [row["id"] for row in data["rows"]] != list(range(1, 21))):
            raise ValueError(f"Official model input failed validation: {source}")
        result[name] = data["rows"]
    if result["official_retest"][18]["validated_score"]["success"]:
        raise ValueError("The preserved official retest needs the original request 19 failure")
    return result


def check_game_profile(row, candidate, probability, blocker, definition, profile):
    expected = {"seed": definition["episode_seed"], "player_weights": profile["player_weights"][candidate],
                "slip_probability": probability, "blocker": blocker, "player_turns": profile["game_turns"],
                "game_seconds": profile["game_seconds"], "player_depth": profile["player_depth"],
                "rival_depth": profile["rival_depth"], "search_seconds": profile["tactical_seconds"],
                "protection": profile["protection"], "planner": "astar",
                "planner_limits": {"max_seconds": 2, "max_bytes": None, "max_depth": None}}
    if any(row["configuration"].get(key) != value for key, value in expected.items()):
        raise ValueError(f"Game configuration mismatch for {definition['id']}")
    if row["metrics"]["verified_slip_replans"] != row["slips"]:
        raise ValueError(f"Slip replan verification mismatch for {definition['id']}")


def raw_bundle(store):
    data = store.manifest
    groups = data["groups"]
    search = {name: {key: needed(store, "search", key) for key in ids}
              for name, ids in (("official", ["official"]), *[(g, [x["id"] for x in groups[g]])
                                                             for g in ("full", "compact")])}
    for track, scenarios in search.items():
        expected = set(ALGORITHMS) | (set(VARIANTS) if track != "compact" else set())
        for row in scenarios.values():
            if "worker_failure" in row:
                raise ValueError(f"A {track} worker returned no per-configuration measurements")
            if set(row["searches"]) != expected:
                raise ValueError("Search matrix differs from frozen profile")
            for key, case in row["searches"].items():
                if case["limits"] != {"max_seconds": 2, "max_bytes": None,
                                      "max_depth": DEPTHS["compact" if track == "compact" else "full"].get(key)}:
                    raise ValueError("Search limits differ from frozen profile")
            if track != "compact" and (not row["cost_map"]["equal"] or not row["adversarial"]):
                raise ValueError(f"Required cost-map parity or adversarial evidence missing for {track}")
    capped = {f"{algo}/{cap}": [needed(store, "capped", f"{x['id']}__{algo}__{cap}") for x in groups["compact"]]
              for algo in ("astar", "ids") for cap in MEMORY_CAPS}
    for label, rows in capped.items():
        algorithm, cap = label.split("/")
        if any(row.get("limits") != {"max_seconds": 2, "max_bytes": int(cap),
                                    "max_depth": DEPTHS["compact"].get(algorithm)}
               for row in rows if "worker_failure" not in row):
            raise ValueError("Capped search limits differ from frozen profile")
    tuning = [needed(store, "tuning", x["id"]) for x in groups["train"]]
    selection = needed(store, "selection", "training")
    if any("worker_failure" in row for row in tuning) or selection != training_selection(tuning):
        raise ValueError("Training records do not reproduce the frozen selection")
    for definition, row in zip(groups["train"], tuning):
        for candidate in CANDIDATES:
            check_game_profile(row[candidate], candidate, .2, True, definition, data["profile"])
    coverage = needed(store, "selection", "holdout")
    if coverage["primary"] != [case["id"] for case in groups["holdout"]] or coverage["reserves_used"] != [
        case["id"] for case in groups["reserve"][:len(coverage["reserves_used"])]
    ]:
        raise ValueError("Holdout order does not match the frozen scenario manifest")
    holdout = [needed(store, "holdout", key) for key in coverage["primary"] + coverage["reserves_used"]]
    definitions = groups["holdout"] + groups["reserve"][:len(coverage["reserves_used"])]
    for definition, row in zip(definitions, holdout):
        if "worker_failure" not in row:
            for name, candidate, probability, blocker in (
                ("default_slip", "default", .2, True), ("selected_slip", selection["winner"], .2, True),
                ("selected_zero", selection["winner"], 0, True), ("control_slip", "default", .2, False),
                ("control_zero", "default", 0, False),
            ):
                check_game_profile(game_result(row, name), candidate, probability, blocker, definition, data["profile"])
    for profile in HOLDOUT[:3]:
        if sum("worker_failure" not in row and game_result(row, profile)["status"] == "completed"
               for row in holdout) < N:
            raise ValueError(f"Holdout {profile} has fewer than {N} completed games")
    model = needed(store, "llm", "model")
    if (model["model_id"], model["context_length"], model["temperature"], model["quantization"]["name"]) != (
        "qwen3-4b-instruct-2507", 4096, 0, "Q4_K_M"
    ):
        raise ValueError("Generated dispatcher model settings differ from the measured profile")
    llm = reference_rows(store)
    llm["generated"] = [needed(store, "llm", oracle["scenario"]) for oracle in data["request_oracles"]]
    if [digest(row["oracle"]) for row in llm["generated"]] != [digest(x) for x in data["request_oracles"]]:
        raise ValueError("Generated dispatcher oracles changed after execution")
    return search, capped, tuning, selection, holdout, coverage, llm


def map_table(search):
    result = []
    for group in ("official", "full"):
        rows = [row["cost_map"] for row in search[group].values() if "cost_map" in row]
        result.append({"track": group, "attempted": len(search[group]), "equal_maps": sum(row["equal"] for row in rows),
                       "numpy_us": interval(row["native"]["medians_seconds_per_call"]["numpy"] * 1e6 for row in rows),
                       "python_us": interval(row["native"]["medians_seconds_per_call"]["python"] * 1e6 for row in rows),
                       "python_converted_us": interval(row["from_ndarray"]["medians_seconds_per_call"]["python_from_ndarray"] * 1e6 for row in rows),
                       "row_setup_us": interval(row["python_setup_seconds"] * 1e6 for row in rows),
                       "paired_speedup": pick(rows, "native_speedup_python_over_numpy")})
    return result


def weighted_table(search, fixture):
    result = []
    for track in ("official", "full", "fixture"):
        for weight in ((2,) if track == "fixture" else (1.5, 2, 3)):
            if track == "fixture":
                base, test = fixture["cases"]
                cases = [(base["run"], test["run"])]
            else:
                cases = [(row["searches"]["astar"]["run"], row["searches"][f"weighted_{weight}"]["run"])
                         for row in search[track].values() if "searches" in row]
            pairs = [(a, b) for a, b in cases if a["status"] == b["status"] == "solved"]
            result.append({"track": track, "weight": weight, "attempts": len(cases),
                           "statuses": dict(Counter(b["status"] for _, b in cases)),
                           "worse_solutions": sum(b["cost"] > a["cost"] for a, b in pairs),
                           "optimum_if_paired": pick([a for a, _ in pairs], "cost"),
                           "weighted_cost_if_paired": pick([b for _, b in pairs], "cost"),
                           "absolute_gap": interval(b["cost"] - a["cost"] for a, b in pairs),
                           "percent_gap": interval(100 * (b["cost"] - a["cost"]) / a["cost"] for a, b in pairs if a["cost"]),
                           "weighted_expanded": pick([b for _, b in cases], "expanded"),
                           "astar_expanded": pick([a for a, _ in cases], "expanded"),
                           "astar_runtime_s": pick([a for a, _ in cases], "elapsed_seconds"),
                           "weighted_runtime_s": pick([b for _, b in cases], "elapsed_seconds")})
    return result


def ablation_pairs(search):
    pairs = [(row["searches"]["nearest"], row["searches"]["astar"]) for row in search["full"].values()]
    solved = [(nearest["run"], custom["run"]) for nearest, custom in pairs
              if nearest["run"]["status"] == custom["run"]["status"] == "solved"]
    return [{"track": "full", "paired_scenarios": len(pairs),
             "cost_difference_nearest_minus_custom": interval(a["cost"] - b["cost"] for a, b in solved),
             "expansions_saved": interval(a["expanded"] - b["expanded"] for a, b in solved),
             "percent_expansions_saved": interval(100 * (a["expanded"] - b["expanded"]) / a["expanded"]
                                                  for a, b in solved if a["expanded"]),
             "runtime_saved_s": interval(a["elapsed_seconds"] - b["elapsed_seconds"] for a, b in solved),
             "traced_peak_saved_KiB": interval((a["traced_run"]["peak_bytes"] - b["traced_run"]["peak_bytes"]) / 1024
                                               for a, b in pairs if a["traced_run"]["status"] ==
                                               b["traced_run"]["status"] == "solved")}]


def adversarial_table(search):
    result = []
    panels = [(root["name"], [root]) for root in search["official"]["official"].get("adversarial", [])]
    panels.append(("generated_MAX", [root for row in search["full"].values() for root in row.get("adversarial", [])]))
    for panel, roots in panels:
        for depth in range(2, 6):
            depth_rows = [root["rows"][depth - 2] for root in roots]
            for method in ("minimax", "alpha_beta", "ordered"):
                runs = [row["runs"][method] for row in depth_rows]
                result.append({"root_set": panel, "depth": depth, "method": method, "attempts": len(runs),
                               "statuses": dict(Counter(run["status"] for run in runs)),
                               "exact_agreement": wilson(sum(run["optimal_action_verified"] is True and
                                                             row["root_values_agree"] is True for run, row in zip(runs, depth_rows)), len(runs)),
                               "nodes": pick(runs, "visited"), "pruned_pct": pick(runs, "pruning_percent"),
                               "runtime_s": pick(runs, "elapsed_seconds"),
                               "ordering_checks": pick(runs, "ordering_evaluations"),
                               "ordering_s": pick(runs, "ordering_seconds"),
                               "more_nodes_than_fixed": sum(run["visited"] > row["runs"]["alpha_beta"]["visited"]
                                   for run, row in zip(runs, depth_rows)) if method == "ordered" else None,
                               "slower_than_fixed": sum(run["elapsed_seconds"] > row["runs"]["alpha_beta"]["elapsed_seconds"]
                                   for run, row in zip(runs, depth_rows)) if method == "ordered" else None})
    return result


def dispatch_table(groups):
    results = []
    for group, rows in groups.items():
        for mode in ("direct", "shadow", "validated"):
            scores = [row["direct"] if mode == "direct" else row[f"{mode}_score"] for row in rows]
            traces = [row[mode] for row in rows]
            results.append({"suite": group, "mode": mode,
                            "success": wilson(sum(row["success"] for row in scores), len(scores)),
                            "tool_selection": None if mode == "direct" else wilson(sum(s["tool_selection_correct"] for s in scores), len(scores)),
                            "arguments_correct": None if mode == "direct" else wilson(sum(s["argument_correct"] for s in scores), len(scores)),
                            "constraints_satisfied": None if mode == "direct" else wilson(sum(s["constraints_satisfied"] for s in scores), len(scores)),
                            "tool_proposals": sum(s.get("tool_calls", 0) for s in scores),
                            "direct_function_calls": sum(s.get("function_calls", 0) for s in scores),
                            "actual_model_calls": (sum(row["actual_model_calls"] for row in rows)
                                                   if mode == "validated" and group == "generated" else None if mode == "validated" else 0),
                            "intent_calls": (sum(row["auxiliary_intent_calls"] for row in rows)
                                             if mode == "validated" and group == "generated" else None if mode == "validated" else 0),
                            "runtime_s": pick(traces, "elapsed_seconds"),
                            "rejections": sum(s.get("validation_rejections", 0) for s in scores),
                            "recovered": sum(bool(s.get("recovered")) for s in scores),
                            "wrong_tool_proposals": sum(len(s.get("wrong_tools", [])) for s in scores),
                            "invented_field_cases": sum(bool(s.get("invented_fields")) for s in scores),
                            "ignored_constraint_cases": sum(bool(s.get("ignored_constraints")) for s in scores),
                            "misleading_summary_flags": sum(bool(r.get("misleading_summary_flags"))
                                                            for r in rows) if mode == "validated" and group == "generated" else None,
                            "successful_looking_shadow_errors": sum(bool(row.get("incorrect_success_like")) for row in traces)
                                                                 if mode == "shadow" else None,
                            "cost_delta_per_case": interval(mean(s["comparable_cost_deltas"]) for s in scores
                                                           if s.get("comparable_cost_deltas"))})
    return results


def review_summary(row):
    """High-confidence contradictions between accepted observations and generated prose."""
    trace = row["validated"]
    issues = list(row.get("misleading_summary_flags", []))
    answer = (trace.get("final_answer") or "").lower()
    for action in trace["actions"]:
        observation = action.get("observation", {})
        if action["tool"] != "plan_route" or not observation:
            continue
        requested = [args for name, args in row["oracle"]["tools"] if name == "plan_route"]
        if requested and requested[-1].get("use_tunnel") is False and observation["tunnel_enabled"]:
            if "teleport" in observation.get("route_actions", ()) and (
                "not used" in answer or "without using" in answer or "avoiding the tunnel" in answer
            ):
                issues.append("Model claimed no tunnel use although the verified route teleported")
            elif "constraints satisfied" in answer and "yes" in answer:
                issues.append("Model claimed constraint satisfaction despite omitting the requested tunnel switch")
            elif "avoiding the tunnel" in answer:
                issues.append("Model attributed the result to tunnel avoidance without applying that setting")
    return list(dict.fromkeys(issues))


def failure_rows(search, capped, tuning, holdout, coverage, llm):
    failures = []
    for track, scenarios in search.items():
        counts, examples = Counter(), {}
        for key, row in scenarios.items():
            for config, case in row.get("searches", {"all": row}).items():
                for pass_name in ("run", "traced_run"):
                    run = case.get(pass_name, {"status": case["worker_failure"]} if "worker_failure" in case else {})
                    status = run.get("status")
                    if status and status != "solved":
                        bucket = (config, pass_name, status)
                        counts[bucket] += 1
                        examples.setdefault(bucket, key)
        for bucket, count in sorted(counts.items()):
            config, pass_name, status = bucket
            failures.append({"stage": track, "configuration": f"{config}/{pass_name}",
                             "status": status, "count": count, "example": examples[bucket]})
    for profile, rows in capped.items():
        for status, count in sorted(Counter(row.get("run", {}).get("status", row.get("worker_failure"))
                                           for row in rows).items()):
            if status != "solved":
                index = next(i for i, row in enumerate(rows) if
                             row.get("run", {}).get("status", row.get("worker_failure")) == status)
                failures.append({"stage": "memory", "configuration": profile, "status": status, "count": count,
                                 "example": f"compact_{index:02}"})
    for stage, rows, configs in (("training", tuning, CANDIDATES), ("holdout", holdout, HOLDOUT)):
        for config in configs:
            counts = Counter(game_result(row, config)["status"] if "worker_failure" not in row
                             else row["worker_failure"] for row in rows)
            failures.extend({"stage": stage, "configuration": config, "status": status, "count": count,
                             "example": "See raw scenario checkpoints"} for status, count in counts.items()
                            if status != "completed")
    for outcome in ("draw", "loss"):
        cases = [(key, game_result(row, "selected_zero")) for key, row in zip(coverage["primary"], holdout)
                 if "worker_failure" not in row and game_result(row, "selected_zero")["outcome"] == outcome]
        if cases:
            key, example = max(cases, key=lambda pair: pair[1]["metrics"]["waits"])
            failures.append({"stage": "holdout", "configuration": "selected_zero",
                             "status": f"completed_{outcome}", "count": len(cases), "example": key,
                             "detail": f"Reached {example['player_turns']} turns with {example['delivered']} deliveries, "
                                       f"{example['metrics']['waits']} waits and "
                                       f"{example['interference_count']} observed blocker interferences"})
    for suite, rows in llm.items():
        for index, row in enumerate(rows):
            case = row.get("oracle", {}).get("scenario", row.get("id", index + 1))
            for mode in ("validated", "shadow"):
                score = row[f"{mode}_score"]
                reasons = [f"ignored {field}" for field in score["ignored_constraints"]]
                reasons += [f"wrong tool {name}" for name in score["wrong_tools"]]
                reasons += [f"invented field {field}" for field in score["invented_fields"]]
                if not score["success"] or reasons:
                    failures.append({"stage": suite, "configuration": mode,
                                     "status": row[mode]["status"], "count": 1, "example": case,
                                     "detail": ", ".join(reasons) or "Oracle requirements not satisfied"})
            for issue in row.get("misleading_summary_flags", ()):
                failures.append({"stage": suite, "configuration": "model summary", "status": "misleading",
                                 "count": 1, "example": case, "detail": issue})
    failures.append({"stage": "official_retest", "configuration": "model summary", "status": "misleading",
                     "count": 1, "example": 19,
                     "detail": "The explanation claimed the tunnel was disabled. The accepted tool call omitted the flag."})
    return failures


def tables(store, raw):
    search, capped, tuning, selection, holdout, coverage, llm = raw
    fixture = needed(store, "fixture", "reference")
    for row in llm["generated"]:
        row["misleading_summary_flags"] = review_summary(row)
    def selected(track, name):
        return [row["searches"][name] if "searches" in row else row for row in search[track].values()]

    data = {
        "cost_map": map_table(search),
        "classical": [{"track": track, "algorithm": algo, **search_summary(selected(track, algo))}
                      for track in ("official", "full", "compact") for algo in ALGORITHMS],
        "heuristics": [{"track": track, "heuristic": "custom" if method == "astar" else method,
                        **search_summary(selected(track, method))}
                       for track in ("official", "full") for method in ("astar", "zero", "farthest", "nearest")],
        "ablation_pairs": ablation_pairs(search),
        "weighted": weighted_table(search, fixture["weighted"]),
        "memory": [{"algorithm_and_cap_bytes": f"{algo}/none", **search_summary(selected("compact", algo))}
                   for algo in ("astar", "ids")] + [
                       {"algorithm_and_cap_bytes": label, **search_summary(rows)} for label, rows in capped.items()],
        "adversarial": adversarial_table(search),
        "consistency": search["official"]["official"].get("consistency", []),
        "training": [{"candidate": name, "selected": name == selection["winner"],
                      "weights": store.manifest["profile"]["player_weights"][name],
                      "common_win_count": selection["common_wins"], **selection["counts"][name],
                      **game_summary([row[name] for row in tuning])} for name in selection["ranking"]],
        "holdout": [], "game_work": [],
        "paired_games": [{"first": first, "second": second, **paired_cost(holdout, first, second)}
                         for first, second in (("selected_zero", "selected_slip"), ("control_zero", "control_slip"),
                                               ("control_zero", "selected_zero"), ("control_slip", "selected_slip"),
                                               ("default_slip", "selected_slip"))],
        "dispatcher": dispatch_table(llm),
        "failures": failure_rows(search, capped, tuning, holdout, coverage, llm),
    }
    for track, rows in (("primary", holdout[:len(coverage["primary"])]), ("reserve", holdout[len(coverage["primary"]):])):
        if not rows:
            continue
        for profile in HOLDOUT:
            runs = [game_result(row, profile) if "worker_failure" not in row else {"status": row["worker_failure"]}
                    for row in rows]
            data["holdout"].append({"set": track, "profile": profile, **game_summary(runs)})
            data["game_work"].append({"set": track, "profile": profile, **game_work(runs)})
    data["game_work"].extend({"set": "training", "profile": profile,
                              **game_work([row[profile] for row in tuning])} for profile in CANDIDATES)
    return data


TABLE_COLUMNS = {
    "classical": ("track", "algorithm", "success", "statuses", "cost_if_solved", "actions_if_solved",
                  "expanded", "runtime_s", "traced_peak_KiB"),
    "heuristics": ("track", "heuristic", "success", "cost_if_solved", "expanded", "preprocessing_s", "runtime_s", "traced_peak_KiB"),
    "weighted": ("track", "weight", "attempts", "worse_solutions", "optimum_if_paired", "weighted_cost_if_paired",
                 "percent_gap", "astar_expanded", "weighted_expanded"),
    "memory": ("algorithm_and_cap_bytes", "success", "statuses", "depth_reached", "expanded",
               "runtime_s", "traced_peak_KiB", "cost_if_solved"),
    "memory_original_audit": ("algorithm", "cap_KiB", "attempts", "min_peak_KiB", "median_peak_KiB",
                              "traced_peak_KiB", "max_peak_KiB", "at_or_above_cap", "memory_limit_failures"),
    "memory_supplement": ("algorithm", "cap_KiB", "success", "statuses", "expanded", "runtime_s",
                          "traced_peak_KiB", "cost_if_solved"),
    "adversarial": ("root_set", "depth", "method", "exact_agreement", "nodes", "pruned_pct", "runtime_s",
                    "ordering_s", "more_nodes_than_fixed", "slower_than_fixed"),
    "training": ("candidate", "selected", "win", "draw", "loss", "failures", "common_win_count", "common_win_cost_sum"),
    "holdout": ("set", "profile", "win", "draw", "loss", "failures", "cost_if_win", "cost_if_draw_or_loss", "delivered"),
    "game_work": ("set", "profile", "eligible_attempts", "slips", "movement_mismatches", "verified_slip_replans",
                  "other_replans_after_initial", "replan_seconds", "interference_count", "longest_wait_streak"),
    "dispatcher": ("suite", "mode", "success", "tool_proposals", "direct_function_calls",
                   "actual_model_calls", "intent_calls", "runtime_s", "rejections"),
}


def display(value):
    if isinstance(value, dict) and ("mean" in value or "rate" in value):
        ci = value["ci95"]
        if "mean" in value:
            center = "—" if value["mean"] is None else f"{value['mean']:.4g}"
            bounds = f" [{ci[0]:.4g}, {ci[1]:.4g}]" if ci else ""
            return f"{center}{bounds} (n={value['n']})"
        bounds = f" [{ci[0]:.1%}, {ci[1]:.1%}]" if ci else ""
        return f"{value['count']}/{value['n']}{bounds}"
    if isinstance(value, dict):
        return ", ".join(f"{key} {count}" for key, count in value.items()) or "—"
    if isinstance(value, float):
        return f"{value:.5g}"
    return str(value) if value is not None else "—"


def write_table(folder, name, rows, stamp):
    path = folder / name
    write_json(path.with_suffix(".json"), {"output_label": stamp, "rows": rows})
    columns = TABLE_COLUMNS.get(name, tuple(dict.fromkeys(key for row in rows for key in row)))
    heading = ["# " + name.replace("_", " ").title(), "", stamp, "",
               "Intervals are 95%. Conditional means use only the observations specified in the column. The companion JSON retains all metrics.", ""]
    lines = ["| " + " | ".join(key.replace("_", " ") for key in columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(display(row.get(key)).replace("|", "\\|") for key in columns) + " |")
    path.with_suffix(".md").write_text("\n".join(heading + lines) + "\n", encoding="utf-8")
    return [path.with_suffix(".json"), path.with_suffix(".md")]


COLORS = ("#17677b", "#df7850", "#6955a5", "#379075", "#a15d41")


def metric_error(metric):
    midpoint = metric.get("mean", metric.get("rate"))
    bounds = metric["ci95"]
    return midpoint, [[max(0., midpoint - bounds[0])], [max(0., bounds[1] - midpoint)]] if bounds else None


def bar(ax, index, metric, color):
    point, error = metric_error(metric)
    if point is not None:
        ax.bar(index, point, yerr=error, color=color, width=.62, capsize=3)


def figure(folder, name, data, stamp):
    chart = Figure(figsize=(7.2, 3.5), layout="constrained", facecolor="white")
    chart.get_layout_engine().set(rect=(0, .10, 1, .9))
    ax = chart.subplots()
    if name == "cost_map":
        row = data[name][1]
        keys, labels = ("numpy_us", "python_us", "python_converted_us"), ["NumPy", "Python list", "Python + conversion"]
        for i, key in enumerate(keys):
            bar(ax, i, row[key], COLORS[i])
        ax.set(xticks=range(3), xticklabels=labels, ylabel="µs per cost map", title="Full-city cost-map timing")
    elif name == "heuristics":
        rows = [row for row in data[name] if row["track"] == "full"]
        for i, row in enumerate(rows):
            bar(ax, i, row["expanded"], COLORS[i])
        ax.set(xticks=range(len(rows)), xticklabels=["Custom", "Zero", "Farthest", "Nearest"],
               ylabel="Nodes expanded", title="A* heuristic comparison and MST ablation")
    elif name == "memory":
        rows = data[name]
        for i, row in enumerate(rows):
            bar(ax, i, row["traced_peak_KiB"], COLORS[i % 2])
        ax.set(xticks=range(len(rows)), xticklabels=[f"{k.upper()}\n{int(cap)//1024} KiB" if cap != "none" else f"{k.upper()}\nuncapped"
                for row in rows for k, cap in [row["algorithm_and_cap_bytes"].split("/")]],
               ylabel="Python-traced peak (KiB)", title="Compact-track memory comparison")
    elif name in ("memory_supplement", "memory_supplement_peaks"):
        rows = data["memory_supplement"]
        field = "success" if name == "memory_supplement" else "traced_peak_KiB"
        for i, row in enumerate(rows):
            bar(ax, i, row[field], COLORS[i % 2])
        ax.set(xticks=range(len(rows)),
               xticklabels=[f"{row['algorithm'].upper()}\n{row['cap_KiB']:g} KiB cap" for row in rows])
        if name == "memory_supplement":
            ax.set(ylabel="Proportion solved", ylim=(0, 1.05), title="Compact search success under tight memory caps")
        else:
            for i, row in enumerate(rows):
                ax.hlines(row["cap_KiB"], i - .36, i + .36, color="#253855", linestyle="dashed",
                          label="Configured cap" if i == 0 else None)
            ax.set(ylabel="Python-traced peak (KiB)", title="Observed search peaks across all measured attempts")
            ax.legend(frameon=False, loc="upper left")
    elif name in ("adversarial", "pruning", "ordering"):
        key, label, title = {
            "adversarial": ("nodes", "Nodes visited", "Adversarial search by depth"),
            "pruning": ("pruned_pct", "Nodes pruned (%)", "Pruning relative to Minimax"),
            "ordering": ("ordering_s", "Ordering time (s)", "Ordered Alpha-Beta overhead"),
        }[name]
        methods = ("ordered",) if name == "ordering" else ("minimax", "alpha_beta", "ordered")
        for i, method in enumerate(methods):
            rows = [row for row in data["adversarial"] if row["root_set"] == "generated_MAX" and row["method"] == method]
            if rows:
                xs = [r["depth"] for r in rows if r[key]["mean"] is not None]
                means = [r[key]["mean"] for r in rows if r[key]["mean"] is not None]
                ax.plot(xs, means, marker="o", color=COLORS[i], label=method.replace("_", " "))
                for row in rows:
                    val, error = metric_error(row[key])
                    if error is not None:
                        ax.errorbar(row["depth"], val, yerr=error, color=COLORS[i], capsize=3)
        ax.legend(frameon=False)
        ax.set(xticks=range(2, 6), xlabel="Search depth (plies)", ylabel=label, title=title)
    elif name == "holdout":
        rows = [row for row in data[name] if row["set"] == "primary"][:3]
        for i, row in enumerate(rows):
            for j, key in enumerate(("win", "draw", "loss")):
                point, error = metric_error(row[key])
                if point is not None:
                    ax.bar(i + .22 * (j - 1), point, width=.19, color=COLORS[j], yerr=error,
                           capsize=2, label=key if i == 0 else None)
        ax.set(xticks=range(len(rows)), xticklabels=["Default, p=.20", "Selected, p=.20", "Selected, p=0"],
               ylabel="Proportion of completed games", ylim=(0, 1.08), title="Blocker outcomes on the primary holdout")
        ax.legend(frameon=False, ncols=3)
    elif name == "paired_games":
        rows = data[name][:4]
        for i, row in enumerate(rows):
            bar(ax, i, row["second_minus_first_cost_if_both_win"], COLORS[i])
        ax.axhline(0, color="#253855", lw=.8)
        ax.set(xticks=range(4), xticklabels=["Slip\nwith blocker", "Slip\nwithout blocker",
               "Blocker\nwithout slip", "Blocker\nwith slip"], ylabel="Paired extra cost (units)",
               title="Cost differences conditional on paired wins")
    elif name == "dispatcher":
        rows = [row for row in data[name] if row["suite"] == "generated"]
        for i, row in enumerate(rows):
            bar(ax, i, row["success"], COLORS[i])
        ax.set(xticks=range(len(rows)), xticklabels=[row["mode"].title() for row in rows],
               ylabel="Successful request proportion", ylim=(0, 1.08), title="Generated dispatcher evaluation")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    chart.text(.5, .032, fill(stamp, 100), ha="center", va="center", fontsize=7, color="#34465b")
    path = folder / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    chart.savefig(path, dpi=300, metadata={"Software": "Matplotlib", "Description": stamp})
    return path


def render(store):
    raw = raw_bundle(store)
    data = tables(store, raw)
    data.update(supplement_tables(store, raw[0], raw[1]))
    output = store.folder / "report_ready"
    assets = []
    sources = {
        "cost_map": ["raw/search"], "classical": ["raw/search"], "heuristics": ["raw/search"],
        "ablation_pairs": ["raw/search"],
        "weighted": ["raw/search", "raw/fixture/reference.json"], "memory": ["raw/search", "raw/capped"],
        "adversarial": ["raw/search"], "pruning": ["raw/search"], "ordering": ["raw/search"],
        "consistency": ["raw/search/official.json"],
        "training": ["raw/tuning", "raw/selection/training.json"],
        "holdout": ["raw/holdout", "raw/selection/holdout.json"],
        "game_work": ["raw/tuning", "raw/holdout"], "paired_games": ["raw/holdout", "raw/selection/holdout.json"],
        "dispatcher": ["inputs", "raw/llm"], "failures": ["inputs", "raw"],
        "memory_original_audit": ["raw/search", "raw/capped"],
        "memory_supplement": ["raw/memory_supplement", "raw/capped"],
        "memory_supplement_peaks": ["raw/memory_supplement"],
    }
    for name, rows in data.items():
        assets.extend((path, name) for path in write_table(output / "tables", name, rows, store.stamp))
    figure_names = ("cost_map", "heuristics", "memory", "adversarial", "pruning", "ordering", "holdout",
                    "paired_games", "dispatcher")
    if "memory_supplement" in data:
        figure_names += ("memory_supplement", "memory_supplement_peaks")
    for name in figure_names:
        assets.append((figure(output / "figures", name, data, store.stamp), name))
    result = {"output_label": store.stamp, "mode": "exact replay of preserved measurements",
              "input_sha256": store.hashes, "scenario_manifest_sha256": digest(store.manifest),
              "official_reference_hashes": {path.name: sha256(path.read_bytes()).hexdigest()
                                            for path in sorted((store.folder / "inputs").glob("*.json"))},
              "render_versions": {name: version(name) for name in ("numpy", "scipy", "matplotlib")},
              "assets": [{"file": path.relative_to(store.folder).as_posix(), "sources": sources[name],
                          "sha256": sha256(path.read_bytes()).hexdigest()} for path, name in assets],
              "selection": raw[3], "coverage": raw[5]}
    write_json(output / "output_manifest.json", result)
    return result
