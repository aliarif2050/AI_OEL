"""Record seed-paired tactical pilots and independently audit their search decisions."""

import argparse
from collections import Counter
from dataclasses import replace
import json

from src.adversarial.game import BLOCKER_WEIGHTS, DeliveryGame, GameState, Weights, outcome
from src.adversarial.search import search
from src.evaluation.phase3 import pilot_games, pruning_pilot, wind_fixture
from src.evaluation.smoke import input_hashes
from src.evaluation.stamping import output_label
from src.planning.search import Limits, PlanOptions
from src.simulation.episode import SimulationConfig, simulate
from src.world.model import ROOT, TwistSettings, load_official


def audit_episode(world, result):
    settings = result["configuration"]
    game = DeliveryGame(world, PlanOptions(**settings["options"]), protection=settings["protection"])
    waits = streak = longest = 0
    checked = 0
    mismatches = []
    wait_starts = []
    choice = None
    visits = Counter()
    adjusted_checks = 0
    changed_optimum = 0
    for event in result["events"]:
        if event["kind"] == "tactical":
            player_turn = event["side"] == "player"
            weights = Weights(*settings["player_weights"]) if player_turn else BLOCKER_WEIGHTS
            root = GameState(event["player"], event["rival"], event["delivered_mask"], player_turn,
                             settings["player_turns"] - event["turn"] + int(player_turn))
            if player_turn:
                visits[root.player, root.delivered] += 1
            if event["status"] != "solved":
                continue
            children, evaluate, cutoff = game.encounter(root.player, weights)
            reference = evaluate
            if event.get("revisit_penalty"):
                # Reconstruct the position history from the trace for the exact reference search.
                cap = min(6, (1000 - sum(map(abs, weights))) / 2)

                def reference(node):
                    score = evaluate(node)
                    if outcome(world.goal_mask, node.delivered, node.turns_left) is None:
                        score -= min(cap, visits[node.player, node.delivered])
                    return score

                adjusted_checks += 1
                unadjusted = search(root, event["depth"], children, evaluate, cutoff, method="minimax")
                changed_optimum += unadjusted.root_action_values.get(event["action"]) != unadjusted.value
            exact = search(root, event["depth"], children, reference, cutoff, method="minimax")
            checked += 1
            if (event["action"] not in exact.root_action_values
                    or exact.root_action_values[event["action"]] != exact.value
                    or event["value"] != exact.value):
                mismatches.append({"event": event, "exact_values": exact.root_action_values})
            if player_turn:
                choice = {
                    "turn": event["turn"], "player": root.player, "rival": root.rival,
                    "delivered_mask": root.delivered, "exact_values": exact.root_action_values,
                    "remaining_by_action": {
                        action: game.heuristic.value((child.player, child.delivered))
                        for action, child in game.children(root)
                    },
                }
        if event["kind"] == "player":
            if event["intended_action"] == "wait":
                waits += 1
                if streak == 0 and choice:
                    wait_starts.append({**choice, "planned_action": event["planned_action"]})
                streak += 1
                longest = max(longest, streak)
            else:
                streak = 0
            choice = None
    return {"waits": waits, "longest_wait_streak": longest, "exact_checks": checked,
            "adjusted_checks": adjusted_checks, "selected_outside_unadjusted_optimum": changed_optimum,
            "exact_mismatches": mismatches, "wait_starts": wait_starts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("before", "ties_only", "after"))
    stage = parser.parse_args().stage
    label = output_label(False)
    world, metadata = load_official()
    no_fragile, _ = load_official(settings=TwistSettings(fragile_enabled=False))
    config = SimulationConfig(planner_limits=Limits(2))
    output = ROOT / "experiments" / "output" / f"phase3_{stage}"
    output.mkdir(parents=True, exist_ok=True)
    common = {"output_label": label, "instance_id": metadata["instance_id"],
              "input_sha256": input_hashes(), "blocker_weights": BLOCKER_WEIGHTS}

    def save(name, data):
        (output / f"{name}_assessed.json").write_text(
            json.dumps({**common, **data}, indent=2) + "\n", encoding="utf-8")

    comparisons = pruning_pilot(world)
    save("adversarial", {"roots": comparisons})
    pilots = pilot_games(world, config)
    seeds = {"seed_" + str(seed): simulate(world, replace(config, seed=seed)) for seed in range(1, 6)}
    fragile_off = simulate(no_fragile, config)
    audits = {}
    episodes = {**pilots["games"], **seeds, "fragile_off": fragile_off}
    for name, result in episodes.items():
        scenario = world
        if name.startswith("wind_"):
            scenario = wind_fixture()
        elif name == "fragile_off":
            scenario = no_fragile
        audits[name] = audit_episode(scenario, result)
        print(name, result["status"], result["outcome"], result["delivered"], result["travel_cost"],
              result["player_turns"], audits[name]["waits"], audits[name]["longest_wait_streak"])
    save("pilots", pilots)
    save("exploratory", {"games": seeds})
    save("fragile_off", {"result": fragile_off})
    save("exact_audit", {"games": audits})
    return int(any(result["status"] != "completed" for result in episodes.values())
               or any(audit["exact_mismatches"] for audit in audits.values())
               or any(not row["root_values_agree"]
                      or not all(run["optimal_action_verified"] for run in row["runs"].values())
                      for root in comparisons for row in root["rows"]))


if __name__ == "__main__":
    raise SystemExit(main())
