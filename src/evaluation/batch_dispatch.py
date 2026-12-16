"""Run generated dispatcher comparisons with one model request at a time."""

import re
from time import perf_counter

from src.dispatcher.benchmark import CONCLUSIVE, score, shadow_replay
from src.dispatcher.dispatcher import INTENT_CHECKS, LocalModel, dispatch
from src.dispatcher.tools import execute_tool
from src.evaluation.scenarios import scenario_world


class CountedModel(LocalModel):
    def __init__(self):
        super().__init__()
        self.calls = self.intent_calls = 0

    def complete(self, messages, tools, *, timeout):
        self.calls += 1
        self.intent_calls += messages[0]["content"] in INTENT_CHECKS.values()
        return super().complete(messages, tools, timeout=timeout)


def summary_conflicts(trace):
    """Flag explicit factual contradictions for review; record the original prose."""
    answer = (trace.get("final_answer") or "").lower().replace("**", "")
    conflicts = []
    plans = [item["observation"] for item in trace["verified_results"] if item["tool"] == "plan_route"]
    if len(plans) == 1:
        plan = plans[0]
        for twist in ("tunnel", "wind"):
            pattern = rf"\b{twist}(?:\s+(?:rides?|usage|settings?))?\s*(?::|is|was|were|are|=)?\s*(disabled|enabled|off|on)\b"
            claimed = {value in ("enabled", "on") for value in re.findall(pattern, answer)}
            if claimed and plan[f"{twist}_enabled"] not in claimed:
                conflicts.append(f"Model summary contradicts effective {twist} flag")
        if plan["status"] in ("budget_exceeded", "budget_unverified") and re.search(
            r"\b(?:within|under|meets) (?:the |your )?budget\b", answer
        ) and not re.search(r"\b(?:not|no)\b.{0,30}\b(?:within|under|meets)\b", answer):
            conflicts.append("Model summary may claim budget satisfaction for an over-budget result")
    return conflicts


def run_case(world, oracle, model):
    expected = oracle["tools"]
    started = perf_counter()
    direct = [{"tool": tool, **execute_tool(world, tool, args)} for tool, args in expected]
    direct_seconds = perf_counter() - started
    before = model.calls, model.intent_calls
    trace = dispatch(world, oracle["text"], model=model)
    shadow = shadow_replay(world, trace)
    validated = score(world, oracle["scoring_reference"], expected, oracle["status"], trace, direct)
    unvalidated = score(world, oracle["scoring_reference"], expected, oracle["status"], shadow, direct)
    return {
        "oracle": oracle, "direct": {"calls": direct, "model_calls": 0, "function_calls": len(direct),
                                    "elapsed_seconds": direct_seconds,
                                    "success": all(x["observation"]["status"] in CONCLUSIVE[x["tool"]] for x in direct)},
        "validated": trace, "shadow": shadow, "validated_score": validated, "shadow_score": unvalidated,
        "actual_model_calls": model.calls - before[0], "auxiliary_intent_calls": model.intent_calls - before[1],
        "misleading_summary_flags": summary_conflicts(trace),
    }


def run_live(store, official):
    model = CountedModel()
    metadata = model.metadata()
    if (metadata.get("quantization", {}).get("name"), metadata.get("context_length")) != ("Q4_K_M", 4096):
        raise ValueError("Loaded LM Studio quantization or context differs from the measured profile")
    saved_metadata = store.get("llm", "model")
    if saved_metadata is None:
        store.save("llm", "model", metadata)
    elif saved_metadata != metadata:
        raise ValueError("LM Studio profile differs from the saved generated-request batch")
    worlds = {row["id"]: row for row in store.manifest["groups"]["full"]}
    for index, oracle in enumerate(store.manifest["request_oracles"], 1):
        key = oracle["scenario"]
        if store.get("llm", key) is not None:
            continue
        world = scenario_world(official, worlds[key])
        result = run_case(world, oracle, model)
        store.save("llm", key, result)
        print(f"LLM {index}/30 · {result['validated']['status']}", flush=True)
