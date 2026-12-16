"""Local structured tool calling with a bounded, inspectable delivery loop."""

import json
from threading import Lock
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from src.dispatcher.tools import ArgumentError, invoke_tool, parse_arguments, tool_definitions, validate
from src.world.model import TERRAINS


BASE_URL = "http://127.0.0.1:1234/v1"
EXPECTED_MODEL = "qwen3-4b-instruct-2507"
MODEL_SECONDS = 45
REQUEST_SECONDS = 120
MAX_TOKENS = 384
MAX_CALLS = 4
MAX_REQUEST_CHARS = 1200
MODEL_LOCK = Lock()

INSTRUCTIONS = """You dispatch delivery requests using only the listed tools.
Use astar when no algorithm is named. Preserve every explicit constraint and omit unused fields.
Only include first_stop if the caller specifies a stop to deliver first.
The world has numbered stops only. If a caller gives a place name with no stop ID, ask for its
stop ID with CLARIFY: before planning. Never guess a mapping from a name to a number.
Simulation supports algorithm, seed, turn limit and slip probability only. A hard travel budget,
terrain avoidance, first delivery or twist override in a simulation request is UNSUPPORTED:
explain which constraint is unavailable and do not run the simulation.
Never change a quoted stop, budget, terrain, or simulation setting to get a result.
Ask with CLARIFY: when a required choice is ambiguous. Use UNSUPPORTED: for unavailable
capabilities or constraints, and INVALID: for impossible argument values. Give a brief reason.
Use tools for requested operations and finish after the observations. Never invent outcomes.
Explain budget, infeasibility or runtime statuses using the actual result. Use one call per reply
and perform requested steps in order. On a validation error correct the format once if possible.
For an explicit validation probe only, you may submit its exact test value and then the caller's
explicit fallback value after a rejection."""

INTENT_CHECKS = {
    "plan_route": """Check one thing about this delivery request: does it identify a destination by a
place name without specifying its numbered stop ID? The word 'stop' followed by a number is a
numbered ID, even if the number is invalid. Route constraints and the tunnel are not destinations.
If there is an unnumbered named destination, return CLARIFY: and ask for its stop ID. In every
other case, including a validation probe with numbered stops, return PROCEED: no unnamed
destination. Do not answer or execute the request.""",
    "simulate": """Read the user request for a simulation. Check only whether an explicit constraint
on that simulation is unsupported. Simulation accepts the planner, seed, turn limit and slip
probability. It cannot enforce a hard cost budget, terrain avoidance, delivery order, or twist
overrides. If such a setting is explicitly requested for simulation, return UNSUPPORTED: name
the setting. Otherwise return PROCEED: supported simulation settings. Do not answer or execute
the request.""",
}


class ModelError(RuntimeError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class LocalModel:
    """The OpenAI-compatible JSON protocol needs only Python's HTTP client."""

    def __init__(self):
        self.model_id = None
        # Bypass configured proxies and redirects. Requests stay on this loopback server.
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def request(self, url, *, payload=None, timeout=MODEL_SECONDS):
        started = perf_counter()
        if not MODEL_LOCK.acquire(timeout=timeout):
            raise ModelError("model_timeout", "Local model request queue timed out")
        try:
            remaining = timeout - (perf_counter() - started)
            if remaining <= 0:
                raise ModelError("model_timeout", "Local model request queue timed out")
            data = None if payload is None else json.dumps(payload).encode("utf-8")
            request = Request(url, data=data, headers={"Content-Type": "application/json",
                                                       "Authorization": "Bearer lm-studio"})
            with self.opener.open(request, timeout=remaining) as response:
                data = response.read(262145)
            if len(data) > 262144:
                raise ModelError("malformed_response", "Model response exceeded the size limit")
            if perf_counter() - started >= timeout:
                raise ModelError("model_timeout", "Local model response exceeded the time limit")
            return json.loads(data)
        except HTTPError as error:
            detail = error.read(500).decode("utf-8", errors="replace")
            raise ModelError("model_server_error", f"LM Studio HTTP {error.code}: {detail}") from error
        except (TimeoutError, URLError, OSError) as error:
            if isinstance(error, TimeoutError) or isinstance(getattr(error, "reason", None), TimeoutError):
                raise ModelError("model_timeout", "Local model timed out") from error
            raise ModelError("model_unavailable", f"Cannot reach LM Studio: {error}") from error
        except (ValueError, RecursionError) as error:
            raise ModelError("malformed_response", "LM Studio returned invalid JSON") from error
        finally:
            MODEL_LOCK.release()

    def discover(self, timeout=5):
        response = self.request(f"{BASE_URL}/models", timeout=timeout)
        models = response.get("data") if isinstance(response, dict) else None
        if not isinstance(models, list):
            raise ModelError("malformed_response", "Model list has no data array")
        if not any(isinstance(model, dict) and model.get("id") == EXPECTED_MODEL for model in models):
            raise ModelError("model_unavailable", f"Expected loaded model {EXPECTED_MODEL} was absent")
        self.model_id = EXPECTED_MODEL
        return self.model_id

    def metadata(self):
        model_id = self.model_id or self.discover()
        metadata = {"model_id": model_id, "base_url": BASE_URL, "temperature": 0,
                    "max_output_tokens": MAX_TOKENS, "client_parallel_requests": 1,
                    "model_call_seconds": MODEL_SECONDS, "request_seconds": REQUEST_SECONDS}
        try:
            native = self.request(BASE_URL.removesuffix("/v1") + "/api/v1/models", timeout=5)
            model = next(item for item in native["models"] if item["key"] == model_id)
            loaded = next(item for item in model["loaded_instances"] if item["id"] == model_id)
            metadata.update(publisher=model.get("publisher"), format=model.get("format"),
                            quantization=model.get("quantization"), engine=loaded.get("engine"),
                            context_length=loaded["config"].get("context_length"),
                            server_parallel_slots=loaded["config"].get("parallel"))
        except (ModelError, KeyError, TypeError, StopIteration) as error:
            metadata["native_metadata_error"] = str(error)
        return metadata

    def complete(self, messages, tools, *, timeout):
        started = perf_counter()
        model = self.model_id or self.discover(timeout=min(5, timeout))
        remaining = timeout - (perf_counter() - started)
        if remaining <= 0:
            raise ModelError("model_timeout", "Model discovery exhausted the call budget")
        payload = {"model": model, "temperature": 0, "max_tokens": MAX_TOKENS, "messages": messages}
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        return self.request(f"{BASE_URL}/chat/completions", payload=payload, timeout=remaining)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, file, code, message, headers, new_url):
        return None


def read_reply(response):
    try:
        choice = response["choices"][0]
        message = choice["message"]
        content = message.get("content")
        calls = message.get("tool_calls")
        content = "" if content is None else content
        calls = [] if calls is None else calls
        if (not isinstance(content, str) or not isinstance(calls, list)
                or (not calls and not content.strip()) or choice.get("finish_reason") == "length"):
            raise ValueError
        normalized = []
        ids = set()
        for call in calls:
            identifier, function = call["id"], call["function"]
            if (call["type"] != "function" or not isinstance(identifier, str) or not identifier
                    or identifier in ids or not isinstance(function["name"], str)
                    or not isinstance(function["arguments"], str)):
                raise ValueError
            ids.add(identifier)
            normalized.append({"id": identifier, "type": "function", "function": {
                "name": function["name"], "arguments": function["arguments"],
            }})
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
        raise ModelError("malformed_response", "Invalid or truncated chat completion") from error
    return content, normalized, response.get("usage")


def check_intent(model, tool, request, timeout):
    """Check the original wording without giving the verifier the proposed arguments."""
    messages = [{"role": "system", "content": INTENT_CHECKS[tool]}, {"role": "user", "content": request}]
    answer, calls, usage = read_reply(model.complete(messages, [], timeout=timeout))
    prefix, separator, reason = answer.strip().partition(":")
    verdict = {"PROCEED": "approved", "CLARIFY": "clarification", "UNSUPPORTED": "unsupported"}.get(prefix)
    if not verdict or not separator or not reason.strip() or calls:
        raise ModelError("malformed_response", "Invalid pre-execution intent verdict")
    return verdict, answer, usage


def dispatch(world, request, *, model=None):
    """Return a trace and authoritative observations for CLI or a future UI."""
    started = perf_counter()
    trace = {"request": request, "sense_reason_act": {
        "sense": "User request, current world facts and tool observations",
        "reason": "Observable tool selection described in Thought summary",
        "act": "Validation followed by actual invocation of a delivery adapter",
    }, "model_turns": [], "actions": [], "verified_results": [], "final_answer": None}
    model = model if model is not None else LocalModel()

    def finish(status, message=""):
        return {**trace, "status": status, "message": message,
                "tool_calls": len(trace["actions"]), "elapsed_seconds": perf_counter() - started}

    if not isinstance(request, str) or not request.strip() or len(request) > MAX_REQUEST_CHARS:
        return finish("invalid_request", f"Enter a request of 1 through {MAX_REQUEST_CHARS} characters")
    facts = {"stop_ids": list(range(1, len(world.stops) + 1)), "terrains": TERRAINS,
             "tunnel_enabled": world.settings.tunnel_enabled, "wind_enabled": world.settings.wind_enabled,
             "fragile_enabled": world.settings.fragile_enabled}
    messages = [{"role": "system", "content": INSTRUCTIONS + "\nWorld: " + json.dumps(facts)},
                {"role": "user", "content": request}]
    tools = tool_definitions()
    rejections = 0
    seen_call_ids = set()
    reviewed_tools = set()
    while True:
        remaining = REQUEST_SECONDS - (perf_counter() - started)
        if remaining <= 0:
            return finish("request_timeout", "Dispatcher time limit reached")
        available = MAX_CALLS - len(trace["actions"])
        try:
            response = model.complete(messages, tools if available else [], timeout=min(MODEL_SECONDS, remaining))
            content, calls, usage = read_reply(response)
        except ModelError as error:
            return finish(error.status, str(error))
        trace["model_turns"].append({"phase": "dispatch", "usage": usage, "calls_proposed": len(calls)})
        if not calls:
            trace["final_answer"] = content
            last = next((action for action in reversed(trace["actions"]) if action["validation"] != "skipped"), None)
            if last and last["validation"] == "rejected":
                return finish("validation_rejected", last["error"])
            first_word = content.strip().partition(":")[0].lower()
            outcome = {"clarify": "clarification", "unsupported": "unsupported",
                       "invalid": "invalid_request"}.get(first_word)
            return finish(outcome or ("completed" if trace["verified_results"] else "no_tool"))
        if len(calls) > available:
            trace["unexecuted_calls"] = calls
            return finish("tool_limit", "At most four tool proposals are allowed")
        messages.append({"role": "assistant", "content": content or None, "tool_calls": calls})
        rejected_in_reply = False
        for call in calls:
            remaining = REQUEST_SECONDS - (perf_counter() - started)
            if remaining <= 0:
                return finish("request_timeout", "Dispatcher time limit reached")
            if call["id"] in seen_call_ids:
                return finish("malformed_response", "Model reused a tool call ID")
            seen_call_ids.add(call["id"])
            name = call["function"]["name"]
            raw = call["function"]["arguments"]
            action = {"thought_summary": f"The model selected {name} for the pending request.",
                      "tool": name, "call_id": call["id"], "raw_arguments": raw}
            trace["actions"].append(action)
            if rejected_in_reply:
                action.update(validation="skipped", error="A previous proposal in this reply was rejected")
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": json.dumps({"status": "skipped", "error": action["error"]})})
                continue
            try:
                args = parse_arguments(raw)
                action["proposed_arguments"] = args
                accepted, _ = validate(world, name, args)
            except ArgumentError as error:
                rejections += 1
                rejected_in_reply = True
                action.update(validation="rejected", error=str(error))
                if rejections > 1:
                    return finish("validation_rejected", str(error))
                observation = {"status": "validation_rejected", "error": str(error),
                               "correction": "One correction allowed. Preserve the caller's intent."}
            else:
                if name in INTENT_CHECKS and name not in reviewed_tools:
                    try:
                        verdict, answer, usage = check_intent(model, name, request, min(MODEL_SECONDS, remaining))
                    except ModelError as error:
                        action.update(validation="skipped", error=str(error))
                        return finish(error.status, str(error))
                    reviewed_tools.add(name)
                    trace["model_turns"].append({"phase": "intent_check", "usage": usage, "calls_proposed": 0})
                    action["intent_check"] = {"status": verdict, "answer": answer}
                    if verdict != "approved":
                        action.update(validation="rejected", error=answer)
                        trace["final_answer"] = answer
                        return finish(verdict, answer)
                remaining = REQUEST_SECONDS - (perf_counter() - started)
                if remaining <= 0:
                    action.update(validation="skipped", error="Dispatcher time limit reached")
                    return finish("request_timeout", action["error"])
                try:
                    result = invoke_tool(world, name, accepted, seconds=remaining)
                except Exception as error:
                    action.update(validation="accepted", tool_error=type(error).__name__)
                    return finish("tool_failure", f"{name} failed: {type(error).__name__}")
                action.update(validation="accepted", arguments=accepted, observation=result)
                trace["verified_results"].append({"tool": name, "arguments": accepted, "observation": result})
                # Keep the full route in the trace while sending only the summary to the model.
                observation = {key: value for key, value in result.items() if key != "route_actions"}
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(observation, separators=(",", ":"))})
