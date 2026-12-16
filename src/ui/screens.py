"""Streamlit screens built on the accepted application APIs."""

from dataclasses import asdict, replace
from io import BytesIO
import json

import streamlit as st

from src.dispatcher.dispatcher import LocalModel, ModelError, dispatch
from src.evaluation.smoke import checked_record
from src.planning.search import DEFAULT_DEPTH_LIMITS, Limits, PlanOptions, plan
from src.simulation.episode import simulate
from src.ui.world_view import compact_world, delivery_order, dispatcher_route, map_figure, playback, route_segments
from src.world.model import TERRAINS


ALGORITHM_NAMES = {"astar": "A*", "bfs": "BFS", "ucs": "UCS", "dls": "DLS",
                   "ids": "IDS", "greedy": "Greedy"}


def current_result(name, signature):
    saved = st.session_state.get(name)
    if saved and saved[0] != signature:
        st.session_state.pop(name)
        return None
    return saved[1] if saved else None


def stamp_table(rows, stamp):
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(stamp)


def download(name, value, stamp, world, scenario):
    data = {"output_label": stamp, "scenario": scenario, "depot": world.start, "stops": world.stops,
            "twists": asdict(world.settings), "effective_tunnel_endpoints": world.endpoints, "result": value}
    st.download_button("Download stamped JSON", data=json.dumps(data, indent=2),
                       file_name=f"{name}.json", mime="application/json", key=f"download_{name}")


def map_panel(world, stamp, **kwargs):
    with BytesIO() as buffer:
        map_figure(world, stamp, **kwargs).savefig(buffer, format="png", dpi=150)
        st.image(buffer.getvalue(), width="stretch", output_format="PNG")


def planner_screen(world, key, scenario, algorithm, stamp):
    st.header("Route Planner")
    st.caption("Compare deterministic delivery routes and inspect the effect of constraints.")
    compact = st.selectbox("Planning map", ("Active city", "Compact depth-search fixture"), key="planning_map")
    use_fixture = compact == "Compact depth-search fixture"
    planning_world = compact_world() if use_fixture else world
    planning_scenario = "Compact depth-search fixture" if use_fixture else scenario
    map_column, controls = st.columns([1.85, 1], gap="large")
    with controls:
        with st.container(border=True):
            st.subheader("Planning constraints")
            st.caption(f"Algorithm · {ALGORITHM_NAMES[algorithm]} (change in sidebar)")
            first = st.selectbox("First delivery stop", [None, *range(1, len(planning_world.stops) + 1)],
                                 format_func=lambda stop: "Any stop" if stop is None else f"Stop {stop}",
                                 key=f"first_stop_{use_fixture}")
            avoid = st.multiselect("Avoid terrains", TERRAINS, key="avoid_terrains")
            use_budget = st.checkbox("Limit travel cost", key="limit_travel_cost")
            budget = None
            if use_budget:
                st.session_state.setdefault("max_travel_cost", 200)
                budget = st.number_input("Maximum travel cost", min_value=0, key="max_travel_cost")
            with st.expander("Search limits"):
                seconds = st.number_input("Time limit (seconds)", min_value=.1, max_value=20.,
                                          step=.5, key="time_limit")
                memory = st.number_input("Memory cap (KiB, 0 for no cap)", min_value=0, max_value=65536,
                                         key="memory_limit")
                depth = None
                if algorithm in DEFAULT_DEPTH_LIMITS:
                    st.session_state.setdefault(f"limit_{algorithm}", DEFAULT_DEPTH_LIMITS[algorithm])
                    depth = st.number_input("Depth limit", min_value=0, max_value=200,
                                            key=f"limit_{algorithm}")
            options = PlanOptions(first, tuple(avoid), budget)
            limits = Limits(seconds, memory * 1024 if memory else None, depth)
            signature = (key if not use_fixture else "compact", algorithm, options, limits)
            result = current_result("planner_result", signature)
            if st.button("Run planner", type="primary", width="stretch"):
                st.session_state.pop("planner_result", None)
                result = None
                try:
                    with st.spinner("Searching the chosen map…"):
                        found = plan(planning_world, algorithm, options=options, limits=limits)
                        verified = checked_record(planning_world, found, options)
                    result = (found, verified)
                    st.session_state["planner_result"] = (signature, result)
                except (MemoryError, ValueError, RuntimeError, AssertionError) as error:
                    st.error(f"Planner could not produce a verified result. {error}")
        if result:
            found, record = result
            st.subheader("Planner result")
            st.write(f"**Status · {found.status}**")
            st.caption(stamp + " · " + planning_scenario)
            if found.message:
                st.info(found.message)
            if found.cost is not None:
                steps, cost = st.columns(2)
                cost.metric("Solution cost" if found.status == "solved" else "Candidate cost", found.cost)
                steps.metric("Actions", found.actions)
                st.write("Delivery order · " + " → ".join(map(str, delivery_order(found.route))))
                st.caption("Route replay verified")
            stamp_table([{"Expanded": found.expanded, "Generated": found.generated,
                          "Runtime (s)": round(found.elapsed_seconds, 4),
                          "Peak traced KiB": round(found.peak_bytes / 1024, 1) if found.peak_bytes is not None else None}],
                        stamp)
            download("planner", {"algorithm": algorithm, "options": asdict(options), "limits": asdict(limits),
                                 **record}, stamp, planning_world, planning_scenario)
    with map_column:
        with st.container(border=True):
            st.subheader("Delivery map")
            st.caption(planning_scenario + " · Zero-based row and column coordinates")
            settings = planning_world.settings
            st.caption(f"Tunnel {'on' if settings.tunnel_enabled else 'off'} · "
                       f"Wind {'on' if settings.wind_enabled else 'off'} · "
                       f"Fragile handling {'on' if settings.fragile_enabled else 'off'}")
            if use_fixture:
                st.info("Teaching fixture · Four by five cells, two stops, and twists off. For shallow DLS and IDS demonstrations.")
            route = result[0].route if result else []
            map_panel(planning_world, stamp, player=planning_world.start,
                      segments=route_segments(planning_world.start, route))


def set_playback(turn):
    st.session_state["play_turn"] = turn


def simulation_screen(world, key, scenario, config, stamp):
    st.header("Rival Simulation")
    st.caption("Play an episode, then scrub the recorded moves one turn at a time.")
    signature = (key, config)
    result = current_result("simulation_result", signature)
    if st.button("Run simulation", type="primary"):
        st.session_state.pop("simulation_result", None)
        result = None
        try:
            with st.spinner("Running the delivery episode…"):
                result = simulate(world, config)
            st.session_state["simulation_result"] = (signature, result)
            set_playback(0)
        except (MemoryError, ValueError, RuntimeError) as error:
            st.error(f"Simulation could not run. {error}")
    if result is None:
        st.info("Run with the sidebar’s seed, slip probability, and blocker settings to enable playback.")
        return

    outcome = result["outcome"]
    if result["status"] == "completed" and outcome:
        st.subheader(f"Final outcome · {outcome.title()}")
    else:
        st.warning(f"Simulation status · {result['status']}. No game outcome was recorded.")
    st.caption(f"{result['player_turns']} moves · {result['delivered']}/{result['total_parcels']} delivered · "
               f"{result['slips']} slips · {result['interference_count']} interference events · "
               f"{result['elapsed_seconds']:.2f} s")
    st.caption(stamp)
    if result["message"]:
        st.info(result["message"])
    last = max((event["turn"] for event in result["events"]), default=0)
    current = st.session_state.get("play_turn", 0)
    interference = [event for event in result["events"] if event["kind"] == "interference"]
    nav = st.columns(4)
    nav[0].button("Previous turn", on_click=set_playback, args=(max(0, current - 1),), disabled=current == 0)
    nav[1].button("Next turn", on_click=set_playback, args=(min(last, current + 1),), disabled=current == last)
    nav[2].button("Reset playback", on_click=set_playback, args=(0,), disabled=current == 0)
    if interference:
        nav[3].button("First interference", on_click=set_playback, args=(interference[0]["turn"],))
    turn = st.slider("Playback turn", 0, last, key="play_turn") if last else 0
    # Navigation and the slider share the same key, updated before the widget is rendered.
    frame = playback(result, turn)
    events = frame["events"]
    marks = [event["unoccupied_landing"] for event in events if event["kind"] == "interference"]
    left, right = st.columns([1.85, 1], gap="large")
    with left, st.container(border=True):
        st.subheader(f"Turn {turn} of {last}")
        map_panel(world, stamp, player=frame["player"], rival=frame["rival"],
                  delivered=frame["delivered_mask"], segments=frame["segments"],
                  trail_label="Actual movement", interference=marks)
    with right:
        st.subheader("Position and activity")
        st.write(f"Player · {frame['player']}  |  Rival · {frame['rival'] or 'Disabled or unavailable'}")
        ids = [stop for stop in range(1, len(world.stops) + 1) if frame["delivered_mask"] & (1 << (stop - 1))]
        st.write(f"Delivered stops · {', '.join(map(str, ids)) if ids else 'None'}")
        st.metric("Cumulative cost", frame["cost"])
        st.caption(f"Slips {frame['slips']} · Replans {frame['replans']} · Interference {frame['interferences']}")
        rows = []
        for event in events:
            kind = event["kind"]
            if kind == "player":
                detail = f"{event['intended_action']} → {event['actual_action']}" + (" (slip)" if event["slip"] else "")
            elif kind == "tactical":
                detail = f"{event['side']} · {event['action']} · depth {event['depth']} · {event['status']}"
                if event.get("revisit_penalty"):
                    detail += " · revisit penalty"
            elif kind == "replan":
                detail = f"{event['reason']} · {event['status']}"
            elif kind == "interference":
                detail = f"{event['action']} {event['effect']} · intended landing {event['unoccupied_landing']}"
            elif kind == "rival":
                detail = f"{event['action']} · {event['policy']}"
            else:
                detail = "Episode started"
            rows.append({"Event": kind.title(), "Detail": detail})
        if rows:
            stamp_table(rows, stamp)
        download("simulation", result, stamp, world, scenario)


EXAMPLES = ("Plan all deliveries with UCS and deliver stop 3 first.",
            "Simulate A* at zero slip with seed 12 and 20 turns.",
            "Inspect the tunnel endpoints and tell me the teleport cost.")


def example_request(request):
    st.session_state["dispatch_request"] = request
    st.session_state.pop("dispatch_result", None)


def dispatcher_screen(world, key, scenario, stamp):
    st.header("AI Dispatcher")
    st.caption("Ask the local model to select a delivery tool. The tool output records what actually ran.")
    status_column, check_column = st.columns([3, 1])
    with check_column:
        if st.button("Check LM Studio"):
            try:
                st.session_state["model_connection"] = f"Connected · {LocalModel().discover(timeout=3)}"
            except ModelError as error:
                st.session_state["model_connection"] = f"LM Studio unavailable · {error}"
    status_column.caption(st.session_state.get("model_connection", "Local LM Studio · connection unchecked"))
    with st.expander("Example requests"):
        for example in EXAMPLES:
            st.button(example, on_click=example_request, args=(example,))
    request = st.text_area("Delivery request", height=105, key="dispatch_request", max_chars=1200)
    signature = (key, request)
    trace = current_result("dispatch_result", signature)
    if st.button("Execute request", type="primary", disabled=not request.strip()):
        model = LocalModel()
        with st.spinner("Waiting for LM Studio and the selected tools…"):
            trace = dispatch(world, request, model=model)
        if trace["status"] in ("model_unavailable", "model_server_error", "model_timeout"):
            st.session_state["model_connection"] = "LM Studio unavailable or timed out"
        elif model.model_id:
            st.session_state["model_connection"] = f"Connected · {model.model_id}"
        st.session_state["dispatch_result"] = (signature, trace)
        st.rerun()
    if trace is None:
        return

    st.subheader("Verified tool observations")
    st.caption(f"Dispatcher status · {trace['status']} · {trace['tool_calls']} tool proposal(s)")
    st.caption("Tool execution does not establish that the original request was fully satisfied.")
    st.caption(stamp)
    if trace["message"]:
        st.info(trace["message"])
    for index, run in enumerate(trace["verified_results"], 1):
        result = run["observation"]
        with st.container(border=True):
            st.markdown(f"**{index}. {run['tool']} · {result['status']}**")
            st.write("Accepted arguments")
            st.json(run["arguments"])
            if run["tool"] == "plan_route":
                st.write(f"Effective settings · Tunnel {'on' if result['tunnel_enabled'] else 'off'} · "
                         f"Wind {'on' if result['wind_enabled'] else 'off'} · "
                         f"Fragile handling {'on' if result['fragile_enabled'] else 'off'}")
            else:
                st.caption(f"Active world · Tunnel {'on' if world.settings.tunnel_enabled else 'off'} · "
                           f"Wind {'on' if world.settings.wind_enabled else 'off'} · "
                           f"Fragile handling {'on' if world.settings.fragile_enabled else 'off'}")
            st.json({k: v for k, v in result.items() if k != "route_actions"}, expanded=1)
            if run["tool"] == "plan_route" and result["route_cost"] is not None:
                with st.expander("Replay verified route" if result["status"] == "solved" else "Replay candidate route"):
                    try:
                        active, steps = dispatcher_route(world, run["arguments"], result)
                        map_panel(active, stamp, player=active.start,
                                  segments=route_segments(active.start, steps))
                    except ValueError as error:
                        st.warning(f"Route display unavailable. {error}")
    if not trace["verified_results"]:
        st.write("No tool observation was recorded.")
    if trace["actions"]:
        st.subheader("Thought summary · Action · Observation")
        stamp_table([{"Thought summary": action["thought_summary"], "Action": action["tool"],
                      "Arguments": action["raw_arguments"], "Validation": action["validation"],
                      "Observation": action.get("error") or action.get("tool_error")
                      or action.get("observation", {}).get("status", "—")}
                     for action in trace["actions"]], stamp)
    if trace["final_answer"]:
        with st.expander("Unverified model summary"):
            st.text(trace["final_answer"])
            st.caption(stamp)
    download("dispatcher", trace, stamp, world, scenario)
