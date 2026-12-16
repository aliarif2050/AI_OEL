"""Launch with python -m streamlit run app.py from the project root."""

from dataclasses import replace

import streamlit as st

from src.evaluation.stamping import output_label
from src.planning.search import Limits
from src.simulation.episode import SimulationConfig
from src.ui.screens import ALGORITHM_NAMES, dispatcher_screen, planner_screen, simulation_screen
from src.ui.world_view import edited_stops
from src.world.model import load_official


DEFAULTS = {
    "algorithm": "astar", "slip": .20, "blocker": True, "player_depth": 3, "rival_depth": 5,
    "seed": 0, "turn_limit": 200, "tunnel": True, "wind": True, "fragile": True,
    "fragile_stop": 2, "surcharge": 4, "stop_to_edit": 1,
}

STYLES = """
<style>
[data-testid="stMainBlockContainer"] {max-width: 1440px; padding-top: 2.2rem; padding-bottom: 2rem;}
[data-testid="stSidebarContent"] {border-right: 1px solid #dce6ed;}
[data-testid="stSidebar"] [data-testid="stHeadingWithActionElements"] h2 {font-size: 1.17rem;}
[data-testid="stTabs"] button[role="tab"] {font-weight: 650; padding-inline: .8rem;}
[data-testid="stMetric"] {background: #f3f8fa; padding: .65rem .8rem; border-radius: .55rem;}
.lab-header {border: 1px solid #d9e5ec; border-top: 4px solid #087c74;
             border-radius: .7rem; padding: 1rem 1.4rem; margin-bottom: .4rem;
             background: linear-gradient(112deg,#f0faf7 0%,#f5f8fc 77%);}
.lab-course {font-size: .76rem; letter-spacing: .09em; font-weight: 750; color: #126e68;}
.lab-header h1 {font-size: clamp(1.85rem, 4vw, 2.85rem); padding: .15rem 0 .25rem;}
.lab-header p {margin: 0; color: #40596b;}
</style>
"""


@st.cache_resource
def official_data():
    return load_official()


def load_stop_editor():
    chosen = st.session_state["stop_to_edit"]
    st.session_state["stop_row"], st.session_state["stop_column"] = st.session_state["active_stops"][chosen - 1]


def reset_settings(stops):
    st.session_state.update({
        **DEFAULTS,
        "planning_map": "Active city",
        "avoid_terrains": [],
        "limit_travel_cost": False,
        "max_travel_cost": 200,
        "time_limit": 2.,
        "memory_limit": 0,
        "first_stop_False": None,
        "first_stop_True": None,
        "limit_dls": 30,
        "limit_ids": 36,
        "dispatch_request": "",
    })
    st.session_state["active_stops"] = stops
    load_stop_editor()
    for key in ("active_world", "planner_result", "simulation_result", "dispatch_result", "play_turn"):
        st.session_state.pop(key, None)


def sidebar(official):
    state = st.session_state
    if "active_stops" not in state:
        reset_settings(official.stops)
    with st.sidebar:
        st.header("Run settings")
        st.button("Reset to official defaults", on_click=reset_settings, args=(official.stops,), width="stretch")
        algorithm = st.selectbox("Planner algorithm", list(ALGORITHM_NAMES), format_func=ALGORITHM_NAMES.get,
                                 key="algorithm")
        st.subheader("Rival configuration")
        slip = st.slider("Slip probability", 0., 1., step=.01, key="slip")
        blocker = st.toggle("Enable blocker", key="blocker")
        depth_left, depth_right = st.columns(2)
        player_depth = depth_left.number_input("Player depth", min_value=1, max_value=5, key="player_depth")
        rival_depth = depth_right.number_input("Rival depth", min_value=1, max_value=7, key="rival_depth")
        seed = st.number_input("Simulation seed", min_value=-(2**31), max_value=2**31 - 1, key="seed")
        turns = st.number_input("Player turn limit", min_value=1, max_value=200, key="turn_limit")
        st.subheader("World switches")
        tunnel = st.toggle("Teleport tunnels", key="tunnel")
        wind = st.toggle("Eastward wind", key="wind")
        fragile = st.toggle("Fragile handling", key="fragile")
        st.caption("Fragile handling · instructor approval pending")
        left, right = st.columns(2)
        fragile_stop = left.number_input("Fragile stop", min_value=1, max_value=len(official.stops),
                                         key="fragile_stop", disabled=not fragile)
        charge = right.number_input("Surcharge", min_value=0, max_value=100, key="surcharge", disabled=not fragile)
        settings = replace(official.settings, tunnel_enabled=tunnel, wind_enabled=wind, fragile_enabled=fragile,
                           fragile_stop=fragile_stop, fragile_surcharge=charge)

        with st.expander("Edit delivery stop"):
            chosen = st.selectbox("Stop to edit", list(range(1, len(official.stops) + 1)),
                                  format_func=lambda stop: f"Stop {stop}", key="stop_to_edit",
                                  on_change=load_stop_editor)
            with st.form("stop_editor"):
                row = st.number_input("Stop row", key="stop_row", step=1)
                col = st.number_input("Stop column", key="stop_column", step=1)
                submitted = st.form_submit_button("Apply stop edit")
            if submitted:
                try:
                    stops = edited_stops(official, state["active_stops"], chosen, row, col)
                    candidate = replace(official, stops=stops, settings=settings)
                except ValueError as error:
                    st.error(f"Stop edit rejected. {error}.")
                else:
                    state["active_stops"] = stops
                    state["active_world"] = ((stops, settings), candidate)
            st.caption(f"Active stop {chosen} · {state['active_stops'][chosen - 1]} · changes are session-local")

    config = SimulationConfig(seed=seed, slip_probability=slip, blocker=blocker,
                              player_depth=player_depth, rival_depth=rival_depth, player_turns=turns,
                              planner=algorithm, planner_limits=Limits(2))
    key = (state["active_stops"], settings)
    cached = state.get("active_world")
    if cached and cached[0] == key:
        return cached[1], key, algorithm, config
    world = official if key == (official.stops, official.settings) else replace(
        official, stops=state["active_stops"], settings=settings)
    state["active_world"] = (key, world)
    return world, key, algorithm, config


def main():
    st.set_page_config(page_title="Delivery Lab", page_icon="🚚", layout="wide")
    st.html(STYLES)
    try:
        official, metadata = official_data()
        stamp = output_label(False, instance_id=metadata["instance_id"])
    except (ValueError, OSError, KeyError, TypeError) as error:
        st.title("Delivery Lab")
        st.error(f"Assessable output requires the official instance and private member configuration. {error}")
        st.stop()

    st.html("""
    <div class="lab-header">
      <div class="lab-course">CS-370 · AUTONOMOUS DELIVERY LAB</div>
      <h1>Delivery Lab</h1>
      <p>Plan parcel routes, replay blocker games, and inspect AI tool decisions.</p>
    </div>
    """)
    st.caption(stamp)
    try:
        world, key, algorithm, config = sidebar(official)
    except ValueError as error:
        st.error(f"World configuration rejected. {error}. Adjust the sidebar settings.")
        st.stop()
    scenario = "Session-edited city" if world.stops != official.stops else "Official city"
    if world.settings != official.settings:
        scenario += " · custom twists"
    st.caption(f"{scenario} · Instance {metadata['instance_id']} · {world.grid.shape[0]} × "
               f"{world.grid.shape[1]} cells · {len(world.stops)} numbered stops")
    planning, simulation, assistant = st.tabs(["Route Planner", "Rival Simulation", "AI Dispatcher"])
    with planning:
        planner_screen(world, key, scenario, algorithm, stamp)
    with simulation:
        simulation_screen(world, key, scenario, config, stamp)
    with assistant:
        dispatcher_screen(world, key, scenario, stamp)


if __name__ == "__main__":
    main()
