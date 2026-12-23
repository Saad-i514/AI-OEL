import json

import plotly.graph_objects as go
import streamlit as st

from engine import ALGORITHMS, DEMO, STAMP, City, adversary, expression, plan, simulate

st.set_page_config(page_title="Parcel City · AI Search Lab", page_icon="📦", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2.4rem; max-width: 1450px;}
.masthead {padding: 1.7rem 2rem; border-radius: 20px; background: #34243e; color: #fff6e8;}
.masthead h1 {color: #fff6e8; font-size: clamp(2.25rem, 6vw, 4.5rem); line-height: 1.05;}
.masthead p {color: #f4c9a7; margin-bottom: 0;}
[data-testid="stMetric"] {background: #f5eade; border-radius: 14px; padding: .65rem 1rem;}
</style>
<div class="masthead">
  <p>CS-370 · ARTIFICIAL INTELLIGENCE</p>
  <h1>Parcel City</h1>
  <p>Edit the city, run a search, and explore the delivery route in 3D.</p>
</div>
""", unsafe_allow_html=True)
st.caption(STAMP)

DEFAULTS = dict(map=DEMO, road=1.0, mud=3.0, toll=2.0, budget=-1, one_way=True,
                algorithm="A*", formula="nearest + tree", depth=40, limit=30000,
                slip=.15, seed=1591673, rival="Chaser", rival_depth=3,
                w0=3.0, w1=-1.0, w2=1.0, w3=.5, game_search="Alpha-beta", turns=100)


def import_lesson():
    try:
        values = json.loads(st.session_state.lesson.getvalue())
        if not isinstance(values, dict) or set(values) != set(DEFAULTS):
            raise ValueError("Expected a complete Parcel City lesson JSON.")
        ranges = dict(road=(.1, 100), mud=(.1, 100), toll=(.1, 100), budget=(-1, 30),
                      depth=(1, 200), limit=(100, 100000), slip=(0, 1), seed=(0, 2**32-1),
                      rival_depth=(2, 6), turns=(1, 300),
                      **{f"w{i}": (-20, 20) for i in range(4)})
        for key, value in values.items():
            expected = type(DEFAULTS[key])
            if expected is float and type(value) is int:
                values[key] = value = float(value)
            if type(value) is not expected or key in ranges and not ranges[key][0] <= value <= ranges[key][1]:
                raise ValueError(f"Invalid value for {key}.")
        for key, options in dict(algorithm=ALGORITHMS, rival=["Off", "Chaser", "Blocker", "Interceptor"],
                                 game_search=["Alpha-beta", "Minimax"]).items():
            if values[key] not in options:
                raise ValueError(f"Invalid choice for {key}.")
        City.parse(values["map"], values["road"], values["mud"], values["toll"])
        expression(values["formula"], {"nearest", "farthest", "tree", "remaining"})
        st.session_state.update(values)
        st.session_state.pop("run", None)
        st.session_state.pop("import_error", None)
    except (AttributeError, ValueError, SyntaxError, OverflowError) as error:
        st.session_state.import_error = str(error)


for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)

with st.sidebar:
    st.header("Lesson controls")
    st.file_uploader("Import lesson JSON", type="json", key="lesson")
    st.button("Load lesson", on_click=import_lesson, disabled=st.session_state.get("lesson") is None)
    if st.session_state.get("import_error"):
        st.error(st.session_state.import_error)
    with st.expander("City and terrain", expanded=True):
        st.text_area("City map", key="map", height=200)
        st.caption("S depot · D stop · R rival · # wall · . road · m mud · t toll · ^ v < > one-way")
        for key in ("road", "mud", "toll"):
            st.number_input(f"{key.title()} entry cost", .1, 100.0, step=.1, key=key)
        st.number_input("Toll passes (−1 for unlimited)", -1, 30, key="budget")
        st.toggle("Enforce one-way streets", key="one_way")
    with st.expander("Route planner", expanded=True):
        st.selectbox("Algorithm", ALGORITHMS, key="algorithm")
        st.text_input("Heuristic formula", key="formula", max_chars=200)
        st.caption("Variables: nearest, farthest, tree, remaining. Try 0, farthest, or 2 * (nearest + tree).")
        st.number_input("Depth limit for DLS and IDS", 1, 200, key="depth")
        st.number_input("Expansion limit", 100, 100000, step=100, key="limit")
    with st.expander("Simulation and rival"):
        st.slider("Slip probability", 0.0, 1.0, step=.01, key="slip")
        st.number_input("Random seed", 0, 2**32-1, key="seed")
        st.selectbox("Rival behaviour", ["Off", "Chaser", "Blocker", "Interceptor"], key="rival")
        st.selectbox("Rival search", ["Alpha-beta", "Minimax"], key="game_search")
        st.slider("Rival search depth", 2, 6, key="rival_depth")
        st.number_input("Turn limit", 1, 300, key="turns")
        for i, label in enumerate(("Rival pressure", "Courier distance to stop",
                                   "Rival distance to stop", "Courier mobility")):
            st.number_input(f"{label} weight", -20.0, 20.0, step=.5, key=f"w{i}")
    settings = {key: st.session_state[key] for key in DEFAULTS}
    signature = json.dumps(settings)
    st.download_button("Download lesson JSON", signature, "parcel-city-lesson.json",
                       "application/json", width="stretch")

try:
    city = City.parse(settings["map"], settings["road"], settings["mud"], settings["toll"])
    heuristic = expression(settings["formula"], {"nearest", "farthest", "tree", "remaining"})
except (ValueError, SyntaxError, OverflowError) as error:
    st.error(f"Check lesson settings. {error}")
    st.stop()

road = settings["road"]
start = (city.start, 0, settings["budget"])
args = (city, start, road, settings["algorithm"], heuristic, settings["one_way"],
        settings["depth"], settings["limit"])
weights = [settings[f"w{i}"] for i in range(4)]


def scene(route, state, rival, view_height):
    colors = {".": "#c9d5b8", "m": "#dbad85", "t": "#e8c076", "#": "#6d5577",
              "S": "#34705d", "R": "#cfaaa4", "D": "#e7a9b2"}
    fig = go.Figure()
    xs, ys, zs, tile_colors = [], [], [], []
    for y, row in enumerate(city.rows):
        for x, symbol in enumerate(row):
            xs.append(x)
            ys.append(y)
            zs.append(.65 if symbol == "#" else 0)
            tile_colors.append(colors.get(symbol, colors["."]))
    fig.add_scatter3d(x=xs, y=ys, z=zs, mode="markers", name="Terrain",
                      marker=dict(symbol="square", size=9, color=tile_colors, opacity=.95),
                      text=["Wall" if z else f"{city.rows[y][x]} · Cost {city.costs.get(city.rows[y][x], road):g}"
                            for x, y, z in zip(xs, ys, zs)],
                      hovertemplate="Column %{x}, row %{y}<br>%{text}<extra></extra>")
    if route:
        fig.add_scatter3d(x=[s[0][0] for s in route], y=[s[0][1] for s in route],
                          z=[.14]*len(route), mode="lines", name="Planned route",
                          line=dict(color="#a43859", width=7))
    fig.add_scatter3d(x=[point[0] for point in city.stops], y=[point[1] for point in city.stops],
                      z=[.26]*len(city.stops), mode="markers+text", name="Stops",
                      text=[f"{i+1} ✓" if state[1] & (1 << i) else str(i+1)
                            for i in range(len(city.stops))], textposition="top center",
                      marker=dict(size=8, color="#b85367"))
    for label, point, color in (("Courier", state[0], "#216b52"), ("Rival", rival, "#5c356d")):
        if point is not None:
            fig.add_scatter3d(x=[point[0]], y=[point[1]], z=[.38], mode="markers", name=label,
                              marker=dict(size=10, color=color, symbol="diamond"))
    fig.update_layout(height=view_height, paper_bgcolor="#fff9f1", font_color="#302439",
                      margin=dict(l=0, r=0, t=22, b=24), uirevision="parcel-city",
                      legend=dict(orientation="h", y=.02), scene=dict(
                          bgcolor="#f8eee1", aspectmode="manual",
                          aspectratio=dict(x=len(city.rows[0])/max(len(city.rows[0]), len(city.rows)),
                                           y=len(city.rows)/max(len(city.rows[0]), len(city.rows)), z=.28),
                          xaxis=dict(title="Column", backgroundcolor="#f3e7db"),
                          yaxis=dict(title="Row", autorange="reversed", backgroundcolor="#f3e7db"),
                          zaxis=dict(visible=False, range=[-.1, 1]),
                          camera=dict(eye=dict(x=1.25, y=-1.45, z=1.25))))
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption(STAMP)


view, lesson, compare = st.tabs(["3D simulator", "How it works", "Compare searches"])
with view:
    st.subheader("Delivery playground")
    st.caption("The starter map is an editable demo. Drag the scene to orbit and scroll to zoom.")
    left, right = st.columns(2)
    run_plan = left.button("Plan route", width="stretch", type="primary")
    run_game = right.button("Simulate delivery", width="stretch")
    if run_plan or run_game:
        st.session_state.pop("run", None)
        try:
            result = plan(*args)
            game = simulate(*args, settings["slip"], settings["seed"], settings["rival"],
                            settings["rival_depth"], weights, settings["game_search"] == "Alpha-beta",
                            settings["turns"]) if run_game else None
            st.session_state.run = (signature, result, game)
        except (ArithmeticError, ValueError) as error:
            st.error(f"Search stopped. {error}")
    run = st.session_state.get("run")
    route, current, rival = [], start, city.rival if settings["rival"] != "Off" else None
    if run and run[0] == signature:
        _, result, game = run
        route = result["route"]
        metrics = st.columns(4)
        for column, (label, value) in zip(metrics, (
            ("Plan status", result["status"]), ("Route cost", result["cost"]),
            ("Expanded states", result["expanded"]), ("Planning time", f'{result["ms"]:.1f} ms')
        )):
            column.metric(label, value if value is not None else "—")
        if game:
            history, outcome, spent, slips, replans = game
            st.info(f"{outcome} · Cost {spent:g} · {slips} slips · {replans} planning calls")
            frame = st.slider("Replay turn", 0, len(history)-1, 0, key=f"replay_{len(history)}")
            current, rival, event = history[frame]
            budget = "unlimited" if current[2] == -1 else current[2]
            st.caption(f"{event} · {current[1].bit_count()}/{len(city.stops)} delivered · Toll passes {budget}")
    scene(route, current, rival, 560)

with lesson:
    st.subheader("What the courier knows")
    st.markdown("""
**State.** The planner tracks the courier’s cell, delivery bitmask, and remaining toll passes.
Entering a stop delivers its parcel. One-way arrows restrict exits. Toll entries use one pass.

**Search.** BFS explores by step count, UCS by cost so far, and Greedy by estimated remaining
cost. A* adds those two values. DFS explores a branch first. DLS limits its depth, and IDS
repeats DLS at increasing depths. DLS and IDS track the active path to avoid cycles.

**Heuristic.** The default adds the distance to the nearest remaining stop to the minimum
spanning tree through all remaining stops. Both use Manhattan distance scaled by the
cheapest entry cost. Any route must first reach a stop and then connect all remaining stops,
so the estimate is a lower bound. Increasing its weight can sacrifice optimality.

**Rival.** Minimax alternates courier and rival turns over nearby legal moves at a fixed depth.
Alpha-beta searches the same game with evaluation-based move ordering. The simulator samples
slips separately and discards the current route whenever a slip occurs.
""")

with compare:
    first, second = st.columns(2)
    with first:
        chosen = st.multiselect("Route algorithms", ALGORITHMS, default=["A*", "UCS", "BFS", "Greedy"])
        if st.button("Compare route algorithms"):
            rows = []
            try:
                for algorithm in chosen:
                    result = plan(city, start, road, algorithm, *args[4:])
                    rows.append({"Algorithm": algorithm, **{k: v for k, v in result.items() if k != "route"}})
                st.dataframe(rows, hide_index=True)
                st.caption("Peak counts live frontier entries for queue-based searches and stack frames for DLS/IDS.")
                st.caption(STAMP)
            except (ArithmeticError, ValueError) as error:
                st.error(f"Comparison stopped. {error}")
    with second:
        if st.button("Compare rival searches", disabled=settings["rival"] == "Off"):
            rows = []
            for depth in range(2, settings["rival_depth"] + 1):
                game_args = (city, city.start, city.rival, city.stops, depth, weights)
                _, score, plain = adversary(*game_args, False, settings["rival"], settings["one_way"])
                _, pruned_score, pruned = adversary(*game_args, True, settings["rival"], settings["one_way"])
                rows.append({"Depth": depth, "Minimax": plain, "Alpha-beta": pruned,
                             "Saved %": round(100 * (1-pruned/plain), 1),
                             "Agrees": score == pruned_score})
            st.dataframe(rows, hide_index=True)
            st.caption(STAMP)
