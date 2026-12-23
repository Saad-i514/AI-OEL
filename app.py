"""Official-instance Streamlit playground for the CS-370 OEL."""
from dataclasses import asdict
import csv
from io import StringIO
import os
import html
import secrets
from types import SimpleNamespace
import json
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from engine import ALGORITHMS, HEURISTICS, ROOT, STAMP, TERRAINS, City, load_official, replay, search

from rival import play_game
from oel_dispatcher import propose_route, run_proposal

from ui.three_scene import show_delivery_scene
from ui.route_graph import show_route_graph
from ui.action_graph import show_action_graph



st.set_page_config(page_title="Autonomous Delivery Agent", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#172b29; --muted:#596d69; --line:#dce6e2; --panel:#fff; --canvas:#f3f6f4;
        --sidebar:#e8efeb; --accent:#14786f; --accent-dark:#0e625a; }
html,body,[class*="css"] { font-family:'DM Sans',sans-serif;color:var(--ink); }
.stApp { background:var(--canvas);color:var(--ink); }
[data-testid="stHeader"] { background:rgba(243,246,244,.96); }
[data-testid="stToolbar"] { right:1rem; }
[data-testid="stAppViewContainer"] > .main .block-container { max-width:1500px;padding:2.1rem 3rem 3.5rem; }
.stApp [data-testid="stSidebar"],.stApp [data-testid="stSidebarCollapsedControl"],
.stApp button[data-testid="collapsedControl"] { display:none!important; }
.brand-lockup { display:flex;align-items:center;gap:12px;padding:8px 2px 22px; }
.brand-mark { width:42px;height:42px;border-radius:12px;display:grid;place-items:center;color:#fff;
  background:#14786f;font:800 17px Manrope,sans-serif; }
.brand-name { color:#18332e;font:750 15px Manrope,sans-serif;letter-spacing:-.2px; }
.brand-sub { color:#60766f;font-size:11px;margin-top:4px;letter-spacing:.09em;text-transform:uppercase; }
.eyebrow { color:#14786f;font-size:11px;font-weight:800;letter-spacing:.13em;text-transform:uppercase; }
.hero-title { color:#172b29;font:800 clamp(28px,3vw,38px) Manrope,sans-serif;letter-spacing:-1.15px;margin:5px 0 5px; }
.hero-subtitle { color:#596d69;font-size:15px;line-height:1.5; }
.status-pill { display:inline-flex;align-items:center;gap:8px;border:1px solid #b6d8cc;background:#e5f2ec;
  color:#176a59;border-radius:8px;padding:9px 12px;font-size:11px;font-weight:800;letter-spacing:.04em;white-space:nowrap; }
.status-dot { width:8px;height:8px;border-radius:50%;background:#1e9a70; }
[data-testid="stMetric"] { background:#fff;border:1px solid var(--line);border-radius:12px;padding:16px 18px;box-shadow:0 2px 7px #1c39300a; }
[data-testid="stMetricLabel"] { color:#526962;font-size:12px;font-weight:700; }
[data-testid="stMetricValue"] { color:#18332e;font:750 27px Manrope,sans-serif; }
[data-testid="stMetricDelta"] { font-size:11px; }
[data-testid="stTabs"] [role="tablist"] { gap:8px;border:0!important;padding:0 0 10px;align-items:center; }
[data-testid="stTabs"] [data-testid="stTab"] { color:#304a44!important;background:#e4ebe7!important;border:1px solid #cedbd5!important;
  border-radius:9px!important;font-size:15px!important;font-weight:700!important;padding:12px 18px!important;min-height:46px;opacity:1!important; }
[data-testid="stTabs"] [data-testid="stTab"] * { color:inherit!important;opacity:1!important; }
[data-testid="stTabs"] [data-testid="stTab"]:hover { color:#0e625a!important;background:#d6e5de!important;border-color:#b6cec3!important; }
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] { color:#fff!important;border-color:#14786f!important;background:#14786f!important; }
[data-testid="stTabs"] [data-testid="stTab"] .react-aria-SelectionIndicator { display:none!important; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color:var(--line)!important;border-radius:12px!important;background:#fff; }
[data-testid="stButton"] button { border-radius:8px;font-weight:700;min-height:43px;transition:background .16s ease,border-color .16s ease; }
[data-testid="stButton"] button:not([kind="primary"]) { color:#24433c!important;background:#e4ebe7!important;border:1px solid #c9d8d0!important; }
[data-testid="stButton"] button:not([kind="primary"]):hover { color:#0e625a!important;background:#d6e5de!important;border-color:#b6cec3!important; }
[data-testid="stButton"] button[kind="primary"] { color:#fff!important;background:var(--accent)!important;border-color:var(--accent)!important;box-shadow:none; }
[data-testid="stButton"] button[kind="primary"] * { color:#fff!important; }
[data-testid="stButton"] button[kind="primary"]:hover { background:var(--accent-dark)!important;border-color:var(--accent-dark)!important; }
div[data-testid="stRadio"] [role="radiogroup"] { display:flex;flex-direction:row!important;gap:8px; }
div[data-testid="stRadio"] [role="radiogroup"] label { min-height:46px;padding:10px 17px!important;border:1px solid #d3dfd9;border-radius:9px;background:#fff;color:#304c46!important;
  font-size:15px!important;font-weight:700!important;opacity:1!important; }
div[data-testid="stRadio"] [role="radiogroup"] label * { color:inherit!important;opacity:1!important; }
div[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) { background:#14786f!important;border-color:#14786f!important;color:#fff!important; }
div[data-testid="stSelectbox"] label,div[data-testid="stSlider"] label,div[data-testid="stMultiSelect"] label,
div[data-testid="stNumberInput"] label,div[data-testid="stTextArea"] label { color:#405a54;font-size:13px;font-weight:700; }
div[data-testid="stSelectbox"] [data-baseweb="select"],div[data-testid="stMultiSelect"] [data-baseweb="select"] { background:#fff!important;color:#172b29!important;border-radius:8px; }
div[data-testid="stSelectbox"] [data-baseweb="select"] > div,div[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
div[data-testid="stSelectbox"] [role="combobox"],div[data-testid="stMultiSelect"] [role="combobox"] { border-radius:8px;background:#fff!important;color:#172b29!important; }
div[data-testid="stSelectbox"] [data-baseweb="select"] *,div[data-testid="stMultiSelect"] [data-baseweb="select"] * { color:#172b29!important; }
[data-testid="stSelectbox"] input,[data-testid="stMultiSelect"] input { color:#172b29!important;background:transparent!important; }
[data-testid="stNumberInputContainer"] { background:#fff!important;border:1px solid #cbd9d2!important;border-radius:8px!important;overflow:hidden; }
[data-testid="stNumberInputContainer"] input { background:#fff!important;color:#172b29!important;caret-color:#14786f; }
[data-testid="stNumberInputContainer"] button { color:#37564f!important;background:#f3f7f4!important;border:0!important; }
[data-testid="stNumberInputContainer"] button:hover { color:#0e625a!important;background:#e5efea!important; }
[data-testid="stTextAreaRootElement"] { background:#fff!important;border:1px solid #cbd9d2!important;border-radius:9px!important;overflow:hidden; }
[data-testid="stTextAreaRootElement"]:focus-within { border-color:#14786f!important;box-shadow:0 0 0 1px #14786f!important; }
[data-testid="stTextAreaRootElement"] textarea { background:#fff!important;color:#172b29!important;caret-color:#14786f!important; }
[data-testid="stTextAreaRootElement"] textarea::placeholder,[data-testid="stNumberInputContainer"] input::placeholder { color:#778982!important; }
[data-testid="stSlider"] [role="group"] > div > div[data-rac][style*="position: absolute"] { background:#14786f!important; }
[data-testid="stCaptionContainer"] { color:#536a64;font-size:14px;line-height:1.5; }
.team-credit { margin-top:14px;padding:15px 17px;border:1px solid #d5e1db;border-radius:10px;background:#e9efeb;
  color:#304c46;font-size:15px;font-weight:600;line-height:1.75; }
.team-credit strong { color:#173a33;font-weight:800; }
div[data-testid="stAlert"] { border-radius:9px; }
@media(max-width:900px) {
 [data-testid="stAppViewContainer"] > .main .block-container { padding:1.2rem 1rem 2rem; }
 .hero-title { font-size:27px; }
 [data-testid="stTabs"] [role="tablist"] { gap:6px;flex-wrap:wrap; }
 [data-testid="stTabs"] [data-testid="stTab"] { padding:10px 11px!important;font-size:14px!important; }
}
</style>
""", unsafe_allow_html=True)




@st.cache_resource(show_spinner=False)
def get_city(payload):
    city = City.from_dict(json.loads(payload))
    city.prepare_heuristics()
    return city


def set_document(data):
    city = City.from_dict(data)
    st.session_state.document = city.to_dict()
    for name, value in zip(TERRAINS, city.costs):
        st.session_state['cost_'+name] = float(value)
    for name in ('wind', 'rush', 'express', 'start_phase', 'rush_multiplier'):
        st.session_state[name] = getattr(city.rules, name)
    st.session_state.start_editor = json.dumps(city.start)
    st.session_state.stops_editor = json.dumps(city.stops)
    st.session_state.grid_editor = '\n'.join(' '.join(str(v) for v in row) for row in city.grid)
    st.session_state.wind_editor = json.dumps(city.rules.wind_vectors)
    st.session_state.rush_editor = json.dumps(city.rules.rush_phases)
    st.session_state.pop('run', None)
    st.session_state.pop('comparison', None)


def import_document():
    try:
        set_document(json.loads(st.session_state.lesson.getvalue()))
        st.session_state.pop('import_error', None)
    except (TypeError, ValueError, KeyError, AttributeError) as error:
        st.session_state.import_error = str(error)


if 'document' not in st.session_state:
    set_document(load_official().to_dict())



official = json.loads((ROOT / 'instance' / 'instance.json').read_text(encoding='utf-8-sig'))
official_city = load_official()
slip_default = official['slip_probability']


header_left, header_right = st.columns([5, 1.4], vertical_alignment="center")
with header_left:
    st.markdown('<div class="eyebrow">Fleet intelligence · CS-370 OEL</div>'
                '<div class="hero-title">Autonomous Delivery Operations</div>'
                '<div class="hero-subtitle">Plan terrain-aware routes, monitor live movement, and evaluate decisions against a competing agent.</div>',
                unsafe_allow_html=True)
with header_right:
    st.markdown('<div class="status-pill"><span class="status-dot"></span>SIMULATION READY</div>',
                unsafe_allow_html=True)

st.markdown(f'<div class="team-credit"><strong>Project team</strong><br>{html.escape(STAMP)}</div>', unsafe_allow_html=True)
st.write("")
overview = st.columns(4)
overview[0].metric("Map coverage", f"{official_city.width} × {official_city.width}", "grid cells")
overview[1].metric("Delivery stops", len(official_city.stops), "available parcels")
overview[2].metric("Terrain types", len(TERRAINS), "entry costs")
overview[3].metric("Route uncertainty", f"{slip_default:.0%}", "movement slip")
st.caption(f"Instance {official['instance_id']}  ·  Rival policy: {official['adversary']}  ·  Active twists: {', '.join(official['twists'])}")
st.write("")

tab_plan, tab_game, tab_dispatcher = st.tabs(["Route planner", "Play against the rival", "LLM dispatcher"])



with tab_plan.expander("City and search settings"):
    st.file_uploader('Import city JSON', type='json', key='lesson')
    st.button('Load city', on_click=import_document, disabled=st.session_state.get('lesson') is None)
    st.button('Restore official city', on_click=lambda: set_document(load_official().to_dict()))
    if st.session_state.get('import_error'):
        st.error(st.session_state.import_error)
    with st.expander('Terrain and assigned twists'):
        for name in TERRAINS:
            st.number_input(name.title()+' entry cost', min_value=.1, max_value=100.0,
                            step=.1, key='cost_'+name)
        st.toggle('Wind drift', key='wind')
        st.toggle('Rush-hour costs', key='rush')
        st.number_input('Rush multiplier', min_value=1.0, max_value=20.0, step=.5, key='rush_multiplier')
        st.number_input('Initial phase', min_value=0, max_value=23, key='start_phase')
        st.toggle('Proposed express permit', key='express')
        st.caption('The express permit is a third-twist proposal awaiting instructor approval.')
    with st.expander('Map and schedules'):
        st.caption('Coordinates use [row, column], starting at zero. Terrain: -1 wall; 0 road; 1 grass; 2 mud; 3 ford.')
        st.text_input('Depot [row, column]', key='start_editor')
        st.text_area('Delivery stops', key='stops_editor', height=90)
        st.text_area('Terrain grid', key='grid_editor', height=180)
        st.text_area('Wind vectors by phase', key='wind_editor', height=90)
        st.text_input('Rush phases', key='rush_editor')
    with st.expander('Search controls'):
        depth = st.number_input('Depth limit (DLS and IDS)', 0, 1000, 160, key='depth')
        limit = st.number_input('Expansion limit', 1, 1000000, 100000, key='limit')
        memory = st.number_input('Search memory limit (MiB)', .01, 512.0, 64.0, key='memory')
        seconds = st.number_input('Search time limit (seconds)', .1, 120.0, 15.0, key='seconds')


try:
    data = dict(st.session_state.document)
    data['grid'] = [[int(v) for v in line.split()] for line in st.session_state.grid_editor.strip().splitlines()]
    data['start'] = json.loads(st.session_state.start_editor)
    data['delivery_stops'] = json.loads(st.session_state.stops_editor)
    data['terrain_cost'] = {name: st.session_state['cost_'+name] for name in TERRAINS}
    rules = dict(data['rules'])
    for name in ('wind', 'rush', 'express', 'start_phase', 'rush_multiplier'):
        rules[name] = st.session_state[name]
    rules['wind_vectors'] = json.loads(st.session_state.wind_editor)
    rules['period'] = len(rules['wind_vectors'])
    rules['rush_phases'] = json.loads(st.session_state.rush_editor)
    data['rules'] = rules
    payload = json.dumps(data, sort_keys=True)
    city = get_city(payload)
except (ValueError, TypeError, KeyError, IndexError) as error:
    st.error(f'Check city settings: {error}')
    st.stop()


budget = dict(depth_limit=depth, max_expansions=limit, memory_mb=memory, time_limit=seconds)


def scene(records, frame, mode, map_city, *, key, rival=None):
    state = records[frame]['state'] if records else map_city.initial
    current = map_city.point(state[0])
    physical = [map_city.point(cell) for item in (records[:frame+1] if rival is not None else records) for cell in item['cells']]
    fig = go.Figure()
    if mode == '3D':
        palette = {-1:'#65536f', 0:'#c9d5b8', 1:'#8ba27b', 2:'#c39b7c', 3:'#8daebb'}
        rr, cc = np.indices(map_city.grid.shape)
        fig.add_scatter3d(x=cc.ravel(), y=rr.ravel(), z=np.where(map_city.grid.ravel()<0,.65,0),
            mode='markers', name='Terrain', marker=dict(symbol='square', size=4,
            color=[palette[int(v)] for v in map_city.grid.ravel()]),
            text=[f'Base entry cost: {v:g}' for v in map_city.cost_map.ravel()],
            hovertemplate='Column %{x}, row %{y}<br>%{text}<extra></extra>')
        if physical:
            fig.add_scatter3d(x=[p[1] for p in physical], y=[p[0] for p in physical],
                z=[.12]*len(physical), mode='lines', name='Route including drift', line=dict(color='#a43859',width=5))
        fig.add_scatter3d(x=[p[1] for p in map_city.stops], y=[p[0] for p in map_city.stops],
            z=[.24]*len(map_city.stops), mode='markers+text', name='Stops',
            text=[str(i+1)+(' ✓' if state[1]&(1<<i) else '') for i in range(len(map_city.stops))],
            marker=dict(color='#ba5067',size=6))
        fig.add_scatter3d(x=[current[1]], y=[current[0]], z=[.35], mode='markers', name='Courier',
            marker=dict(color='#216b52',size=8,symbol='diamond'))
        fig.update_layout(scene=dict(xaxis_title='Column', yaxis=dict(title='Row',autorange='reversed'),
            zaxis=dict(visible=False), aspectmode='manual', aspectratio=dict(x=1,y=1,z=.2),
            camera=dict(eye=dict(x=1.3,y=-1.5,z=1.5))))
    else:
        cost = map_city.cost_map.copy()
        if map_city.rules.rush and state[2] in map_city.rules.rush_phases:
            cost *= map_city.rules.rush_multiplier
        cost[~np.isfinite(cost)] = np.nan
        fig.add_heatmap(z=cost, colorscale='YlGnBu', colorbar=dict(title='Entry cost'), name='Terrain')
        if physical:
            fig.add_scatter(x=[p[1] for p in physical],y=[p[0] for p in physical],mode='lines',
                            name='Route including drift',line=dict(color='#b23559',width=3))
        fig.add_scatter(x=[p[1] for p in map_city.stops],y=[p[0] for p in map_city.stops],mode='markers+text',
            text=[str(i+1) for i in range(len(map_city.stops))],textposition='top center',name='Stops',
            marker=dict(color='#c83355',size=10))
        fig.add_scatter(x=[current[1]],y=[current[0]],mode='markers',name='Courier',
                       marker=dict(color='#244b3b',size=12,symbol='diamond'))
        fig.update_yaxes(autorange='reversed',scaleanchor='x')
        fig.update_xaxes(title='Column')
        fig.update_yaxes(title='Row')
    if rival is not None:
        row, col = map_city.point(rival)
        marker = dict(color='#b33e45', size=10, symbol='x')
        if mode == '3D':
            fig.add_scatter3d(x=[col], y=[row], z=[.35], mode='markers', name='Rival', marker=marker)
        else:
            fig.add_scatter(x=[col], y=[row], mode='markers', name='Rival', marker=marker)
    fig.add_annotation(text=STAMP.replace(' | ', '<br>'),xref='paper',yref='paper',x=.5,y=-.12,
                       showarrow=False,font=dict(size=10),align='center')
    fig.update_layout(height=650,margin=dict(l=15,r=15,t=30,b=100),paper_bgcolor='#f3f6f4',
                      legend=dict(orientation='h'),uirevision='official-city')
    st.plotly_chart(fig, width='stretch', key=key)




def display_world(model):
    """Expose the original visualizers' inputs from the current OEL city."""
    return SimpleNamespace(grid=model.grid, n=model.width, start=model.start,
                           stops=model.stops, stations=(),
                           inst={'terrain_cost': dict(zip(TERRAINS, model.costs))})


def physical_route(model, records):
    return [model.point(cell) for record in records for cell in record['cells']]


def delivery_scene(model, records, *, key, autoplay=False):
    if model.height == model.width:
        show_delivery_scene(display_world(city), physical_route(model, records),
                            height=740, autoplay=autoplay)
    else:
        scene(records, 0, '3D', model, key=key)


choices = {
    'A* (own heuristic)': ('A*', 'RTT'),
    'A* (Manhattan farthest)': ('A*', 'Farthest'),
    'A* (Manhattan nearest)': ('A*', 'Nearest'),
    'Weighted A* (inadmissible)': ('A*', 'Weighted'),
    'UCS': ('UCS', 'RTT'),
    'BFS': ('BFS', 'RTT'),
    'Greedy best-first': ('Greedy', 'RTT'),
    'A* (NoTree ablation)': ('A*', 'NoTree'),
    'Depth-limited search': ('DLS', 'RTT'),
    'Iterative deepening': ('IDS', 'RTT'),
}

with tab_plan:
    with st.container(border=True):
        st.markdown('#### Route configuration')
        st.caption('Choose a search strategy, delivery stops, and the courier’s departure phase.')
        c1, c2, c3 = st.columns([1.2, 1.6, 1])
        selected = c1.selectbox('Algorithm', list(choices))
        algorithm, heuristic = choices[selected]
        stop_ids = list(range(1, len(city.stops) + 1))
        stops = c2.multiselect('Parcels to deliver', stop_ids, default=stop_ids)
        phase = c3.number_input('Departure phase', 0, city.rules.period-1, city.rules.start_phase)
        info, button = st.columns([2, 1])
        if heuristic == 'Weighted':
            info.caption('Weighted A* uses the benchmark weight of 4.')
        plan = button.button('Plan route', type='primary', width='stretch')
    config = dict(stops=stops, algorithm=algorithm, heuristic=heuristic, phase=phase)
    signature = json.dumps([payload, config, budget], sort_keys=True)
    if plan or 'restored_plan' not in st.session_state:
        if stops:
            with st.spinner('Planning the delivery route…'):
                route_city, result = run_proposal(city, config, budget)
            st.session_state.restored_plan = (signature, route_city, result)
        else:
            st.warning('Select at least one parcel.')
    saved = st.session_state.get('restored_plan')
    if not saved or saved[0] != signature:
        st.info('Select **Plan route** to calculate the route for these settings.')
    else:
        _, route_city, result = saved
        records = replay(route_city, result)
        if records:
            path = physical_route(route_city, records)
            actions = [record['action'] for record in records[1:]]
            st.markdown('#### Live route view')
            visualization = st.radio('Route visualization', ['3D world', 'Route graph'],
                                     horizontal=True, label_visibility='collapsed')
            if visualization == 'Route graph' and route_city.height == route_city.width:
                st.subheader('Directed route graph')
                st.caption('Nodes mark visited grid cells and arrows show movement order.')
                show_route_graph(display_world(city), path, height=800)
            else:
                st.subheader('Live 3D delivery world')
                st.caption('Drag to orbit, scroll to zoom, or start the route to follow the courier.')
                if visualization == 'Route graph':
                    scene(records, 0, '2D', route_city, key='rectangular_route_graph')
                else:
                    delivery_scene(route_city, records, key='rectangular_route')
            show_action_graph([route_city.point(record['state'][0]) for record in records], actions)
            metrics = st.columns(5)
            for col, label, value in zip(
                metrics, ('Route cost', 'Moves', 'Search time', 'Nodes expanded', 'Peak frontier'),
                (result['cost'], len(actions), f"{result['runtime_ms']:.1f} ms",
                 result['expanded'], result['frontier_peak']),
            ):
                col.metric(label, value)
            with st.expander('View generated action sequence (text)'):
                st.code('  →  '.join(actions) or '(already at destination)', language=None)
            output = StringIO()
            writer = csv.writer(output)
            writer.writerow(['Action', 'Row', 'Column', 'Phase', 'Cost so far', 'Team'])
            for record in records:
                row, col = route_city.point(record['state'][0])
                writer.writerow([record['action'], row, col, record['state'][2], record['cost'], STAMP])
            st.download_button('Download route CSV', output.getvalue(), 'route.csv', 'text/csv')
        else:
            st.warning(f"Search ended with status: {result['status']}. Check the limits or select fewer parcels.")
    model = st.expander('Model and rules')
    compare = st.expander('Compare searches')
    report = st.expander('Report and experiments')

with model:
    st.markdown('''### What changes a route
Each action takes one phase. A cardinal move enters its intended neighbor, then wind can force one extra step.
Both visited cells deliver parcels and charge their terrain entry costs. A wall or map boundary cancels drift.
Waiting is sheltered, costs the cheapest terrain entry, and advances the phase.

Rush-hour movement costs use the departure phase. The default six-phase cycle has east, calm, north,
calm, west, calm wind. Phases 2 and 3 double movement costs. These mechanics are documented group choices
because the generator supplies twist names without detailed rules.

The proposed express permit can waive the rush surcharge on one action while still paying terrain costs.
It is disabled by default and awaits instructor approval.

### How the searches differ
BFS and IDS minimize the number of actions when allowed to finish, rather than travel cost.
UCS orders paths by accumulated cost. Greedy orders them by the heuristic alone. A* combines both.
DLS explores to a specified depth; IDS repeats it with increasing depth bounds.

RTT adds the cheapest relaxed terrain trip to a remaining stop to a spanning-tree lower bound connecting
remaining stops. Nearest and Farthest use scaled Manhattan distance. NoTree removes the tree component.
Weighted multiplies RTT by four and can return a more expensive route.

Search memory counts peak Python allocations during search. Shared map and heuristic preparation are
measured separately in the experiments. An expansion limit is distinct from a memory limit.''')
    st.caption(STAMP)

with compare:
    chosen = st.multiselect('Algorithms to compare',ALGORITHMS,default=['A*','UCS','Greedy'])
    if st.button('Compare selected searches'):
        rows=[]
        with st.spinner('Comparing selected algorithms...'):
            for name in chosen:
                result=search(city,name,heuristic,**budget)
                rows.append({k:v for k,v in result.items() if k not in ('route','actions')})
        st.session_state.comparison=(payload,rows)
    comparison=st.session_state.get('comparison')
    if comparison and comparison[0] == payload:
        st.dataframe([dict(row,Team=STAMP) for row in comparison[1]],hide_index=True)
        st.caption(STAMP)

with report:
    pdf=ROOT/'output'/'pdf'/'oel_report.pdf'
    if pdf.exists():
        st.download_button('Download IEEE report',pdf.read_bytes(),'oel_report.pdf','application/pdf')
    else:
        st.info('The report appears here after the experiment suite completes.')
    for filename in ('algorithm_summary','heuristic_summary','memory_limits','twist_ablation'):
        path=ROOT/'results'/f'{filename}.csv'
        if path.exists():
            st.subheader(filename.replace('_',' ').title())
            content=path.read_text(encoding='utf-8-sig')
            st.dataframe(list(csv.DictReader(StringIO(content))),hide_index=True)
            st.download_button('Download '+filename,content,filename+'.csv','text/csv',key='download_'+filename)
            st.caption(STAMP)

with tab_game:
    g1, g2, g3 = st.columns(3)
    slip = g1.slider('Slip probability', 0.0, 0.5, slip_default, 0.02)
    if 'game_seed_value' not in st.session_state:
        st.session_state.game_seed_value = 14781596
    if g2.button('New random seed', key='new_game_seed', width='stretch'):
        st.session_state.game_seed_value = secrets.randbelow(1_000_000_001)
    seed = g2.number_input('Game seed', 0, 10**9, key='game_seed_value')
    g2.caption('The same seed and settings reproduce the same match.')
    depth = g3.slider('Rival search depth', 2, 6, official['adversary_search_depth'])
    method = g3.selectbox('Search method', ['Alpha-Beta', 'Minimax'])
    game_signature = (payload, slip, seed, depth, method)
    if st.button('Simulate one game', type='primary'):
        try:
            with st.spinner('Simulating decisions and preparing the live 3D replay…'):
                game = play_game(city, seed=seed, slip_probability=slip, depth=depth,
                                 prune=method == 'Alpha-Beta', turns=100, kind=official['adversary'])
            st.session_state.restored_game = (game_signature, game)
        except ValueError as error:
            st.error(str(error))
    saved_game = st.session_state.get('restored_game')
    if saved_game and saved_game[0] == game_signature:
        game = saved_game[1]
        frames = game['frames']
        stats = dict(result={'Won': 'win', 'Intercepted': 'loss'}.get(game['outcome'], 'draw'),
                     why=game['outcome'], turns=len(frames)-1, cost=round(frames[-1]['cost'], 2),
                     slips=game['slips'])
        st.subheader('Live 3D match')
        st.caption('Follow both agents. Pause, replay, orbit, or change playback speed in the scene.')
        if city.height == city.width:
            courier, opponent = [], []
            for i, frame in enumerate(frames):
                for j, cell in enumerate(frame['cells']):
                    courier.append(city.point(cell))
                    opponent_frame = frames[i-1] if i and j < len(frame['cells'])-1 else frame
                    opponent.append(city.point(opponent_frame['rival']))
            show_delivery_scene(display_world(city), courier, height=760, opponent_route=opponent,
                                game_result=stats, autoplay=True)
        else:
            turn = st.slider('Match replay turn', 0, len(frames)-1, 0) if len(frames) > 1 else 0
            scene(frames, turn, '3D', city, key='rectangular_game', rival=frames[turn]['rival'])
        with st.expander('Recorded game statistics'):
            metrics = st.columns(3)
            for col, label, value in zip(metrics, ('Turns', 'Travel cost', 'Slips'),
                                         (stats['turns'], stats['cost'], stats['slips'])):
                col.metric(label, value)
            st.caption(f"{game['outcome']} · {game['nodes']:,} nodes · {game['cutoffs']:,} cutoffs")
    elif saved_game:
        st.info('Click **Simulate one game** to play with the new settings.')

with tab_dispatcher:
    st.subheader('Ask the delivery dispatcher')
    st.caption('The configured language model can interpret a delivery request and call the route planner.')
    prompt = st.text_area('Delivery request', 'Deliver stops 1 and 3 using A*.',
                          key='llm_dispatch_request', max_chars=1000)
    dispatch_signature = (payload, prompt.strip(), tuple(budget.items()))
    if st.button('Ask dispatcher', type='primary', key='ask_llm_dispatcher'):
        st.session_state.pop('restored_dispatch', None)
        key = os.getenv('OPENAI_API_KEY')
        if not key:
            try:
                key = st.secrets.get('OPENAI_API_KEY')
            except FileNotFoundError:
                pass
        if not key:
            st.warning('Set OPENAI_API_KEY in Streamlit app secrets or the server environment.')
        else:
            try:
                with st.spinner('Asking the dispatcher to plan the delivery…'):
                    proposal = propose_route(prompt, city, key)
                    if proposal:
                        route_city, result = run_proposal(city, proposal, budget)
                        st.session_state.restored_dispatch = (dispatch_signature, proposal, route_city, result)
                if not proposal:
                    st.info('No route was proposed. Specify valid stop IDs, an algorithm, or a phase.')
            except (ValueError, RuntimeError) as error:
                st.error(str(error))
    dispatched = st.session_state.get('restored_dispatch')
    if dispatched and dispatched[0] == dispatch_signature:
        _, proposal, route_city, result = dispatched
        if result['cost'] is not None:
            st.success(f"Route planned: {result['steps']} moves, cost {result['cost']:g}.")
            trace = replay(route_city, result)
            st.subheader('3D delivery route')
            delivery_scene(route_city, trace, key='rectangular_dispatch', autoplay=True)
            with st.expander('View planned action sequence'):
                st.code('  →  '.join(record['action'] for record in trace[1:]), language=None)
        else:
            st.warning(f"Search ended with status: {result['status']}.")
        with st.expander('Dispatcher tool trace'):
            st.json(proposal)
