"""Official-instance Streamlit playground for the CS-370 OEL."""
from dataclasses import asdict
import csv
from io import StringIO
import os
import json
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from engine import ALGORITHMS, HEURISTICS, ROOT, STAMP, TERRAINS, City, load_official, replay, search

from rival import play_game
from oel_dispatcher import propose_route, run_proposal

st.set_page_config(page_title='Autonomous Delivery Agent', page_icon='📦', layout='wide')
st.markdown("""
<style>
.stApp {background:#f3f6f4;color:#172b29}
.block-container {padding-top:2.1rem;max-width:1500px}
[data-testid="stTabs"] [role="tablist"] {gap:8px;flex-wrap:wrap}
[data-testid="stTabs"] [role="tab"] {
    background:#e4ebe7;color:#304a44;border:1px solid #cedbd5;
    border-radius:9px;padding:8px 14px;font-weight:700
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background:#14786f;color:white;border-color:#14786f
}
[data-testid="stTabs"] [role="tab"] * {color:inherit}
</style>
""", unsafe_allow_html=True)
st.title('Autonomous Delivery Agent')
st.caption(STAMP)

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

planner_tab, rival_tab, dispatcher_tab = st.tabs([
    'Route planner', 'Play against the rival', 'LLM dispatcher',
])

with planner_tab.container():
    st.caption('Edit the city or choose search settings, then plan and replay a route.')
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
        algorithm = st.selectbox('Algorithm', ALGORITHMS, index=5, key='algorithm')
        heuristic = st.selectbox('Heuristic', HEURISTICS, key='heuristic')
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
signature = json.dumps([payload, algorithm, heuristic, budget], sort_keys=True)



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


with planner_tab:
    st.caption(f'Instance {city.instance_id} · {city.height} × {city.width} · '
               f'{len(city.stops)} stops · {city.rules.period} phases')
    st.download_button('Download city JSON', json.dumps(city.to_dict(), indent=2),
                       'parcel-city.json', 'application/json')
    view, model, compare, report = st.tabs([
        'Route explorer', 'Model and rules', 'Compare searches', 'Report and experiments',
    ])

with view:
    st.subheader('Plan all deliveries')
    if st.button('Plan route', type='primary', width='stretch'):
        with st.spinner('Searching the city...'):
            result = search(city, algorithm, heuristic, **budget)
        st.session_state.run = (signature, result, replay(city,result))
    run = st.session_state.get('run')
    records = []
    frame = 0
    if run and run[0] == signature:
        _, result, records = run
        cols = st.columns(5)
        for col,(label,value) in zip(cols,[('Status',result['status']),('Cost',result['cost']),
            ('Expanded',result['expanded']),('Time (ms)',round(result['runtime_ms'],2)),
            ('Peak search MiB',round(result['peak_bytes']/1024**2,3))]):
            col.metric(label,'—' if value is None else value)
        if records:
            frame = st.slider('Replay action',0,len(records)-1,0) if len(records)>1 else 0
            item = records[frame]
            state = item['state']
            st.info(f"{item['action']} · phase {state[2]} · {state[1].bit_count()}/{len(city.stops)} delivered · "
                    f"express permits {state[3]} · cost so far {item['cost']:g}")
            output = StringIO()
            writer = csv.DictWriter(output,fieldnames=['action_number','row','column','phase','delivered_mask',
                                                       'express_remaining','cost_so_far','action','Team'])
            writer.writeheader()
            for item in records:
                cell,mask,phase,permit=item['state']
                r,c=city.point(cell)
                writer.writerow(dict(action_number=item['step'],row=r,column=c,phase=phase,
                    delivered_mask=mask,express_remaining=permit,cost_so_far=item['cost'],action=item['action'],Team=STAMP))
            st.download_button('Download route CSV',output.getvalue(),'route.csv','text/csv')
        else:
            st.warning('No complete route was returned within the selected bounds. Increase a budget or choose another search.')
    mode = st.radio('Map view',['3D','2D'],horizontal=True)
    scene(records, frame, mode, city, key="planner_map")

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


with rival_tab:
    st.subheader('Live 3D match')
    st.caption('The courier plans over the active city, applying its wind and rush rules on every turn.')
    official = json.loads((ROOT / 'instance' / 'instance.json').read_text(encoding='utf-8-sig'))
    with st.form('rival_settings'):
        settings = st.columns(3)
        method = settings[0].selectbox('Rival search', ['Alpha-Beta', 'Minimax'])
        depth = settings[1].number_input('Search depth', 1, 6, official['adversary_search_depth'])
        seed = settings[2].number_input('Game seed', 0, 2**32-1, 6716)
        if st.form_submit_button('Simulate one game', type='primary'):
            try:
                with st.spinner('Playing the match…'):
                    game = play_game(city, depth=depth, seed=seed, prune=method == 'Alpha-Beta',
                                     turns=100, kind=official['adversary'],
                                     slip_probability=official['slip_probability'])
                st.session_state.rival_game = (payload, game)
            except ValueError as error:
                st.error(str(error))
    saved_game = st.session_state.get('rival_game')
    if saved_game and saved_game[0] == payload:
        game = saved_game[1]
        frames = game['frames']
        metrics = st.columns(4)
        for col, label, value in zip(metrics, ['Outcome', 'Nodes searched', 'Cutoffs', 'Slips'],
                                     [game['outcome'], game['nodes'], game['cutoffs'], game['slips']]):
            col.metric(label, value)
        turn = st.slider('Match replay turn', 0, len(frames)-1, 0) if len(frames) > 1 else 0
        current = frames[turn]
        st.caption(f"Turn {turn} · {current['action']} · cost {current['cost']:g}")
        scene(frames, turn, '3D', city, key='rival_map', rival=current['rival'])
    else:
        scene([], 0, '3D', city, key='rival_preview')

with dispatcher_tab:
    st.subheader('Ask the delivery dispatcher')
    st.caption('Ask for selected stops, a search algorithm, or a starting phase. '
               'Review the proposed arguments before running the current planner.')
    key = os.getenv('OPENAI_API_KEY')
    if not key:
        try:
            key = st.secrets.get('OPENAI_API_KEY')
        except FileNotFoundError:
            pass
    if not key:
        st.info('To enable OpenAI, configure OPENAI_API_KEY in Streamlit app secrets '
                'or the server environment.')
    with st.form('dispatcher_request'):
        prompt = st.text_area('Delivery request', placeholder='Visit stops 1 and 3 with A*.',
                              max_chars=1000)
        if st.form_submit_button('Ask dispatcher', type='primary', disabled=not key):
            st.session_state.pop('route_proposal', None)
            st.session_state.pop('dispatcher_route', None)
            try:
                with st.spinner('Preparing a route request…'):
                    proposal = propose_route(prompt, city, key)
                if proposal is None:
                    st.info('No route was proposed. Specify stop IDs, an algorithm, or a phase.')
                else:
                    st.session_state.route_proposal = (payload, proposal)
            except (ValueError, RuntimeError) as error:
                st.error(str(error))
    saved_proposal = st.session_state.get('route_proposal')
    if saved_proposal and saved_proposal[0] == payload:
        proposal = saved_proposal[1]
        st.json(proposal)
        if st.button('Run proposed route'):
            selected_city, result = run_proposal(city, proposal, budget)
            st.session_state.dispatcher_route = (signature, selected_city, result)
        dispatched = st.session_state.get('dispatcher_route')
        if dispatched and dispatched[0] == signature:
            _, selected_city, result = dispatched
            st.write('Status', result['status'])
            if result['cost'] is not None:
                st.metric('Route cost', result['cost'])
                route = replay(selected_city, result)
                scene(route, 0, '3D', selected_city, key='dispatcher_map')
