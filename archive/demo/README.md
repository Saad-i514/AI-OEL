# Parcel City

CS-370 Artificial Intelligence · Open Ended Lab

**Tooba Akram · 534701 | Abeeha Noor · 534659 | Muhammad Saad bin Mazhar · 508313**

## Start the lab

From this directory on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

To regenerate the demo experiment CSVs:

```powershell
.\.venv\Scripts\python.exe run_all.py
```

## Teach with the simulator

1. Edit the map in the sidebar. Enter one rectangular row per line with a depot `S`, a rival `R`, and up to eight `D` stops. Use `.` roads, `#` walls, `m` mud, `t` toll gates and `^ v < >` one-way exits. Stops are numbered in row order.
2. Adjust entry costs, the toll passes, or the one-way toggle. Plan a route with UCS, then change to A* and compare the cost and number of expanded states.
3. Try `nearest + tree`, `nearest`, `farthest`, and `4 * (nearest + tree)` in the heuristic field. The field supports arithmetic expressions over the listed features. Set the expansion limit and use DLS or IDS to demonstrate depth bounds.
4. Set the rival to Off and simulate with slip probability zero. Increase slip and rerun at the same seed. Turn on a rival, change its search depth or evaluation weights, and use the replay slider to inspect what happened.
5. Use the comparison tab for algorithm metrics and minimax pruning. Download your lesson as JSON to restore the map and all controls later.

## Model and experiments

The courier senses its current cell, the known street map, delivered parcels, remaining toll passes, and rival position. Its actions are legal moves along streets. Its performance measures include delivery completion, travel cost, and capture avoidance. The environment is observable in the demo, stochastic under slips, sequential, dynamic with the rival enabled, discrete, and multi-agent with the rival enabled. Completion drives the goal-based route search. Cost ordering and rival evaluation add preferences over how that goal is reached. A reflex rule cannot account for delivery order, future toll passes, or explored alternatives.

The state includes position, delivered parcels, and toll passes. The default heuristic lower bound adds the cheapest possible trip to any remaining stop to a minimum spanning tree over the remaining stops. Any completion route must pay at least the first term to reach its first stop and traverse edges whose total costs at least the second term. Grid obstacles, one-way exits, and toll limits can only remove paths. Terrain costs can only exceed or equal the cheapest entry cost. The game model alternates deterministic local moves, while simulation samples actual slips and replans before the next courier move.

`run_all.py` produces a NumPy cost-map benchmark, a consistency check, a rival pruning comparison through depth six, and paired results on 30 CMS-seeded demo scenarios. `routes.csv` reports a cost gap against UCS, expansion count, measured time, and peak frontier occupancy. `summary.csv` includes 95% Student's t intervals for numeric metrics and Wilson intervals for game outcomes.

The included map is a demo. The instructor's `oel_instance.py` was absent from the supplied files, so the group's official map and assigned twists are pending. The implemented teaching twists are one-way streets and toll passes. Lesson JSON uses the app's own format. The approved third twist, LLM dispatcher and its evaluation, and IEEE report also remain pending.
