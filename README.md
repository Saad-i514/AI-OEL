# CS-370 Autonomous Delivery Agent

Muhammad Saad bin Mazhar (508313) | Tooba Akram (534701) | Abeeha Noor (534659)

The application uses official instance **6716c2c3**, a 38 by 38 city with four stops, and implements its assigned **wind drift** and **rush-hour time-varying costs**. The original demo is preserved under `archive/demo/`.

## Install and run

Python 3.12 and the pinned packages in `requirements.txt` are used for the recorded results.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The official generator is included unchanged as `oel_instance.py`. ID order does not matter. To regenerate only its grid using the instructor's CLI:

```powershell
Push-Location instance
..\.venv\Scripts\python.exe ..\oel_instance.py 508313 534701 534659
Pop-Location
```

For Streamlit Community Cloud, select this repository's `main` branch and either `app.py` or the backward-compatible `ui/app.py` entry point. Use Python 3.12 in Advanced settings. The separate semester project is maintained in [Smart-City-Delivery-Control-Tower](https://github.com/Saad-i514/Smart-City-Delivery-Control-Tower).

## Reproduce the submission

Install [Tectonic](https://tectonic-typesetting.github.io/) and make `tectonic` available on PATH for IEEEtran PDF compilation. Its first build requires internet access to download the LaTeX bundle; later builds reuse `tmp/tectonic-cache/`. No TeX shell escape is used. Then run:

```powershell
.\.venv\Scripts\python.exe run_all.py
```

This one command regenerates the official grid and metadata, runs all six algorithms on the official city plus **20 CMS-seeded scenarios**, compares five heuristics, checks consistency, measures memory budgets, performs ablations, and rebuilds all report tables, figures, LaTeX source, and the IEEE PDF. The full traced benchmark can take several minutes. Progress is printed after each run. Timing and wall-clock-capped outcomes can vary with machine load.

```powershell
.\.venv\Scripts\python.exe run_all.py --artifacts-only
.\.venv\Scripts\python.exe -m pytest -q
```

The first command above redraws the report from existing measurements without rerunning experiments. The second runs functional and independent small-graph optimality checks.

## Files and outputs

- `engine.py`: validated official model; from-scratch BFS, UCS, DLS, IDS, Greedy, and A*; allocation budgets; route replay; terrain-relaxed heuristic.
- `instance/instance.json`, `instance/grid_6716c2c3.npy`: original generated metadata and complete terrain grid. Coordinates are zero-based **row, column**.
- `instance/rules.json`: documented, editable twist mechanics. Assigned twist names come from the generator; detailed mechanics are group modelling choices.
- `app.py`: official map, editable costs/stops/schedules, route playback, comparisons, identified exports, and report download.
- `run_all.py`: all experiment inputs and measurements; `reporting.py`: figures, tables, and report compilation.
- `results/algorithms.csv`: every algorithm on every scenario, including explicit failure statuses.
- `results/heuristics.csv`: RTT, nearest, farthest, NoTree ablation, and weighted RTT.
- `results/*_summary.csv`: means, sample counts, and 95% Student t intervals.
- `results/scenarios/`: complete seeded scenario definitions; `results/manifest.json`: budgets, environment, versions, and source hashes.
- `results/memory_limits.csv`: IDS versus A* under actual traced-allocation limits.
- `results/consistency.csv`: exhaustive official-state consistency checks.
- `results/inadmissible_example.json`: measured worse-cost example with repeated timings.
- `results/figures/`: every report figure with all members' names and CMS IDs embedded.
- `output/oel_submission.zip`: complete submission package without virtual environments or caches.
- `output/pdf/oel_report.pdf`: 4-6 page IEEE-format report; `report/oel_report.tex`: editable IEEEtran source.
- `docs/MODELLING.md`: full modelling assumptions and proof; `docs/THIRD_TWIST_PROPOSAL.md`: approval-ready proposal; `docs/REQUIREMENTS.md`: completion mapping.

## Rules that actually change the search

State is `(cell, delivered_mask, phase, express_permits_remaining)`. Every action advances one phase modulo six. Wind by phase is east, calm, north, calm, west, calm. After a voluntary cardinal move, a legal wind step is forced. Both entered cells are charged and can deliver parcels. Obstacles/boundaries cancel the drift. Waiting is sheltered and costs the cheapest entry cost. At departure phases 2 and 3, movement entry costs are doubled. Waiting is not surcharged.

The **proposed third twist** is one express permit that can waive one movement action's rush surcharge, while paying its base terrain costs. It is implemented, has a real state resource, and is separately evaluated. It is **disabled in the primary benchmark and default app settings** because instructor approval and uniqueness cannot be claimed from the supplied files. See the proposal for the one-paragraph submission. If approved, enable `express` in the app or rules JSON and rerun.

The generator's chaser, 0.12 slip probability, and adversary depth 6 are retained in official metadata for the semester project. The OEL comparison is deterministic; it does not silently interpret slip probability as an unspecified wind law.

## Reading results honestly

Main algorithms share a 100,000 expansion cap, 15 second cap, 64 MiB traced search allocation cap, and depth bound 160 for DLS/IDS. Failure rows have no solution cost. Cost intervals use successful runs only, with their sample counts; expansion/time/memory intervals include all bounded attempts. Random scenarios perturb terrain and depot/stops on the official obstacle topology, so inference is limited to that scenario generator.

`peak_bytes` is measured with `tracemalloc`, not estimated from frontier size. It covers allocations during search and includes tracing overhead in runtime. Shared model construction and heuristic preparation precede search; heuristic preparation has a separate table. It is not whole-process RSS. Memory limits are checked during search, with at most one expansion of overshoot. The frontier count is retained only as a separate diagnostic.

RTT combines relaxed terrain distance to the first remaining delivery with an MST over remaining deliveries, using the cheaper of the two directed relaxed distances for each undirected tree edge. Our implementation builds these distances and the MST itself; it uses no search solver libraries. All physical entries pay their base costs, including drift and permit use, so the relaxation stays valid. Baselines use Manhattan distance scaled by the cheapest terrain entry. See `docs/MODELLING.md` for the proof.

## Viva preparation

Every member should explain the transition model, mask and phase representation, all six search orders, why BFS/IDS do not minimize weighted cost, the RTT relaxation proof, confidence intervals, censored failures, memory scope, and their own code contributions. Change a stop, a terrain price, the rush multiplier, or a wind phase in the sidebar and replan with A*. The map and rule changes are real model changes, and a JSON export preserves the edited lesson. Instructor approval and individual viva performance remain external requirements.

