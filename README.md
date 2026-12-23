# AI Open-Ended Lab · Autonomous Delivery Agent

CS-370 Artificial Intelligence · Official instance **6716c2c3**

**Team** — Muhammad Saad bin Mazhar (508313), Tooba Akram (534701), Abeeha Noor (534659).

Find a route from the depot through four delivery stops on a weighted city grid. Every action advances the clock, so leaving during rush hour or crossing a stop during wind drift can change the cheapest route. The Streamlit app lets you edit the scenario, compare six search algorithms, and replay the resulting route in 2D or 3D.

[Six-page IEEE report](output/pdf/oel_report.pdf) · [Submission ZIP](output/oel_submission.zip) · [Experiment tables](results/tables.md) · [Semester project](https://github.com/Saad-i514/Smart-City-Delivery-Control-Tower)

## Run locally

Requires **Python 3.12**. Run these commands from a clone of this repository.

~~~powershell
git clone https://github.com/Saad-i514/AI-OEL.git
Set-Location AI-OEL
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

Open [http://localhost:8501](http://localhost:8501). On macOS/Linux, use `cd AI-OEL` and substitute `./.venv/bin/python` for the Windows executable. For Streamlit Community Cloud, select the `main` branch, `app.py` as the entry point, and Python 3.12. Existing deployments can also use `ui/app.py`.

| Dashboard tab | What to do there |
| --- | --- |
| Route planner | Plan, replay, or export a route. The Model and rules, Compare searches, and Report and experiments panels remain inside this tab. |
| Play against the rival | Run a seeded Minimax or Alpha-Beta match on the active city and replay the courier and rival in 3D. |
| LLM dispatcher | Ask for a route, review the proposed search arguments, and run the current OEL planner. |

Use the Route planner controls to edit terrain prices, the depot and stops, or the wind and rush settings. Reset to the official city before comparing your results with the published baseline. The city JSON export records the rules and layout for an edited run.

To enable the dispatcher, set `OPENAI_API_KEY` in the server environment or as a top-level Streamlit secret. `OPENAI_MODEL` overrides the default model, `gpt-6.1-terra`. Try “Visit stops 1 and 3 using A*.” The dispatcher supports stop selection, departure phase, and search settings. Its search finds the visit order within the selected stop set. Keep keys in server configuration. [Streamlit secrets documentation](https://docs.streamlit.io/develop/concepts/connections/secrets-management)

## Official instance and search model

| Setting | Assigned or configured value |
| --- | --- |
| Grid | 38 × 38, with blocked cells and four terrain types |
| Depot | Row 11, column 6 |
| Stops | (12, 26), (20, 15), (26, 20), (16, 0) |
| Terrain entry costs | Road 1, grass 3, mud 7, ford 8 |
| Wind by phase | East, calm, north, calm, west, calm |
| Rush hour | Movement costs double in departure phases 2 and 3 |

Coordinates are zero-based `(row, column)`. A search state stores the current cell, a delivered-stop bit mask, the current phase, and the remaining express permit. An action advances one phase modulo six. A legal cardinal move is followed by a forced wind step when the destination allows it. Both entered cells are charged and can complete deliveries. A wall or boundary cancels the drift step. Waiting costs the cheapest terrain entry and remains sheltered. The goal is complete when all four stop bits are set after the action.

The express permit is a **proposed third twist** that waives one action’s rush surcharge while retaining its base costs. It is disabled in the official comparison and default app. Instructor approval and uniqueness are pending. The generated chaser, 0.12 slip probability, and depth 6 are used in the separate semester project. [Model and proof](docs/MODELLING.md) · [Third-twist proposal](docs/THIRD_TWIST_PROPOSAL.md)

The six searches are implemented in `engine.py`. BFS and IDS prioritize shallow solutions, UCS orders by cost so far, DLS applies a depth bound, Greedy selects by the heuristic, and A* combines cost so far with the estimate to the goal. The main heuristic, **RTT**, combines a relaxed terrain distance to the first remaining stop with a minimum spanning tree over the remaining stops. The experiment also compares nearest, farthest, NoTree, and weighted RTT. [Search engine](engine.py)

## Recorded results

| Search | Status on the official map | Route cost | Expansions |
| --- | --- | ---: | ---: |
| BFS | Solved | 433 | 51,558 |
| UCS | Solved | 223 | 64,141 |
| DLS | Expansion limit | — | 100,000 |
| IDS | Expansion limit | — | 100,000 |
| Greedy | Solved | 463 | 136 |
| A* with RTT | Solved | 223 | 3,165 |

A* matched the minimum cost found by UCS while expanding about **95% fewer states**. BFS took fewer actions than A* but paid more in terrain and rush costs. Weighted RTT expanded 207 states in the documented example and found a route costing 287, an increase of 64 over the optimum. [Algorithm measurements](results/algorithms.csv) · [Weighted example](results/inadmissible_example.json)

The benchmark covers the official map plus **20 CMS-seeded perturbations** on its obstacle topology. The primary comparison uses a 100,000-expansion cap, 15-second time cap, and 64 MiB traced allocation cap, with depth 160 for DLS and IDS. Cost averages include successful attempts and report their sample counts. Resource averages include bounded attempts. Traced peak allocations cover search and exclude shared model preparation. Timings include tracing overhead and can vary by machine. [Run manifest](results/manifest.json) · [Algorithm summary](results/algorithm_summary.csv) · [Heuristic summary](results/heuristic_summary.csv)

## Reproduce and verify

Install Tectonic on PATH to compile the IEEEtran report. The first report build may download TeX resources into `tmp/tectonic-cache/`. A full benchmark takes several minutes. [Tectonic](https://tectonic-typesetting.github.io/)

~~~powershell
# Run experiments and regenerate report, figures and submission ZIP.
.\.venv\Scripts\python.exe run_all.py

# Rebuild artifacts from the saved measurements.
.\.venv\Scripts\python.exe run_all.py --artifacts-only

# Test the model, searches and artifacts.
.\.venv\Scripts\python.exe -m pytest -q
~~~

To regenerate the official grid directly with the supplied generator, run the following inside the repository. CMS ID order does not affect the generated instance.

~~~powershell
Push-Location instance
..\.venv\Scripts\python.exe ..\oel_instance.py 508313 534701 534659
Pop-Location
~~~

| Path | Contents |
| --- | --- |
| [app.py](app.py) / [engine.py](engine.py) | Streamlit dashboard and handwritten search engine |
| [instance/](instance/) | Official metadata and grid, plus the team’s explicit twist rules |
| [run_all.py](run_all.py) / [reporting.py](reporting.py) | Experiment runner and publication artifact builder |
| [results/](results/) | Per-run measurements, map snapshots, ablations, consistency checks, and figures |
| [report/](report/) / [output/](output/) | Editable IEEEtran source, compiled report, and submission ZIP |
| [tests/](tests/) | Functional tests and independent small-graph optimality checks |
| [archive/demo/](archive/demo/) | Earlier simulator preserved for provenance |

For the viva, start with the official A* route. Change one wind phase or terrain price, replan, and explain how the transition or cost changed. The requirements checklist maps each assignment item to evidence. [Requirements](docs/REQUIREMENTS.md) · [Verification](docs/VERIFICATION.md) · [Viva guide](docs/VIVA_GUIDE.md)
