# Submission requirements and remaining external decisions

Muhammad Saad bin Mazhar (508313) | Tooba Akram (534701) | Abeeha Noor (534659)

This mapping concerns the active official implementation. The previous demo is archived. Measurements and report must be regenerated with `python run_all.py`; see `results/manifest.json` for the exact environment and limits.

| Requirement | Implementation and evidence |
| --- | --- |
| Official generated city | Unchanged `oel_instance.py`, all three CMS IDs in `engine.py`, regenerated metadata and NumPy grid under `instance/`; generator equivalence checked in tests. |
| Assigned wind drift | Phase-dependent forced transitions, wall cancellation, cost and delivery updates for both entered cells; rule ablation and focused tests. |
| Assigned rush-hour costs | Departure-phase multiplier, periodic phase in state, explicit wait action, editable schedule/multiplier; tested and ablated. |
| Third twist | Express-permit resource is implemented, tested, separately evaluated, and described in a one-paragraph proposal. Instructor approval/uniqueness remains external and pending; disabled by default. |
| Identification | Instructor `stamp(MEMBERS)` supplies every CSV Team field, log heading, figure footer, report footer/table, and UI header/chart/export. |
| Part A1 | Vectorized cost map and equality/timing comparison against actual-grid Python loops; `results/cost_map.csv`. |
| Part A2-A4 | PEAS with both twists, environment justifications, goal-based agent model, and a concrete simulated reflex failure in the IEEE report; expanded derivation in `docs/MODELLING.md`. |
| Part B1 | Six from-scratch algorithms in `engine.py`; small-map routes and independent Bellman oracle tests. |
| Part B2 | One `(position, mask, phase, permit)` search problem, positive costs, goal test, and complete intermediate-cell transitions. |
| Part B3 | RTT definition, admissibility/consistency proof, exhaustive official finite-state transition checks, two scaled Manhattan baselines, expanded/time/peak-allocation/cost comparison. |
| Part B4 | Weighted RTT counterexample selected from measured UCS-certified gaps; five reruns per timing configuration; raw timings and JSON summary. |
| Part B5 | IDS and A* under five explicit traced-allocation caps, with actual peak measurements and honest failure statuses; `results/memory_limits.csv`. |
| Part C1 | `python run_all.py` rebuilds instance, every measured table, figure, and the IEEEtran PDF. Tectonic is an explicit compilation prerequisite. |
| Part C2 | Six algorithms times 21 scenarios = 126 algorithm rows; five A* heuristics times 21 = 105 heuristic rows; means and 95% t intervals for four requested metrics with explicit sample counts. |
| Part C3 | Identified A* and Greedy route figures, raw official route traces, interactive 2D/3D route views and action replay. |
| Part C4 | Paired RTT versus NoTree component ablation; paired raw differences and confidence intervals; extra actual-rule ablations. |
| Part C5 / deliverables | IEEEtran conference source and 4-6 page PDF with measured values; README, pinned requirements, generator, tests, runner, report builder, and editable rules. |
| Viva parameter change | Editable city JSON, terrain costs, stops, initial phase, wind/rush schedule in the UI; A* replanning. Individual explanation/performance must be demonstrated by the students. |

## External requirements that cannot be completed by software

1. The instructor must approve the proposed third twist and confirm uniqueness. The repository does not invent an approval or signature.
2. Each member must understand the code, present their actual contribution, and answer the viva. No individual contribution history or viva result is fabricated.
3. The instructor's detailed OEL rubric/manual was not supplied beyond the PDF, so no claim is made about additional manual-only criteria.
