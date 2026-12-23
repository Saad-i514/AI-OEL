# Verification record

Muhammad Saad bin Mazhar (508313) | Tooba Akram (534701) | Abeeha Noor (534659)

- **24 automated tests pass:** 17 engine tests plus seven saved-artifact/integration test cases. Small-graph optimal costs are independently established by a Bellman fixed-point oracle. The stored source hashes match the measured engine, runner and instructor generator.
- **126 main algorithm runs:** six algorithms on the official city and 20 additional CMS-seeded scenarios. BFS, UCS, Greedy and A* solved all 21. DLS/IDS retain 40 expansion-limited and two time-limited attempts, with blank solution costs.
- **105 heuristic runs:** five A* configurations on those same 21 scenarios. All completed. RTT, nearest, farthest and NoTree matched the UCS cost in every scenario.
- **Consistency:** each of four admissible heuristic modes had zero violations over 968,192 transitions and 213,312 enumerated cell/mask/phase/permit states in the official depot component. This includes hypothetical permit states for a conservative check, even though the primary benchmark starts without a permit.
- **Official plan:** A* and UCS cost 223; BFS cost 433; Greedy cost 463. Weighted RTT cost 287, a +64 gap against UCS. Across five reruns per heuristic its mean traced time was about 12.33 ms, versus 247.93 ms for RTT. These timings include tracing and can vary with load.
- **Memory:** five actual traced-allocation caps compare IDS and A*. IDS remains small but fails the expansion budget; A* hits the three smaller memory caps and solves at 2 and 8 MiB. Actual peaks and one-expansion overshoot are retained rather than replaced by cap values.
- **Ablation:** paired NoTree-minus-RTT differences and confidence intervals are saved. Wind-off, rush-off and the proposed express rule also have actual A* measurements.
- **App:** Streamlit AppTest passed initialization, the official A* cost, 2D and 3D views, a mud-price change followed by replanning, express toggle, selected-algorithm comparison, invalid stop JSON handling, and restoration of the official city. No application exceptions occurred in those paths. This is a headless functional check, not a browser pixel comparison.
- **IEEE report:** compiled using the actual IEEEtran conference class with embedded Times-family fonts, six pages, identified figures/tables/page footers, all report values generated from recorded CSV/JSON. Every page was rendered and inspected; the last-page columns were balanced. Figure PDFs were also checked for all CMS identifiers.
- **Reproduction:** `python run_all.py` executed all measurements (about 851 seconds on this host), generated every table/figure and the paper source; initial LaTeX resources were then cached and the artifact stage was rerun successfully with `--artifacts-only`. `pip check` reports no broken requirements. All experiment CSV rows carry the instructor-helper team stamp.
- **Packaging:** the report builder creates `output/oel_submission.zip` with source, inputs, tests, recorded results, figures, report source and final PDF. Virtual environments, caches, the historical demo and intermediate logs are excluded. The ZIP is CRC-checked before completion.

## Remaining external actions

The proposed express-permit twist is implemented and separately measured, but instructor approval and uniqueness are still pending. It is disabled in the primary model. Each group member must prepare for and complete the viva; no software run can certify individual understanding or invent contribution history.
