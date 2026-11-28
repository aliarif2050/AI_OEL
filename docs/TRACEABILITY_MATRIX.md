# Requirements traceability matrix

Evidence listed here is planned for implementation and submission unless marked verified. The marks use the assignment PDF §7.

Phase 1–2 development checks are reproducible with the README commands. The ignored `experiments/output/audit_development.json` and `benchmark_development.json` contain initial evidence for A1 and B1–B5. U2 transition checks pass in both fragile configurations. Instructor approval, uniqueness confirmation and the private stamped runs remain pending.

| ID | Source | Requirement | Acceptance evidence |
| --- | --- | --- | --- |
| U1 | §§1–3, 6 | CMS-derived instance and authenticity | Local generator rerun with genuine IDs reproduces the JSON values and grid array. Phase 0B verified file structure and reachability. |
| U2 | §3 | Two assigned mechanics, unique third twist and approval | Independent transition/cost tests and switches. One-paragraph proposal and recorded instructor decision. |
| U3 | §§2–3, 6 | Original algorithms, heuristic and evaluation, individual understanding | Source inspection, design justifications and member-by-member viva walkthrough. |
| U4 | §3, Part E | Full names and CMS IDs on each required output | Stamp audit over figures, tables, logs, reports and UI screens. |
| A1 | Part A | NumPy grid, vectorized cost map, pure-Python comparison | Checked mapping equality and paired timings with speed-up. |
| A2 | Part A | PEAS, six environment dimensions, agent type and reflex limitation | Instance-specific analysis in requirements and report. |
| B1 | Part B | Six original searches on a single multi-stop problem | All six use the same problem interface. Replay demonstrates state, costs and goal. |
| B2 | Part B | Original admissible heuristic and empirical consistency | Proof and deterministic edge checks on the official instance. |
| B3 | Part B | At least two heuristics for comparison | Paired baseline table with expansions, runtime, peak memory and cost. |
| B4 | Part B | Faster inadmissible variant yields a worse solution in one case | Paired runs from the same state with a verified cost gap and speed evidence. |
| B5 | Part B | IDS versus A* under a memory limit | Matched cap profiles and status counts with an on-path cycle check. |
| C1 | Part C | Reduced game, Minimax, ordered Alpha-Beta | Shared roots and backed-up values, counts and pruning savings at depths 2–5. |
| C2 | Part C | Stochastic slip, deterministic lookahead, replan every slip | Seeded event log and matched slip-free baseline for extra cost, replans and incorrect predictions. |
| C3 | Part C | At least four weighted features and measured tuning | Feature justification, fixed candidate sets, tuning scores and held-out games. |
| C4 | Part C | At least 30 blocker games and outcome intervals | Win, draw and loss counts, rates and 95% Wilson intervals. |
| D1 | Part D | LLM calls three real tools, including one assigned-twist tool | Local model smoke test and tool observations from the actual application. |
| D2 | Part D | Twenty progressive requests and direct baseline | Same tasks and constraints with success, cost and tool-call counts. |
| D3 | Part D | Validation improvement and dispatcher errors | Paired shadow and validated outcomes, wrong tool, invented arguments and ignored constraints. |
| D4 | Part D | Two real Thought/Action/Observation traces | Stamped decision summaries, exact actions and observations mapped to Sense–Reason–Act. |
| E1 | Part E | Parameterized UI and names/IDs | Route and blocker demo with a live edit and visible stamp. |
| E2 | Part E, §5 | Single-command reproduction and repository files | Fresh regeneration of all report tables and figures with seed manifest and pinned environment. |
| E3 | Part E | At least 30 scenarios per configuration, 95% intervals, ablation and failure analysis | Paired manifests, raw outcomes, aggregate tables and documented failed runs. |
| E4 | Part E | Half-page ethics and reflection | IEEE report covers affected parties, failure consequences and safeguards. |
| V1 | §§5–7 | Source, 8–10 page IEEE report, UI and live viva | Submission checklist and rehearsed parameter edit plus rerun within about five minutes. |

| Rubric criterion | Weight | Supporting evidence |
| --- | ---: | --- |
| Conceptual Understanding and Presentation | 20 | A2, B2, U3, V1 |
| Implementation and Originality | 30 | U1–U3, B1–B2, C1–C3 |
| Model Selection and Training | 20 | B2–B4, C3, D1–D4 |
| System Deployment and UI | 15 | U4, E1–E2 |
| Documentation and Reporting | 15 | A1, B3–B5, C1–C4, D2–D4, E3–E4, V1 |

The PDF grades each criterion on a 0–3 scale before weighting. Individual marks may be adjusted for viva performance and group contribution.
