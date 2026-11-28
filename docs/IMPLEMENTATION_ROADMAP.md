# Implementation roadmap through 30 November 2026

Phase 0B ends with design review. The dates below are targets after approval. Today's priority is a complete, replayable planner on the verified instance.

| Date | Order of work | Gate |
| --- | --- | --- |
| 28 November | Approve operating rules. Build validated world load, cost map, shared deterministic transitions and tests. Implement six planners and the custom heuristic. Run the official route replay, UCS/A* cost agreement and initial consistency audit. Start the reduced game only if that gate passes. | Both assigned twists change legal landings. All algorithms share one multi-delivery problem. The fragile switch has observable on/off behavior and pending approval is visible in the design. |
| 29 November | Complete blocker game, Minimax, ordered Alpha-Beta and stochastic replay. Pilot resource caps and start required CPU runs early. After the model is available, smoke-test real structured calls before the request batch. Integrate Streamlit and stamped outputs. Draft IEEE requirements, methods and ethics sections while results run. | Validated full or compact sample results, depth and slip traces, three real tools, route and rival visible in the UI. |
| 30 November | Finish required batches and classify failures. Build report tables and figures from the run command. Compile the 8–10 page IEEE report. Audit stamps, regenerate the exact instance privately, rerun from a fresh session, rehearse live editing and viva, then assemble the private submission. | Verify the submission manifest and timed live rerun. Every member can explain state, proof, pruning, stochastic failures and one actual dispatcher failure. |

## Work that can proceed independently

- World transition contract and fixture design come first. With that agreed, route search and heuristic work can proceed alongside the reduced game definition and simulator event format.
- Benchmark scenarios, aggregation and report methods can be prepared while the world and planner are being completed. The eventual measurements depend on working planners and the simulation.
- Tool schemas, the request oracle and UI layout can be designed against the shared world/planner interfaces. Actual tool demos require a compatible local model. Actual UI integration requires replayable search and simulator output.
- Run the CPU benchmark and local model evaluation in parallel only after a pilot verifies CPU, memory and GPU headroom. Keep the same run profile within paired experiments.

## Deadline risks

IDS may spend its entire limit on even a compact five-stop search. Preserve full-instance bounded results and use the compact track to illustrate tractable behavior. Blocker depth-5 calls and model corrections may dominate measured runtime. Measure a pilot before committing run budgets and retain partial raw records. Record unavailable comparisons or insufficient completed samples explicitly. Secure instructor feedback on the third twist when available and keep the feature switch independent. A time-bounded demo should rerun one case and may display previously generated batch results separately.

After approval, implement the world loader, deterministic transitions and landing costs. Then replay a multi-delivery UCS/A* solution on `eb47ac61` and test both assigned twists and the fragile switch.
