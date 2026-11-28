# Open decisions for Phase 0B

## Group approval

| Decision | Proposed resolution |
| --- | --- |
| World rules | Accept the explicit 1-unit bidirectional tunnel, braced walking plus east wind ride, perpendicular slip and the documented collision and delivery order. |
| Fragile defaults | Use stop 2 and a +4 handling surcharge on mud and ford until it is delivered. Keep the independently editable setting and off switch. Include enabled and disabled runs and identify which settings each result uses. |
| Blocker and outcomes | Protect the depot-to-stop tree paths, start the blocker at (9, 3), use its assigned depth 5, start player lookahead at depth 3, and use the 200-turn win/draw/loss policy. |
| Experiment tiers | Retain bounded full-instance results and pair 30 CMS-seeded scenarios in each declared track. Use the compact cases for IDS and memory evidence. Freeze caps after the pilot. Leave the optional exact-city sweep out of the initial batch. |
| Private inputs and submission | Supply actual names/IDs later in local member settings. Submit the stamped evidence, instance files and genuine dispatcher records privately with the source or as an accompanying archive, per the instructor's submission instructions. |
| Model | Confirm the model ID only after the later LM Studio structured-tool-call smoke test. Qwen3-4B Q4_K_M remains the candidate. Model compatibility and latency are open. |

## Third twist proposal for the instructor

**Fragile Parcel Handling.** One parcel is marked fragile. Until that parcel is delivered, the agent pays an additional handling charge whenever it lands on mud or ford, including the move that completes the fragile delivery. The charge ends once delivery is recorded. The rule makes delivery order matter because an early fragile delivery can reduce later rough-terrain costs, while detouring to deliver it early can increase travel cost. The initial proposal uses stop 2 and a charge of four units, with both parameters editable.

**Approval and uniqueness confirmation are pending.** Fragile Parcel Handling is the group's working third twist, enabled by default. Its surcharge is centralized in the world model and the switch supports a complete run either way. Present the paragraph to the instructor and record the decision once available.

## Source discrepancies and interpretations

| Source | Issue | Working interpretation |
| --- | --- | --- |
| OEL PDF p. 1 and generator | Header allows 3–4 students and penalizes 5+, while uniqueness text says use all three IDs. The script accepts any number of arguments and performs no group-size check. | This group has three members per the project brief. Validate completeness and use all actual IDs locally. |
| OEL PDF p. 1 and generator | The PDF describes 4–6 stops. The generator can produce 3–6 because its integer upper bound is exclusive. | Load the five stops in this instance. Support a variable number of valid stops, including three when output by the original script. |
| Instance metadata and generator | Density is the rounded Bernoulli obstacle probability. The realized fraction can differ. The script verifies cardinal reachability of stops, while optional twist and rival rules are group design. | Keep both density values in the report, independently verify reachability and retain a legal base route under the new rules. |
| OEL PDF pp. 1–2 and Lab 5 | The general core search list leaves out DLS, but Part B explicitly includes it. The lab example illustrates depth outcomes on a small tree. | Implement DLS as required and distinguish depth cutoff from frontier exhaustion and resource failure. |
| OEL PDF pp. 2–4 and supplied manual | The PDF cites a rubric in the manual and references R3/R4. The copy through Lab 8 contains no separate OEL rubric table. The deliverables' live-modification cross-reference points to §7, while the details are in §6 and the five-minute target is on p. 2. | Use the PDF's visible 0–3 rubric and weights. Apply the explicit authenticity, contribution and live-rerun requirements, and confirm if a separate rubric sheet becomes available. |
| OEL PDF Parts C and E | The PDF does not define depth units, win/draw/loss or the granularity of “per configuration.” | Count individual plies. Use the documented 200-turn outcomes. Reuse 30 paired scenarios per measured configuration and report exact strata. Seek clarification if the instructor expects 30 scenarios for every one of the 20 individual prompt templates. |
| OEL PDF Part D and Lab 2 | The lab uses older LangChain example APIs and a reasoning trace. | Use current structured local tool calls and authentic action/observation logs with concise decision summaries. |

## Git and reproducibility review

The existing ignore rules cover `config/` contents, generated grid and metadata files and `experiments/output/`. Keep member settings and stamped logs ignored. Put future shareable defaults, seeds schema notes and request definitions in tracked source or docs. The private hand-in can explicitly include the local instance, required stamped outputs and authentic captured records without staging them in Git. Regenerate the grid from actual IDs if needed and compare parsed JSON and array content to the originals. Keep instructor files in their original locations. No additional persistent project instructions are needed.
