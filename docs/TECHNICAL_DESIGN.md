# Phase 0B technical design

## Verified world

The read-only audit matched the metadata for instance `eb47ac61` and loaded a 23 × 23 integer NumPy grid with pickle disabled. The filename agrees with the JSON ID. Grid SHA-256 is `ed460721a03790be26918c8eace8e33f9556ed21d15619e3bfdb3dc84290be37` and JSON SHA-256 is `0791aa928789ae0d5eda202b53f064f84638a9d98701fbd556d27d1b6e39c4aa`. Independent cardinal reachability found 395 of 401 traversable cells in the depot component, including all five distinct stops. A later local rerun using genuine IDs establishes provenance. The hashes identify the audited files.

| Cell code | Terrain | Entry cost | Count |
| ---: | --- | ---: | ---: |
| -1 | Blocked | — | 128 |
| 0 | Road | 1 | 166 |
| 1 | Grass | 3 | 112 |
| 2 | Mud | 5 | 86 |
| 3 | Ford | 8 | 37 |

The realized blocked fraction is 128/529 = 24.20%. The configured obstacle probability is 25.8%. Coordinates are zero-based (row, column).

| Location | Coordinate | Terrain | Cardinal steps from depot |
| --- | --- | --- | ---: |
| Depot | (10, 4) | Road | 0 |
| Stop 1 | (8, 18) | Road | 18 |
| Stop 2 | (13, 19) | Ford | 32 |
| Stop 3 | (3, 5) | Road | 10 |
| Stop 4 | (16, 9) | Mud | 11 |
| Stop 5 | (7, 14) | Road | 13 |

The instance specifies blocker, rival depth 5, slip probability 0.20, and assigned twists `teleport_tunnels` and `wind_drift`. Build the cost map by applying a lookup vector indexed by grid code plus one, with a separate blocked sentinel. Use the same mapping for the loop benchmark.

## Proposed movement and twist rules

| Rule | Proposed behavior |
| --- | --- |
| Ordinary walk | One cardinal step, legal when the intended adjacent cell is in bounds, traversable and unoccupied. Cost is the terrain of the final landing. Use the same stable order N, E, S, W everywhere. |
| Teleport tunnels | From road cells in the depot component, exclude the depot and stops. Choose the pair of maximum Manhattan separation, breaking ties lexicographically by the sorted endpoint pair. The instance gives (1, 1) and (19, 21), 38 ordinary steps apart. An explicit action travels either direction in one turn for 1 unit. It requires an open exit and bypasses slip and wind. Entering an endpoint on foot leaves the agent there. Reject a tunnel-enabled scenario lacking two eligible road cells. |
| Wind drift | Prevailing wind blows east. Choose `ride_wind` only where a legal initial east step would land on grass. A successful first step moves one additional cell east if that cell is in bounds, traversable and unoccupied, otherwise the agent stays on the grass. A braced cardinal walk remains available and experiences no drift. Wind is applied once and charges the terrain of the final cell. The read-only scan found 58 usable two-cell rides in the depot component, including (9, 6) → (9, 8) via (9, 7). |
| Slip | In simulation, independently per walk or wind-ride attempt, with probability 0.20 substitute one of the two perpendicular directions with equal probability. A blocked, occupied or off-grid slip leaves the agent in place and costs 1 unit. A slip on a wind ride cancels the drift. Tunnel and wait have no slip. Use separate reproducible per-turn draws for the slip event and direction. |
| Fragile Parcel Handling | With the independent switch enabled, charge 4 extra units when an ordinary or wind-assisted move lands on mud or ford while stop 2's parcel is still undelivered. A slipped step that lands on rough terrain follows the same charge rule. The delivery step is charged if it lands on rough terrain. Later steps are exempt. The intermediate wind cell is always grass. Tunnel and wait have no handling charge. Parcel ID, nonnegative penalty and switch are world settings. **Instructor approval pending.** |

The only ordinary neighbor of stop 2 is mud at (13, 20), and stop 2 is a ford. With default actions and the fragile switch on, its approach charges at least 8 handling units before delivery. Two inspected cardinal walks entering this corridor had 8 and 16 rough landings before or at delivery, illustrating how order changes the surcharge. These walks are geometry checks, with no claim about optimality or measured planner performance.

**Turn order.** Select one legal action. Resolve slip for walking actions, then the first step. Apply wind only for a successful wind ride. A tunnel action resolves directly to its paired endpoint. Charge the landing cost and any still-carried fragile surcharge, then deliver only at the final, changed position. A wait costs 1 and consumes a turn. Update outcome before the rival acts. If play continues, the rival moves and the player refreshes its plan when needed. On every slip the simulator invokes the replanner from the actual state, including a trivial goal return if the slip delivered the final parcel. Also refresh an invalid planned action or a route broken by a tactical deviation. Attribute each replan once, prioritizing the slip tag.

**Solvability.** Ordinary cardinal edges remain available with all switches on. Form a deterministic BFS tree from the depot and protect the union of its paths to all stops from rival occupancy. For this instance the union contains 63 cells. Visiting each stop along its tree path and returning to the depot after each has a 168-move upper bound, below the default 200-turn game cap in a slip-free run. The fragile rule adds a finite cost and requires no extra resource. This provides a feasible route through the default world. Stochastic runs and particular policies can still miss the cap. Validate edited scenarios before use and raise the cap for a scenario if the same conservative witness exceeds it.

Phase 3 retained the tree as a reference profile. The tree pilot recorded zero direct obstruction of a planned action. The default profile now protects the depot, all stops and any cell whose occupation disconnects the depot from a stop. To derive these cells, temporarily exclude each candidate on the tree and repeat cardinal BFS. The original tree already establishes reachability when a cell outside it is excluded. This yields 11 protected cells on the official grid and retains the derived spawn at `(9, 3)`. The 168-move witness applies to the tree profile. The narrower rule establishes depot-to-stop reachability under each legal fixed rival position on the unrestricted grid. A moving rival, active terrain restrictions or a tactical policy can still impede progress.

## Shared route planning

A state is `(position, delivered_mask)`, with a bit per numbered stop. Start from the depot and mask zero, or from the observed position and existing mask on replanning. The goal is that all bits for the selected task are set. Stop delivery changes the bit on landing. Fixed settings and grid are shared across states. The planner considers deterministic travel and leaves the moving rival to tactical control. It searches the complete delivery task in a single state space. There are at most 395 × 32 = 12,640 position/mask combinations in the official depot component.

- `World.successors(state, ...)` yields action, next state, cost and entered cells in stable order. Each legal action retains its own transition details, including a wind ride that falls back to the same cell as a braced walk. A route is replayable from its initial state and action names.
- `plan(world, algorithm, start=..., options=..., limits=...)` returns status, route, cost, action count, timings, expanded/generated counts and optional traced peak memory. Count expansion when an accepted non-goal state enumerates the next depth of successors. Generated counts include legal children inspected before duplicate and cycle checks, including cutoff probes. Check the goal after removing a valid frontier entry or entering a depth-first node.
- BFS uses a FIFO queue, seen set and parent links, minimizing action count. UCS and A* share best-cost updates, stale-entry rejection and reopening. Greedy orders by heuristic alone. Heap ties use an insertion counter. DLS uses a depth-first stack of successor iterators and a current-path set of full states, removing states on backtrack. IDS increases the bound from zero, totals all work and minimizes steps with sufficient limits. DLS returns a cutoff when the depth bound omits a legal continuation outside the current path.
- A first-stop request postpones automatic delivery at other stops until the priority stop is delivered. A different stop can be physically visited earlier. Terrain avoidance checks every entered cell, including the intermediate wind grass. A route within the budget is a feasible witness. A completed optimal route over budget gives `budget_exceeded`. Other over-budget routes give `budget_unverified` and retain the candidate for inspection. Resource limits preserve the corresponding failure status.
- `TwistSettings.fragile_enabled` defaults to true. `World.fragile_landing_surcharge` uses the pre-delivery mask and is the only handling-cost rule. With the flag off, its contribution is zero for every transition. Instructor approval and uniqueness confirmation are pending.

## Custom heuristic

Build a directed graph over positions using legal braced moves, enabled wind rides and tunnel travel. Use their deterministic base charges and ignore fragile surcharges, delivery-order restrictions, rival occupancy and optional user restrictions. Preserve an edge for every allowed landing, including the final positions of usable wind rides and the two tunnel edges. For each stop, compute distances to it with from-scratch UCS on reverse edges. Let `d(a,b)` be the resulting directed cost. Cache the distance tables by world and movement settings, and tree costs by remaining mask.

For remaining stops `R`, set

`h(p,R) = min_{r in R} d(p,r) + MST(R, w)`, with `w(a,b) = min(d(a,b), d(b,a))`.

Return zero for empty `R`. A singleton has zero tree cost. Compute a small spanning tree with a simple Prim loop. Unreachable positions or subsets are detected by reachability validation or frontier exhaustion. Use a zero fallback if the heuristic is called on an out-of-component diagnostic state with no finite bound.

This is the group's adaptation of established shortest-path and minimum spanning tree techniques to its directed movement rules and delivery task.

**Admissibility.** Take any valid completion and list the remaining stops in their actual first-delivery order. Its segment to the first stop costs at least the smallest relaxed cost from the current cell to any remaining stop. Each later segment costs at least the symmetric edge weight for the two stops. Those links connect all remaining stops as a path, so their sum is at least the minimum spanning tree cost. Every actual move has a relaxed edge of no greater cost. An occupied wind fallback has the ordinary east edge to the same grass cell. Ignoring nonnegative fragile surcharges preserves the bound in either configuration.

**Consistency.** If a move keeps the same remaining set, directed shortest-path distances satisfy the triangle inequality across its relaxed edge and the MST term stays fixed. If it delivers stop `r`, the old minimum approach cost is at most the move's cost to `r`. Link `r` to a closest remaining stop in directed distance from `r` and add that link to an MST of the new remaining set. Its symmetric weight is at most the new minimum approach cost from `r`, so the old MST costs at most the new MST plus that new approach cost. Delivering the final stop has zero tree cost and leaves heuristic zero. These bounds give `h(s) <= c(s,a,s') + h(s')`. The zero fallback applies outside the depot component, which is disconnected from the delivery cells under the validated movement rules.

The `nearest` ablation removes the MST term while keeping the same relaxed distances, successor order and heap tie breaks. The nearest relaxed stop gives a lower bound on the cost before the next delivery. Across a move without a delivery, the bound follows from the relaxed triangle inequality. Across a delivery, the move cost already covers the old nearest-stop bound.

| Heuristic | Admissibility and role |
| --- | --- |
| Zero | Admissible and consistent. A* with zero is the UCS baseline. |
| Farthest remaining stop by `d` | Admissible because every completion must eventually reach that stop. This baseline also accounts for wind and tunnels. |
| Scaled farthest Manhattan | Optional inadmissible comparator. In the official geometry, with only stop 3 remaining and the agent at (19, 21), Manhattan times the minimum terrain cost is 32. A read-only distance check gives cost 8 via the tunnel. Wind can also cover two cells in one action. |
| Weighted custom `2h` | Inadmissible in general. With one adjacent road stop reached for 1, the bound becomes 2. Use `g + 2h` as the primary faster-variant candidate and measure its cost gap and speed. |

Test consistency on every reachable deterministic state/edge of the official instance with the default twists, and repeat with the fragile switch disabled. Check goal values and `h(s) <= c(s,a,s') + h(s')`, logging edge count, violations and maximum excess. Cross-check solved cases against UCS and use tiny hand-checkable maps for unit tests. The experimental protocol defines prespecified secondary weighted cases.

## Reduced blocker game

At each encounter root, fix a Chebyshev-radius-4 window around the player's current position. Invoke tactical search when the rival is within four Manhattan steps or its occupancy obstructs or redirects the next planned action. Search state is player cell, rival cell, delivered mask, side to move, remaining player turns and local travel cost. Depth counts individual actions as plies. Player MAX has the simulator's deterministic legal actions, including wait at cost one. Rival MIN takes a cardinal step when available and otherwise stays. Rival steps exclude obstacles, the player cell, tunnel endpoints and protected cells. Evaluate a move outside the window as a leaf, including a tunnel exit. The tree uses deterministic motion.

Start the blocker on the closest eligible depot-component cell at least two cardinal steps from the depot that has an eligible rival neighbor. Break ties by coordinate. The verified default is (9, 3). Away from encounters the blocker moves toward the next intended player landing. Use ordinary BFS on the rival's legal subgraph to select the reachable guard cell nearest that landing, breaking ties by shortest rival path then coordinate. If already guarding the target, choose the legal neighboring guard of lowest Manhattan distance. At encounters use ordered Alpha-Beta on the rival turn at the assigned depth 5. The player normally follows its global route and uses ordered Alpha-Beta when the encounter condition is met, with initial player depth 3. Freeze the blocker policy during player-weight tuning.

In the adversarial phase, verify that protected routes leave meaningful opportunities to interfere and compare against a paired no-blocker control. Freeze the opponent's evaluation weights independently of player weight tuning. Bound repeated obstruction replanning by advancing the turn or ending with a recorded computational failure. Keep computational failures separate from game outcomes.

Win immediately after all deliveries. At the 200-player-turn cap, score a draw if there is partial progress and a loss if none. A window exit or search-depth cutoff is an evaluated leaf, with game outcome still pending. Use utilities +1000 for win, 0 for draw and −1000 for loss. A failure to compute a plan is logged separately from a game outcome. During transient obstruction, wait or follow a tactical detour within the game limit.

| Player evaluation term | Initial weight | Reason |
| --- | ---: | --- |
| Delivered fraction | +80 | Favors progress that survives future interference. |
| Remaining relaxed route cost, capped at 120 and divided by 120 | −25 | Favors positions with cheaper continuation through shortcuts. |
| Legal immediate non-wait mobility divided by 6 | +8 | Preserves escape and approach options near walls. |
| Fraction of heuristic-improving moves removed or redirected by the current rival occupancy | −12 | Measures direct interference with progress. Use zero if there are no improving moves with the rival absent. |
| Local accumulated travel cost, capped at 60 and divided by 60 | −6 | Discourages costly detours and reflects rough handling charges. |

Count a mobility action once using its resolved landing. For interference, compare the same intent with rival occupancy enabled and disabled. Order Alpha-Beta children by one-step evaluation, highest first for MAX and lowest for MIN, then stable action order. Use the same transitions and terminal utilities in Minimax. Verify identical root values and that the selected action has the optimal value with ties allowed. Count all visited nodes, including roots and leaves. Report ordering overhead separately from node savings.

At the simulator's player root, give earlier search order to legal actions that reduce the relaxed remaining route cost. Within those actions, put the matching planned transition first. A matching planned transition that makes no relaxed progress follows the improving actions. The search keeps its incumbent on equal returns. A later Alpha-Beta child can return the incumbent's value as a cutoff bound, so equality alone cannot justify replacing the action. A strictly better wait can still win the search.

On the third tactical visit to a player position with the same delivered mask, score each nonterminal leaf one point lower per tactical visit to its position and mask. Cap the deduction at six points and half the remaining margin between the absolute weight sum and the terminal utility magnitude. The score uses the same visit counts throughout one search. This small deduction addresses waiting and movement loops while preserving the usual evaluation on the first two visits, the search depth, and the terminal outcomes. The blocker uses its original fixed weights, ordering and policy. Exact Minimax audits use the applicable leaf score and record when the recovery evaluation selects an action outside the original optimal set.

Run `python -m src.evaluation.tactical_pilots after` to regenerate the assessed nine pilots, official stochastic seeds 1–5, fragile-off run, and exact audit under the current implementation. The stage argument selects the output directory under `experiments/output/`. Reproducing the baseline requires the archived baseline source. The pilots are exploratory.

## Execution structure

| Area | Responsibility |
| --- | --- |
| `src/world/` | Load and validate the instance and settings, map terrain costs, define motion and delivery rules. |
| `src/planning/` | Shared planning interface, six searches, heuristic and search metrics. |
| `src/adversarial/` and `src/simulation/` | Blocker rules and reduced game, then real turn execution, slip, replanning and event records. |
| `src/dispatcher/` | Three tool adapters, validation and bounded local model tool loop. |
| `src/evaluation/`, `experiments/`, root `run_all.py` | Scenario generation, paired runs, raw records, aggregation, stamped figures and tables. |
| `src/ui/` and `tests/` | Streamlit controls and visualization, plus small correctness fixtures and live-change checks. |

The Streamlit entry point `app.py` builds a session-local world from the official grid, validated stops, and twist settings. `src/ui/screens.py` calls the existing applications through explicit run buttons. Result signatures contain the world and relevant parameters, so changes discard stale results. Search rebuilds its heuristic for a changed world. A small two-stop fixture is available for manual DLS and IDS.

`src/ui/world_view.py` renders the recorded cells and stops with Matplotlib. It draws ordinary segments and marks teleport jump endpoints individually. Playback folds saved simulator events through the chosen turn, including actual landings, the rival, cost, deliveries, slips, and interference. Planner routes are independently replayed before display. Dispatcher route plots replay the returned actions using the accepted arguments and effective twist flags. Numerical observations and the model's unverified explanation are displayed separately. The group stamp appears on each screen and in figures, result displays, and JSON downloads.

## Dispatcher and output stamping

The dispatcher uses structured OpenAI-compatible chat completions through LM Studio at `127.0.0.1:1234/v1`. A small Python HTTP client discovers the expected model ID, sends temperature 0 and caps output at 384 tokens per reply. The native metadata endpoint records the loaded context, quantization and server slot count. The process serializes its own model requests.

- `plan_route(algorithm, first_stop?, avoid_terrains?, max_cost?, use_tunnel?, use_wind?)` calls the shared planner. The model supplies A* for requests without an algorithm. The adapter creates a local world for twist overrides and replays the returned actions under the same settings and constraints.
- `simulate(algorithm, seed?, max_turns?, slip_probability?)` runs the actual simulator from its configured start and returns computational status, outcome, deliveries, cost, turns, slips, and replans.
- `inspect_tunnel()` reports current endpoints, direction, charge and whether the tunnel is enabled. It reads the configured world, which is useful for explaining shortcut availability.
- The Python validator rejects unknown tools or fields, missing required fields, duplicate JSON keys, coercion, invalid stop IDs or terrain names, nonfinite values, and incompatible options. One correction is permitted across up to four tool proposals. The limits are 200 simulation turns, 2 seconds per planner invocation, 30 seconds per game, 45 seconds per model call and a 120-second cooperative dispatcher deadline. Tools expose only the three delivery operations.
- Before the first valid plan or simulation proposal of each kind, make a short language-only check of the original request. Planning checks for a named destination with no stop ID. Simulation checks for unsupported constraints such as a hard budget. The check sees the request without the proposed arguments and can stop execution with a clarification or refusal. It shares the request deadline and leaves argument validation to Python.
- The request and genuine observations are Sense. The observable tool choice is Reason and is recorded as a Thought summary. Validation and invocation are Act. Evidence includes raw and accepted arguments, validation decisions, observations, and the final model answer. The caller receives tool observations as the authoritative results. A model can still choose a valid argument that misinterprets the request, so benchmark scoring checks intent separately.

Load genuine member data once from private `config/members.json` as ordered full-name/CMS-ID pairs, validate completeness, then call the original instructor `stamp()` helper. A shared formatting function supplies the stamp to console lines, saved log records, figure footers, table captions or metadata, and all UI views. Fail early if member data is missing from an assessed run. Submit stamped material privately through the instructor channel.
