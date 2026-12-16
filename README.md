# Autonomous Delivery Agent under Uncertainty and Competition

CS-370 Artificial Intelligence Open Ended Lab.

## Environment setup

Run these commands from the project root in PowerShell with Python 3.14 available as `python`.

```powershell
python --version
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -B -c "import instructor.oel_instance"
```

## Generate your group's instance

Run regeneration in an empty scratch directory to preserve the original generated files in `config/`. Replace the placeholders with the actual CMS IDs of your group members, using one quoted argument per member. The generator saves `grid_<instance_id>.npy` in the working directory and the command writes the JSON metadata alongside it.

```powershell
$repo = (Get-Location).Path
$scratch = Join-Path ([System.IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $scratch | Out-Null
Push-Location $scratch
try {
    $instanceJson = & "$repo\.venv\Scripts\python.exe" "$repo\instructor\oel_instance.py" 'CMS_ID_1' 'CMS_ID_2' 'CMS_ID_3'
    if ($LASTEXITCODE -ne 0) { throw 'Instance generation failed.' }
    $instanceJson | Set-Content -LiteralPath .\instance.json -Encoding ascii -ErrorAction Stop
} finally {
    Pop-Location
}
```

Git ignores the generated files and any private member configuration stored under `config/`.

## Run Phases 1 and 2

Run these commands from the project root in PowerShell. The development flag explicitly labels unstamped diagnostics.

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv\Scripts\python.exe route_lab.py --development world
& .\.venv\Scripts\python.exe route_lab.py --development plan --algorithm astar
& .\.venv\Scripts\python.exe route_lab.py --development plan --algorithm ucs --no-fragile
& .\.venv\Scripts\python.exe route_lab.py --development audit
& .\.venv\Scripts\python.exe route_lab.py --development benchmark
```

`plan` accepts `bfs`, `ucs`, `dls`, `ids`, `greedy` and `astar`. Use `--help` after the subcommand for parameters. Use `--first-stop` for a one-based delivery priority, repeat `--avoid` for multiple terrains and use `--max-cost` to evaluate a hard budget. A route over budget proves infeasibility only when produced by a cost-optimal search. Other over-budget routes return `budget_unverified`.

The tunnel, wind and fragile handling switches default to on. Use `--no-tunnel`, `--no-wind` or `--no-fragile` for independent changes. Use `--fragile-stop` and `--fragile-surcharge` to edit the default stop 2 and +4 charge. Instructor approval and uniqueness confirmation for Fragile Parcel Handling are pending.

The audit and benchmark save JSON under `experiments/output/`. The files record twist settings and input hashes. The benchmark retains verified routes, search statuses, timing samples and traced Python memory. It runs the bounded initial comparisons on the official city and the prescribed weighted fixture.

The minimum official solution depth is 62 actions with fragile handling enabled or disabled. The DLS and IDS smoke bounds are 30 and 36, so neither can solve the full task at those bounds. Use the compact fixtures in `tests/test_planning.py` for successful DLS and IDS demonstrations. Traced peak memory covers Python allocations during the search phase. It excludes preprocessing and route assembly and is distinct from end-to-end process memory.

For an assessed run, create the Git-ignored `config/members.json` with a JSON array of three pairs. In each pair put the member's genuine full name first and their genuine CMS ID second. Use the CMS IDs that generated this instance. Omit `--development` to require the configuration and apply the instructor's stamp. Share assessed output through the private submission channel.

## Run Phase 3

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py route_lab.py adversarial
& $py route_lab.py simulate
& $py route_lab.py simulate --seed 0 --slip 0 --player-depth 2 --rival-depth 4 --no-blocker --no-fragile
& $py route_lab.py simulate --seed 0 --slip 0.20 --weights mobility
& $py route_lab.py pilots --seed 0
```

The simulator defaults to A*, seed 0, slip probability 0.20, player depth 3, blocker depth 5 and 200 player turns. Use `--planner`, `--first-stop` and repeated `--avoid` flags for alternate planners and route restrictions. A slip into an obstacle, rival, boundary or avoided terrain costs one and leaves the player in place. Successful slips land in one perpendicular cell and use the ordinary terrain, fragile and delivery rules.

The commands save their latest stamped JSON under `experiments/output/`. The pilot command compares seed-matched policies and includes a small reproducible wind scenario. Search and simulation failures have separate statuses. See the [technical design](docs/TECHNICAL_DESIGN.md) for the protection rule and [experimental protocol](docs/EXPERIMENTAL_PROTOCOL.md) for the full-batch requirements.

## Run Phase 4

Start the LM Studio local server with `qwen3-4b-instruct-2507` (Unsloth GGUF, Q4_K_M) loaded at a 4096-token context. The dispatcher uses `127.0.0.1:1234/v1`, temperature 0 and one in-flight client request. It checks the loaded model ID before submitting prompts.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py route_lab.py dispatch 'Use UCS and deliver stop 3 first.'
& $py route_lab.py dispatch --smoke
& $py route_lab.py dispatch --benchmark
& $py route_lab.py dispatch --no-fragile 'Show the tunnel, then plan with it disabled.'
& $py -m unittest discover -s tests
```

Each dispatcher mode writes its latest JSON under `experiments/output/`. Assessed runs use the local instructor stamp. The model receives world facts and compact tool observations. The CLI displays authoritative tool results separately from the model summary. Route budgets are hard constraints on successful plans. Tool-specific rejection, resource failure and game outcome have separate fields.

## Run Phase 5

Use the Python 3.14 environment and `requirements.txt` from the setup above. Keep the official files and genuine private `config/members.json` in place.

```powershell
& .\.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://127.0.0.1:8501`. The application binds to loopback and displays the instructor stamp on every tab. It supports these demonstrations.

1. **Route Planner.** Run A* and UCS on the active city. Change the algorithm in the sidebar. Use the compact depth-search fixture for DLS and IDS, and adjust the depth in Search limits. Choose a first delivery, avoid terrains, or set a maximum cost. Use the stamped download for the replay and plan metrics.
2. **Rival Simulation.** Run the official blocker at zero slip, then select **First interference** to inspect an event. Scrub the recorded turns or use Previous, Next, and Reset. The turn limit is 1–200. Change slip probability, seed, blocker, or search depths and run again to compare.
3. **AI Dispatcher.** Optionally start LM Studio as in Phase 4, then select **Check LM Studio**. Use an example request or enter your own. Read the accepted arguments, active settings, and verified observations before consulting the unverified model summary. The dispatcher inherits the active map and world switches. Its simulation settings come from the accepted tool call and Phase 4 defaults. The manual tabs work independently of LM Studio.
4. **Live world edit.** Change the tunnel, wind, or fragile switches independently. Open **Edit delivery stop** and apply new zero-based coordinates. For example, on the official map move stop 1 to row 8, column 17, then rerun the planner. **Reset to official defaults** restores settings and clears old results.

The compact fixture applies only to manual route planning. Edits stay in session memory. Changing a relevant setting clears its previous result. Dispatcher simulation observations include summary statistics; use the manual simulation tab to record turn-by-turn playback. Share stamped downloads and screenshots through the private submission channel.

## Reproduce Phase 6A evidence

Run from the project root with the official instance, private member configuration and preserved batch evidence in place.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py run_all.py
```

The standard command validates and replays existing observations, including the 4 KiB and 8 KiB supplemental compact-search profiles. It writes the stamped tables, figures and output manifest under `experiments/output/phase6a/report_ready/`. It does not start LM Studio or take new measurements.

For the default batch, the same command also recreates the ten numbered Phase 6B
tables and two figures in `experiments/output/phase6a/phase6b_assets/`. It reads the
archived screenshot at `experiments/output/phase5_ui/02_rival_simulation.png`,
which is included in the Phase 6B review bundle. The report, editable source and
review records are in [`docs/phase6b/`](docs/phase6b/).

To rebuild the Word report after replay, use Python with `python-docx` and run
`python docs/phase6b/build_report.py`. On Windows with Word installed, use
`./docs/phase6b/render_report.ps1` to export the lab-report PDF from the single-column DOCX.

To measure a separate batch, pick a fresh directory name. Start the Phase 4 LM Studio configuration before the live-model stage.

```powershell
& $py run_all.py --batch phase6a_repeat --fresh-cpu --workers 2
& $py run_all.py --batch phase6a_repeat --live-model
& $py run_all.py --batch phase6a_repeat
```

Rerun a measurement command with the same batch name to continue missing checkpoints. Use a different name for an independent measurement. Stamped outputs contain private member information and stay under the Git-ignored output directory.

To measure missing supplemental profiles on a batch with completed original compact runs, use `python run_all.py --supplemental-memory --workers 2`. The review ZIP contains the private stamping configuration and assessed evidence. Share it through the private review channel.

## Source guide for the viva

| Source | What to explain |
| --- | --- |
| `src/world/model.py` | Validated terrain and costs, explicit tunnel and wind moves, one fragile surcharge function, and delivery-mask updates after charging. |
| `src/planning/search.py` | BFS uses FIFO and minimizes actions. UCS orders by accumulated cost. DLS uses a bounded DFS stack and a current-path set. IDS repeats DLS with increasing bounds. Greedy orders by estimated remaining cost. A* adds that estimate to accumulated cost and shares UCS's best-cost and stale-entry checks. |
| `src/planning/heuristic.py` | Reverse UCS computes directed distances while retaining forward costs. Prim connects remaining stops with symmetric lower-bound weights. The consistency audit traverses every reachable state and outgoing transition. |
| `src/evaluation/smoke.py` and `src/evaluation/stamping.py` | Separate timing and memory passes, independent action replay and private member stamping. |
| `src/adversarial/game.py` and `src/adversarial/search.py` | Protect delivery bottlenecks, score a fixed local window, back up utilities and prune with alpha and beta. |
| `src/simulation/episode.py` and `src/evaluation/phase3.py` | Apply slips, replan, record turns and run paired pilots. |
| `src/dispatcher/` | Validate model-generated arguments, call existing algorithms, and compare genuine tool traces with direct references. |
| `app.py` and `src/ui/` | Build a shared session-local world, draw verified routes, and replay the simulator's genuine events. |
| `tests/test_world.py` and `tests/test_planning.py` | Hand-checkable rule, optimality, resource-limit and replay cases with official-instance validation. |
