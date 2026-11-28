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

From the project root, replace the placeholders with the actual CMS IDs of your group members, using one quoted argument per member. The generator saves `grid_<instance_id>.npy` in the working directory. The command saves the JSON metadata alongside it as `config/instance.json`.

```powershell
Push-Location .\config
try {
    $instanceJson = & ..\.venv\Scripts\python.exe ..\instructor\oel_instance.py 'CMS_ID_1' 'CMS_ID_2' 'CMS_ID_3'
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

For an assessed run, create the Git-ignored `config/members.json` with a JSON array of three pairs. In each pair put the member's genuine full name first and their genuine CMS ID second. Use the CMS IDs that generated this instance. Omit `--development` to require the configuration and apply the instructor's stamp. Share assessed output through the private submission channel.

## Source guide for the viva

| Source | What to explain |
| --- | --- |
| `src/world/model.py` | Validated terrain and costs, explicit tunnel and wind moves, one fragile surcharge function, and delivery-mask updates after charging. |
| `src/planning/search.py` | BFS uses FIFO and minimizes actions. UCS orders by accumulated cost. DLS uses a bounded DFS stack and a current-path set. IDS repeats DLS with increasing bounds. Greedy orders by estimated remaining cost. A* adds that estimate to accumulated cost and shares UCS's best-cost and stale-entry checks. |
| `src/planning/heuristic.py` | Reverse UCS computes directed distances while retaining forward costs. Prim connects remaining stops with symmetric lower-bound weights. The consistency audit traverses every reachable state and outgoing transition. |
| `src/evaluation/smoke.py` and `src/evaluation/stamping.py` | Separate timing and memory passes, independent action replay and private member stamping. |
| `tests/test_world.py` and `tests/test_planning.py` | Hand-checkable rule, optimality, resource-limit and replay cases with official-instance validation. |
