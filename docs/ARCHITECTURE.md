# How SEMA runs a search

SEMA is a modular Python application. A CLI command and an HTTP submission enter the same run manager. A strategy chooses hypotheses, a supervised worker performs exact symbolic computation, and a report builder turns recorded evidence into a document.

## Where to make a change

| Concern | Start here | Responsibility |
|---|---|---|
| Single request | [cli.py](../src/cli.py), [API](../src/api/app.py) | Validate input, submit work and return representations |
| Experiment | [benchmark.py](../src/benchmark.py) | Prepare all requests, schedule comparisons and attribute results |
| Startup | [bootstrap.py](../src/bootstrap.py), [config.py](../src/config.py) | Load settings, acquire the scheduler lease and release resources |
| Run lifecycle | [run_manager.py](../src/application/run_manager.py), [repository.py](../src/storage/repository.py) | Queue, checkpoint, recover, cancel, resume and publish |
| Strategy | [research.py](../src/application/research.py), [strategy.py](../src/agent/strategy.py) | Choose the execution path and enforce coverage |
| Model interaction | [harness.py](../src/agent/harness.py), [extension.py](../src/agent/extension.py) | Send bounded context, validate tool choices and handle provider failures |
| Search space | [catalog.py](../src/tools/catalog.py), [planning.py](../src/tools/planning.py) | Construct and rank hypotheses while retaining proven aliases |
| Tool calls | [registry.py](../src/tools/registry.py), [executor.py](../src/tools/executor.py) | Define schemas, check references and budgets, dispatch and record results |
| Worker boundary | [process.py](../src/application/process.py), [worker.py](../src/application/worker.py) | Exchange structured JSON, enforce deadlines and reap processes |
| Symbolic method | [mathematics](../src/mathematics/) | Parse, reduce, solve, compare and verify without importing the API, ORM or agent |
| Scientific report | [report.py](../src/application/report.py), [reporting](../src/reporting/) | Assemble evidence, calculate metrics, render and publish |
| Model and report wording | [agent templates](../templates/agent/), [report templates](../templates/report/) | Define instructions and deterministic presentation |

The checkout maps `src/` directly to the installed package `sema`. Keep `bin/run_agent.py` and `bin/run_benchmark.py` as entry points. After changing package layout or package data, run `uv sync --reinstall-package sema`. Keep mathematical logic out of CLI wrappers and general utilities.

## One request from submission to publication

1. **Validate.** The API and CLI accept a JSON object up to 64 KiB. [Contracts](../src/application/contracts.py) check fields, distinct symbols, phase parameters and compatible budgets. The CLI applies overrides before validating. The benchmark runner checks the inputs before starting a potentially paid series.
2. **Persist.** `RunManager.submit` assigns effective limits and stores a pending request. It preserves the distinction between an omitted auxiliary coefficient and one explicitly fixed at its default. This determines what the parametric planner may vary.
3. **Schedule.** One manager owns each SQLite database. Its scheduler claims work up to the configured concurrency. Blocking database work runs outside the event loop. The exclusive SQLite sidecar lease prevents two schedulers from manipulating the same queue.
4. **Analyze.** `conduct` creates a new `ResearchState` and `ToolExecutor`. A fresh request runs equation analysis. A continuation restores its snapshot and rebuilds the plan if analysis is already available.
5. **Plan.** Each analysis has its own `HypothesisPlan`. Selecting a symbolic wave changes the effective equation and triggers analysis again. The catalog groups mathematically supported aliases and retains parameter transport. `pending_hypotheses` supplies both the live queue and the report's list of skipped trials.
6. **Execute.** The strategy requests a tool action. The executor checks it and sends supported mathematical work to the child process. The worker constructs symbolic objects, returns exact results and supplies verification records. The event sink stores snapshots during the run.
7. **Publish.** The manager reads the saved events and passes them with a snapshot to `build_report` in a separate thread. The function assembles families, coverage and metrics without SQL or provider calls. Rendering, publication and removal of finished SQL records follow the [protocol](PROTOCOL.md#publication-and-recovery).

## Strategy and memory

A new run has no cross-run model memory. It does not retrieve past answers by equation name. The model sees the current problem, the shared [method guide](../templates/agent/simplest_equation_method.md.j2), permitted tools, selected evidence, recent feedback and remaining resources. A repeated request can vary with provider output and deadline timing.

| Execution path | Control flow |
|---|---|
| Local search | `deterministic` follows the focused method. `baseline` uses the catalog order. `heuristic` uses mathematical and cost features. |
| One intervention | `random_extension` and `llm_extension` select a menu item after initial exploration. The open model variant may submit a custom trial. |
| Early extension | `extended_heuristic` tries additional deterministic constructions. `discovery` invites repeated model proposals before ordinary coverage continues. |
| Heuristic first | `heuristic_then_agent` records the first stage before inviting extra hypotheses. The two stages share total limits. |
| Model-directed search | `agent` selects tools, proposes trials and may delegate batches. The harness checks remaining mandatory work. |

Three operations deliberately transfer evidence. A resume restores an eligible earlier snapshot. A paired benchmark forks a shared heuristic prefix into separate runs. The second stage of `heuristic_then_agent` reads evidence from its own first stage. Track `resumed_from` and the stage event before crediting a discovery.

## Tool contract

The [registry](../src/tools/registry.py) is authoritative. The available subset depends on the mode, phase and prior inspections. Discovery receives a narrower interface than the full agent.

| Tool | Purpose |
|---|---|
| `analyze_equation`, `find_dominant_balance` | Inspect the residual, candidate orders, amplitudes and reduction evidence |
| `select_traveling_wave` | Request symbolic phase coefficients when a PDE lacks a phase |
| `list_simplest_equations` | Inspect laws, configurable coefficients and admissible weights |
| `list_hypotheses` | Page through the queue, inspect one trial, prioritize a key or retry a saved system |
| `solve_with_ansatz` | Inspect a construction, extract coefficients or solve and verify |
| `search_batch` | Delegate up to 16 filtered trials with a stopping rule |
| `verify_solution` | Read the existing verification for a candidate in this run |
| `compare_solutions` | Compare candidate profiles, including allowed specializations and limits |
| `propose_transformation` | Record a proposal. Execution requires a supported trial field. |
| `finish_research` | Ask the harness to finish subject to coverage checks |

There are three different references. A `trial_key` addresses a planned choice. A hypothesis ID addresses an attempt. A candidate ID addresses a result of that attempt. For verification pass the returned `reference` with `kind: "candidate"` or the legacy `candidate_id`, never both. Matching identifier lengths do not imply matching types.

A batch can filter by auxiliary equations, families, degree and parametric status. `stop_on` accepts `new_profile`, `unresolved` or `count`. A local `cas_seconds` allowance is bounded by the remaining run budget. Inspect the returned evidence before asking for another batch.

## From a proposal to a formula

The agent sends arguments for `solve_with_ansatz`. These are separate from the top-level research request. For example, the following trial asks the worker to solve simultaneously for both Weierstrass invariants.

```json
{
  "auxiliary": "weierstrass",
  "degree": 2,
  "coefficients": {
    "g2": {"mode": "solve"},
    "g3": {"mode": "solve"}
  },
  "operation": "solve"
}
```

The [trial model](../src/application/trial.py) validates allowed fields and sizes. The worker maps named parameters to symbols in the appropriate namespace. The mathematical core uses the defining equation to reduce derivatives. Only after substitution, coefficient solving and verification can a candidate enter the result set.

- `operation` selects `inspect`, `coefficients` or `solve`. A preview is not a verified result.
- `basis` accepts up to 16 terms with exponents `q`, `velocity` and `log_derivative`. The empty object represents the constant term. Coefficients of the profile are separate from the law's `coefficients`.
- `exact_weight: false` permits a lower leading weight. `integrate` requests a supported first integral. `root_degree`, `profile_power` and `denominator_degree` cover the supported transformations.
- `elimination` accepts `default`, `reverse` and `groebner_first`. Use the unresolved system and prior attempts to decide whether a retry is useful.

## Custom profile expressions

The `expression` field represents a bounded tree. For example, this trial requests $a_0 Q_z/(Q+b_0)$.

```json
{
  "auxiliary": "riccati",
  "degree": 1,
  "expression": {
    "operation": "multiply",
    "arguments": [
      "a0",
      {
        "operation": "divide",
        "numerator": {"operation": "derivative", "argument": "Q"},
        "denominator": {"operation": "add", "arguments": ["Q", "b0"]}
      }
    ]
  }
}
```

Leaves are `Q`, `a0` through `a7`, `b0` through `b7` or integers between −1000 and 1000. Addition and multiplication take 2–8 arguments. Division has a numerator and denominator. Derivatives have one argument. Powers have one argument and a positive integer exponent up to eight. The tree is limited to 48 nodes, depth eight and expansion cost 64.

Use a positive degree and the polynomial family. The expression replaces the basis and the root, denominator and profile-power transformations. It cannot be combined with `energy`. The [compiler](../src/mathematics/profile_expression.py) reduces the tree under the selected law and retains divisor restrictions. In the example $Q+b_0\ne0$ must be tracked. No Python source is executed.

## HTTP API

Use one Uvicorn worker per database. Submission returns a UUID before the mathematics completes. All run-specific paths below start with `/v1/runs/{id}`.

| Method and path | Behavior |
|---|---|
| `GET /health` | Check scheduler and storage health |
| `POST /v1/runs` | Validate and enqueue a request, returning HTTP 202 |
| `GET /v1/runs/{id}` | Read current status and run details |
| `GET …/solutions` | Read available verified solutions |
| `GET …/report` | Retrieve Markdown, JSON, Typst or PDF after completion. An active run returns 409. |
| `GET …/events` | Stream server-sent events. Use `Last-Event-ID` to continue after a sequence number. |
| `POST …/cancel` | Request cancellation |
| `POST …/resume` | Start an eligible continuation with a new UUID, returning HTTP 202 |

The [README](../README.md#run-the-http-service) includes a complete example. A scheduler ownership error usually means another CLI or server is using the database. Stop that process cleanly or use a different database. Deleting a live lock can break mutual exclusion.

## Persistence and failure boundaries

SQLite stores requests, limits, snapshots and ordered events. New databases use `auto_vacuum=FULL`. Existing databases retain their layout. The scheduler recovers pending work and marks interrupted execution explicitly. Provider errors, symbolic timeouts and publication failures belong to different layers. Check the event stream and the original evidence before retrying.

Configuration comes from [Settings](../src/config.py) and the environment. Only the provider adapter needs credentials. The mathematical worker communicates through JSON. Keep provider secrets out of payloads, logs and reports. The [test suite](../tests/) uses isolated storage and fake providers.
