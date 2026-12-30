# SEMA

SEMA searches for **particular exact solutions** of nonlinear ordinary differential equations (ODEs) and traveling waves of partial differential equations (PDEs). It uses Kudryashov's method of simplest equations. You supply an equation and assumptions. SEMA constructs candidate profiles, solves for coefficients, and checks each candidate against the original equation with SymPy.

Start with the local heuristic. Add a language model when you want to explore hypotheses outside the standard plan. Both paths use the same symbolic verifier. A completed search can still leave open mathematical questions.

[Mathematics](docs/MATHEMATICS.md) · [Research protocol](docs/PROTOCOL.md) · [Benchmarks](benchmarks/README.md) · [Agent evaluation](docs/AGENT_EVALUATION.md) · [Architecture](docs/ARCHITECTURE.md) · [Roadmap](docs/ROADMAP.md)

## Run your first search

Use Python 3.12 or newer. From the repository root, install the locked environment with [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run sema benchmarks/fisher.json --mode deterministic --format pdf
```

If the project already has a working virtual environment, you can skip the installation and run the executable directly. The remaining shell examples use the macOS and Linux paths.

```sh
.venv/bin/sema benchmarks/fisher.json --mode deterministic --format pdf
```

This example runs locally without a provider key. The command prints the path to the PDF. Open the problem statement first and check the phase convention. Then find a solution branch, read its parameter restrictions, and follow the verification back to the original PDE.

| What you want | CLI option |
|---|---|
| Read the report in the terminal | `--format markdown` (default) |
| Inspect the input, hypotheses, evidence and events | `--format json` |
| Edit the typeset source | `--format typst` |
| Open the rendered paper | `--format pdf` |
| Change report detail | `--verbosity summary`, `standard` or `detailed` |

`.venv/bin/python bin/run_agent.py` invokes the same CLI. Its name does not select a model. Use `--mode` to choose a strategy explicitly.

## Describe an equation

Write the left side of an equation whose right side is zero. For example, save this request as `problem.json`.

```json
{
  "equation": {
    "name": "logistic-ode",
    "kind": "ode",
    "expression": "y2 + y1 - 2*y**2*(y-1)",
    "dependent": "y",
    "independent": ["z"]
  },
  "target_solution_types": ["nonconstant"],
  "auxiliary_equations": ["logistic"],
  "ansatz_families": ["polynomial"]
}
```

```sh
.venv/bin/sema problem.json --mode deterministic --format json > result.json
```

Here `y1` and `y2` denote the first and second derivatives. As a check, the logistic profile satisfies $y'=y^2-y$ and $y''=(2y-1)(y^2-y)$. Substitution gives $y''+y'-2y^2(y-1)=0$. This check illustrates the output. The search request contains no target formula.

### Traveling waves

For a PDE, list the spatial coordinate first and time second. The following request asks SEMA to determine the viscosity and temporal phase coefficient while keeping the wave number positive.

```json
{
  "equation": {
    "name": "kdv-burgers",
    "kind": "pde",
    "expression": "ut + u*ux + uxxx - mu*uxx",
    "dependent": "u",
    "independent": ["x", "t"],
    "parameters": ["mu", "k", "omega"],
    "assumptions": ["k > 0"],
    "solve_for": ["mu", "omega"],
    "traveling_wave": {"k": "k", "omega": "omega"}
  },
  "target_solution_types": ["nonconstant"],
  "expand_auxiliary_search": true
}
```

The convention is $u(x,t)=y(z)$ with $z=kx+\omega t-z_0$. The speed is $-\omega/k$ for $k\ne0$. Omitting the entire `traveling_wave` object allows the harness to select a symbolic phase when the request has room for the extra unknowns. Supplying an empty object uses its field defaults $k=1$ and $\omega=0$.

- Use explicit multiplication, `**` for integer powers and `1/3` for exact fractions. Write `uxxt` for a mixed derivative. The parser accepts a restricted polynomial grammar. See [input rules](docs/MATHEMATICS.md#input-language).
- Declare all equation and phase parameters. Use `solve_for` for unknowns the solver may eliminate. A remaining free parameter can still be subject to compatibility conditions.
- Use `assumptions` for individual comparisons such as `"k > 0"`. Use `source` to record the publication, equation number, page and any specialization made before the search.
- Select `constant`, `nonconstant` or both in `target_solution_types`. Constants are useful checks but do not count as waves.
- Use `auxiliary_equations`, `auxiliary_parameters` and `ansatz_families` for a focused experiment. With `expand_auxiliary_search` enabled, initial choices do not restrict the entire catalog. See [auxiliary laws](docs/MATHEMATICS.md#auxiliary-equations) and the [Riccati example](benchmarks/riccati.json).

## Choose a search strategy

The CLI respects an explicit mode, then the mode in the file. If neither is set, the CLI selects `heuristic` for an expanded request and `deterministic` otherwise. HTTP clients should set the mode explicitly. The request model defaults to `deterministic`.

| Mode | Who chooses the next hypothesis? | Model API |
|---|---|---|
| `deterministic` | A focused search uses the requested laws, bases and balance | No |
| `baseline` | The scheduler follows the catalog in sequence | No |
| `heuristic` | The scheduler ranks trials using balance, cost and coverage | No |
| `extended_heuristic` | A deterministic extension follows the initial trials | No |
| `random_extension` | A seeded choice selects an item from the extension menu | No |
| `llm_extension` | The model selects one intervention, then the scheduler continues | Yes |
| `discovery` | The model proposes additional trials early and receives solver feedback | Yes |
| `heuristic_then_agent` | The heuristic saves its results before the model proposes additions | Yes |
| `agent` | The model directs tool calls and can delegate batches. The harness checks coverage | Yes |

For a local search with no model calls, run

```sh
.venv/bin/sema benchmarks/kuramoto_sivashinsky.json --mode heuristic --format pdf
```

### Connect a model

**Model calls may incur charges.** Start with a small explicit budget. Create `.env` from [the example](.env.example) only if you do not already have one. Set `DEEPSEEK_API_KEY` locally. Use `DEEPSEEK_BASE_URL` and `DEEPSEEK_MODEL` for the endpoint and model identifier supplied by your provider. The defaults are `https://api.deepseek.com` and `deepseek-flash`. Keep credentials out of research requests, logs and version control.

[DeepSeek tool calling](https://api-docs.deepseek.com/guides/tool_calls/) · [Polza quickstart](https://polza.ai/docs/glavnoe/quickstart)

### Run the heuristic before the agent

This example allows up to 60 seconds of symbolic computation for the first stage and 120 seconds **in total** per equation. Unused time carries forward. Model latency counts toward wall time.

```sh
.venv/bin/python bin/run_benchmark.py benchmarks/challenges/*.json \
  --blind --modes heuristic_then_agent --heuristic-cas-seconds 60 \
  --cas-seconds 120 --agent-steps 10 --tool-seconds 20 \
  --data-dir .data/experiments/heuristic-first
```

For the full configured limits, omit the four budget flags. The heuristic can then use the entire run before the model receives a turn. In a JSON request, place these fields alongside `equation`.

```json
{
  "mode": "heuristic_then_agent",
  "search_budget": {
    "heuristic_cas_seconds": 60,
    "cas_seconds": 120,
    "agent_steps": 10,
    "tool_seconds": 20
  }
}
```

The `heuristic_stage_finished` event records the boundary. Compare `research.metrics.heuristic_stage.solution_ids` with final profiles and inspect hypotheses selected by `discovery`. An increase in records can reflect a change of parametrization. The [evaluation notes](docs/AGENT_EVALUATION.md) give concrete examples.

### Compare strategies

Each normal submission starts with fresh research state. The same equation name only determines the public report path. A deliberate resume or a paired experiment carries forward earlier evidence.

For a **local** comparison of the seven manuscript equations, run this command in Bash or Zsh.

```sh
.venv/bin/python bin/run_benchmark.py benchmarks/{kdv_burgers,modified_kdv_burgers,quadratic_reaction,cubic_reaction,kuramoto_sivashinsky,quadratic_diffusion,cubic_diffusion}.json \
  --blind --modes baseline heuristic --cas-seconds 120 \
  --data-dir .data/experiments/local-comparison
```

The script emits one JSON line per run. `--blind` removes names, source data and manual catalog hints. It preserves equation assumptions, phase choices and `solve_for`. In particular, the supplied cases (4), (6) and (7) fix $k=1$, and (7) sets $\beta=0$ because the printed term is ambiguous. See the [benchmark notes](benchmarks/README.md) before generalizing the results.

For a **paid** paired study, use a fresh directory. This example compares continuations from a shared checkpoint. The prefix is excluded from new discoveries.

```sh
d=.data/experiments/paired-$(date +%Y%m%d-%H%M%S)
mkdir -p "$d"
.venv/bin/python bin/run_benchmark.py benchmarks/controls/*.json \
  --paired --prefix-calls 2 --blind --modes heuristic agent \
  --cas-seconds 120 --agent-repeats 5 --seed 42 --data-dir "$d" > "$d/results.jsonl"
.venv/bin/python tests/evaluate_extensions.py "$d"
```

For equal wall time, use `--wall-seconds` instead of `--cas-seconds`. A fixed seed controls scheduling and seeded choices. It cannot reproduce a provider response or the exact point of a timeout.

## Read and preserve results

1. Check `status` and `reason`. A budget-exhausted run can contain valid solutions. The CLI returns 0 for completion, 1 for an incomplete run or unavailable export, 2 for input or configuration errors, and 130 on keyboard interruption.
2. Check `search_coverage`, `skipped_hypotheses` and `unresolved_branches`. A timeout leaves the mathematical question open.
3. For each profile in `research.solutions`, inspect its originating hypothesis, parameter relations, domain and verification evidence. Accepted profiles require `verified` and an identically zero residual.
4. Use `research.solution_families` to compare representations. Distinguish candidate records, realizations, algebraic branches and families. Canonicalization proves only some equivalences.

By default, `reports/` holds the latest Typst and PDF for each named equation. A later run with the same name replaces those files. `.data/run-reports/` preserves Markdown, Typst, PDF and the structured JSON by UUID. Benchmark runs use the selected `--data-dir`. Archive JSON contains the evidence needed for comparison and resume. Deleting it can make a published run impossible to resume.

After successful publication, SEMA removes the corresponding SQL records. A failed export leaves the data in SQLite for retry. To continue a cancelled, interrupted or budget-exhausted search, use its UUID with the same storage settings.

```sh
.venv/bin/sema --resume "$RUN_ID" --format pdf
```

A continuation gets a new UUID and reuses the saved request. To change the input or strategy, submit a fresh request.

## Run the HTTP service

Use one scheduler per database. Stop the CLI or choose a separate `DATA_DIR` before starting the server. An explicit `DATABASE_URL` overrides the SQLite location.

```sh
.venv/bin/python -m uvicorn sema.api.app:app --host 127.0.0.1 --port 8000 --workers 1
```

In a second terminal, submit a local example and save the returned UUID.

```sh
base=http://127.0.0.1:8000
curl -fsS "$base/health"
RUN_ID=$(curl -fsS -X POST "$base/v1/runs" -H 'Content-Type: application/json' \
  --data-binary @benchmarks/fisher.json | .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["run_id"])')
curl -fsS "$base/v1/runs/$RUN_ID"
curl -fsSN "$base/v1/runs/$RUN_ID/events"
```

For event replay, include `-H 'Last-Event-ID: 4'`. Once the run finishes, retrieve its solutions and report.

```sh
curl -fsS "$base/v1/runs/$RUN_ID/solutions"
curl -fsS "$base/v1/runs/$RUN_ID/report?format=pdf" -o run-report.pdf
```

The report endpoint also accepts `markdown`, `typst` and `json`. Use `POST /v1/runs/{id}/cancel` to stop an active run or `POST /v1/runs/{id}/resume` to continue an eligible one. See the [API contract](docs/ARCHITECTURE.md#http-api).

### Docker

```sh
docker build -t sema .
docker run --rm -p 127.0.0.1:8000:8000 -v sema-data:/data sema
```

Pass provider settings at runtime only when needed. The image stores data under `/data`. Keep the service on a trusted network.

## Configuration and limits

| Environment variable | Default | Scope |
|---|---:|---|
| `DATA_DIR` | `.data` | Database and UUID archives |
| `REPORTS_DIR` | `reports` | Latest public reports |
| `DATABASE_URL` | unset | Optional SQLite URL |
| `MAX_RUN_SECONDS` | 86,400 | Wall time per bounded run |
| `MAX_TOOL_SECONDS` | 3,600 | Hard deadline for one mathematical subprocess |
| `MAX_TOOL_CALLS` | 4,096 | Tool calls per bounded run |
| `MAX_AGENT_STEPS` | 128 | Model turns in expanded searches |
| `MAX_AGENT_TOKENS` | 4,096,000 | Token budget in expanded searches |
| `MAX_CONCURRENT_RUNS` | 2 | Active jobs per scheduler |
| `MAX_PENDING_RUNS` | 32 | Queue capacity |
| `MAX_ANSATZ_DEGREE` | 4 | Default maximum weight in bounded searches |

The ordinary request budget can lower these limits. There is no separate cumulative CAS limit unless requested. **Special case:** `agent` with `expand_auxiliary_search: false` uses the exhaustive budget policy. Explicitly set `run_seconds`, `tokens`, `agent_steps` and `tool_calls` if you need ceilings there. The subprocess deadline still applies. Restart a running service after changing settings.

## Tests and report regeneration

```sh
.venv/bin/ruff check .
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest -q tests/test_equation_reports.py
```

Pytest uses local computations and fake providers. Running the report script directly is a separate operation. It regenerates all seven public reports using the heuristic by default.

```sh
.venv/bin/python tests/test_equation_reports.py
```

The script's `--mode agent` and `--mode llm_extension` options use the configured provider and can incur charges. For a profile comparison against saved evidence, run

```sh
.venv/bin/python tests/test_equation_reports.py --compare-reference "$REFERENCE_JSON" "$RUN_JSON"
```

For implementation guidance, start with [AGENTS.md](AGENTS.md). Model instructions live in [templates/agent](templates/agent/) and report templates in [templates/report](templates/report/).
