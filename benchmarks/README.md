# Benchmark inputs

Each JSON file is a SEMA research request.

## Nonlinear PDE benchmarks

The following files correspond to equations (1)–(7) on pages 1–2 of the supplied draft
*Artificial intelligence for finding exact solutions of nonlinear differential equations*,
dated 10 November 2026.

| Equation | Request |
|---|---|
| (1) | [kdv_burgers.json](kdv_burgers.json) |
| (2) | [modified_kdv_burgers.json](modified_kdv_burgers.json) |
| (3) | [quadratic_reaction.json](quadratic_reaction.json) |
| (4) | [cubic_reaction.json](cubic_reaction.json) |
| (5) | [kuramoto_sivashinsky.json](kuramoto_sivashinsky.json) |
| (6) | [quadratic_diffusion.json](quadratic_diffusion.json) |
| (7) | [cubic_diffusion.json](cubic_diffusion.json) |

Run all seven cases through the standard research service and replace their
Typst source files and PDFs under `reports/`.

```sh
.venv/bin/python tests/test_equation_reports.py
```

Use pytest on the same file for an offline run with a fake provider and temporary
output directories.

Run one case directly with the CLI.

```sh
uv run sema benchmarks/quadratic_diffusion.json
```

Each request declares its PDE coefficients as symbols and uses `solve_for` to
select which parameters SEMA may solve for. The speed coefficient `omega` is
unknown in every case. Cases (4), (6), and (7) choose the wave number `k = 1`
to keep their symbolic search within the test budget. Cases (1), (2), (3), and
(5) retain `k > 0` as a symbolic wave number. The Riccati law and the quartic
`Q'^2 = Q^2 - Q^4` in the inputs are initial choices. Each request enables
`expand_auxiliary_search`, so the model can choose any registered law, a mixed
or Laurent basis, coefficient modes, and supported transformations. The weight
limit comes from the shared configuration. The report records how many trials
were planned, attempted, and evaluated for each group, and lists skipped trials
when the run reaches its budget.

Equation (7) uses the branch `beta = 0`, which is independent of the printed
notation for the beta term. For the literal reading `beta*x*ux**2`,
the independent [coefficient derivation](../tests/derive_coefficients.py)
gives `beta = 0` for its centered moving-wave ansatz. The independent
[verification script](../tests/verify_solutions.py) checks additional
particular solutions by direct substitution, including (2) with nonzero viscosity
and families with nonzero beta under the literal reading of (7). Run either script
to reproduce the supplementary calculations.

```sh
uv run python tests/derive_coefficients.py
uv run python tests/verify_solutions.py
```

## Published elliptic profiles

- [kudryashov_2005_section_4.json](kudryashov_2005_section_4.json) uses a specialization of equation (4.1).
- [kudryashov_2005_section_6.json](kudryashov_2005_section_6.json) uses a specialization of equation (6.17).

The requests contain the profile equations and search limits. The reference
profiles used for comparison are in the [publication regression tests](../tests/integration/test_published_solutions.py).
Run either input with the CLI to search offline and publish a Typst and PDF report. The report records any unsearched trials if the budget is exhausted.

```sh
uv run sema benchmarks/kudryashov_2005_section_4.json --format pdf
uv run sema benchmarks/kudryashov_2005_section_6.json --format pdf
```

## Strategy comparison

The seven PDE requests were run in all three modes on one frozen SEMA source
snapshot, identified by SHA-256 prefix `4c858b55c78e` in the archived run metadata.
Each trial allowed at most 4 seconds for a mathematical operation and two model
turns in Agent mode. The 7-second CAS experiment allowed 40 seconds of overall
time and used two independent agent repeats. The 12-second wall-time experiment
used one run per mode and equation.

| Common budget per PDE | Baseline families | Heuristic families | Agent families |
|---|---:|---:|---:|
| 7 s CAS | 36 | 48 | 48.5 |
| 12 s wall time | 42 | 64 | 48 |

The table sums canonical families across the seven equations. The first Agent
value is the mean across the two repeats. The counts reflect proved merges and
specializations, with general pairwise equivalence still open. At 7 seconds of
CAS, the baseline examined 50 hypotheses, the heuristic examined 66, and the
agent examined 65 on average. The archived results from earlier, longer runs
provide a separate recovery check. At the same CAS budget, proved matches
were 68 of 302 earlier verified profiles for Baseline, 48 for Heuristic, and
50 for Agent on average. On Kuramoto–Sivashinsky the agent repeats yielded
4 and 14 canonical families respectively.

The local run archives and Typst reports are under
`.data/experiments/optimization-equal-cas` and
`.data/experiments/optimization-equal-wall`. Two archived runs reaching the
wall deadline recorded `coverage_time_reserved` as the completion reason.
The harness now labels an interrupted coverage pass as wall-time exhaustion.
The experiment uses the verified solutions obtained before that deadline.
The [comparison commands](../README.md#baseline-heuristic-и-agent) describe how
to reproduce both resource controls.

## Publication oracles and strategy regressions

The four publication inputs contain equations and search limits. Five exact
references, including both optical signs, live only in
[tests/compare_publications.py](../tests/compare_publications.py). The
comparison runs after publication of the research results. It distinguishes
an equivalent profile, a proved specialization, a broader verified family,
an unestablished correspondence, and a run with no verified profile. For
the 2005 cases the comparator checks the profile in the auxiliary variables
and the defining quartic. More general transformations may require a
separate equivalence proof.

```sh
.venv/bin/python bin/run_benchmark.py benchmarks/{kudryashov_2005_section_4,kudryashov_2005_section_6,kudryashov_2012_fisher_profile,kudryashov_2022_optical_profile,kdv_burgers,modified_kdv_burgers,quadratic_reaction,cubic_reaction,kuramoto_sivashinsky,quadratic_diffusion,cubic_diffusion}.json --cas-seconds 120 --data-dir .data/experiments/followup-confirmed
.venv/bin/python tests/compare_publications.py .data/experiments/followup-confirmed/run-reports
```

Pass `--reference` followed by earlier run archives to compare their verified
families with the new runs. The evaluator separates proved matches and merges
from stopped searches and unresolved algebra. A missing family with a completed
matching trial or a reused representative is flagged for branch or
canonicalization review. Such a flag records an unestablished correspondence.

A short pilot used a 22-second wall ceiling and returned zero model tokens.
Its Agent rows measure heuristic coverage following an LLM deadline. The
55-second follow-up preserves the same 6-second CAS limit and allows a complete
provider request. Use the technical events and token count to identify
runs with model participation.

### Follow-up measurement

The final local comparison used 55 seconds of wall time, 6 seconds of CAS time
and 4 seconds per operation for each request. The seven PDEs gave the following
totals. Published-oracle recovery is measured separately on the four inputs
from the papers.

| Measure | Baseline | Heuristic |
|---|---:|---:|
| Canonical PDE families | 33 | 38 |
| PDE hypotheses attempted | 43 | 39 |
| PDE coefficient systems built | 28 | 19 |
| Total PDE CAS time | 42.04 s | 42.04 s |
| Total PDE research time | 45.94 s | 45.99 s |
| Earlier families recovered or covered by a proved correspondence | 50 of 203 | 54 of 203 |
| Published profiles recovered within the budget | 1 of 5 | 1 of 5 |

Both local strategies recovered the Fisher reference. Neither established the
remaining four correspondences under this budget. The targeted symbolic
regressions reproduced all five profiles. The archived comparison separates
budget omissions and unresolved algebra from matches established by
deduplication or reparameterization.

The follow-up issued 11 Agent requests to Polza. All timed out while connecting,
with no completed model turn. A separate TLS probe timed out after TCP
connection. The Agent archives therefore contain deterministic fallback results
and give no estimate of live agent effectiveness. Final local data are in
`.data/experiments/followup-local-final`. Provider attempts and their fallback
results are in `.data/experiments/followup-confirmed`.

## Continuation controls

`controls/oscillator.json` and `controls/dispersive.json` supply two separate problems
without hints about auxiliary equations or ansatz families. The paired comparison
uses one initial snapshot per problem. These examples were not used to tune
hypothesis priorities. They are too few to support a general performance claim.

### Held-out tasks for the shared method instructions

The inputs in `holdout/` were added after the initial agent tuning. The hardening
oscillator and nonlinear transport/reaction equation contain no solution data.
The first comparison starts from two heuristic tool calls per problem. Both
continuations have 120 seconds of CAS time. The agent mode uses a paid API.

```sh
d=.data/experiments/method-$(date +%Y%m%d-%H%M%S)
mkdir -p "$d"
.venv/bin/python bin/run_benchmark.py benchmarks/holdout/*.json --paired --prefix-calls 2 --blind --modes heuristic agent --cas-seconds 120 --data-dir "$d" > "$d/results.jsonl"
.venv/bin/python tests/evaluate_extensions.py "$d"
```

These cases become regression tasks after inspection. Use fresh cases for
further claims of generalization. A paired agent/heuristic comparison does not
isolate the effect of replacing the agent instructions.

### Higher-order and fractional-balance challenges

The three files under `challenges/` contain equations and search constraints only.
They exercise variable inertia, a fractional pole order and fifth-order dispersion.
The independent witnesses in `tests/test_challenge_references.py` are constructed
checks, not claims about published formulas. The search process never imports them.

Run the three strategies from fresh states in a new directory. The command below
runs one task at a time to reduce contention. The first pilot ran the three
tasks concurrently on the same host, rotating the order as shown.

```sh
d=.data/experiments/challenges-$(date +%Y%m%d-%H%M%S)
run_challenge() {
  local problem="$1"
  shift
  .venv/bin/python bin/run_benchmark.py "benchmarks/challenges/$problem.json" \
    --blind --modes "$@" --cas-seconds 60 --tool-seconds 20 --agent-steps 10 \
    --data-dir "$d/$problem"
}
run_challenge variable_inertia discovery extended_heuristic heuristic
run_challenge quintic_front extended_heuristic heuristic discovery
run_challenge modified_kawahara heuristic discovery extended_heuristic
.venv/bin/python -m pytest -q tests/test_challenge_references.py
.venv/bin/python tests/evaluate_challenges.py "$d"
```

Only `discovery` calls the paid provider. The offline evaluator checks archived
residuals, profile specializations and the selector responsible for a match.
It reports sufficient matches to one witness per equation. A missed match
can mean an unrecognized parameterization. Counts of records and canonical
groups do not establish mathematical distinctness.
