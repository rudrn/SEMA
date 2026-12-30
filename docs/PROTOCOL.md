# Research and reporting protocol

Use this document to audit a run or implement a compatible client. The [mathematical specification](MATHEMATICS.md) explains the formulas. The [architecture](ARCHITECTURE.md) maps each step to code.

The current [protocol constants](../src/application/protocol.py) are **research 12** and **report 14**. The request and event schema version is 1. Read the recorded versions when comparing historical runs. A missing historical version means unknown. A wording change that preserves the semantics does not require a new mathematical protocol.

## 1. Record the problem

1. Validate the JSON object. Reject unknown fields, invalid symbols, unsafe expressions and incompatible settings. Keep the submitted residual and source metadata so a reader can identify the exact problem.
2. Record dependent and independent variables, equation parameters, assumptions, `solve_for`, the phase if supplied, and any pre-search specialization. A result for a reduced PDE must be labeled accordingly.
3. Record the requested laws, coefficient settings, bases, solution types, mode and budgets. Preserve omitted fields when omission allows later symbolic choices. Record the effective limits separately.
4. Allocate a run UUID and a fresh research state. The same equation name does not authorize reuse of earlier calculations. Only an explicit checkpoint supplies prior evidence.
5. The run-start event captures the research version and source provenance. The source fingerprint covers package code, templates and, in a checkout, entry points and dependency metadata. Record the working-tree state when interpreting a Git revision.

## 2. Reduce and analyze

For an ODE, identify the profile and derivatives directly. For a PDE, preserve the original residual and apply $u(x,t)=y(kx+\omega t-z_0)$. Record the phase coefficients, their origin and the chain-rule substitutions. If the phase is absent, select a supported symbolic reduction before attempting a nonconstant profile. If reduction fails, report that limitation.

Record the reduced ODE. When a first integral is established, retain both equations, the integration constant and its relations. Verify all branches in the original equation.

For each dominant balance record the candidate pole order, terms of maximal weight, leading coefficient equation, allowed amplitudes and parameter conditions. Distinguish a complex formal amplitude from a real-domain check. Keep fractional orders and possible root substitutions visible. Orders beyond the configured weight are skipped.

## 3. Build the plan

Each trial identifies an auxiliary law, coefficient modes, family, weight and any custom basis or transformation. Keep the exact `trial_key` separate from the `canonical_key` used for proven equivalences. Record aliases, parameter transport, estimated complexity and group.

| Decision | Required evidence |
|---|---|
| Merge planned trials | A supported change of variables maps the admissible spaces and conditions |
| Reuse an existing result | A matching representative and its saved result, with transport where needed |
| Attempt a different parameterization | The proposed change alters the admissible space or equivalence is undecided |
| Skip or reject a proposal | A concrete reason such as an unsupported operation, invalid weight or configured bound |
| Retry a system | A link to the earlier hypothesis and the available residual equations, conditions and assignments |

The local baseline visits catalog entries sequentially. The heuristic combines balance, complexity estimates, prior outcomes, group coverage and remaining resources. A fixed input gives a reproducible ordering for the same observations. Different timeout points can change later observations.

For model-assisted paths, store the selector of each attempted hypothesis. A proposal only becomes an attempt when the harness dispatches it. A finish request does not override the coverage rules. Consult the [mode table](../README.md#choose-a-search-strategy) for the differences between selection, delegation and extension.

### Heuristic first

The initial allowance includes analysis. `heuristic_cas_seconds` is valid only for `heuristic_then_agent` and must be smaller than the total CAS budget when both are given. The CLI comparison script requires an explicit larger total when the first allowance is set.

At `heuristic_stage_finished`, save the reason, elapsed CAS time, call count, verified IDs and coverage. Restore the total limits before asking the model for work outside the catalog. The agent sees the remaining resources and feedback from its own proposals. Previously verified profiles remain available. A repeated rejection, no proposal or provider failure can end discovery.

An exhausted first stage can leave `reason=heuristic_cas_time` even after the second stage succeeds. If the entire allowance is exhausted, the total budget takes precedence. A first stage that uses all available resources can leave no time for a model call.

## 4. Execute and preserve branches

1. Validate the trial using the [tool schema](../src/application/trial.py). Check law coefficients, basis weights, domain restrictions and supported transformations.
2. Construct the ansatz with named unknowns. Derive the necessary derivatives from the auxiliary law, substitute into the reduced equation and retain all nonzero divisor conditions.
3. Reduce to independent basis terms. Save the coefficient equations and the correspondence between equations and powers. A preview or a prepared system does not count as a solved branch.
4. Factor, branch, eliminate and back-substitute. When division requires $d\ne0$, investigate $d=0$ separately if admissible. Preserve correlated parameter assignments and compatibility conditions on each branch.
5. Try exact univariate roots before expensive general elimination where appropriate. A nonlinear solver can yield usable candidates while leaving exceptional cases open. A failed operation does not certify inconsistency.
6. Retain unresolved systems and available elimination steps. A retry may reverse the variable order or try a Gröbner basis first. The worker may omit a long trace to fit its transfer budget. Mark missing evidence explicitly.

### Resource accounting

The [configuration table](../README.md#configuration-and-limits) lists ordinary defaults. A request can lower them. Wall time includes provider latency and persistence. CAS time measures elapsed time inside mathematical calls, including process overhead. Parallel system load can change both. The sum of CAS time and model time need not equal total elapsed time.

- A batch can use only its own remaining allowance and the remaining global budget. A single tool call is bounded by the tightest applicable deadline.
- For solve calls lasting at least two seconds, the process allocates half the timeout to algebra and sets a cooperative verification deadline at 70% of the timeout. The algebra allowance is divided across law components. The remaining deadline bounds each operation, normally to half the component allowance.
- The algebraic solver visits at most 2,048 queue entries per invocation. It preserves pending branches when the cap or deadline is reached. The worker output limit is 32 MiB. A transfer failure is a technical limitation.
- The hard process deadline remains authoritative. Cancellation terminates the child. Only evidence already delivered to the parent can survive a hard stop.
- Count tool calls, model turns and tokens separately. Record the model and provider failure when known. A token count alone cannot establish monetary cost.

## 5. Verify the original equation

For each candidate, reconstruct the formula, phase, assignments, assumptions and domain. Keep the auxiliary defining relations for implicit profiles. Restore derivatives with respect to the original coordinates and substitute symbolically. Simplify the residual under compatible parameter relations and valid divisor conditions.

| Verification status | Interpretation |
|---|---|
| `verified` | The exact residual vanishes under the stated admissible conditions |
| `rejected` | Verification establishes a contradiction or failure of the candidate |
| `inconclusive` | The residual, consistency or domain could not be established |

Only verified candidates enter `research.solutions`. An admissible parameter witness is useful for consistency. Agreement at sampled points cannot prove an identity. A constant profile does not satisfy a request for nonconstant solutions.

Keep the candidate ID, originating hypothesis, algebraic branch, formula or implicit realization, parameter substitutions, exclusions, original and reduced residual evidence and verification status. Inspect the saved result through `verify_solution`. A hypothesis ID cannot substitute for a candidate reference.

## 6. Interpret outcomes at the correct level

| Level | How to read it |
|---|---|
| Run | `pending` and `running` describe active work. `completed`, `budget_exhausted`, `cancelled`, `interrupted` and `failed` are terminal states. |
| Plan | Unattempted trials belong under `skipped_hypotheses`. Keep excluded balances and unsupported transformations distinguishable. |
| Hypothesis | Distinguish verified branches, proved inconsistency, no admissible nonconstant candidate, unresolved algebra, unsupported work and interruption. |
| Candidate | Use only the three verification statuses above. |
| Algebra | Read `algebraic_completeness` and `unresolved_branches` together. A verified hypothesis can still contain unresolved branches. |

`completed` means the execution path finished. `resolved_within_tested_systems` concerns the systems actually tested. Neither label proves that all exact solutions of the original equation have been found. For a timeout report the stage and surviving evidence. Never infer nonexistence from a time limit.

## 7. Count discoveries

Group profiles only under a supported equivalence. Preserve alternative representations, phase shifts, parameter conditions, domains and branch provenance. Distinguish a specialization, a limit and an undecided match. A residual of zero for two expressions does not imply equality of their families.

| Field in `research.metrics` | Interpretation |
|---|---|
| `canonical_families` | Count under the current grouping rules, excluding known specializations |
| `verified_realizations` | Realizations retained across families |
| `attempted_hypotheses` | Distinct trial keys attempted |
| `solved_coefficient_systems` | Result components marked verified |
| `catalog_results_reused` | Recorded uses of established catalog equivalences |
| `time_to_first_verified_seconds` | First recorded verified discovery, if any |
| `family_discoveries` | Earliest recorded realization of each discovered family, with selector and timing |
| `new_canonical_families` | Families attributed to the continuation after removing inherited provenance and known specializations |
| `new_nondegenerate_families` | New families without the `degenerate_pde` label |
| `effective_mode` | Requested strategy with a fallback suffix where applicable |

A provider reply and an executed model-selected hypothesis are separate events. Inspect `model_responded`, `model_participated`, `provider_failure` and selector counts. When a model strategy falls back, report it separately from both pure local searches and successful model participation.

## 8. Present the evidence

Use the [report template](../templates/report/report.md.j2) and the same structured evidence for all verbosity levels. Any optional editorial text is subordinate to the recorded mathematics.

1. State the problem, source, assumptions and pre-search specializations.
2. Show the phase and reduction or identify the original ODE.
3. Present the dominant balances and amplitude conditions.
4. Introduce the method and organize the construction by hypothesis. For each attempt give the law, ansatz, weight justification, derivatives, substitution, coefficient system, branch relations, solutions and verification as available. Finish the current hypothesis before moving to the next. If an operation ended before an equation was recorded, say so.
5. Summarize verified families with their conditions, realizations, domain restrictions and provenance.
6. Put coverage, unsuccessful attempts, resource limits and unsolved cases in the appendix.

Use `summary` for an overview, `standard` for the normal presentation and `detailed` for derivation review. Read the technical JSON when a long expression is abbreviated. Presentation must never change a branch, a condition or its status.

## Publication and recovery

The manager builds the report from an ordered event stream and the run snapshot. It archives Markdown, Typst, PDF and JSON by UUID under `DATA_DIR/run-reports/`. The latest name-based Typst and PDF go to `REPORTS_DIR`. An unnamed input uses a label derived from its expression and a digest. The renderer gives Pandoc and Typst up to 240 seconds each.

SQL cleanup follows successful publication. If publication fails, retain the finished row and its events so export can be retried. Avoid manually removing a database or scheduler lock during an active run.

To resume, supply the original UUID of an interrupted, cancelled or budget-exhausted request. The manager creates a new run with the original input, current permitted budgets and the saved research snapshot. Completed work remains available. A fresh submission starts without that history. Removing the UUID archive after SQL cleanup removes the corresponding recovery evidence.

## Reproducibility checklist

- Save the original JSON, reported source fingerprint, dependency versions, effective limits, hardware and model settings. Record the exact command and whether work was paired.
- Keep publication references isolated until after the search. A prescribed-hypothesis regression tests symbolic capability. An autonomous run also tests selection.
- Compare equal CAS time and equal wall time separately. Repeat model runs, report failures and variability, and retain every outcome.
- Match profiles under parameter maps, admissible phase changes and domain restrictions. Explain a missed reference by tracing the plan, attempt, algebraic branches, realization and equivalence checks.
- Use the [experimental notes](AGENT_EVALUATION.md) for examples of misleading raw counts.
