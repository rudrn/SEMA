# SEMA roadmap

Each milestone should yield a testable path from input to verified output. Establish the deterministic method before evaluating model decisions. A checked item records implemented scope. Open items describe remaining research or engineering work.

## M0 — Project foundations

- [x] Package the code directly under `src/` with uv, dependency locks, configuration, Ruff, pytest and setup instructions.
- [x] Validate domain inputs with a restricted parser and unit tests. Provide an extensible registry of auxiliary equations.

Acceptance check: valid inputs parse, unsupported syntax fails safely, and the locked environment runs the tests.

## M1 — Deterministic search

- [x] Support ODEs, traveling-wave reduction of PDEs, multiple balances and the logistic equation.
- [x] Construct an ansatz, derive the required derivatives and extract coefficient equations.
- [x] Solve branches with conditions, reconstruct formulas and verify symbolically.
- [x] Provide Markdown and JSON through `bin/run_agent.py --mode deterministic`.

Acceptance check: recover a verified nonconstant Fisher profile, reject a false candidate and expose incomplete coverage.

## M2 — Agent harness

- [x] Implement the provider protocol, fake provider, DeepSeek adapter, tool schemas and dispatcher.
- [x] Track hypotheses, duplicates, budgets, events and bounded context in research state.
- [x] Provide deterministic and agent strategies, stopping rules and typed failures.
- [x] Isolate heavy computation and support timeout and cancellation.

Acceptance check: a scripted provider explores multiple hypotheses without redoing identical work. Malformed tool calls and budget exhaustion leave interpretable evidence. Final prose cannot change verification.

## M3 — HTTP service

- [x] Manage SQLite schema versions, persistence and run lifecycle.
- [x] Share the CLI use case with HTTP, replay events, cancel runs and recover from interruption.
- [x] Provide a Docker image, startup instructions and HTTP integration tests.

Acceptance check: submission returns HTTP 202 promptly, health checks remain responsive, and saved results and events can be retrieved without an external provider.

## M4 — Generalized method from 2005

- [x] Accept nested rational expressions, record their construction and verify derivatives and divisors.
- [x] Expose Riccati, Jacobi and Weierstrass laws through the shared catalog.
- [x] Support weighted powers of $Q$ and $Q'$, Laurent, logarithmic and mixed bases with domain checks.
- [x] Handle standard degeneracies and explicit square quartics. Identify coincident formulas and supported Jacobi half-period shifts.
- [ ] Extend symbolic decomposition of arbitrary degenerate quartics and prove more equivalences between analytic families.

## M5 — Transformations motivated by the 2022 method

- [ ] Generalize the framework for admissible changes of variables.
- [x] Support local positive root substitutions of orders 2–4 and verify the restored equation.
- [x] Support general cubic and quartic laws with implicit local realizations.
- [x] Invert polynomial energy quadratures locally through degree eight where the squared velocity is positive.
- [x] Support profile powers and normalized rational denominators through degree three.
- [ ] Implement changes of the independent variable with inversion of the resulting quadrature.
- [ ] Add further soliton constructions with rigorous verification.

## M6 — Experimental validation

- [x] Isolate selected publication regressions from 2005 (§4 and §6), 2012 and 2022.
- [ ] Version a publication dataset with sources, assumptions and independently checked answers.
- [x] Compare sequential, heuristic and agent searches on a common catalog with comparable budgets.
- [ ] Complete the metrics suite, including verified nonconstant success rate, distinct solutions, elapsed time, hypotheses, usage, actual provider pricing and timeouts.
- [x] Support independent agent repeats with fixed inputs and limits, and technical evidence by UUID.
- [x] Support paired continuations, random controls and attribution of newly verified families.
- [ ] Complete the one-intervention comparison against heuristic and random choices on control problems with a live provider.
- [ ] Estimate variability across larger samples and independent holdouts.
- [x] Produce scientific Typst and PDF reports with formulas, evidence and coverage.

The research question is whether adaptive choices of auxiliary equations, ansatzes and transformations improve verified mathematical coverage at a fixed cost. Read the [pilot results](AGENT_EVALUATION.md) before proposing a new comparison.
