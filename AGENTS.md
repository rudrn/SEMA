# Working on SEMA

SEMA is a research service for finding particular exact solutions of nonlinear differential equations by the method of simplest equations. The project covers multiple equations and symbolic strategies. Keep numerical solvers, PINNs and benchmark-specific shortcuts out of the search core.

## Before editing

1. Read [Architecture](docs/ARCHITECTURE.md), [Mathematics](docs/MATHEMATICS.md) and [Roadmap](docs/ROADMAP.md). Consult the [protocol](docs/PROTOCOL.md) before changing evidence, budgets or run states.
2. Run `git status --short` and inspect the relevant code and tests. Preserve local changes. Prefer focused edits to rewrites.
3. Identify the mathematical invariant or user-visible behavior you will test. Update roadmap checkboxes only for work actually completed.

## Keep responsibilities separate

- Use Python 3.12+, uv, the existing `src/` layout, FastAPI, Pydantic v2, SymPy, SQLAlchemy 2, SQLite, pytest and Ruff.
- Keep the modular monolith. API and CLI call the application layer, which coordinates domain logic. The mathematical core must remain independent of FastAPI, the ORM, the harness and LLM providers.
- Keep `bin/` for entry points and `utils/` for general technical helpers. Put domain logic with its owner. Use small modules, typed public interfaces and explicit errors.
- Use the existing harness and OpenAI-compatible DeepSeek adapter. Keep the endpoint and model configurable. The default model is `deepseek-flash`. Avoid LangChain, LangGraph, mandatory MCP and unnecessary infrastructure dependencies.
- Use Pydantic DTOs at boundaries, SymPy expressions inside the core and structured JSON for persistence. Never use pickle for this interchange.

## Protect mathematical validity

- Preserve exact rational arithmetic, parameter correlations, assumptions and domains. When dividing by a symbolic factor, retain its nonzero condition and examine the zero branch separately.
- Separate constants from nonconstant profiles. Distinguish particular solutions from a general solution. A timeout, unsupported ansatz or unsuccessful solver call does not prove nonexistence.
- Validate every accepted candidate against the original equation. For PDEs, restore the original coordinates. Numerical checks may supplement a proof but cannot replace an identity.
- Use `verified`, `rejected` and `inconclusive` for verification. Only `verified` belongs in the proven solution set. Preserve each branch's evidence and provenance.
- Keep symbolic computations deterministic. Models may choose tools and propose hypotheses. Only the symbolic core establishes mathematical results. Keep reference answers in evaluation code and tests, outside the agent's inputs.

## Protect execution and data

- Never run model-generated Python, shell commands or SQL. Use the restricted grammar and allowlisted operations. Never pass untrusted text to `eval`, `exec`, unrestricted `sympify` or `parse_expr`.
- Run expensive mathematics in a supervised child process. Bound problem size, enforce timeouts and terminate the process on timeout or cancellation. Keep the event loop responsive.
- Keep secrets out of source, logs and artifacts. Use blank values or examples in `.env.example`. Never call a paid model API in tests. Use a fake provider for harness tests and an isolated database for API tests.
- Do not commit, push or modify external resources without an explicit request.

## Verify the change

Test each layer before integration. After each stage run the following from the repository root.

```sh
uv run ruff check .
uv run pytest
```

If uv is unavailable and the environment already exists, use `.venv/bin/ruff check .` and `.venv/bin/python -m pytest`. Report the actual commands and outcomes, including checks you could not run. Document how to reproduce the change, with an input, expected result and limitations. A live benchmark is a separate experiment from the offline test suite.
