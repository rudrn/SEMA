# Benchmark inputs

Each JSON file is a SEMA research request. The catalog contains eight examples
and seven test cases from `Intellect_261110.pdf`.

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
(5) retain `k > 0` as a symbolic wave number. The cases search for nonconstant
profiles with the Riccati law or, for (2), the quartic `Q'^2 = Q^2 - Q^4`.
In agent mode these inputs allow both the polynomial and logarithmic-derivative
families. Agent runs attempt every admissible combination of law, family, and weight
within each input’s declared degree range. The report lists trials without a
verified result separately.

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
