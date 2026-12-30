# Does the agent improve exact-solution search?

**The pilots did not establish a consistent mathematical advantage over the heuristic.** A model sometimes selected a successful construction sooner. Several apparent gains disappeared after parameter and domain comparisons. The strongest practical reason to try a model is to explore an unresolved branch or an additional ansatz after saving the heuristic results.

These are historical observations from December 2026. The original run archives were cleared after the experiments. The tables and source fingerprints below preserve the recorded results. The commands create new evidence using the current checkout. They cannot reconstruct a deleted run or guarantee the same answers. **Commands that select a model use a paid API.**

## How to interpret the tables

- Live trials used `deepseek/deepseek-v4.1-flash` through Polza. Reference formulas were reserved for evaluation. An accepted profile had a verified symbolic residual in the original equation.
- A *profile* is a recorded realization. A *group* is a family under the grouping algorithm at the time. A new identifier or group does not prove a distinct mathematical solution.
- Paired trials start from a common heuristic checkpoint. New counts and times exclude the prefix. Independent trials start from the input. Avoid comparing increments across different starting points.
- CAS measures elapsed mathematical tool time. Search time also includes model calls and state management. Equal CAS limits do not imply equal wall time. Timeouts depend on system load.
- A fallback is reported separately. A direct solver replay with a prescribed trial measures solver capability, not autonomous discovery.

## 26 December — Model-directed continuation

Source fingerprint on top of `8a371fc` was `1b7131ea5b4c1dc50dae839b4b838d05d33f17731c700c3c16714dc5590967cb`. Guidance for invalid coefficient names was added after measurement.

Each control had one shared prefix of two heuristic tool calls. Each continuation received 120 seconds of CAS, 7,200 seconds of wall time, 600 seconds per operation, 32 model turns, 256,000 tokens and 512 tool calls. The schedule used seed 42. All four continuations exhausted CAS.

| Problem | Strategy | New groups | New profiles | New trials | Timeouts | Search (s) | LLM (s) | Tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Oscillator | Heuristic | 64 | 89 | 72 | 1 | 182.49 | 0 | 0 |
| Oscillator | Agent with automatic continuation | 63 | 93 | 48 | 2 | 163.53 | 26.75 | 63 856 |
| Dispersive PDE | Heuristic | 30 | 42 | 16 | 1 | 126.64 | 0 | 0 |
| Dispersive PDE | Agent with automatic continuation | 21 | 29 | 12 | 2 | 157.90 | 33.59 | 92 211 |

The model selected the first discovery for nine oscillator groups. The automatic continuation supplied the remaining 54. On the dispersive problem all 21 groups first appeared after model choices. This attribution concerns the order within a run.

**Dispersive problem.** The heuristic recovered all additional agent profile IDs. Its 13 extra records comprised seven Jacobi, four mixed Weierstrass and two cubic-law realizations.

**Oscillator.** The runs shared 83 IDs. Six quartic records appeared only in the heuristic run. The agent's ten additional Riccati records satisfied either $c=0,\ b^2=6$ or $b=0,\ a=-3/(2c)$. Both give $b^2-4ac=6$. The profiles reduce to

$$
y(z)=\pm\frac{\sqrt6}{2} F\left(\frac{\sqrt6}{2}(z-z_0)\right),
\qquad F\in\{\tanh,\coth\}.
$$

The heuristic already contained these profiles at $a=1,b=\sqrt6,c=0$. Exclude $z=z_0$ for coth. Additional denominators exclude values $\pm1$ that neither function attains at finite real arguments. The symbolic comparison covered both signs of $b$. Independence of the six extra heuristic records remains unproved.

### Run a new paired comparison

```sh
d=.data/experiments/multistep-$(date +%Y%m%d-%H%M%S)
mkdir -p "$d"
.venv/bin/python bin/run_benchmark.py benchmarks/controls/*.json --paired --blind --modes heuristic agent --seed 42 --cas-seconds 120 --data-dir "$d" > "$d/results.jsonl"
.venv/bin/python tests/evaluate_extensions.py "$d"
```

### Separate solver replay

Two model choices were replayed locally without additional API calls. One used a degree-two ansatz with five free quartic coefficients. The other solved for the Jacobi parameter $m$ at degree two.

| Setting | Observation |
|---|---|
| 3 s | Both attempts timed out. |
| 90 s | Jacobi gave six profiles. Verification ran out of time for 18 quartic branches after propagation of zero factors. |
| 300 s | The quartic result exceeded the former 4,000,000-byte transfer limit. |
| 600 s and 32 MiB transfer limit | The quartic produced 18 verified nonconstant profiles in 243.69 s with about 5.2 MB of output. Jacobi produced six in 7.04 s. |

The quartic left 36 unresolved cases. Real feasibility was undecided in 28, and nonlinear elimination could not certify exhaustiveness in eight. Two Jacobi branches remained unresolved. Time, zero-factor handling and output capacity changed together. These observations cannot isolate the effect of a longer timeout.

## 26 December — Proposals beyond the catalog

Source fingerprint `5ca381e8574f50be8546febc435e585958ffd3bb829fa3568f969128ff9641e1`. Each blind continuation started after eight calls and received 120 seconds of CAS. All four reached this limit.

| Problem | Strategy | New groups | New profiles | Model-selected profiles | Search (s) | Tokens |
|---|---|---:|---:|---:|---:|---:|
| Oscillator | heuristic | 62 | 85 | — | 218.77 | 0 |
| Oscillator | discovery | 62 | 85 | 27 | 350.43 | 161 133 |
| Dispersive PDE | heuristic | 10 | 14 | — | 128.96 | 0 |
| Dispersive PDE | discovery | 7 | 10 | 0 | 234.19 | 129 841 |

There were 42 provider replies and 32 attempted constructions, of which 14 were unsupported. A repeated rejection returned the dispersive search to the heuristic. The provider truncated the last oscillator response.

On the oscillator, 25 profiles came from

$$
y=AQ+B\frac{Q'}{Q},\qquad (Q')^2=c_2Q^2+Q^4.
$$

Solving for $c_2$ with the amplitudes yielded secant realizations at $c_2=-3$. Explicit sn selection supplied two more profiles. All 27 matched heuristic formulas, normalized conditions and exclusions. Later changes added weight checks, rejection feedback, recognition of matching sn laws, truncation diagnostics and an increase from 4,096 to 8,192 response tokens for discovery.

## 26 December — Delegated batches

Source fingerprint `14700ac4ee6252cc2615a49c8364ec0543c85d9474964a7284d8955970f29466`. Each run began after two heuristic calls and used 120 seconds of CAS. Both left work pending.

| Problem | Turns | Batches | Trials in batches | Direct trials | New profiles | Search (s) | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Oscillator | 21 | 9 | 50 | 2 | 46 | 192.56 | 182 544 |
| Dispersive PDE | 6 | 5 | 17 | 0 | 43 | 138.86 | 44 130 |

The model first inspected the oscillator and balance, then requested polynomial trials of weight one with an early stop at the first new profile. The fifth trial succeeded. Later requests included Laurent, mixed and logarithmic expansions, residual system inspection and two alternate elimination attempts. An invalid ID was rejected. Guidance on identifiers was added afterwards. For the dispersive problem the first three batches stopped at new profiles, followed by a request for ten polynomial and derivative trials.

All new profiles came through delegated batches. The runs added 39 and 31 groups and left 57 and 103 trials pending, respectively. Historical heuristic runs added 89 and 42 profiles. All oscillator IDs from the new run appeared in that earlier search. Five dispersive IDs occurred only in the new run and four only in the earlier one. Their mathematical equivalence was unresolved.

```sh
d=.data/experiments/adaptive-$(date +%Y%m%d-%H%M%S)
mkdir -p "$d"
.venv/bin/python bin/run_benchmark.py benchmarks/controls/*.json --paired --prefix-calls 2 --blind --modes agent --cas-seconds 120 --data-dir "$d" > "$d/results.jsonl"
.venv/bin/python tests/evaluate_extensions.py "$d"
```

For a paired comparison on the current checkout, select `--modes heuristic agent`.

## 26–27 December — Two held-out equations

Source fingerprint `6e44538847c2c3265d7bcf02333514db45cac44252d80ab9128d5451d77cf2f6`. The model received the shared methodology from the three papers. Each equation had one pair of continuations after two prefix calls. All reached 120 seconds of CAS. Both agent runs executed model choices without fallback.

| Equation | Strategy | Trials | New groups | New profiles | Search (s) | LLM (s) | Tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| y″ + y + y³ = 0 | heuristic | 89 | 4 | 4 | 151.08 | 0 | 0 |
| y″ + y + y³ = 0 | agent | 61 | 0 | 0 | 254.24 | 43.77 | 136 918 |
| u_t + u u_x − u_xx − u + u³ = 0 | heuristic | 54 | 66 | 100 | 173.03 | 0 | 0 |
| u_t + u u_x − u_xx − u + u³ = 0 | agent | 63 | 16 | 34 | 197.78 | 30.20 | 138 821 |

The initial PDE checkpoint contained eight profiles and the ODE checkpoint none. Of 34 additional agent PDE profiles, 33 matched heuristic expressions, normalized restrictions and exclusions. The remaining pair matched by $\coth(s)=1/\tanh(s)$ for real $s\ne0$. No added mathematical family was established.

**Why the oscillator was missed.** Both strategies retained the complex amplitudes $\pm i\sqrt2$ and tried a weight-one general quartic with free coefficients. Four candidates were inconclusive. The equalities $c_1=c_3=0,\ c_2=-1$ cancel the residual, but a radical reality condition obstructed polynomial Gröbner reduction. The heuristic also reached polynomial and mixed trials solving for all five coefficients. The model did not reach those trials within the budget.

A later general verification step substituted unconditional single-symbol equalities with rational numerical coefficients. The original constraints still had to hold for the witness. A local replay of the free-coefficient hypothesis verified four records. These were excluded from the autonomous comparison.

## 28 December — Independent extensions

Source fingerprint `36ed7dd6186e7f64af4fea1a68714c352831ef301df71ea8b11cdec8cf9902d7`. One fresh blind run per cell compared the ordinary plan, deterministic extension and model proposals. The two equations were chosen to exercise transformations. Each extension began after two heuristic trials.

```sh
.venv/bin/python bin/run_benchmark.py benchmarks/extension/sextic.json benchmarks/extension/drift.json --blind --modes discovery extended_heuristic heuristic --cas-seconds 30 --agent-steps 6 --tool-seconds 12 --data-dir .data/experiments/independent-1228
```

| Problem | Effective strategy | Trials | Profiles | Groups | CAS (s) | Search (s) | Tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| A | heuristic | 48 | 0 | 0 | 30.00 | 32.50 | 0 |
| A | extended_heuristic | 21 | 2 | 2 | 30.00 | 33.85 | 0 |
| A | discovery | 47 | 2 | 2 | 30.00 | 60.19 | 52 205 |
| B | heuristic | 53 | 54 | 35 | 30.03 | 44.79 | 0 |
| B | extended_heuristic | 57 | 56 | 35 | 30.00 | 45.98 | 0 |
| B | discovery_with_fallback | 53 | 54 | 35 | 30.05 | 57.15 | 14 763 |

**A. Sextic energy.** For $y''+y+y^5=0$ both extensions obtained $(y')^2=C-y^2-y^6/3$. The two orientations had matching conditions and initial point on an interval where the right side is positive. They trace the same energy level.

**B. Drift.** For $y''+3y'+2y-2y^3=0$, a proposed derivative exceeded the generic Riccati weight. Its quadratic coefficient was fixed at zero, making the generic estimate too conservative. The fallback row cannot be treated as an independent agent result.

### Follow-up on B

After the worker began using the actual linear law for this degeneracy, the previously rejected trial reached an inconsistent system. A separate fresh run with fingerprint `d06156276a4f11af9b6490434aaadee57fc44da4c0935fd5d10321e6221057eb` used the same budget. It does not replace the fallback row.

Of six proposals, three reached the worker and three repeated planned or attempted trials. The run recorded 55 attempts, 54 verified profiles, 37 groups, 30.05 seconds CAS, 18.33 seconds API, 61.54 seconds search time and 43,191 tokens. Four Riccati records reduced to

$$
y(z)=\pm\frac{1-F((z-z_0)/2)}{2},\qquad F\in\{\tanh,\coth\}.
$$

The coth profiles exclude $z=z_0$. The remaining nonzero law parameter cancels. Both original controls contained the same profiles and exclusions. The two additional groups do not establish novelty. The source change also prevents a paired speed comparison.

## 28 December — Three harder problems

Source fingerprint `d06156276a4f11af9b6490434aaadee57fc44da4c0935fd5d10321e6221057eb`. The [challenge inputs and commands](../benchmarks/README.md#higher-order-and-fractional-balance-challenges) are separated from the [reference identities](../tests/test_challenge_references.py). The nine trials used the same code. Problems ran in parallel in separate stores. Strategies ran sequentially within each problem in rotated order. Each fresh run allowed 60 seconds CAS, 20 seconds per call and up to ten extension proposals.

| Problem | Strategy | Trials | Records | Groups | Search (s) | Tokens | Reference found by |
|---|---|---:|---:|---:|---:|---:|---|
| A | heuristic | 47 | 8 | 8 | 122.97 | 0 | Heuristic |
| A | extended_heuristic | 13 | 0 | 0 | 74.76 | 0 | Missed |
| A | discovery | 48 | 4 | 4 | 178.74 | 80 566 | Model |
| B | heuristic | 25 | 14 | 14 | 64.65 | 0 | Heuristic |
| B | extended_heuristic | 22 | 6 | 6 | 67.96 | 0 | Heuristic |
| B | discovery | 6 | 8 | 4 | 114.62 | 105 919 | Missed |
| C | heuristic | 13 | 20 | 14 | 70.02 | 0 | Heuristic |
| C | extended_heuristic | 13 | 4 | 2 | 65.02 | 0 | Missed |
| C | discovery | 19 | 28 | 20 | 119.82 | 100 382 | Heuristic |

### A. Variable inertia

$$
(1+y^2)y''+y(y')^2+y-6y^5=0.
$$

Multiplication by $2y'$ gives $(1+y^2)(y')^2+y^2-2y^6=C$. At $C=1$ the squared velocity is $2y^4-2y^2+1=2(y^2-1/2)^2+1/2$. This independent check was outside the search. The equation falls outside the automatic constant-leading-coefficient reduction.

The model proposed $aQ$ with all five quartic coefficients to solve, then $aQ/(1+bQ)$. Both maps $f(Q)$ satisfied $f_Q^2H=2f^4-2f^2+1$ under the saved law $(Q')^2=H(Q)$. Four records describe one energy level with two orientations. The rational map requires $1+bQ\ne0$. Positive squared velocity does not guarantee a globally bounded solution.

The first verified profile appeared at 44.60 seconds for discovery and 94.11 seconds for the heuristic, including 5.55 and 45.58 seconds of mathematical attempts respectively. The heuristic later reached the same energy level. Separate local replays with a 20-second limit took 0.56 and 0.58 seconds with basis $Q$, and 5.07 and 1.31 seconds with basis $1,Q$ in forward and reverse order. These replays were excluded from the comparison.

### B. Quintic front

$$
u_t-u_{xx}-u+u^5=0,\qquad
u=(1+\exp(2x/\sqrt3-8t/3-z_0))^{-1/2}.
$$

Both deterministic strategies recovered the front. At $Q(0)=1/2$, the velocity $-1/4$ selects the decreasing logistic branch. All eight records in discovery had $\omega=0$. Removing the exact-weight requirement duplicated four initial records. Their conditions already implied nonzero amplitude through $c_2c_4\ne0$. Several proposals used bases incompatible with the root substitution.

### C. Modified Kawahara equation

$$
u_t+u^2u_x+u_{xxx}-u_{xxxxx}=0,\qquad
u=\frac{3}{\sqrt{10}}\operatorname{sech}^2
\left(\frac{x-4t/25}{\sqrt{20}}-z_0\right).
$$

The heuristic and the heuristic portion of discovery recovered this pulse at $k=1/\sqrt{20}$. The extended control returned four elliptic realizations with fixed invariants.

The model requested an energy law with unknown coefficients. For $\epsilon=\pm1$ the resulting law was

$$
(y')^2=c_0+c_1 y+\frac{y^2}{5k^2}
+\epsilon\frac{\sqrt{10}}{15k^2}y^3,\qquad
\omega=\epsilon\frac{3\sqrt{10}}{10}c_1 k^3-\frac{4k}{25}.
$$

Substituting $y=\epsilon(6\sqrt{10}k^2W-1/\sqrt{10})$ with $(W')^2=4W^3-g_2W-g_3$ gives the same law and $\omega=-18g_2k^5-k/10$. For $k>0$ the invariant map to $(c_0,c_1)$ is invertible. Compare the bounded Jacobi branch at positive discriminant and the degenerate formulas at zero discriminant separately. The energy representation requires a strictly positive initial radicand. Agreement on regular intervals does not establish identical global domains.

**Reference recovery.** The ordinary heuristic recovered 3/3 targets, discovery 2/3 and the extended control 1/3. Only in A did a model proposal directly recover the target. One run per cell cannot establish a stable ranking.

## 29 December — Nested expression proposals

Source fingerprint `eec85f165c7c494e223d11cf14b91c0e6fdf574ee688d5c91b8d371a52bf80ce`. Each blind run allocated 60 seconds CAS to the heuristic, 120 seconds CAS overall, 20 seconds per call and up to ten model turns. All three received model responses without fallback. The reason `heuristic_cas_time` refers to the first stage.

| Problem | Profiles before → after | Turns | Executed proposals | With expression | Agent CAS (s) | API (s) | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Variable inertia | 8 → 10 | 10 | 8 | 3 | 40.72 | 50.08 | 118 058 |
| Front | 14 → 14 | 6 | 2 | 0 | 20.44 | 30.01 | 63 606 |
| Kawahara | 20 → 20 | 10 | 7 | 1 | 38.13 | 50.31 | 128 052 |

The heuristic already recovered all three targets. The original audit checked retained IDs, provenance, verification statuses and zero residuals across the stage boundary. The model guide contained $Q'/(Q+b_0)$ as an example. Using the field demonstrates tool use, not independent invention of that expression.

- **Variable inertia.** Two trials with the example expression were inconsistent. A Riccati fraction $AQ/(Q+B)$ remained unresolved in the run. Separately, for $AB\ne0$ the velocity must be polynomial of degree at most two in $y$. Divisibility of $(C-y^2+2y^6)/(1+y^2)$ requires $C=1$, but the resulting quartic has no repeated roots and cannot be a polynomial square. For $AB=0$ the profile is constant or undefined. The two extra energy records at $c_0=1$ match the original level at $a_1=1$ for both orientations.
- **Front.** Two invalid proposals triggered the repeated-rejection rule. Only validated calls could be counted as expression trials.
- **Kawahara.** The trial $a_0(Q'/(Q+b_0))^2+a_1$ with free Riccati coefficients remained unresolved. Two separate 120-second replays in opposite elimination orders hit the historical 15-second algebraic operation ceiling. The shift $R=Q+b_0$ preserves the Riccati class and gives $a_0(R'/R)^2+a_1$ on $R\ne0$. Comparing branches still requires matching restrictions.

Across 26 turns the worker attempted 17 proposals, including four expression trees, for 309,716 tokens. No additional mathematically distinct solution was established. This within-run comparison does not measure the effect of giving the same extra time to the heuristic.

### Reproduce the design

```sh
d=.data/experiments/trees-$(date +%Y%m%d-%H%M%S)
for task in modified_kawahara quintic_front variable_inertia; do
  .venv/bin/python bin/run_benchmark.py "benchmarks/challenges/$task.json" \
    --blind --modes heuristic_then_agent --heuristic-cas-seconds 60 \
    --cas-seconds 120 --tool-seconds 20 --agent-steps 10 --data-dir "$d/$task" &
done
wait
.venv/bin/python tests/evaluate_challenges.py "$d"
```

## What to test next

Preserve the heuristic checkpoint. Give each continuation the same remaining problem, assumptions, time and information. Compare a longer heuristic search with sparse deterministic bases, random interventions and model feedback. Repeat each configuration on independent holdouts at least five times. Compare both equal CAS and equal total time, keep fallback runs separate and publish the spread. Count verified reference recovery and proven additional families before drawing conclusions from record counts.
