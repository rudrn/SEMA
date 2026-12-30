# Mathematical specification

SEMA searches for exact profiles in selected finite-dimensional spaces. A result consists of a formula or local auxiliary law, compatible parameter relations, a domain and a symbolic identity. A profile alone is insufficient to identify a solution.

## Sources and scope

- N. A. Kudryashov (2005), [Simplest equation method to look for exact solutions of nonlinear differential equations](https://doi.org/10.1016/j.chaos.2004.09.109), *Chaos, Solitons & Fractals* 24, 1217–1231. This motivates mixed expansions, elliptic laws and singularity weights.
- N. A. Kudryashov (2012), [One method for finding exact solutions of nonlinear differential equations](https://doi.org/10.1016/j.cnsns.2011.10.016), *Communications in Nonlinear Science and Numerical Simulation* 17, 2248–2253. The logistic polynomial gives the simplest reproducible path through the solver.
- N. A. Kudryashov (2022), [Method for finding optical solitons of generalized nonlinear Schrödinger equations](https://doi.org/10.1016/j.ijleo.2022.169163), *Optik* 261, 169163. This motivates auxiliary first-order laws, transformations and domain-aware reconstruction.

The [agent guide](../templates/agent/simplest_equation_method.md.j2) summarizes the method. It supplies no benchmark answers. A transformation discussed in a paper is executable only if the [trial schema](../src/application/trial.py) and symbolic worker implement it.

## Input language

The input expression is an autonomous polynomial residual $F=0$. A jet is a symbol representing the dependent variable or one of its derivatives.

| Input | Meaning |
|---|---|
| `y`, `y1`, `y2` | $y$, $y_z$, $y_{zz}$ for an ODE |
| `u`, `ut`, `ux`, `uxxt` | $u$, $u_t$, $u_x$, $u_{xxt}$ for a PDE |
| `2*mu/3` | An exact coefficient using a declared parameter |
| `k > 0`, `a != 0` | Separate assumptions on parameters |

The derivative suffixes are fixed by the grammar. Declare one coordinate for an ODE or spatial and temporal coordinates in that order for a PDE. Do not insert coordinates explicitly into the residual. Parameter names must not collide with jets. The [parser](../src/mathematics/parser.py) accepts integer literals, parentheses, unary signs and arithmetic operations. Use `**` for powers, explicit multiplication and rational fractions. Function calls, floats, implicit multiplication and denominators containing jets are outside this grammar.

A parameter denominator adds a nonzero condition. Scalar fields that allow half-integer powers also impose the corresponding real-domain restrictions. Current bounds include order eight, jet degree eight, 2,048 characters per formula, 128 syntax nodes and nesting depth 20. The request allows up to eight parameters, eight assumptions and four `solve_for` entries. These bounds describe the input language, not a theorem about solvability.

## Reduction and balance

For a phase $z=kx+\omega t-z_0$ and $u(x,t)=y(z)$, the chain rule gives

$$
\partial_x^i\partial_t^j u=k^i\omega^j y^{(i+j)}(z).
$$

Keep the specified phase sign. The arbitrary translation $z_0$ moves the profile. For $k\ne0$, its propagation speed is $-\omega/k$. Any normalization must preserve the corresponding phase scale and coefficient relations.

When a first integral can be certified, a trial may use the lower-order equation. Include an integration constant $C_1$ and any relations that determine it. A branch of the integrated equation still has to satisfy the original equation.

To determine a possible pole order, let $s=z-z_\ast$ and $y\sim A s^{-p}$ with $p>0$ and $A\ne0$. Then

$$
y^{(j)}\sim(-1)^j A\,p(p+1)\cdots(p+j-1)s^{-p-j}.
$$

For a monomial $\prod_j(y^{(j)})^{n_j}$ its pole weight is $\sum_j n_j(p+j)$. Compare the largest weights. A pair of equal subleading weights alone cannot justify a balance. Substitute the leading terms and solve for all admissible amplitudes under the coefficient conditions. If a PDE coefficient vanishes, repeat the reasoning for the reduced structure. Complex leading amplitudes can occur at poles of real-valued profiles.

The pole order $p$, amplitude $A$, highest polynomial power $N$ and search weight `degree` play different roles. For a polynomial in a single auxiliary function of weight $w$, a generic highest term has $p=Nw$. Thus a pole of order two suggests $Q^2$ for Riccati but $Q$ for Weierstrass. A fractional order can motivate a root substitution. Record unsupported orders rather than rounding them.

## Auxiliary equations

Write $V=Q_z$. Local letters $a,b,c,c_j$ below denote auxiliary coefficients, distinct from PDE parameters and ansatz amplitudes $a_i$. Defaults are starting choices. Singular parameter values can change the true order.

| Request name | Defining law or default | Generic weight of $Q$ |
|---|---|---:|
| `logistic` | $Q_z=Q^2-Q$ | 1 |
| `riccati` | $Q_z=aQ^2+bQ+c$, default $1-Q^2$ | 1 |
| `jacobi` | $V^2=(1-Q^2)(1-mQ^2)$ for sn, default $m=1/2$ | 1 |
| `weierstrass` | $V^2=4Q^3-g_2Q-g_3$, default $(g_2,g_3)=(4,0)$ | 2 |
| `cubic` | $V^2=\sum_{j=0}^3 c_jQ^j$, default $4Q^3-4Q$ | 2 |
| `quartic` | $V^2=\sum_{j=0}^4 c_jQ^j$, default $1-3Q^2/2+Q^4/2$ | 1 |

A request can give exact `auxiliary_parameters`. Riccati aliases `r2`, `r1` and `r0` correspond to `a`, `b` and `c`. A trial specifies each configurable coefficient as `fixed` with an exact value, `free` as a symbolic parameter, or `solve` as an elimination unknown. A free parameter may acquire compatibility conditions. The expanded catalog includes joint assignments for unspecified coefficients, including both Weierstrass invariants. Sparse cases supplement the joint system.

### Differentiate within the auxiliary law

For $Q_z=P(Q)$ use $D=P(Q)\partial_Q$. For $V^2=P(Q)$ use

$$
Q_z=V,\qquad V_z=\tfrac12P'(Q),\qquad
D=V\partial_Q+\tfrac12P'(Q)\partial_V.
$$

Reduce every $V^2$ to $P(Q)$. These rules describe smooth nonconstant branches, with continuation through regular turning points when justified. Check equilibrium branches separately. For rational expressions, record every required divisor, including those introduced before cancellation.

### Realizations and degeneracies

**Logistic and Riccati.** One logistic realization is $Q(z)=1/(1+e^z)$ with translation absorbed into the phase. For $a\ne0$, put $\Delta=b^2-4ac$ and $B=-b/(2a)$.

- If $\Delta>0$, set $h=\sqrt{\Delta}/2$. Both $B-(h/a)\tanh(hz)$ and $B-(h/a)\coth(hz)$ solve the law. The second excludes $z=0$.
- If $\Delta<0$, set $h=\sqrt{-\Delta}/2$. The profile $B+(h/a)\tan(hz)$ requires $\cos(hz)\ne0$.
- If $\Delta=0$, the nonconstant rational branch is $B-1/(az)$ away from zero.
- For $a=0$ and $b\ne0$ the law is linear, with $Q=C_1e^{bz}-c/b$. If $a=b=0$, use $Q=cz+C_1$. Check constants separately.

**Jacobi.** The notation $\operatorname{sn}(z\mid m)$ uses parameter $m$, not modulus $\sqrt m$. The sn branch starts at $Q(0)=0,V(0)=1$. For $m>0$ the reciprocal branch $1/(\sqrt m\,\operatorname{sn}(z\mid m))$ excludes zeros of sn. The cn and dn laws are respectively

$$
V^2=(1-Q^2)(1-m+mQ^2),\qquad
V^2=(1-Q^2)(Q^2+m-1).
$$

At $m=0$ and $m=1$ the standard functions reduce to elementary or constant branches. For example, sn becomes sine or tanh. A constant auxiliary realization cannot establish a nonconstant solution. A custom `jacobi.quartic` supplies five coefficients in ascending order instead of `m` and a named form.

**Weierstrass.** Use $\wp(z;g_2,g_3)$ away from its poles when $g_2^3-27g_3^2\ne0$. For three distinct real roots $e_1>e_2>e_3$ of the cubic, a bounded branch is

$$
Q=e_3+(e_2-e_3)\operatorname{sn}^2\left(\sqrt{e_1-e_3}\,z\mid
\frac{e_2-e_3}{e_1-e_3}\right).
$$

At a repeated root, work with the factored law. The triple-root case includes $Q=1/z^2$. Double roots can yield hyperbolic or trigonometric branches. Record the corresponding restrictions before comparing realizations.

**Other polynomial laws.** A cubic with nonzero leading term admits an affine reduction to Weierstrass form. A perfect-square quartic admits signed first-order components. When no named explicit form is certified, a nonconstant solution may be given locally by

$$
z=\pm\int_{Q_0}^{Q(z)}\frac{dq}{\sqrt{P(q)}},\qquad P(Q_0)>0.
$$

Choose an interval where the radicand stays positive. The two signs are orientations of the same law. Neither a turning point nor a global continuation follows from local existence.

## Construct an ansatz

The polynomial family uses $y=\sum_{i=0}^N a_iQ^i$. Laurent terms allow negative powers where $Q\ne0$. A logarithmic derivative uses powers of $Q_z/Q$. The mixed Riccati form is

$$
y=a_0+\sum_{i=1}^{N}a_iQ^i+\sum_{i=1}^{N}b_i(Q_z/Q)^i.
$$

With elliptic laws include $Q^iV$ in the basis. A power of $V$ costs $w+1$ per factor before reduction. For custom terms the tool uses the three exponents `q`, `velocity` and `log_derivative`. Check behavior at both poles and zeros of $Q$. Remove established linear dependencies after reduction. For example, the logistic identity $Q_z/Q=Q-1$ makes a mixed polynomial expansion redundant on its admissible domain. If several terms share the leading weight, check the combined leading part.

Supported extensions include normalized rational denominators through degree three, profile powers $\pm1,\pm2,\pm3$, and local positive roots $R=Q^{1/n}$ for $2\le n\le4$. On $R>0$ use $R_z=V/(nR^{n-1})$. Recheck denominators and real branches in the original coordinates. The [expression grammar](ARCHITECTURE.md#custom-profile-expressions) permits nested rational constructions.

An expanded trial may also use `energy` with $y=Q$ and $(y_z)^2=H(y)$. The worker can derive a law for supported conservative equations or work with proposed polynomial coefficients through degree eight. For $y_{zz}=f(y)$, multiplying by $2y_z$ gives $H(y)=2\int f(y)\,dy+C_1$. A trial must still pass the original residual test.

## Solve and verify

1. Differentiate the ansatz as required and substitute into the reduced residual. Clear denominators subject to their restrictions.
2. Collect powers of $Q$, or reduce to $A(Q)+VB(Q)$ and collect both components where independent. Split reducible auxiliary laws before treating components as independent.
3. Factor equations, branch on zero and nonzero pivots, eliminate linear unknowns, enumerate exact roots and back-substitute. Preserve the correlation of roots with earlier assignments and conditions. General nonlinear elimination may leave exceptional cases unresolved.
4. Reconstruct the profile and phase, simplify conditions and check real admissibility. A witness establishes consistency for that choice. It cannot prove the differential identity.
5. Verify the original equation symbolically under the branch assumptions. A timeout, unknown domain or undecided residual leaves the candidate inconclusive. Keep original conditions as evidence even when a shorter equivalent presentation is available.

## Equivalence and coverage

Two trial spaces may be compared before solving when an invertible transformation preserves their basis, phase scale and assumptions. For example $R=2Q-1$ transforms the logistic law into $R_z=(R^2-1)/2$. Dropping the factor $1/2$ without changing the phase would give a different problem. Keep the representative, the aliases and the parameter transport.

For final profiles compare formulas **and** parameter relations, domains, shifts and singularities. Specialization and a continuous limit are weaker statements than equivalence. Equal residuals prove that both solve the equation, not that they are the same family. Only extend a removable singularity after checking the simplified expression again.

The finite catalog, supported transformations and available elimination algorithms bound all coverage claims. See the [research protocol](PROTOCOL.md) for precise status and evidence rules.
