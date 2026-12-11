import re
from collections import Counter
from fractions import Fraction
from functools import partial
from itertools import count, islice

import sympy as sp
from sympy.printing.latex import LatexPrinter

from sema.mathematics.conditions import normalize_constraints
from sema.mathematics.exposition import jet_latex
from sema.templating import templates
from sema.utils.serialization import decode


def _code(value: object) -> str:
    text = " ".join(str(value).split())
    length = max(map(len, re.findall(r"`+", text)), default=0) + 1
    delimiter = "`" * length
    return f"{delimiter} {text} {delimiter}" if length > 1 else f"`{text}`"


def _plain_prose(value: str) -> str:
    text = " ".join(value.split())
    return re.sub(r"([\\\x60*_[\]<>$!&|~#+=])", r"\\\1", text)


def _table_math(tex: str) -> str:
    return "$" + tex.replace("|", r"\vert ") + "$"


def _conditions(items: list[dict], *, table: bool = False) -> str:
    return ", ".join(
        _table_math(item["latex"]) if table else f"${item['latex']}$" for item in items
    )


def _compact_profile(
    profile: dict, phase: dict | None, prefix: str = "d_"
) -> tuple[list[str], str]:
    original = profile["latex"]
    if (
        len(original) < 240
        or not profile.get("ast")
        or not phase
        or not phase.get("ast")
    ):
        return [], original
    try:
        expression, variable = decode(
            {"op": "Tuple", "args": [profile["ast"], phase["ast"]]}
        )
    except ValueError:
        return [], original
    names = {symbol.name for symbol in expression.free_symbols}
    symbols = (
        symbol for symbol in sp.numbered_symbols(prefix) if symbol.name not in names
    )
    replacements, (reduced,) = sp.cse(expression, symbols=symbols, ignore=(variable,))
    if not replacements:
        return [], original
    definitions = [
        f"{sp.latex(name)} = {sp.latex(value)}" for name, value in replacements
    ]
    return definitions, sp.latex(reduced)


def _symbol(name: str) -> str:
    return sp.latex(sp.Symbol(name))


def _integration_constant(index: int, parameters: frozenset[str]) -> str:
    occupied = {_symbol(parameter) for parameter in parameters}
    available = (name for i in count(1) if (name := f"C_{{{i}}}") not in occupied)
    return next(islice(available, index - 1, None))


def _phase_derivative(order: int) -> str:
    if order == 0:
        return "y"
    return "y_{" + ("z" * order if order <= 4 else f"z^{order}") + "}"


class _PaperPrinter(LatexPrinter):
    def _print_Mul(self, expr):
        def rank(factor):
            base = factor.as_base_exp()[0]
            if factor.is_Number:
                return 0
            if base.is_Symbol and re.fullmatch(r"a\d+", base.name):
                return 2
            if base.is_Symbol and not (
                base.name in {"Q", "V"} or re.fullmatch(r"y\d+", base.name)
            ):
                return 1
            return 3

        return super()._print_Mul(sp.Mul(*sorted(expr.args, key=rank), evaluate=False))


def _paper_expression(
    node: dict,
    *,
    ascending: bool = False,
    root: int | None = None,
    parameters: frozenset[str],
) -> str:
    try:
        expr = decode(node["ast"]) if node.get("ast") else None
    except ValueError:
        expr = None
    if expr is None:
        return node["latex"]
    names = {}
    for symbol in expr.atoms(sp.Dummy):
        if match := re.fullmatch(r"y(\d+)", symbol.name):
            names[symbol] = _phase_derivative(int(match[1]))
        elif symbol.name in parameters and (
            match := re.fullmatch(r"a(\d+)", symbol.name)
        ):
            names[symbol] = rf"a_{{{match[1]}}}^{{(y)}}"
        elif symbol.name == "V":
            names[symbol] = "Q_z"
        elif root and symbol.name == "Q":
            names[symbol] = "R"
    if ascending and expr.is_Add:

        def degree(term):
            order = min(
                (
                    int(s.name[1:])
                    for s in term.atoms(sp.Dummy)
                    if re.fullmatch(r"a\d+", s.name)
                ),
                default=None,
            )
            if order is not None:
                return order
            return sum(
                power
                for base, power in term.as_powers_dict().items()
                if isinstance(base, sp.Dummy)
                and base.name in {"Q", "V"}
                and power.is_Integer
            )

        expr = sp.Add(*sorted(expr.args, key=degree), evaluate=False)
    return _PaperPrinter({"order": "none", "symbol_names": names}).doprint(expr)


def _aligned(rows: list[str]) -> str:
    return r"\begin{aligned}" + r" \\ ".join(rows) + r"\end{aligned}"


def _validity(items: list[dict]) -> str:
    if not items or not all(item.get("ast") for item in items):
        return _conditions(items)
    try:
        expressions = decode({"op": "Tuple", "args": [item["ast"] for item in items]})
        reduced = normalize_constraints(tuple(expressions))
    except ValueError:
        return _conditions(items)
    if sp.S.false in reduced:
        return _conditions(items)
    return ", ".join(f"${sp.latex(item)}$" for item in reduced if item is not sp.S.true)


def _chain_rule(formula: str) -> str:
    return re.sub(r"^(Y_\{\d+\}) (.+)$", r"\2 \1", formula)


def _equation_references(document: str) -> str:
    equations = list(re.finditer(r"(?m)^\$\$.*?\$\$", document, re.S))
    for name in ("source", "profile"):
        marker = f"[[equation:{name}]]"
        start = document.find(marker)
        if start >= 0:
            number = next(i for i, eq in enumerate(equations, 1) if eq.start() > start)
            document = document.replace(marker, f"({number})").replace(
                f"[[ref:{name}]]", f"({number})"
            )
            equations = list(re.finditer(r"(?m)^\$\$.*?\$\$", document, re.S))
    return document


def _power(degree: int, weight: int) -> str:
    if not degree:
        return str(-weight)
    leading = "-p" if degree == 1 else f"-{degree}p"
    return f"{leading}-{weight}" if weight else leading


def _rational(item: dict | None) -> Fraction | None:
    ast = item.get("ast") if item else None
    if ast and ast.get("op") == "rational":
        return Fraction(int(ast["numerator"]), int(ast["denominator"]))
    return None


def _matching_powers(branch: dict, terms: list[dict]) -> list[str]:
    order = _rational(branch["pole_order"])
    lowest = _rational(branch.get("leading_power"))
    if order is None or lowest is None:
        return []
    weights = {
        (item["degree"], item["weight"])
        for item in terms
        if lowest == -item["degree"] * order - item["weight"]
    }
    return [_power(*key) for key in sorted(weights, reverse=True)]


def _balance_weight(
    analysis: dict, degree: int, root_degree: int | None
) -> tuple[str, bool]:
    weight = str(Fraction(degree, root_degree or 1))
    orders = {str(order) for order in analysis.get("pole_orders", [])}
    orders.update(
        branch["pole_order"]["text"]
        for branch in analysis.get("fractional_pole_orders", [])
    )
    return weight, weight in orders


def _mathematical_notation(
    document: str, parameters: frozenset[str] = frozenset()
) -> str:
    used = {_symbol(parameter) for parameter in parameters}

    def auxiliary(base: str, index: str = "") -> str:
        name = f"{base}_{{{index}}}" if index else base
        if name in used:
            name += r"^{(Q)}"
        return name

    def replace_formula(match: re.Match[str]) -> str:
        formula = match[0]
        formula = re.sub(
            r"(?<![a-zA-Z])aux_?\{?(g|c|p|r)(\d+)\}?",
            lambda symbol: auxiliary(symbol[1], symbol[2]),
            formula,
        )
        formula = re.sub(
            r"(?<![a-zA-Z])aux([gcpr])_\{(\d+)\}",
            lambda symbol: auxiliary(symbol[1], symbol[2]),
            formula,
        )
        formula = re.sub(
            r"(?<![a-zA-Z])aux_\{([a-z])\}",
            lambda symbol: auxiliary(symbol[1]),
            formula,
        )
        formula = re.sub(
            r"(?<![a-zA-Z])(?:qinit|q_\{init\})(?![a-zA-Z])", "Q_{0}", formula
        )
        formula = re.sub(
            r"(?<![a-zA-Z])(?:Cint|C_\{int\})(?![a-zA-Z])",
            _integration_constant(1, parameters),
            formula,
        )
        formula = formula.replace(r"\xi", "z")
        if "V" not in used:
            formula = re.sub(r"(?<![a-zA-Z])V(?![a-zA-Z])", "Q_z", formula)
        formula = re.sub(
            r"(?<![a-zA-Z])Q('{1,2})", lambda m: "Q_{" + "z" * len(m[1]) + "}", formula
        )
        formula = re.sub(
            r"(?<![a-zA-Z])[yY]_\{(\d+)\}",
            lambda jet: _phase_derivative(int(jet[1])),
            formula,
        )
        return re.sub(
            r"(?<![a-zA-Z])Y(?![a-zA-Z])('{1,4})?",
            lambda jet: _phase_derivative(len(jet[1] or "")),
            formula,
        )

    return re.sub(r"\$\$[^$]+\$\$|\$[^$\n]+\$", replace_formula, document)


def _grouped_failures(failures: list[dict]) -> Counter[tuple[str, str]]:
    groups: Counter[tuple[str, str]] = Counter()
    for failure in failures:
        groups[failure["status"], failure["reason"]] += failure["count"]
    return groups


def _earlier_branch(
    candidates: list[dict], index: int, fields: tuple[str, ...]
) -> int | None:
    current = candidates[index]
    for number, earlier in enumerate(candidates[:index], start=1):
        if earlier["verification"]["status"] == "verified" and all(
            earlier.get(key) == current.get(key) for key in fields
        ):
            return number
    return None


def markdown(report: dict) -> str:
    equation = report["input"]["equation"]
    parameters = frozenset(equation.get("parameters", []))
    solutions = sorted(
        report["research"].get("solutions", []),
        key=lambda item: item["type"] != "nonconstant",
    )
    proof_locations = {}
    verified_branches = set()
    integrated = None
    for number, hypothesis in enumerate(report["research"].get("hypotheses", []), 1):
        result = hypothesis.get("result", {})
        summary = iter(hypothesis.get("candidates", []))
        for component, part in enumerate(result.get("components", [result]), 1):
            integrated = integrated or part.get("first_integral")
            for branch, candidate in enumerate(part.get("candidates", []), 1):
                item = next(summary, None)
                if item and item["status"] == "verified":
                    verified_branches.add(
                        (number, component, candidate.get("algebraic_branch", branch))
                    )
                    section = f"hypothesis {number}"
                    if result.get("components"):
                        section += f", component {component}"
                    proof_locations.setdefault(item["id"], []).append(
                        f"{section}, branch {branch}"
                    )
    families = list(report["research"].get("solution_families", []))
    by_id = {item.get("id"): item for item in solutions}
    groups = []
    for family in families:
        identities = dict.fromkeys(
            [
                *(item["id"] for item in family["realizations"]),
                *(item["candidate_id"] for item in family.get("provenance", [])),
            ]
        )
        groups.append([by_id[identity] for identity in identities if identity in by_id])
    represented = {item["id"] for group in groups for item in group}
    for solution in solutions:
        if solution["id"] not in represented:
            groups.append([solution])
            families.append({})
    rendered = templates.get_template("report/report.md.j2").render(
        report=report,
        solutions=solutions,
        groups=groups,
        families=families,
        family_indices={
            family["id"]: index
            for index, family in enumerate(families, 1)
            if "id" in family
        },
        family_count=len(groups),
        realization_count=sum(map(len, groups)),
        algebraic_branch_count=len(verified_branches),
        verbosity=report["input"].get("report_verbosity", "standard"),
        integrated=integrated,
        earlier_branch=_earlier_branch,
        proof_locations=proof_locations,
        events=report.get("events", []),
        coordinates=",".join(map(_symbol, equation["independent"])),
        assumptions=list(map(_code, equation["assumptions"])),
        plain_prose=_plain_prose,
        code=_code,
        conditions=_conditions,
        validity=_validity,
        chain_rule=_chain_rule,
        compact_profile=_compact_profile,
        paper=partial(_paper_expression, parameters=parameters),
        phase_derivative=_phase_derivative,
        integration_constant=partial(_integration_constant, parameters=parameters),
        aligned=_aligned,
        auxiliary_title=lambda name: {
            "weierstrass": "Weierstrass",
            "riccati": "Riccati",
            "jacobi": "Jacobi",
        }.get(name, name.capitalize()),
        symbol=_symbol,
        table_math=_table_math,
        power=_power,
        matching_powers=_matching_powers,
        balance_weight=_balance_weight,
        grouped_failures=_grouped_failures,
        jet_latex=jet_latex,
    )
    return _mathematical_notation(_equation_references(rendered), parameters)
