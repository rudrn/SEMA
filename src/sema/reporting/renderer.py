import re
from collections import Counter
from fractions import Fraction

import sympy as sp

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


def _mathematical_notation(document: str) -> str:
    def replace_formula(match: re.Match[str]) -> str:
        formula = match[0]
        formula = re.sub(
            r"(?<![a-zA-Z])aux_?\{?(g|c|p|r)(\d+)\}?",
            lambda symbol: f"{symbol[1]}_{{{symbol[2]}}}",
            formula,
        )
        formula = re.sub(r"(?<![a-zA-Z])aux([gcpr])_\{(\d+)\}", r"\1_{\2}", formula)
        formula = re.sub(r"(?<![a-zA-Z])aux_\{([a-z])\}", r"\1", formula)
        formula = re.sub(
            r"(?<![a-zA-Z])(?:qinit|q_\{init\})(?![a-zA-Z])", "Q_{0}", formula
        )
        formula = re.sub(r"(?<![a-zA-Z])(?:Cint|C_\{int\})(?![a-zA-Z])", "C", formula)
        return re.sub(
            r"(?<![a-zA-Z])Y_\{?(\d+)\}?",
            lambda jet: (
                "Y" + "'" * int(jet[1]) if int(jet[1]) <= 3 else f"Y^{{({jet[1]})}}"
            ),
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
        compact_profile=_compact_profile,
        symbol=_symbol,
        table_math=_table_math,
        power=_power,
        matching_powers=_matching_powers,
        balance_weight=_balance_weight,
        grouped_failures=_grouped_failures,
        jet_latex=jet_latex,
    )
    return _mathematical_notation(rendered)
