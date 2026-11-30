import re
from collections import Counter
from fractions import Fraction

import sympy as sp

from sema.mathematics.exposition import jet_latex
from sema.templating import templates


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
    families = report["research"].get("solution_families", [])
    by_id = {item.get("id"): item for item in solutions}
    groups = [
        [by_id[item["id"]] for item in family["realizations"] if item["id"] in by_id]
        for family in families
    ] or [[solution] for solution in solutions]
    return templates.get_template("report/report.md.j2").render(
        report=report,
        solutions=solutions,
        groups=groups,
        families=families,
        family_indices={
            family["id"]: index for index, family in enumerate(families, 1)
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
        symbol=_symbol,
        table_math=_table_math,
        power=_power,
        matching_powers=_matching_powers,
        grouped_failures=_grouped_failures,
        jet_latex=jet_latex,
    )
