"""Post-run oracles. The search process never imports this module."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import sympy as sp

from sema.mathematics.simplest_equations import Q, V
from sema.mathematics.solution_identity import profile_relation, proves_same_profile
from sema.utils.serialization import decode

S = sp.Symbol("s", real=True)


@dataclass(frozen=True)
class Oracle:
    case: str
    source: str
    profile: sp.Expr
    law: sp.Expr | None = None


ORACLES = (
    Oracle(
        "kudryashov-2005-section-4",
        "2005 (4.8), (4.10), (4.11)",
        15 + 60 * Q**3 - 60 * Q * V,
        Q**4 + Q,
    ),
    Oracle(
        "kudryashov-2005-section-6",
        "2005 (6.14), (6.16), (6.17)",
        -sp.Rational(16, 11) - 6 * Q / 11 - 6 * Q**2 + 6 * V + 6 * V / (11 * Q),
        Q**4 + Q**2 / 121,
    ),
    Oracle(
        "kudryashov-2012-fisher-profile",
        "2012 (3.14), Fisher wave at the documented profile scale",
        (1 + sp.exp(S)) ** -2,
    ),
    Oracle(
        "kudryashov-2022-optical-profile",
        "2022 (30), positive branch at A=1, B=2",
        1 / sp.cosh(S),
    ),
    Oracle(
        "kudryashov-2022-optical-profile",
        "2022 (30), negative branch at A=1, B=2",
        -1 / sp.cosh(S),
    ),
)


def symbolic(*nodes: dict) -> tuple[sp.Basic, ...]:
    return tuple(decode({"op": "Tuple", "args": [n["ast"] for n in nodes]}))


def replacement(
    template: sp.Expr, concrete: sp.Expr, variables: set[sp.Symbol]
) -> dict:
    wild = {v: sp.Wild("parameter_" + v.name, exclude=[S]) for v in variables}
    match = concrete.match(template.xreplace(wild))
    if match is None:
        return {}
    return {
        v: match[w] for v, w in wild.items() if w in match and match[w].is_real is True
    }


def compare_oracle(oracle: Oracle, solution: dict) -> str:
    try:
        if oracle.law is not None:
            profile, law = symbolic(
                solution["polynomial"], solution["verification"]["auxiliary_relation"]
            )
            named = {"Q": Q, "V": V}
            mapping = {
                item: named[item.name]
                for item in (*profile.atoms(sp.Dummy), *law.atoms(sp.Dummy))
                if item.name in named
            }
            profile, law = profile.xreplace(mapping), law.xreplace(mapping)
            if (
                law.lhs == V**2
                and sp.expand(law.rhs - oracle.law) == 0
                and proves_same_profile(profile, oracle.profile, ())
            ):
                return "equivalent"
            return "unestablished"
        profile, phase = symbolic(solution["phase_profile"], solution["phase_symbol"])
        profile = profile.xreplace({phase: S})
        if proves_same_profile(profile, oracle.profile, ()):
            return (
                "special_case"
                if solution.get("coordinate_exclusions")
                else "equivalent"
            )
        identity = solution.get("solution_identity") or {}
        guards = symbolic(
            *identity.get("conditions", []), *identity.get("relations", [])
        )
        if not solution.get("coordinate_exclusions"):
            mapping = replacement(profile, oracle.profile, profile.free_symbols - {S})
            if (
                mapping
                and profile_relation(
                    profile, oracle.profile, guards, (), (), (), mapping
                )
                == "specialization"
            ):
                return "more_general"
            mapping = replacement(
                oracle.profile, profile, oracle.profile.free_symbols - {S}
            )
            if (
                mapping
                and profile_relation(
                    oracle.profile, profile, (), guards, (), (), mapping
                )
                == "specialization"
            ):
                return "special_case"
    except (KeyError, ValueError, TypeError, AttributeError, sp.PolynomialError):
        pass
    return "unestablished"


def published_recovery(run: dict) -> dict[str, str]:
    name = run["input"]["equation"]["name"]
    output = {}
    for oracle in ORACLES:
        if name != oracle.case:
            continue
        outcomes = {
            compare_oracle(oracle, solution)
            for solution in run["research"]["solutions"]
            if solution["verification"]["status"] == "verified"
            and solution["verification"]["residual"]["text"] == "0"
        }
        output[oracle.source] = next(
            (
                status
                for status in (
                    "equivalent",
                    "more_general",
                    "special_case",
                    "unestablished",
                )
                if status in outcomes
            ),
            "not_found",
        )
    return output


def _compare_saved_profiles(general: dict, target: dict) -> str:
    left = general.get("solution_identity")
    right = target.get("solution_identity")
    if not left or not right or left["interval"] != right["interval"]:
        return "unproved"

    def identity_sets(data, groups):
        return {
            json.dumps(node["ast"], sort_keys=True)
            for group in groups
            for node in data[group]
        }

    if not identity_sets(left, ("conditions", "relations")) <= identity_sets(
        right, ("conditions", "relations")
    ):
        return "unproved"
    if not identity_sets(left, ("exclusions",)) <= identity_sets(
        right, ("exclusions",)
    ):
        return "unproved"
    try:
        guards = tuple(
            {
                "ast": {
                    "op": "Tuple",
                    "args": [node["ast"] for group in groups for node in record[group]],
                }
            }
            for groups in (("conditions", "relations"), ("exclusions",))
            for record in (left, right)
        )
        lhs, rhs, old_guard, new_guard, old_domain, new_domain = symbolic(
            left["profile"], right["profile"], *guards
        )
        return profile_relation(
            lhs,
            rhs,
            tuple(old_guard),
            tuple(new_guard),
            tuple(old_domain),
            tuple(new_domain),
            {},
        )
    except (ValueError, TypeError, sp.PolynomialError):
        return "unproved"


def historical_recovery(reference: dict, run: dict) -> Counter:
    equation_fields = (
        "kind",
        "dependent",
        "independent",
        "expression",
        "parameters",
        "assumptions",
        "traveling_wave",
    )
    if any(
        reference["input"]["equation"].get(key) != run["input"]["equation"].get(key)
        for key in equation_fields
    ):
        raise ValueError("equation and assumptions must match the reference run")
    old, new = reference["research"], run["research"]
    old_trials = {entry["id"]: entry for entry in old["hypotheses"]}
    planned = {
        trial["trial_key"]
        for entry in new.get("analysis", {}).get("admissible_hypotheses", [])
        for trial in (entry, *entry.get("aliases", []))
        if "trial_key" in trial
    }
    new_trials = {entry["trial_key"]: entry for entry in new["hypotheses"]}
    representatives = {
        alias["trial_key"]: entry
        for entry in new["hypotheses"]
        for alias in (
            *entry.get("catalog_equivalences", entry.get("catalog_reuses", [])),
            *entry.get("aliases", []),
        )
    }
    old_profiles = {entry["id"]: entry for entry in old["solutions"]}
    new_profiles = {entry["id"]: entry for entry in new["solutions"]}
    owners = {
        item["id"]: family["id"]
        for family in new["solution_families"]
        for item in family["realizations"]
    }
    used = set()
    counts = Counter()
    for family in old["solution_families"]:
        missing = []
        mapped = set()
        reparameterized = False
        for realization in family["realizations"]:
            identity = realization["id"]
            if identity in new_profiles:
                mapped.add(owners.get(identity, identity))
                continue
            old_profile = old_profiles[identity]
            match = next(
                (
                    candidate
                    for candidate in new_profiles.values()
                    if _compare_saved_profiles(candidate, old_profile)
                    in {"equivalent", "specialization"}
                ),
                None,
            )
            if match:
                mapped.add(owners.get(match["id"], match["id"]))
                reparameterized = True
            else:
                missing.append(old_profile)
        if not missing:
            reason = (
                "proved_merge"
                if mapped and mapped <= used
                else "reparameterized"
                if reparameterized
                else "preserved"
            )
            used.update(mapped)
        else:
            reasons = set()
            for profile in missing:
                key = old_trials[profile["hypothesis_id"]]["trial_key"]
                direct = new_trials.get(key)
                trial = direct or representatives.get(key)
                if trial is not None and (
                    trial.get("result", {}).get("unresolved_branches")
                    or trial["status"]
                    in {"timeout", "inconclusive", "running", "budget_exhausted"}
                ):
                    reasons.add("algebra_unresolved_or_interrupted")
                elif direct is None and trial is not None:
                    reasons.add("canonicalization_requires_review")
                elif trial is not None and trial["status"] in {
                    "verified",
                    "inconsistent",
                }:
                    reasons.add("branch_recovery_requires_review")
                elif run["status"] == "budget_exhausted" and key in planned:
                    reasons.add("budget_not_reached")
                else:
                    reasons.add("unestablished")
            reason = "+".join(sorted(reasons))
        counts[reason] += 1
    return counts


def load(path: Path) -> dict:
    return json.loads(path.read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--reference", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    references = {
        run["input"]["equation"]["name"]: run
        for path in args.reference
        if (run := load(path))
    }
    for path in sorted(args.archive.glob("*.json")):
        run = load(path)
        name = run["input"]["equation"]["name"]
        result = published_recovery(run)
        if name in references:
            result = historical_recovery(references[name], run)
        if result:
            print(
                json.dumps(
                    {
                        "equation": name,
                        "mode": run["input"]["mode"],
                        "id": run["id"],
                        "recovery": result,
                    },
                    ensure_ascii=False,
                )
            )


if __name__ == "__main__":
    main()
