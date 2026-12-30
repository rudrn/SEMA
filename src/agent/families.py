"""Collect verified realizations with a common coefficient branch."""

import hashlib
import json
from dataclasses import asdict, dataclass, field


@dataclass
class SolutionFamily:
    id: str
    canonical_profile: dict
    phase_definition: dict | None
    parameter_relations: list
    parameters: dict
    validity_constraints: list
    auxiliary_equation: dict | None
    classification: list
    free_coefficients: list
    realizations: list = field(default_factory=list)
    provenance: list = field(default_factory=list)
    specialization_of: list[str] = field(default_factory=list)
    limits_from: list[str] = field(default_factory=list)


def collect_families(
    hypotheses: dict, solutions: dict, relationships: list[dict] | None = None
) -> list[dict]:
    families: dict[str, SolutionFamily] = {}
    owners: dict[str, SolutionFamily] = {}
    aliases = {}

    def representative(identity: str) -> str:
        while identity in aliases:
            identity = aliases[identity]
        return identity

    for relation in relationships or []:
        left, right = (
            representative(relation["left"]),
            representative(relation["right"]),
        )
        if relation["status"] == "equivalent" and left != right:
            aliases[max(left, right)] = min(left, right)
    for hypothesis in hypotheses.values():
        result = hypothesis.get("result", {})
        for summary, candidate in zip(
            hypothesis.get("candidates", ()), result.get("candidates", ())
        ):
            if summary["status"] != "verified":
                continue
            proof = candidate["verification"]
            data = {
                "canonical_profile": candidate["polynomial"],
                "phase_definition": candidate.get("phase_definition"),
                "parameter_relations": candidate["parameter_relations"],
                "parameters": candidate.get("parameters", {}),
                "validity_constraints": proof.get(
                    "normalized_conditions", proof["conditions"]
                ),
                "auxiliary_equation": proof.get("auxiliary_relation"),
                "classification": candidate.get("classification", [])[:1],
                "free_coefficients": candidate.get("free_coefficients", []),
            }
            identity_data = dict(data)
            # Guard order and presentation (LaTeX) do not change a branch.
            for field_name in ("parameter_relations", "validity_constraints"):
                identity_data[field_name] = sorted(
                    {
                        json.dumps(item.get("ast") or item, sort_keys=True)
                        for item in data[field_name]
                    }
                )
            if candidate.get("implicit_auxiliary"):
                identity_data["implicit_auxiliary"] = candidate["implicit_auxiliary"]
            identity = hashlib.sha256(
                json.dumps(identity_data, sort_keys=True).encode()
            ).hexdigest()[:24]
            original_id = summary["id"]
            candidate_id = representative(original_id)
            family = families.get(identity) or owners.get(candidate_id)
            if family is None:
                family = SolutionFamily(identity, **data)
                families[identity] = family
            if candidate_id not in owners:
                solution = solutions[candidate_id]
                family.realizations.append(
                    {
                        key: solution[key]
                        for key in (
                            "id",
                            "profile",
                            "phase_profile",
                            "classification",
                            "coordinate_exclusions",
                            "interval",
                        )
                        if key in solution
                    }
                )
                owners[candidate_id] = family
            family.provenance.append(
                {"hypothesis_id": hypothesis["id"], "candidate_id": original_id}
            )
    for family in families.values():
        for general in families.values():
            if (
                family is not general
                and family.canonical_profile == general.canonical_profile
                and family.phase_definition == general.phase_definition
                and family.auxiliary_equation == general.auxiliary_equation
                and family.parameter_relations == general.parameter_relations
                and len(family.validity_constraints) > len(general.validity_constraints)
                and all(
                    item in family.validity_constraints
                    for item in general.validity_constraints
                )
                and all(
                    any(
                        narrower.get("interval") == wider.get("interval")
                        and narrower.get("phase_profile", narrower["profile"])
                        == wider.get("phase_profile", wider["profile"])
                        and all(
                            condition in narrower.get("coordinate_exclusions", [])
                            for condition in wider.get("coordinate_exclusions", [])
                        )
                        for wider in general.realizations
                    )
                    for narrower in family.realizations
                )
            ):
                family.specialization_of.append(general.id)
    for relation in relationships or []:
        general = owners.get(representative(relation["left"]))
        specific = owners.get(representative(relation["right"]))
        if not general or not specific or general is specific:
            continue
        if (
            relation["status"] == "specialization"
            and general.id not in specific.specialization_of
        ):
            specific.specialization_of.append(general.id)
        if relation["status"] == "limit" and general.id not in specific.limits_from:
            specific.limits_from.append(general.id)
    return [asdict(item) for item in families.values()]
