"""Offline evaluation of run_benchmark --paired output. No network or provider."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev
from uuid import UUID

from compare_publications import published_recovery

from sema.application.contracts import ResearchRequest


def references() -> dict[str, dict]:
    base = Path(__file__).resolve().parents[1] / "benchmarks"
    return {
        path.stem: ResearchRequest.model_validate_json(
            path.read_bytes()
        ).equation.model_dump(exclude={"name"})
        for path in base.glob("kudryashov_*.json")
    }


def assess(directory: Path, row: dict, expected: dict) -> dict:
    def read(identity):
        return json.loads(
            (directory / "run-reports" / f"{UUID(identity)}.json").read_bytes()
        )

    doc = read(row["run_id"])
    prefix = read(row["checkpoint"])
    if doc["research"].get("resumed_from") != prefix["id"]:
        raise ValueError("unmatched checkpoint")
    if (
        doc["input"]["mode"] != row["mode"]
        or doc["input"]["equation"] != prefix["input"]["equation"]
    ):
        raise ValueError("experiment and archive do not describe the same task")
    for run in (doc, prefix):
        for s in run["research"]["solutions"]:
            proof = s["verification"]
            if proof["status"] != "verified" or proof["residual"]["text"] != "0":
                raise ValueError("unverified result in archive")
    m = doc["research"]["metrics"]
    if m["effective_mode"] != row["effective_mode"]:
        raise ValueError("selection provenance disagrees with the archive")
    old = {s["id"] for s in prefix["research"]["solutions"]}
    new = {s["id"] for s in doc["research"]["solutions"]}
    if not old <= new or len(new - old) != m["new_verified_profiles"]:
        raise ValueError("inconsistent profile increment")
    direct_trials = {
        h["id"]
        for h in doc["research"]["hypotheses"]
        if h.get("selector") == row["mode"]
        and h["id"] not in m.get("inherited_hypotheses", [])
    }
    direct_profiles = {
        s["id"]
        for s in doc["research"]["solutions"]
        if s["hypothesis_id"] in direct_trials
    } - old
    recovered = {}
    if row["equation"] in expected:
        # Restore the label only after identifying the problem by its full input.
        for run in (doc, prefix):
            eq = run["input"]["equation"]
            if {k: v for k, v in eq.items() if k != "name"} != expected[
                row["equation"]
            ]:
                raise ValueError("reference mismatch")
            eq["name"] = row["equation"].replace("_", "-")
        prior = published_recovery(prefix)
        recovered = {
            key: value
            for key, value in published_recovery(doc).items()
            if prior[key] not in {"equivalent", "more_general"}
        }
    return {
        **row,
        "new": m["new_canonical_families"],
        "nd": m["new_nondegenerate_families"],
        "direct": m["new_families_by"].get(row["mode"], 0),
        "profiles": new - old,
        "direct_profiles": direct_profiles,
        "success": int(bool(new - old)),
        "direct_success": int(
            any(
                h.get("selector") == row["mode"]
                and h.get("new_profiles", 0) > 0
                and h["id"] not in m.get("inherited_hypotheses", [])
                for h in doc["research"]["hypotheses"]
            )
        ),
        "source": doc["source"]["source_sha256"],
        "limits": doc["limits"],
        "oracles": recovered,
    }


def summarize(directory: Path) -> None:
    expected = references()
    groups = defaultdict(list)
    pairs = defaultdict(dict)
    for line in (directory / "results.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["status"] not in {"completed", "budget_exhausted"}:
            print("Excluded execution", row["run_id"], row["status"])
            continue
        row = assess(directory, row, expected)
        mode = row["effective_mode"]
        groups[mode].append(row)
        key = (
            row["checkpoint"],
            row["repeat"],
            row["source"],
            json.dumps(row["limits"], sort_keys=True),
        )
        if mode in pairs[key]:
            raise ValueError("Repeated mode in a pair")
        pairs[key][mode] = row
    for mode, rows in sorted(groups.items()):
        counts = Counter(value for r in rows for value in r["oracles"].values())
        recovered = counts["equivalent"] + counts["more_general"]
        print(mode, len(rows), "runs", dict(counts))
        if counts:
            print(f"  additional reference recovery: {recovered}/{counts.total()}")
        for task in sorted({r["equation"] for r in rows}):
            values = [r["new"] for r in rows if r["equation"] == task]
            print(
                f"  {task}: mean {mean(values):.3f}, median {median(values):.3f}, sd {stdev(values) if len(values) > 1 else 'n/a'}"
            )
        for metric in (
            "new",
            "nd",
            "direct",
            "success",
            "direct_success",
            "new_hypotheses_executed",
            "timeouts",
            "tokens",
            "cas_seconds",
            "llm_seconds",
            "wall_seconds",
        ):
            values = [r[metric] for r in rows]
            print(
                f"  {metric}: mean {mean(values):.3f}, median {median(values):.3f}, sd {stdev(values) if len(values) > 1 else 'n/a'}"
            )
        if mode == "heuristic" or mode.endswith("_with_fallback"):
            continue
        controls = ["heuristic"]
        if mode == "llm_extension":
            controls.append("random_extension")
        for control in controls:
            compare(pairs, mode, control)


def compare(pairs: dict, mode: str, control: str) -> None:
    matched = [
        (p[mode], p[control]) for p in pairs.values() if {mode, control} <= p.keys()
    ]
    if matched:
        by_problem = defaultdict(list)
        for x, h in matched:
            by_problem[x["equation"]].append(x["new"] - h["new"])
        print(
            f"  paired vs {control}",
            len(matched),
            "mean delta per problem",
            {k: mean(v) for k, v in by_problem.items()},
        )
        if mode == "discovery":
            for run, reference in matched:
                extra = run["direct_profiles"] - reference["profiles"]
                print(
                    "  direct profile IDs absent from heuristic (novelty unproved)",
                    run["equation"],
                    run["repeat"],
                    len(extra),
                    sorted(extra),
                )
        print(
            "  profile IDs absent from control (novelty unproved)",
            sum(len(x["profiles"] - h["profiles"]) for x, h in matched),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
