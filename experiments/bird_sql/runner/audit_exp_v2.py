"""Verify the matched G0 and replay the final BIRD verifiers in Docker."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from docker_gate_probe import DockerFixtureBackend
from rsi_harbor.gate import run_coupled_gate


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def relations(path):
    if path is None:
        return set()
    fixture = path / "tests/fixtures/primary.sqlite"
    if not fixture.is_file():
        raise FileNotFoundError(fixture)
    with closing(sqlite3.connect(fixture.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        return set(db.execute(
            "SELECT type, name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT GLOB 'sqlite_*'"
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    plan = read(root / "plan.json")
    final = plan["generations"]
    backend = DockerFixtureBackend(root / "final-replay", plan["image"])
    arms = ("rsi", "static")
    for arm in arms:
        telemetry = (root / arm / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        incomplete = [
            (row["generation"], row["seed_id"], row["candidate_idx"])
            for row in map(json.loads, telemetry)
            if row["gate_passed"] and row["metrics"] is None
        ]
        if incomplete:
            raise ValueError(f"{arm} has unscored gate-passing candidates {incomplete}")
        for generation in range(final + 1):
            checkpoint = read(root / arm / f"g{generation}_eval.json")
            if any(trial["error"] for task in checkpoint["tasks"] for trial in task["evals"]):
                raise ValueError(f"{arm} has infrastructure errors in G{generation}")
    def prefix(arm, generation):
        rows = read(root / arm / f"g{generation}_eval.json")["tasks"]
        signature = []
        for row in rows:
            path = root / arm / f"g{generation}_selected" / row["task_id"]
            outcomes = [(t["model"], t["passed"], t["error"]) for t in row["evals"]]
            signature.append(
                (row["seed_id"], (path / "instruction.md").read_bytes(),
                 (path / "environment/workspace/schema.sql").read_bytes(),
                 (path / "tests/fixtures/reference.sql").read_bytes(), outcomes)
            )
        return signature

    for generation in (0, 1):
        if prefix(arms[0], generation) != prefix(arms[1], generation):
            raise ValueError(f"The two arms did not reproduce the same G{generation} prefix.")
    jobs = []
    for arm in arms:
        parent = {row["seed_id"]: row["task_id"]
                  for row in read(root / arm / f"g{final - 1}_eval.json")["tasks"]}
        selected = read(root / arm / f"g{final}_eval.json")["tasks"]
        if [row["seed_id"] for row in selected] != plan["seed_ids"]:
            raise ValueError(f"{arm} changed the locked seed cohort.")
        for item in selected:
            task = root / arm / f"g{final}_selected" / item["task_id"]
            previous = None if item["fallback"] else root / arm / f"g{final - 1}_selected" / parent[item["seed_id"]]
            jobs.append((arm, task, previous))

    def replay(item):
        arm, task, parent = item
        receipt = run_coupled_gate(task, backend, parent_task_dir=parent).to_dict()
        added = relations(task) - relations(parent) if parent else set()
        return {
            "arm": arm, "task_id": task.name, "fallback": parent is None,
            "added_tables": sorted(name for kind, name in added if kind == "table"),
            "added_views": sorted(name for kind, name in added if kind == "view"),
            **receipt,
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        audit = list(pool.map(replay, jobs))
    (root / "final-gate-replay.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    passed = sum(item["passed"] for item in audit)
    print(f"Matched G0 and G1. Final Docker replay passed {passed}/{len(audit)}.", flush=True)
    return 0 if passed == len(audit) else 1


if __name__ == "__main__":
    raise SystemExit(main())
