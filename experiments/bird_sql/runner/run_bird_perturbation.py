"""Run the BIRD-SQL single-operator control against the completed 120k pilot."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4

from rsi_harbor.engine import EngineConfig, LadderModel, run_evolution
from rsi_harbor.playbook import HarborPlaybook
from rsi_harbor.task_format import discover_tasks
from run_bird_deepseek_swap import DeploymentClient, StrictBackend
from run_bird_exp_v2 import CandidateEvolver, MODELS, write_json


ARM = "perturbation"
CAP = 120_000


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reuse_g0(source, arm):
    arm.mkdir(parents=True, exist_ok=True)
    for name in ("g0_eval.json", "playbooks/playbook_g0.json"):
        prior, target = source / name, arm / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            if target.read_bytes() != prior.read_bytes():
                raise ValueError(f"The resumed arm has a different locked {name}.")
        else:
            tmp = target.with_name(f".{target.name}-{uuid4().hex}")
            shutil.copyfile(prior, tmp)
            tmp.replace(target)
    selected = arm / "g0_selected"
    if not selected.exists():
        tmp = selected.with_name(f".{selected.name}-{uuid4().hex}")
        shutil.copytree(source / selected.name, tmp, copy_function=os.link)
        tmp.replace(selected)


def reuse_completions(reference, spool):
    reused = {}
    for name in ("responses", "inference"):
        copied = 0
        for item in (reference / "spool" / name).glob("*.json"):
            target = spool / name / item.name
            if target.exists():
                continue
            data = read(item)
            if name == "responses" and (data.get("error") or data.get("model") != MODELS["codex"]):
                continue
            if name == "inference" and data.get("finish_reason") not in ("stop", "length"):
                continue
            os.link(item, target)
            copied += 1
        reused[name] = copied
    return reused


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    key = sys.stdin.readline().strip()
    if not key:
        parser.error("Expected the authorized API credential on stdin.")
    if args.out.resolve() == args.reference.resolve():
        parser.error("Use a separate output directory for the control.")
    args.out.mkdir(parents=True, exist_ok=True)
    ref = read(args.reference / "plan.json")
    if ref["api_output_tokens"] != CAP or ref["generations"] != 3 or ref["author"] != MODELS["codex"]:
        parser.error("Expected the completed Codex-authored 120k pilot.")
    if [task.seed_id for task in discover_tasks(args.dataset)] != ref["seed_ids"]:
        parser.error("The BIRD seeds differ from the reference cohort.")
    reference = args.reference / "rsi"
    playbook = HarborPlaybook.load(reference / "playbooks/playbook_g0.json")
    operator = playbook.domains["bird_sql"].operators[0].name
    plan = {**ref, "arm": ARM, "g0_source": args.reference.name, "operator": operator,
            "meta": None, "adaptive_candidates": True, "model_workers": 3}
    saved = args.out / "plan.json"
    if saved.exists() and read(saved) != plan:
        parser.error("The saved control plan differs from the requested protocol.")
    reuse_g0(reference, args.out / ARM)
    write_json(saved, plan)
    client = DeploymentClient(args.out / "spool", key, CAP, balance_deployments=True)
    if not all(client.deployments.get(role) for role in ("qwen", "deepseek")):
        parser.error("Expected qualified Qwen and DeepSeek deployments.")
    reused = reuse_completions(args.reference, client.root)
    print(f"{ARM}: {operator}; matched G0; cached completions added {reused}.", flush=True)
    ladder = [LadderModel(name, "strong" if name == "codex" else "weak", "text") for name in MODELS]
    summary = run_evolution(
        args.dataset, args.out / ARM, StrictBackend(args.out, plan["image"], client, plan["backend"]),
        CandidateEvolver(client, "author"), ladder,
        EngineConfig(arm=ARM, generations=plan["generations"], candidates_per_seed=plan["candidate_budget"],
                     adaptive_candidates=True, adaptive_threshold=plan["early_stop_threshold"],
                     seed=plan["seed"], resume=True, lineage_workers=plan["lineage_workers_per_arm"],
                     model_workers=plan["model_workers"]),
        playbook=playbook,
    )
    print(json.dumps(summary["by_generation"]), flush=True)


if __name__ == "__main__":
    main()
