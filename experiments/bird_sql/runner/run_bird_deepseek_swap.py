"""Run the DeepSeek evolver and meta-evolver swap on the locked 120k BIRD cohort."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

from rsi_harbor.engine import EngineConfig, LLMMetaEvolver, LadderModel, run_evolution
from rsi_harbor.task_format import discover_tasks
from src.llm_client import LLMError

from run_bird_exp_v2 import (
    Client, CandidateEvolver, MODELS, SQLBackend, reuse_baseline, solver_prompt, write_json,
)


CAP = 120_000
AUTHOR_RETRY_CAP = 200_000


class DeploymentClient(Client):
    """Try equivalent, prequalified deployments when a service rejects a request."""

    def request_api(self, model, payload, deployment, *, timeout=None, attempts=3):
        ordered = [deployment, *(row for row in self.deployments.get(model, [])
                                 if row["label"] != deployment["label"])]
        errors = []
        for route in ordered:
            try:
                reply = super().request_api(
                    model, payload, route, timeout=timeout, attempts=attempts if len(ordered) == 1 else 1,
                )
                return {**reply, "requested_max_tokens": payload["max_tokens"]}
            except RuntimeError as error:
                errors.append(str(error))
        raise RuntimeError("All qualified deployments failed. " + " | ".join(errors))


class StrictBackend(SQLBackend):
    def run_trial(self, task_dir, agent, model=None, **kwargs):
        result = super().run_trial(task_dir, agent, model, **kwargs)
        if model and result.error:
            raise RuntimeError(f"Unscored solver trial {task_dir.name} {model} {result.error_reason}")
        return result


class MetaDeploymentClient(DeploymentClient):
    def __init__(self, *args, reasoning_effort, **kwargs):
        super().__init__(*args, **kwargs)
        self.reasoning_effort = reasoning_effort

    def api_payload(self, model, messages, max_tokens=None, temperature=0.0):
        payload = super().api_payload(model, messages, max_tokens, temperature)
        payload["reasoning_effort"] = self.reasoning_effort
        return payload


class AuthorDeploymentClient(DeploymentClient):
    def complete(self, model, messages, *, max_tokens=None, temperature=0.0, json_mode=False):
        kwargs = {"temperature": temperature, "json_mode": json_mode}
        first = super().complete(model, messages, max_tokens=max_tokens, **kwargs)
        if first.finish_reason != "length":
            return first
        preflight = self.root.parent / "author-200k-preflight.json"
        if not preflight.is_file():
            return first
        receipt = json.loads(preflight.read_text())
        accepted = {row["deployment"] for row in receipt["deployments"] if row["accepted"]}
        expected = {row["label"] for row in self.deployments[model]}
        if receipt["requested_max_tokens"] != AUTHOR_RETRY_CAP or not expected <= accepted:
            return first
        print(f"DeepSeek author reached {CAP:,} output tokens; retrying at {AUTHOR_RETRY_CAP:,}.", flush=True)
        return super().complete(model, messages, max_tokens=AUTHOR_RETRY_CAP, **kwargs)


class RepairableMetaEvolver(LLMMetaEvolver):
    def update_playbook(self, current, telemetry, generation):
        try:
            return super().update_playbook(current, telemetry, generation)
        except (LLMError, ValueError, KeyError, TypeError) as error:
            print(f"G{generation} playbook format repair required", flush=True)
            detail = str(error)[:280]

            def repair(model, messages, **kwargs):
                return self.client.complete(model, [
                    *messages,
                    {"role": "user", "content": f"Previous output was invalid: {detail}. "
                     "Return one complete JSON object including all original domain keys, operators and guardrails."},
                ], **kwargs)

            repaired = LLMMetaEvolver(SimpleNamespace(complete=repair), self.model, self.max_tokens)
            return repaired.update_playbook(current, telemetry, generation)


def prime_g0(client, tasks, reference):
    """Preserve solver replies for exactly repeated G0 prompts, including carried parents."""
    source = reference / "spool"
    for task in tasks:
        prompt = solver_prompt(task.path)
        for model in ("qwen", "deepseek"):
            payload = client.api_payload(model, [{"role": "user", "content": prompt}])
            key = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
            prior = source / "inference" / f"{key}.json"
            dest = client.root / "inference" / prior.name
            if prior.is_file() and not dest.exists():
                shutil.copyfile(prior, dest)
        key = hashlib.sha256(f"solve\n{prompt}".encode()).hexdigest()
        for kind in ("requests", "responses"):
            prior = source / kind / f"{key}.json"
            dest = client.root / kind / prior.name
            if prior.is_file() and not dest.exists():
                shutil.copyfile(prior, dest)


def save_results(root, plan, summary):
    stages = []
    for g in range(4):
        checkpoint = json.loads((root / "rsi" / f"g{g}_eval.json").read_text())
        counts = {model: Counter() for model in MODELS}
        for task in checkpoint["tasks"]:
            for trial in task["evals"]:
                status = "error" if trial["error"] else "pass" if trial["passed"] else "fail"
                counts[trial["model"]][status] += 1
        stages.append({"generation": g, "counts": counts, **summary["by_generation"][f"g{g}"]})
    write_json(root / "results.json", {"plan": plan, "comparison": {"rsi": stages}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--meta-reasoning", choices=("high", "none"), default="high")
    args = parser.parse_args()
    key = sys.stdin.readline().strip()
    if not key:
        parser.error("Expected the authorized API credential on stdin.")
    args.out.mkdir(parents=True, exist_ok=True)
    ref = json.loads((args.reference / "plan.json").read_text())
    if ref["api_output_tokens"] != CAP or ref["generations"] != 3 or "g0_source" in ref:
        parser.error("Use the completed Codex-authored 120k pilot with its original G0 checkpoint.")
    replay_path = args.reference / "final-gate-replay.json"
    if not replay_path.is_file():
        parser.error("Run audit_exp_v2.py on the reference before starting the author swap.")
    receipts = json.loads(replay_path.read_text())
    if len(receipts) != 2 * len(ref["seed_ids"]) or not all(row["passed"] for row in receipts):
        parser.error("The reference needs a complete passing Docker gate replay for both arms.")
    tasks = discover_tasks(args.dataset)
    assert [task.seed_id for task in tasks] == ref["seed_ids"]
    plan = {**ref, "author": MODELS["deepseek"], "meta": MODELS["deepseek"],
            "author_access": "text-only", "meta_access": "text-only",
            "author_output_tokens": CAP, "meta_output_tokens": CAP,
            "g0_source": args.reference.name, "g0_api_output_tokens": CAP}
    saved = args.out / "plan.json"
    if saved.is_file() and json.loads(saved.read_text()) != plan:
        parser.error("The saved run plan differs from the requested swap.")
    reuse_baseline(args.reference, args.out, ("rsi",), plan)
    write_json(saved, plan)
    solver = DeploymentClient(args.out / "spool", key, CAP, balance_deployments=True)
    if not all(solver.deployments.get(role) for role in ("qwen", "deepseek")):
        parser.error("Expected a qualified Qwen deployment and a qualified DeepSeek deployment.")
    prime_g0(solver, tasks, args.reference)

    def share_routes(client):
        for attr in ("inflight", "routing_lock", "active_deployments", "next_deployment"):
            setattr(client, attr, getattr(solver, attr))
        return client

    author = share_routes(AuthorDeploymentClient(args.out / "author", key, CAP, balance_deployments=True))
    meta_folder = "meta" if args.meta_reasoning == "high" else "meta-direct"
    meta = share_routes(MetaDeploymentClient(args.out / meta_folder, key, CAP,
                                              balance_deployments=True, reasoning_effort=args.meta_reasoning))
    write_json(args.out / "meta-protocol.json", {
        "reasoning_effort": args.meta_reasoning, "completion_cap": CAP, "inference_directory": meta_folder,
    })
    ladder = [LadderModel(model, "strong" if model == "codex" else "weak", "text") for model in MODELS]
    result = run_evolution(
        args.dataset, args.out / "rsi", StrictBackend(args.out, plan["image"], solver, plan["backend"]),
        CandidateEvolver(author, "deepseek", max_tokens=CAP), ladder,
        EngineConfig(arm="rsi", generations=3, candidates_per_seed=plan["candidate_budget"],
                     adaptive_candidates=True, seed=plan["seed"], resume=True,
                     lineage_workers=plan["lineage_workers_per_arm"], model_workers=3),
        meta_evolver=RepairableMetaEvolver(meta, "deepseek", max_tokens=CAP),
    )
    save_results(args.out, plan, result)
    print("DeepSeek swap completed G0–G3.", flush=True)


if __name__ == "__main__":
    main()
