"""Run the BIRD adaptation of exp_v2 with the upstream Harbor evolution engine."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from threading import BoundedSemaphore, Lock
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

from docker_gate_probe import DockerFixtureBackend
from stage_native_harbor import stage
from rsi_harbor.adapters.bird_evolution import require_query
from rsi_harbor.adapters.bird_external import write_answer
from rsi_harbor.engine import EngineConfig, LLMEvolver, LLMMetaEvolver, LadderModel, run_evolution
from rsi_harbor.runtime import HarborCLIBackend, TrialResult
from rsi_harbor.task_format import discover_tasks


MODELS = {
    "qwen": "Qwen3.8-Flash-Next",
    "deepseek": "deepseek-v4.1-flash-1017-h20",
    "codex": "gpt-6.2-sol",
}
TRIAL_MODE = "schema-only"


def write_json(path, value):
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


class Client:
    def __init__(self, root, key, solver_max_tokens=8192, max_inflight_per_model=8, *, balance_deployments=False):
        self.root = root
        self.key = key
        self.solver_max_tokens = solver_max_tokens
        self.inference_locks = {}
        route_file = os.environ.get("BIRD_ENDPOINTS_FILE")
        config = Path(route_file) if route_file else None
        self.deployments = json.loads(config.read_text(encoding="utf-8")) if config and config.is_file() else {}
        self.balance_deployments = balance_deployments and bool(self.deployments)
        self.routing_lock = Lock()
        self.active_deployments = Counter()
        self.next_deployment = Counter()
        qwen_inflight = max_inflight_per_model
        if self.balance_deployments and solver_max_tokens >= 120000:
            qwen_inflight = min(qwen_inflight, len(self.deployments["qwen"]))
        self.inflight = {
            "qwen": BoundedSemaphore(qwen_inflight),
            "deepseek": BoundedSemaphore(max_inflight_per_model),
        }
        for name in ("requests", "responses", "inference"):
            (root / name).mkdir(parents=True, exist_ok=True)

    def complete(self, model, messages, *, max_tokens=None, temperature=0.0, json_mode=False):
        role = model if model in ("author", "meta") else "solve"
        if model in ("author", "meta", "codex"):
            prompt = "\n\n".join(msg["content"] for msg in messages)
            key = hashlib.sha256(f"{role}\n{prompt}".encode()).hexdigest()
            request = self.root / "requests" / f"{key}.json"
            response = self.root / "responses" / f"{key}.json"
            if not request.exists():
                write_json(request, {"id": key, "role": role, "prompt": prompt})
            deadline = time.monotonic() + 900
            while not response.is_file() and time.monotonic() < deadline:
                time.sleep(1)
            if not response.is_file():
                raise RuntimeError(f"Codex {role} bridge timed out")
            receipt = json.loads(response.read_text(encoding="utf-8"))
            if receipt["error"] or receipt["model"] != MODELS["codex"]:
                raise RuntimeError(f"Codex {role} request failed: {receipt['error']}")
            return SimpleNamespace(content=receipt["content"], finish_reason="stop")

        payload = self.api_payload(model, messages, max_tokens, temperature)
        data = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode()
        fingerprint = hashlib.sha256(data).hexdigest()
        path = self.root / "inference" / f"{fingerprint}.json"
        # Parallel arms share one identical request instead of resampling it.
        with self.inference_locks.setdefault(fingerprint, Lock()):
            if path.exists():
                return SimpleNamespace(**json.loads(path.read_text(encoding="utf-8")))
            with self.inflight[model]:
                deployment = self.route(model, fingerprint)
                try:
                    reply = self.request_api(model, payload, deployment)
                finally:
                    if self.balance_deployments:
                        with self.routing_lock:
                            self.active_deployments[deployment["label"]] -= 1
            write_json(path, reply)
            return SimpleNamespace(**reply)

    def route(self, model, fingerprint):
        if not self.deployments:
            return {"label": model, "model": MODELS[model], "url": os.environ[f"BIRD_{model.upper()}_URL"]}
        deployments = self.deployments[model]
        if not self.balance_deployments:
            return deployments[int(fingerprint[:16], 16) % len(deployments)]
        with self.routing_lock:
            start = self.next_deployment[model]
            order = list(range(start, len(deployments))) + list(range(start))
            slot = min(order, key=lambda i: self.active_deployments[deployments[i]["label"]])
            selected = deployments[slot]
            self.active_deployments[selected["label"]] += 1
            self.next_deployment[model] = (slot + 1) % len(deployments)
            return selected

    def api_payload(self, model, messages, max_tokens=None, temperature=0.0):
        payload = {
            "model": MODELS[model], "messages": messages,
            "max_tokens": self.solver_max_tokens if max_tokens is None else max_tokens,
            "temperature": temperature,
        }
        if model == "qwen":
            payload["chat_template_kwargs"] = {"enable_thinking": True}
        else:
            payload.update(stream=True, stream_options={"include_usage": True}, reasoning_effort="high")
        return payload

    def request_api(self, model, payload, deployment, *, timeout=None, attempts=3):
        payload = {**payload, "model": deployment["model"]}
        if model == "qwen" and "stream" in deployment:
            payload["stream"] = deployment["stream"]
            if payload["stream"]:
                payload["stream_options"] = {"include_usage": True}
        data = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode()
        request = Request(deployment["url"], data=data, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}",
        })
        if timeout is None:
            if model == "qwen" and not payload.get("stream"):
                timeout = 2400 if payload["max_tokens"] > 60000 else 900
            elif model == "qwen" and payload["max_tokens"] >= 120000:
                timeout = 1800
            else:
                timeout = 480
        for attempt in range(attempts):
            try:
                with urlopen(request, timeout=timeout) as result:
                    reply = self.read_api(result, payload)
                break
            except (HTTPError, URLError, TimeoutError, ValueError) as error:
                if isinstance(error, HTTPError) and error.code < 429:
                    try:
                        detail = json.loads(error.read(4096)).get("error", {})
                        reason = detail.get("message", "") if isinstance(detail, dict) else str(detail)
                        reason = reason.replace(self.key, "[redacted]").splitlines()[0][:250] if reason else ""
                    except (ValueError, OSError, AttributeError):
                        reason = ""
                    suffix = f" ({reason})" if reason else ""
                    raise RuntimeError(f"{model} {deployment['label']} HTTP {error.code}{suffix}") from None
                if attempt == attempts - 1:
                    raise RuntimeError(f"{model} {deployment['label']} transport: {type(error).__name__}") from None
                time.sleep(2 ** attempt)
        reply["content"] = reply["content"].replace(self.key, "[redacted]")
        return {**reply, "model_role": model, "deployment": deployment["label"]}

    @staticmethod
    def read_api(response, payload):
        if not payload.get("stream"):
            item = json.load(response)
            choice = item["choices"][0]
            return {"content": choice["message"].get("content") or "", "finish_reason": choice.get("finish_reason"),
                    "usage": item.get("usage"), "served_model": item.get("model", payload["model"])}
        pieces, finish, usage = [], None, None
        served = payload["model"]
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            usage = chunk.get("usage") or usage
            served = chunk.get("model") or served
            for choice in chunk.get("choices", []):
                pieces.append(choice.get("delta", {}).get("content") or "")
                finish = choice.get("finish_reason") or finish
        if not finish:
            raise ValueError("Incomplete streaming response")
        return {"content": "".join(pieces), "finish_reason": finish, "usage": usage, "served_model": served}


def solver_prompt(path):
    schema = (path / "environment/workspace/schema.sql").read_text(encoding="utf-8")
    instruction = (path / "instruction.md").read_text(encoding="utf-8")
    return ("Return exactly one SQLite SELECT or WITH query, with no prose. You have no tools and cannot inspect "
            "database rows. The query is evaluated against two snapshots of the same schema.\n\n"
            f"{schema}\n\n{instruction}")


class CandidateEvolver(LLMEvolver):
    def evolve(self, parent, operator, playbook, generation, arm, candidate_idx, repair_feedback=""):
        # A slot-specific prompt prevents memoizing slot 2 as a duplicate of slot 1.
        feedback = f"Candidate slot {candidate_idx}; propose a distinct semantic change for this slot."
        if repair_feedback:
            feedback += f"\n{repair_feedback}"
        return super().evolve(parent, operator, playbook, generation, arm, candidate_idx, feedback)


class SQLBackend:
    """Use text-only model calls and run the same SQLite verifier for every answer."""

    def __init__(self, root, image, client, backend):
        self.root, self.image, self.client, self.name = root, image, client, backend
        self.docker = DockerFixtureBackend(root / "docker-trials", image)
        self.harbor = HarborCLIBackend(environment_type="docker", jobs_root=root / "harbor-jobs",
                                       auto_mounting=True)

    def run_trial(self, task_dir, agent, model=None, timeout_sec=None, agent_runner=None):
        del agent_runner
        start = time.monotonic()
        answer = None
        if model:
            try:
                result = self.client.complete(model, [{"role": "user", "content": solver_prompt(task_dir)}])
            except (RuntimeError, OSError, ValueError, KeyError) as error:
                print(f"Trial request failed {task_dir.name} {model} {error}", flush=True)
                return TrialResult(task_dir.name, agent, model, self.name, 0, False,
                                   time.monotonic() - start, 1, error=True, error_reason=str(error))
            try:
                text = result.content.strip()
                fenced = re.fullmatch(r"```(?:sql|sqlite)?\s*\n(.*?)\n?```", text, re.I | re.S)
                answer = write_answer(require_query(fenced[1] if fenced else text))
            except ValueError as error:
                reason = ("Response exhausted its token budget before a final SQL query"
                          if result.finish_reason == "length" else str(error))
                return TrialResult(task_dir.name, agent, model, self.name, 0, False,
                                   time.monotonic() - start, 0, error_reason=reason,
                                   metadata={"finish_reason": result.finish_reason})
        stage_root = self.root / "trial-inputs" / f"{task_dir.name}-{uuid4().hex[:12]}"
        if self.name == "harbor-cli":
            task_path = stage(task_dir, stage_root, self.image)
            if answer or agent.startswith("script:"):
                if not answer:
                    answer = Path(agent.split(":", 1)[1]).read_text(encoding="utf-8")
                (task_path / "solution/solve.sh").write_text(answer, encoding="utf-8")
            mapped_agent = "oracle" if answer or agent.startswith("script:") else agent
            completed = self.harbor.run_trial(task_path, mapped_agent, timeout_sec=timeout_sec)
        else:
            mapped_agent = agent
            if answer:
                stage_root.mkdir(parents=True)
                script = stage_root / "answer.sh"
                script.write_text(answer, encoding="utf-8")
                mapped_agent = f"script:{script}"
            completed = self.docker.run_trial(task_dir, mapped_agent, timeout_sec=timeout_sec)
        return replace(completed, agent=agent, model=model, latency_seconds=time.monotonic() - start)


def report(root, plan):
    compare = {}
    for arm in ("rsi", "static"):
        stage_root = root / arm
        summary = json.loads((stage_root / "summary.json").read_text(encoding="utf-8"))
        history = []
        for generation in range(plan["generations"] + 1):
            source = json.loads((stage_root / f"g{generation}_eval.json").read_text(encoding="utf-8"))
            counts = {name: Counter() for name in MODELS}
            for task in source["tasks"]:
                for result in task["evals"]:
                    status = "error" if result["error"] else "pass" if result["passed"] else "fail"
                    counts[result["model"]][status] += 1
            history.append({"generation": generation, "counts": counts, **summary["by_generation"][f"g{generation}"]})
        compare[arm] = history
    topology = root / "endpoints.json"
    artifact = {"plan": plan, "comparison": compare}
    if topology.is_file():
        topology = json.loads(topology.read_text(encoding="utf-8"))
        artifact["deployments"] = {
            model: [{key: row[key] for key in ("label", "model", "stream") if key in row} for row in rows]
            for model, rows in topology.items()
        }
    write_json(root / "results.json", artifact)


def prefetch_g0(client, tasks):
    def request(entry):
        task, model = entry
        try:
            client.complete(model, [{"role": "user", "content": solver_prompt(task.path)}])
            print("G0 cached", task.task_id, model, flush=True)
        except (RuntimeError, ValueError, KeyError) as error:
            print("G0 request error", task.task_id, model, str(error), flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(request, [(task, model) for task in tasks for model in MODELS]))


def reuse_baseline(source, target, arms, plan):
    original_plan = json.loads((source / "plan.json").read_text(encoding="utf-8"))
    shared = ("seed_ids", "score_contract", "solver_access", "image", *MODELS)
    if any(original_plan[name] != plan[name] for name in shared):
        raise ValueError("The supplied G0 study has a different cohort or evaluation contract.")
    for arm in arms:
        original = source / arm
        destination = target / arm
        destination.mkdir(exist_ok=True)
        baseline = original / "g0_eval.json"
        rows = json.loads(baseline.read_text(encoding="utf-8"))["tasks"]
        if [r["seed_id"] for r in rows] != plan["seed_ids"] or any(e["error"] for r in rows for e in r["evals"]):
            raise ValueError(f"The {arm} G0 checkpoint must cover the locked cohort without infrastructure failures.")
        selected = destination / "g0_selected"
        if not selected.exists():
            temporary = selected.with_name(f".{selected.name}-{uuid4().hex}")
            shutil.copytree(original / "g0_selected", temporary, copy_function=os.link)
            temporary.replace(selected)
        saved = destination / "g0_eval.json"
        if saved.exists() and saved.read_bytes() != baseline.read_bytes():
            raise ValueError("The resumed G0 differs from the requested checkpoint.")
        if not saved.exists():
            shutil.copyfile(baseline, saved)
    return original_plan.get("api_output_tokens", 8192)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--backend", choices=("harbor-cli", "docker-sql"), default="harbor-cli")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-tokens", type=int, default=8192)
    parser.add_argument("--lineage-workers", type=int, default=1)
    parser.add_argument("--model-workers", type=int, default=1)
    parser.add_argument("--reuse-g0-from", type=Path,
                        help="Reuse the completed G0 input and evaluation checkpoints from a previous run")
    parser.add_argument("--generations", type=int, choices=range(4), default=3)
    parser.add_argument("--arm", choices=("rsi", "static"), help="Run one arm into its own output directory")
    args = parser.parse_args()
    if min(args.output_tokens, args.lineage_workers, args.model_workers) < 1:
        parser.error("Output tokens and lineage workers must be positive.")
    key = sys.stdin.readline().strip()
    tasks = discover_tasks(args.dataset)
    if not key or len(tasks) != 8 or any(t.generation != 0 or t.domain != "bird_sql" for t in tasks):
        parser.error("Expected the authorized API credential and exactly eight imported BIRD seeds.")
    args.out.mkdir(parents=True, exist_ok=True)
    plan = {"seed_ids": [t.seed_id for t in tasks], "generations": 3,
            "replicates_per_model": 1, "candidate_budget": 2, "early_stop_threshold": .55,
            "seed": 42, "backend": args.backend, "image": args.image, "solver_access": TRIAL_MODE,
            "score_contract": "Score missing or truncated answers as model failures",
            "codex_in_ladder": True, "author": MODELS["codex"], "meta": MODELS["codex"], **MODELS}
    if args.output_tokens != 8192 or args.lineage_workers > 1:
        plan.update(
            api_output_tokens=args.output_tokens,
            codex_output_cap="Codex CLI provider defaults; no caller-specified cap",
            lineage_workers_per_arm=args.lineage_workers,
            operator_rng="arm-paired per-generation and seed streams" if args.lineage_workers > 1 else "serial",
        )
    arms = (args.arm,) if args.arm else ("rsi", "static")
    if args.reuse_g0_from:
        if args.reuse_g0_from.resolve() == args.out.resolve():
            parser.error("G0 source and run output must be distinct.")
        plan["g0_source"] = args.reuse_g0_from.name
        plan["g0_api_output_tokens"] = reuse_baseline(args.reuse_g0_from, args.out, arms, plan)
    plan_path = args.out / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        parser.error("The recorded run plan differs from the requested protocol.")
    write_json(plan_path, plan)
    client = Client(
        args.out / "spool", key, args.output_tokens, balance_deployments=args.model_workers > 1,
    )
    if args.generations == 0 and not (args.out / "rsi/g0_eval.json").is_file():
        prefetch_g0(client, tasks)
    backend = SQLBackend(args.out, args.image, client, args.backend)
    ladder = [LadderModel(name, "strong" if name == "codex" else "weak", "text") for name in MODELS]
    def run_arm(arm):
        summary = run_evolution(
            args.dataset, args.out / arm, backend, CandidateEvolver(client, "author"), ladder,
            EngineConfig(arm=arm, generations=args.generations, candidates_per_seed=2,
                         adaptive_candidates=True, resume=True, lineage_workers=args.lineage_workers,
                         model_workers=args.model_workers),
            meta_evolver=LLMMetaEvolver(client, "meta") if arm == "rsi" else None,
        )
        print(arm, json.dumps(summary["by_generation"]), flush=True)

    if args.lineage_workers > 1 and len(arms) > 1:
        with ThreadPoolExecutor(max_workers=len(arms)) as pool:
            list(pool.map(run_arm, arms))
    else:
        for arm in arms:
            run_arm(arm)
    if args.generations == plan["generations"] and args.arm is None:
        report(args.out, plan)


if __name__ == "__main__":
    main()
