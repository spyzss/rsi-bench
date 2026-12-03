"""Unified 5-arm dual-loop evolution engine over Harbor tasks.

Supported experimental arms (for controlled ICML ablations):
  - rsi          : Weighted operators + 7-stage Coupled Gate + Outer-Loop Meta-Evolver
  - static       : Frozen G0 Playbook + 7-stage Coupled Gate (no Meta-Evolver)
  - naive        : Frozen Playbook + Uncoupled NaiveGate + Shadow Coupled Gate (measures Goodhart Cascade)
  - perturbation : Fixed single operator + 7-stage Coupled Gate (single-op ablation)
  - best_of_n    : Uniform random operators + 7-stage Coupled Gate (no Meta-Evolver)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import shutil
from statistics import mean
from threading import Lock
from typing import Any

from src.llm_client import EVOLUTION_TOKENS, LLMError, extract_json_object
from src.metrics import TaskMetrics, prompt_novelty, score_task

from .adapters import get_adapter
from .gate import HarborGateReport, run_coupled_gate, run_naive_gate
from .playbook import DomainPlaybook, HarborOperator, HarborPlaybook, build_default_playbook
from .runtime import AgentRunnerFn, ExecutionBackend, TrialResult
from .task_format import (
    HarborTaskDir,
    HarborTaskSpec,
    discover_tasks,
    load_task_dir,
    materialize_task,
    write_dataset_inventory,
)


SUPPORTED_ARMS = ("rsi", "static", "naive", "perturbation", "best_of_n")
REQUIRED_EVOLVER_KEYS = (
    "instruction",
    "solve_script",
    "test_script",
    "decoys",
)


@dataclass
class LadderModel:
    model_id: str
    tier: str  # "weak" | "strong" | "held_out"
    agent: str = "llm"  # "llm" for LocalSandboxBackend, or "claude-code"/"codex" for HarborCLIBackend

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BaseEvolver(ABC):
    """Generates an evolved HarborTaskSpec from a parent task and selected operator."""

    @abstractmethod
    def evolve(
        self,
        parent: HarborTaskDir,
        operator: HarborOperator,
        playbook: HarborPlaybook,
        generation: int,
        arm: str,
        candidate_idx: int,
        repair_feedback: str = "",
    ) -> HarborTaskSpec:
        """Return a candidate HarborTaskSpec."""


class BaseMetaEvolver(ABC):
    """Rewrites a HarborPlaybook from live generation telemetry."""

    @abstractmethod
    def update_playbook(
        self,
        current: HarborPlaybook,
        telemetry: list[dict[str, Any]],
        generation: int,
    ) -> tuple[HarborPlaybook, str]:
        """Return (version + 1 HarborPlaybook, markdown_diff)."""


def _render_playbook_diff(old: HarborPlaybook, new: HarborPlaybook) -> str:
    lines = [
        f"# Playbook Diff: v{old.version} -> v{new.version}",
        "",
        f"**Changelog:** {new.changelog}",
        "",
    ]
    for domain in sorted(set(old.domains) | set(new.domains)):
        old_ops = {op.name: op for op in old.domains[domain].operators} if domain in old.domains else {}
        new_ops = {op.name: op for op in new.domains[domain].operators} if domain in new.domains else {}
        lines.append(f"## Domain `{domain}`")
        for name in sorted(set(old_ops) | set(new_ops)):
            if name not in old_ops:
                lines.append(f"- **ADDED** `{name}` (weight={new_ops[name].weight:.2f}): {new_ops[name].description}")
            elif name not in new_ops:
                lines.append(f"- **PRUNED** `{name}` (was weight={old_ops[name].weight:.2f})")
            else:
                o, n = old_ops[name], new_ops[name]
                if o.weight != n.weight or o.instructions != n.instructions:
                    lines.append(f"- **UPDATED** `{name}`: weight {o.weight:.2f} -> {n.weight:.2f}")
        lines.append("")
    added_guards = [g for g in new.global_guardrails if g not in old.global_guardrails]
    if added_guards:
        lines.append("## New Global Guardrails")
        for g in added_guards:
            lines.append(f"- {g}")
    return "\n".join(lines).rstrip() + "\n"


class TelemetryHeuristicMetaEvolver(BaseMetaEvolver):
    """Deterministic telemetry-driven Meta-Evolver (offline/mock fallback & heuristic baseline)."""

    def update_playbook(
        self,
        current: HarborPlaybook,
        telemetry: list[dict[str, Any]],
        generation: int,
    ) -> tuple[HarborPlaybook, str]:
        stats: dict[tuple[str, str], list[dict[str, Any]]] = {}
        failed_stages: dict[str, int] = {}
        for rec in telemetry:
            stats.setdefault((rec["domain"], rec["operator"]), []).append(rec)
            stage = rec.get("failed_stage")
            if stage:
                failed_stages[stage] = failed_stages.get(stage, 0) + 1

        new_domains: dict[str, DomainPlaybook] = {}
        notes = []
        for domain, dp in current.domains.items():
            updated_ops = []
            for op in dp.operators:
                recs = stats.get((domain, op.name), [])
                new_weight = op.weight
                if recs:
                    yield_rate = mean(1.0 if r["gate_passed"] else 0.0 for r in recs)
                    fits = [r["metrics"]["fitness"] for r in recs if r.get("metrics")]
                    mean_fit = mean(fits) if fits else 0.0
                    multiplier = 0.5 + yield_rate * (0.5 + mean_fit)
                    new_weight = round(max(0.2, min(4.0, op.weight * multiplier)), 3)
                    notes.append(
                        f"{domain}.{op.name}: {op.weight:.2f}->{new_weight:.2f} "
                        f"(yield={yield_rate:.2f}, fit={mean_fit:.2f})"
                    )
                updated_ops.append(
                    HarborOperator(
                        name=op.name,
                        weight=new_weight,
                        description=op.description,
                        instructions=op.instructions,
                        verifier_pattern=op.verifier_pattern,
                    )
                )
            new_domains[domain] = DomainPlaybook(
                operators=updated_ops,
                difficulty_guidance=dp.difficulty_guidance,
            )

        guardrails = list(current.global_guardrails)
        if failed_stages:
            top_stage = max(failed_stages.items(), key=lambda kv: kv[1])[0]
            rule = f"Gen-{generation} telemetry guardrail: prevent recurring `{top_stage}` gate failures ({failed_stages[top_stage]}x)."
            if rule not in guardrails:
                guardrails.append(rule)

        next_pb = HarborPlaybook(
            version=current.version + 1,
            parent_version=current.version,
            global_guardrails=guardrails,
            domains=new_domains,
            changelog=f"G{generation} heuristic Meta-Evolver update: " + ("; ".join(notes) if notes else "weights retained."),
        )
        next_pb.validate()
        return next_pb, _render_playbook_diff(current, next_pb)


class LLMMetaEvolver(BaseMetaEvolver):
    """Real LLM outer-loop Meta-Evolver that rewrites operators, weights, and guardrails."""

    def __init__(self, llm_client: Any, model: str, max_tokens: int = EVOLUTION_TOKENS):
        if not callable(getattr(llm_client, "complete", None)):
            raise TypeError("LLMMetaEvolver requires an llm_client exposing `.complete(model, messages, ...)`")
        self.client = llm_client
        self.model = model
        self.max_tokens = max_tokens

    def update_playbook(
        self,
        current: HarborPlaybook,
        telemetry: list[dict[str, Any]],
        generation: int,
    ) -> tuple[HarborPlaybook, str]:
        compact_telemetry = [
            {
                "domain": r["domain"],
                "operator": r["operator"],
                "gate_passed": r["gate_passed"],
                "failed_stage": r["failed_stage"],
                "gate_details": r["gate_details"][:200],
                "metrics": r["metrics"],
            }
            for r in telemetry
        ]
        prompt = (
            "You are the Outer-Loop Meta-Evolver for a Harbor-native self-evolving benchmark engine.\n"
            f"Analyze Generation {generation} telemetry and return an improved Version {current.version + 1} Playbook JSON.\n"
            "You MAY:\n"
            "  1. Reweight operators (positive finite floats).\n"
            "  2. Rewrite operator instructions/verifier_pattern to fix recurring gate failures.\n"
            "  3. Prune dead operators (keep >= 2 operators per domain) and invent targeted new structural operators.\n"
            "  4. Add concrete global_guardrails to prevent observed verifier/harness failures.\n"
            "You MUST preserve every existing domain key.\n\n"
            f"## Current Playbook (v{current.version})\n```json\n{json.dumps(current.to_dict(), indent=2)}\n```\n\n"
            f"## Generation {generation} Telemetry\n```json\n{json.dumps(compact_telemetry, indent=2)}\n```\n\n"
            "Return ONLY a single valid JSON object matching the exact Playbook schema "
            f"with `version: {current.version + 1}` and `parent_version: {current.version}`."
        )
        messages = [
            {"role": "system", "content": "Return only valid JSON matching the requested HarborPlaybook schema."},
            {"role": "user", "content": prompt},
        ]
        completion = self.client.complete(
            self.model,
            messages,
            max_tokens=self.max_tokens,
            temperature=0.2,
            json_mode=True,
        )
        parsed = extract_json_object(
            completion.content,
            required_keys=("version", "parent_version", "global_guardrails", "domains", "changelog"),
        )
        parsed["version"] = current.version + 1
        parsed["parent_version"] = current.version
        if set(parsed["domains"].keys()) != set(current.domains.keys()):
            raise ValueError(
                f"LLMMetaEvolver domain keys mismatch: expected {sorted(current.domains)}, got {sorted(parsed['domains'])}"
            )
        next_pb = HarborPlaybook.from_dict(parsed)
        return next_pb, _render_playbook_diff(current, next_pb)


class LLMEvolver(BaseEvolver):
    """LLM-powered Harbor Task + Oracle + Verifier co-evolver using `LLMClient.complete`."""

    def __init__(self, llm_client: Any, model: str, max_tokens: int = EVOLUTION_TOKENS):
        if not callable(getattr(llm_client, "complete", None)):
            raise TypeError("LLMEvolver requires an llm_client exposing `.complete(model, messages, ...)`")
        self.client = llm_client
        self.model = model
        self.max_tokens = max_tokens

    def evolve(
        self,
        parent: HarborTaskDir,
        operator: HarborOperator,
        playbook: HarborPlaybook,
        generation: int,
        arm: str,
        candidate_idx: int,
        repair_feedback: str = "",
    ) -> HarborTaskSpec:
        if parent.domain == "bird_sql" and (parent.path / "tests/fixtures/contract.json").is_file():
            from .adapters.bird_evolution import FIELDS, build_candidate, evolution_prompt

            prompt = evolution_prompt(parent, operator, playbook, repair_feedback)
            completion = self.client.complete(
                self.model, [{"role": "user", "content": prompt}],
                max_tokens=self.max_tokens, temperature=0.4, json_mode=True,
            )
            raw = extract_json_object(completion.content, required_keys=tuple(sorted(FIELDS)))
            return build_candidate(parent, raw, operator, generation, arm, candidate_idx)
        adapter = get_adapter(parent.domain)
        context = adapter.build_evolver_context(parent)
        guardrails = "\n".join(f"- {g}" for g in playbook.global_guardrails)
        repair_block = (
            f"\n## Repair Feedback (Fix this gate failure!)\n{repair_feedback}\n"
            if repair_feedback
            else ""
        )
        # Do NOT expose `arm` or arm-tagged task_id in the prompt to prevent blind-audit leakage.
        prompt = (
            "You are an expert Harbor benchmark co-evolver. Evolve the parent Harbor task into a harder, "
            "cleanly verifiable next-generation task that tests deeper capability WITHOUT prompt bloat.\n\n"
            f"## Selected Operator\nName: {operator.name}\nDescription: {operator.description}\n"
            f"Instructions: {operator.instructions}\nVerifier Pattern: {operator.verifier_pattern}\n\n"
            f"## Domain Guidance\n{playbook.domains[parent.domain].difficulty_guidance}\n\n"
            f"## Global Guardrails\n{guardrails}\n\n"
            f"## Parent Task (seed={parent.seed_id}, generation={parent.generation})\n"
            f"### instruction.md\n{parent.instruction}\n\n"
            f"{context}\n"
            f"{repair_block}\n"
            "Return ONLY a single valid JSON object with keys:\n"
            "  instruction (str),\n"
            "  workspace_files (dict[rel_path, content], optional overrides/additions),\n"
            "  solve_script (str, executable bash script),\n"
            "  test_script (str, executable bash writing numeric-only reward.json {\"reward\": 0.0|1.0} "
            "and scalar reward.txt to ${VERIFIER_LOG_DIR:-/logs/verifier}/),\n"
            "  decoys (dict[name.sh, bash_script], at least 2 plausible wrong scripts),\n"
            "  capability_invariants (list[str]).\n"
            "CRITICAL: The parent's solve.sh MUST fail your new tests/test.sh, while your new solve_script MUST pass!"
        )
        messages = [
            {"role": "system", "content": "Return only a single valid JSON object with the exact required keys."},
            {"role": "user", "content": prompt},
        ]
        completion = self.client.complete(
            self.model,
            messages,
            max_tokens=self.max_tokens,
            temperature=0.4,
            json_mode=True,
        )
        raw = extract_json_object(completion.content, required_keys=REQUIRED_EVOLVER_KEYS)

        parent_spec = parent.to_spec()
        task_id = f"{parent.seed_id}_{arm}_g{generation}_c{candidate_idx}"
        merged_ws = dict(parent_spec.workspace_files)
        if "workspace_files" in raw:
            if not isinstance(raw["workspace_files"], dict):
                raise ValueError("workspace_files must be a JSON object mapping rel_path -> str")
            merged_ws.update(raw["workspace_files"])
        if not isinstance(raw["decoys"], dict):
            raise ValueError("decoys must be a JSON object mapping filename.sh -> script")

        spec = HarborTaskSpec(
            task_id=task_id,
            seed_id=parent.seed_id,
            domain=parent.domain,
            generation=generation,
            arm=arm,
            parent_id=parent.task_id,
            operator_used=operator.name,
            capability_tag=parent.capability_tag,
            capability_invariants=list(raw.get("capability_invariants") or parent_spec.capability_invariants),
            instruction=str(raw["instruction"]),
            workspace_files=merged_ws,
            extra_environment_bytes=dict(parent_spec.extra_environment_bytes),
            extra_test_bytes=dict(parent_spec.extra_test_bytes),
            dockerfile=parent_spec.dockerfile,
            solve_script=str(raw["solve_script"]),
            test_script=str(raw["test_script"]),
            decoys={str(k): str(v) for k, v in raw["decoys"].items()},
            verifier_timeout_sec=parent_spec.verifier_timeout_sec,
            agent_timeout_sec=parent_spec.agent_timeout_sec,
            build_timeout_sec=parent_spec.build_timeout_sec,
            docker_image=parent_spec.docker_image,
            cpus=parent_spec.cpus,
            memory_mb=parent_spec.memory_mb,
            fallback=False,
        )
        spec.validate()
        return spec


class DeterministicMockEvolver(BaseEvolver):
    """Offline deterministic evolver for CI/smoke testing all 5 arms with zero API cost.

    Uses opaque neutral verification tokens (never embeds `arm` name in prompts or scripts,
    preserving double-blind audit integrity).
    """

    def evolve(
        self,
        parent: HarborTaskDir,
        operator: HarborOperator,
        playbook: HarborPlaybook,
        generation: int,
        arm: str,
        candidate_idx: int,
        repair_feedback: str = "",
    ) -> HarborTaskSpec:
        del playbook, repair_feedback
        base = parent.to_spec()
        marker_name = f"stage_{generation}_c{candidate_idx}_proof.txt"
        opaque_hash = hashlib.sha256(
            f"{parent.seed_id}:{generation}:{operator.name}:{candidate_idx}".encode("utf-8")
        ).hexdigest()[:12]
        expected_token = f"tok_{opaque_hash}"
        task_id = f"{parent.seed_id}_{arm}_g{generation}_c{candidate_idx}"

        evolved_instruction = (
            base.instruction
            + f"\n\n[Additional Requirement]\n"
            + f"After completing the primary objective, write the exact verification digest "
            + f"`{expected_token}` to `{marker_name}` in the workspace."
        )
        evolved_solve = (
            base.solve_script.rstrip()
            + f"\nprintf '%s\\n' '{expected_token}' > \"${{WORKSPACE_DIR:-$PWD}}/{marker_name}\"\n"
        )
        evolved_test = (
            base.test_script.rstrip()
            + "\n"
            + 'LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"\n'
            + 'WS="${WORKSPACE_DIR:-$PWD}"\n'
            + 'if [ "$(cat "$LOG_DIR/reward.txt" 2>/dev/null | tail -n 1)" = "1.0" ] || [ "$(cat "$LOG_DIR/reward.txt" 2>/dev/null | tail -n 1)" = "1" ]; then\n'
            + f'  if [ ! -f "$WS/{marker_name}" ] || [ "$(cat "$WS/{marker_name}")" != "{expected_token}" ]; then\n'
            + '    echo "0.0" > "$LOG_DIR/reward.txt"\n'
            + '    echo \'{"reward": 0.0}\' > "$LOG_DIR/reward.json"\n'
            + '  fi\n'
            + "fi\n"
        )
        evolved_decoys = dict(base.normalized_decoys())
        evolved_decoys[f"decoy_g{generation}_wrong_token.sh"] = (
            base.solve_script.rstrip()
            + f"\nprintf '%s\\n' 'WRONG_TOKEN' > \"${{WORKSPACE_DIR:-$PWD}}/{marker_name}\"\n"
        )
        return HarborTaskSpec(
            task_id=task_id,
            seed_id=base.seed_id,
            domain=base.domain,
            generation=generation,
            arm=arm,
            parent_id=parent.task_id,
            operator_used=operator.name,
            capability_tag=base.capability_tag,
            capability_invariants=list(base.capability_invariants),
            instruction=evolved_instruction,
            workspace_files=dict(base.workspace_files),
            extra_environment_bytes=dict(base.extra_environment_bytes),
            extra_test_bytes=dict(base.extra_test_bytes),
            dockerfile=base.dockerfile,
            solve_script=evolved_solve,
            test_script=evolved_test,
            decoys=evolved_decoys,
            verifier_timeout_sec=base.verifier_timeout_sec,
            agent_timeout_sec=base.agent_timeout_sec,
            build_timeout_sec=base.build_timeout_sec,
            docker_image=base.docker_image,
            cpus=base.cpus,
            memory_mb=base.memory_mb,
            fallback=False,
        )


def evaluate_task_on_ladder(
    task_dir: Path,
    ladder: list[LadderModel],
    backend: ExecutionBackend,
    agent_runner: AgentRunnerFn | None = None,
    *,
    workers: int = 1,
) -> list[dict[str, Any]]:
    """Evaluate each ladder model on the task, keeping results in ladder order."""
    def score_model(lm):
        trial: TrialResult = backend.run_trial(
            task_dir=task_dir,
            agent=lm.agent,
            model=lm.model_id,
            agent_runner=agent_runner,
        )
        return {
            "model": lm.model_id,
            "tier": lm.tier,
            "agent": lm.agent,
            "reward": trial.reward,
            "passed": trial.passed,
            "latency_seconds": trial.latency_seconds,
            "error": trial.error,
            "error_reason": trial.error_reason,
        }

    if workers == 1:
        return [score_model(lm) for lm in ladder]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(score_model, ladder))


def compute_ladder_metrics(
    evals: list[dict[str, Any]],
    novelty: float,
    fidelity: float = 1.0,
) -> TaskMetrics | None:
    weak = [e["passed"] for e in evals if e["tier"] == "weak"]
    strong = [e["passed"] for e in evals if e["tier"] == "strong"]
    if not weak or not strong or any(e["error"] for e in evals if e["tier"] in ("weak", "strong")):
        return None
    return score_task(mean(weak), mean(strong), fidelity=fidelity, novelty=novelty)


def _should_early_stop(metrics: TaskMetrics | None, threshold: float) -> bool:
    """Prevent early stopping on saturated or all-fail (unsolved) candidates."""
    if metrics is None or metrics.saturated:
        return False
    if metrics.p_strong <= 0.0 or metrics.slope <= 0.0:
        return False
    return metrics.fitness >= threshold


@dataclass
class EngineConfig:
    arm: str = "rsi"
    generations: int = 2
    candidates_per_seed: int = 2
    max_repairs: int = 1
    adaptive_candidates: bool = True
    adaptive_threshold: float = 0.55
    seed: int = 42
    resume: bool = False
    strict_network_check: bool = True
    lineage_workers: int = 1
    model_workers: int = 1


def _write_fallback_copy(parent: HarborTaskDir, dest_root: Path) -> HarborTaskDir:
    dest = dest_root / parent.path.name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(parent.path, dest)
    meta_path = dest / "rsi_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else dict(parent.rsi_meta)
    meta["fallback"] = True
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return load_task_dir(dest)


def _restore_operator_rng(
    rng: random.Random,
    checkpoint: dict[str, Any],
    config: EngineConfig,
    playbook: HarborPlaybook,
    telemetry: list[dict[str, Any]],
) -> None:
    saved_state = checkpoint.get("operator_rng_state")
    if saved_state is not None:
        version, state, gaussian = saved_state
        rng.setstate((version, tuple(state), gaussian))
    elif config.arm == "best_of_n":
        for row in telemetry:
            playbook.sample_operator(row["domain"], rng, uniform=True)
    elif config.arm != "perturbation":
        # Older checkpoints contain the number of slots drawn. Weighted choices
        # consume one random() call per slot, including candidates the gate rejected.
        slots = checkpoint.get("summary", {}).get("candidates_evaluated", len(telemetry))
        for _ in range(slots):
            rng.random()


def _map_lineages(work, tasks, workers):
    if workers == 1:
        return [work(task) for task in tasks]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(work, tasks))


def run_evolution(
    dataset_dir: Path,
    outdir: Path,
    backend: ExecutionBackend,
    evolver: BaseEvolver,
    ladder: list[LadderModel],
    config: EngineConfig,
    meta_evolver: BaseMetaEvolver | None = None,
    playbook: HarborPlaybook | None = None,
    agent_runner: AgentRunnerFn | None = None,
    held_out_ladder: list[LadderModel] | None = None,
) -> dict[str, Any]:
    """Execute one full multi-generation evolution run for any of the 5 supported arms."""
    if config.arm not in SUPPORTED_ARMS:
        raise ValueError(f"Unsupported arm {config.arm!r}; expected one of {SUPPORTED_ARMS}")
    weak_models = {m.model_id for m in ladder if m.tier == "weak"}
    strong_models = {m.model_id for m in ladder if m.tier == "strong"}
    if not weak_models or not strong_models:
        raise ValueError("Ladder must contain at least one 'weak' and one 'strong' model")
    if weak_models & strong_models:
        raise ValueError(f"Weak and strong tiers must be disjoint; overlap={sorted(weak_models & strong_models)}")

    outdir = Path(outdir)
    g0_eval_path = outdir / "g0_eval.json"
    telemetry_path = outdir / "telemetry.jsonl"

    if not config.resume and (g0_eval_path.is_file() or telemetry_path.is_file()):
        raise FileExistsError(
            f"Output directory {outdir} already contains run artifacts. "
            "Pass --resume to continue from checkpoints or choose a fresh --outdir."
        )

    outdir.mkdir(parents=True, exist_ok=True)
    playbooks_dir = outdir / "playbooks"
    rng = random.Random(config.seed)

    g0_tasks = discover_tasks(dataset_dir)
    if not g0_tasks:
        raise ValueError(f"No Harbor tasks discovered in {dataset_dir}")

    domains = sorted({t.domain for t in g0_tasks})
    active_playbook = playbook or build_default_playbook(domains)
    pb0_path = playbooks_dir / "playbook_g0.json"
    if config.resume and pb0_path.is_file():
        active_playbook = HarborPlaybook.load(pb0_path)
    else:
        active_playbook.save(pb0_path)

    meta = meta_evolver or TelemetryHeuristicMetaEvolver()
    ladder_dicts = [m.to_dict() for m in ladder]
    saved_telemetry = []
    if config.resume and telemetry_path.is_file():
        saved_telemetry = [
            json.loads(line) for line in telemetry_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]

    g0_dir = outdir / "g0_selected"
    if config.resume and g0_eval_path.is_file() and g0_dir.is_dir():
        g0_saved = json.loads(g0_eval_path.read_text(encoding="utf-8"))
        if g0_saved.get("ladder") != ladder_dicts:
            raise ValueError("Cannot --resume: saved G0 ladder does not match current ladder")
        saved_seeds = [r["seed_id"] for r in g0_saved["tasks"]]
        if saved_seeds != [t.seed_id for t in g0_tasks]:
            raise ValueError("Cannot --resume: saved G0 seeds do not match input dataset")
        g0_eval_records = g0_saved["tasks"]
        current_tasks = [load_task_dir(g0_dir / r["task_id"]) for r in g0_eval_records]
    else:
        g0_dir.mkdir(parents=True, exist_ok=True)
        def score_seed(t):
            dest = g0_dir / t.path.name
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(t.path, dest)
            loaded = load_task_dir(dest)
            evals = evaluate_task_on_ladder(
                loaded.path, ladder, backend, agent_runner, workers=config.model_workers,
            )
            metrics = compute_ladder_metrics(evals, novelty=0.0)
            return loaded, {
                "task_id": loaded.task_id,
                "seed_id": loaded.seed_id,
                "domain": loaded.domain,
                "generation": 0,
                "arm": "seed",
                "fallback": False,
                "evals": evals,
                "metrics": metrics.to_dict() if metrics else None,
            }

        scored_seeds = _map_lineages(score_seed, g0_tasks, config.lineage_workers)
        current_tasks = [task for task, _ in scored_seeds]
        g0_eval_records = [row for _, row in scored_seeds]
        write_dataset_inventory(g0_dir, f"{config.arm}_g0", [t.path for t in current_tasks])
        g0_eval_path.write_text(
            json.dumps(
                {"generation": 0, "arm": config.arm, "ladder": ladder_dicts, "tasks": g0_eval_records},
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    summary: dict[str, Any] = {
        "arm": config.arm,
        "seed": config.seed,
        "generations": config.generations,
        "ladder": ladder_dicts,
        "by_generation": {
            "g0": _summarize_gen_records(g0_eval_records),
        },
    }

    for gen in range(1, config.generations + 1):
        gen_eval_path = outdir / f"g{gen}_eval.json"
        sel_root = outdir / f"g{gen}_selected"

        # Resume completed generation directly from checkpoint!
        if config.resume and gen_eval_path.is_file() and sel_root.is_dir():
            saved_gen = json.loads(gen_eval_path.read_text(encoding="utf-8"))
            gen_selected_records = saved_gen["tasks"]
            current_tasks = [load_task_dir(sel_root / r["task_id"]) for r in gen_selected_records]
            summary["by_generation"][f"g{gen}"] = saved_gen.get("summary") or _summarize_gen_records(gen_selected_records)
            completed_rows = [row for row in saved_telemetry if row["generation"] == gen]
            _restore_operator_rng(rng, saved_gen, config, active_playbook, completed_rows)
            pb_gen_path = playbooks_dir / f"playbook_g{gen}.json"
            if config.arm == "rsi":
                diff_path = playbooks_dir / f"meta_diff_g{gen}.md"
                if pb_gen_path.is_file():
                    next_playbook = HarborPlaybook.load(pb_gen_path)
                    if not diff_path.is_file():
                        diff_path.write_text(_render_playbook_diff(active_playbook, next_playbook), encoding="utf-8")
                    active_playbook = next_playbook
                else:
                    active_playbook, diff_md = meta.update_playbook(active_playbook, completed_rows, gen)
                    active_playbook.save(pb_gen_path)
                    diff_path.write_text(diff_md, encoding="utf-8")
            continue

        if config.resume and any(row["generation"] >= gen for row in saved_telemetry):
            saved_telemetry = [row for row in saved_telemetry if row["generation"] < gen]
            temporary = telemetry_path.with_suffix(".tmp")
            temporary.write_text("".join(json.dumps(row) + "\n" for row in saved_telemetry), encoding="utf-8")
            temporary.replace(telemetry_path)

        cand_root = outdir / f"g{gen}_candidates"
        if cand_root.exists():
            shutil.rmtree(cand_root)
        if sel_root.exists():
            shutil.rmtree(sel_root)
        cand_root.mkdir(parents=True, exist_ok=True)
        sel_root.mkdir(parents=True, exist_ok=True)

        telemetry_lock = Lock()

        def evolve_lineage(parent):
            records = []
            # A paired stream per lineage makes early stops independent of thread
            # order and gives both arms the same random draws for the same slots.
            operator_rng = (
                rng if config.lineage_workers == 1
                else random.Random(f"{config.seed}:{gen}:{parent.seed_id}")
            )
            best_cand_dir: Path | None = None
            best_evals: list[dict[str, Any]] | None = None
            best_metrics: TaskMetrics | None = None
            best_operator = ""

            for c_idx in range(1, config.candidates_per_seed + 1):
                if config.arm == "perturbation":
                    operator = active_playbook.domains[parent.domain].operators[0]
                elif config.arm == "best_of_n":
                    operator = active_playbook.sample_operator(parent.domain, operator_rng, uniform=True)
                else:
                    operator = active_playbook.sample_operator(parent.domain, operator_rng, uniform=False)

                repair_feedback = ""
                gate_report: HarborGateReport | None = None
                cand_dir: Path | None = None

                for _attempt in range(config.max_repairs + 1):
                    try:
                        spec = evolver.evolve(
                            parent=parent,
                            operator=operator,
                            playbook=active_playbook,
                            generation=gen,
                            arm=config.arm,
                            candidate_idx=c_idx,
                            repair_feedback=repair_feedback,
                        )
                        cand_dir = materialize_task(spec, cand_root, overwrite=True)
                    except (AttributeError, TypeError) as exc:
                        # Infrastructure/API contract bugs must fail loudly rather than silently fallback!
                        raise RuntimeError(f"Evolver infrastructure error: {exc}") from exc
                    except (ValueError, KeyError, LLMError) as exc:
                        gate_report = HarborGateReport(
                            passed=False,
                            gate_mode="naive" if config.arm == "naive" else "coupled",
                            failed_stage="evolver_schema",
                            details=str(exc),
                            checks={"schema_structure": False},
                        )
                        repair_feedback = f"Schema/generation error: {exc}"
                        continue

                    if config.arm == "naive":
                        gate_report = run_naive_gate(cand_dir, backend)
                    else:
                        gate_report = run_coupled_gate(
                            cand_dir,
                            backend,
                            parent_task_dir=parent.path,
                            require_determinism_repeat=True,
                            strict_network_check=config.strict_network_check,
                        )
                    if gate_report.passed:
                        break
                    repair_feedback = f"Failed stage `{gate_report.failed_stage}`: {gate_report.details}"

                assert gate_report is not None
                shadow_coupled_passed: bool | None = None
                shadow_failed_stage = ""
                if config.arm == "naive" and gate_report.passed and cand_dir is not None:
                    # Shadow coupled-gate audit: measures Goodhart Cascade rate WITHOUT blocking naive selection.
                    shadow = run_coupled_gate(
                        cand_dir,
                        backend,
                        parent_task_dir=parent.path,
                        require_determinism_repeat=True,
                        strict_network_check=config.strict_network_check,
                    )
                    shadow_coupled_passed = shadow.passed
                    shadow_failed_stage = shadow.failed_stage

                evals = None
                metrics = None
                if gate_report.passed and cand_dir is not None:
                    loaded_cand = load_task_dir(cand_dir)
                    evals = evaluate_task_on_ladder(
                        loaded_cand.path, ladder, backend, agent_runner, workers=config.model_workers,
                    )
                    nov = prompt_novelty(parent.instruction, loaded_cand.instruction)
                    metrics = compute_ladder_metrics(evals, novelty=nov)

                    if metrics is not None and (best_metrics is None or metrics.fitness > best_metrics.fitness):
                        best_cand_dir = cand_dir
                        best_evals = evals
                        best_metrics = metrics
                        best_operator = operator.name

                rec = {
                    "generation": gen,
                    "arm": config.arm,
                    "seed_id": parent.seed_id,
                    "parent_id": parent.task_id,
                    "domain": parent.domain,
                    "candidate_idx": c_idx,
                    "operator": operator.name,
                    "gate_mode": gate_report.gate_mode,
                    "gate_passed": gate_report.passed,
                    "failed_stage": gate_report.failed_stage,
                    "gate_details": gate_report.details,
                    "shadow_coupled_passed": shadow_coupled_passed,
                    "shadow_failed_stage": shadow_failed_stage,
                    "metrics": metrics.to_dict() if metrics else None,
                }
                records.append(rec)
                with telemetry_lock, telemetry_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

                if (
                    config.adaptive_candidates
                    and config.arm != "best_of_n"
                    and _should_early_stop(metrics, config.adaptive_threshold)
                ):
                    break

            if best_cand_dir is not None and best_evals is not None and best_metrics is not None:
                selected_dest = sel_root / best_cand_dir.name
                if selected_dest.exists():
                    shutil.rmtree(selected_dest)
                shutil.copytree(best_cand_dir, selected_dest)
                sel_task = load_task_dir(selected_dest)
                fallback = False
            else:
                sel_task = _write_fallback_copy(parent, sel_root)
                best_evals = evaluate_task_on_ladder(
                    sel_task.path, ladder, backend, agent_runner, workers=config.model_workers,
                )
                best_metrics = compute_ladder_metrics(best_evals, novelty=0.0)
                best_operator = "fallback"
                fallback = True

            return sel_task, records, {
                "task_id": sel_task.task_id,
                "seed_id": sel_task.seed_id,
                "domain": sel_task.domain,
                "generation": gen,
                "arm": config.arm,
                "operator_used": best_operator,
                "fallback": fallback,
                "evals": best_evals,
                "metrics": best_metrics.to_dict() if best_metrics else None,
            }

        lineages = _map_lineages(evolve_lineage, current_tasks, config.lineage_workers)
        next_tasks = [task for task, _, _ in lineages]
        gen_selected_records = [row for _, _, row in lineages]
        gen_telemetry = [row for _, rows, _ in lineages for row in rows]
        if config.lineage_workers > 1:
            # Reorder the live log before committing the generation so the
            # Meta-Evolver also sees a stable ordering when resumed.
            temporary = telemetry_path.with_suffix(".tmp")
            complete_rows = saved_telemetry + gen_telemetry
            temporary.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in complete_rows),
                encoding="utf-8",
            )
            temporary.replace(telemetry_path)
            saved_telemetry = complete_rows

        write_dataset_inventory(sel_root, f"{config.arm}_g{gen}", [t.path for t in next_tasks])
        gen_summary = {
            **_summarize_gen_records(gen_selected_records),
            "candidates_evaluated": len(gen_telemetry),
            "gate_yield": round(mean(1.0 if r["gate_passed"] else 0.0 for r in gen_telemetry), 4)
            if gen_telemetry
            else 0.0,
        }
        shadow_checked = [r for r in gen_telemetry if r["shadow_coupled_passed"] is not None]
        if shadow_checked:
            gen_summary["goodhart_cascade_rate"] = round(
                mean(0.0 if r["shadow_coupled_passed"] else 1.0 for r in shadow_checked), 4
            )
        gen_eval_path.write_text(
            json.dumps(
                {"generation": gen, "arm": config.arm, "summary": gen_summary, "tasks": gen_selected_records,
                 "operator_rng_state": rng.getstate()},
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        summary["by_generation"][f"g{gen}"] = gen_summary

        # Outer-loop Meta-Evolver updates Playbook after every generation for the `rsi` arm
        # (ensuring `--resume` with larger `--generations` immediately picks up playbook_g{gen}.json!).
        if config.arm == "rsi":
            active_playbook, diff_md = meta.update_playbook(active_playbook, gen_telemetry, gen)
            active_playbook.save(playbooks_dir / f"playbook_g{gen}.json")
            (playbooks_dir / f"meta_diff_g{gen}.md").write_text(diff_md, encoding="utf-8")

        current_tasks = next_tasks

    # Optional clean held-out cross-family evaluation on final generation (eliminates winner's curse)
    if held_out_ladder:
        held_out_records = []
        for task in current_tasks:
            evals = evaluate_task_on_ladder(
                task.path, held_out_ladder, backend, agent_runner, workers=config.model_workers,
            )
            held_out_records.append({
                "task_id": task.task_id,
                "seed_id": task.seed_id,
                "domain": task.domain,
                "fallback": task.fallback,
                "evals": evals,
            })
        (outdir / f"g{config.generations}_held_out.json").write_text(
            json.dumps({"generation": config.generations, "arm": config.arm, "tasks": held_out_records}, indent=2) + "\n",
            encoding="utf-8",
        )
        per_model = {}
        for lm in held_out_ladder:
            vals = [
                e["passed"]
                for r in held_out_records
                for e in r["evals"]
                if e["model"] == lm.model_id and not e["error"]
            ]
            per_model[lm.model_id] = round(mean(vals), 4) if vals else None
        summary["held_out_final_pass_rate"] = per_model

    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _summarize_gen_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r["metrics"] for r in records if r.get("metrics")]
    fallbacks = sum(1 for r in records if r.get("fallback"))
    evolved_rate = round(1.0 - fallbacks / len(records), 4) if records else 0.0
    if not scored:
        return {
            "tasks": len(records),
            "scored": 0,
            "fallbacks": fallbacks,
            "evolution_success_rate": evolved_rate,
            "mean_fitness": None,
            "mean_slope": None,
            "saturation_rate": None,
        }
    return {
        "tasks": len(records),
        "scored": len(scored),
        "fallbacks": fallbacks,
        "evolution_success_rate": evolved_rate,
        "mean_fitness": round(mean(m["fitness"] for m in scored), 4),
        "mean_slope": round(mean(m["slope"] for m in scored), 4),
        "saturation_rate": round(mean(1.0 if m["saturated"] else 0.0 for m in scored), 4),
    }
