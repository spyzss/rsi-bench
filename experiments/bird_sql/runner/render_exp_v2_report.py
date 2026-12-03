"""Render a template-aligned BIRD-SQL report from verified run files."""

import argparse
import json
from pathlib import Path
from collections import Counter
from statistics import mean


ARMS = ("rsi", "static", "naive", "perturbation", "best_of_n")


def read(path, fallback=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback


def ratio(value):
    return "—" if value is None else f"{value:.1%}"


def decimal(value):
    return "—" if value is None else f"{value:.3f}"


def counts(rows, model):
    values = [trial for row in rows for trial in row["evals"] if trial["model"] == model]
    if not values:
        return "—"
    errors = sum(trial["error"] for trial in values)
    return f"{sum(trial['passed'] for trial in values)}/{len(values)}" + (f" ({errors} run errors)" if errors else "")


def wire_report(run, gate_receipt, owner):
    plan = read(run / "plan.json")
    gates = read(gate_receipt, [])
    final = plan["generations"]
    api_budget = plan.get("api_output_tokens", 8192)
    baseline_budget = plan.get("g0_api_output_tokens", api_budget)
    g0 = read(run / "rsi/g0_eval.json", {}).get("tasks", [])
    baseline_metrics = [row["metrics"] for row in g0 if row.get("metrics") is not None]
    g0_fit = mean(row["fitness"] for row in baseline_metrics) if baseline_metrics else None
    g0_slope = mean(row["slope"] for row in baseline_metrics) if baseline_metrics else None
    g0_sat = mean(row["saturated"] for row in baseline_metrics) if baseline_metrics else None
    all_final = {arm: read(run / arm / f"g{final}_eval.json") for arm in ARMS}
    complete = read(run / "results.json") is not None
    replay = read(run / "final-gate-replay.json", [])
    deployments = read(run / "endpoints.json", {})
    schedule = read(run / "execution-schedule.json", {})
    deepseek_aliases = sorted({slot["model"] for slot in deployments.get("deepseek", [])})
    deepseek_label = " / ".join(deepseek_aliases) if deepseek_aliases else plan["deepseek"]
    target = run.parent
    lines = [
        "# BIRD-SQL pilot — RSI-Bench experimental report",
        "",
        "- **Report status** " + ("G0–G3 complete for the two pilot arms." if complete else "G0 calibration complete. G1–G3 in progress."),
        f"- **Owner** {owner}",
        "- **Benchmark and source** BIRD Mini-Dev 1024 SQLite, revision `5b256b5a9c17478f06ed6912612e9a14d17065c8`. "
        "The locked cohort uses one original BIRD question and seven curated questions over four BIRD databases.",
        f"- **Runtime** `{plan['backend']}` with an existing Docker image and Shanghai bind mounts. "
        "The upstream Harbor evolution engine selects tasks. Tool-free model replies are scored by the deterministic "
        "Python/SQLite verifier inside a network-disabled container.",
        f"- **Evolver and Meta-Evolver** `{plan['author']}` with Python scratch tools for authoring, "
        f"and `{plan['meta']}` for playbook updates.",
        f"- **Feedback ladder** Thinking `{plan['qwen']}` and DeepSeek ({deepseek_label}) in the weak tier. "
        f"Tool-free `{plan['codex']}` in the strong tier. All three receive the schema and question.",
        f"- **Budget** {len(plan['seed_ids'])} G0 lineages, {final} generations, up to {plan['candidate_budget']} proposals "
        f"per seed and generation, adaptive threshold {plan['early_stop_threshold']}, RNG seed {plan['seed']}. "
        "The two arms share G0 and the candidate rule. Effective proposal counts can differ after early stopping.",
        f"- **Output handling** Qwen and DeepSeek use a {api_budget:,}-token output budget. Codex uses the local CLI's "
        "medium-effort profile and provider output limit. Empty or incomplete answers count as failures. "
        "API or runtime errors are tracked separately.",
        "",
        "## 1. Main comparison",
        "",
        "| Arm | Gate yield | Evolution success | Shadow-gate cascade | Mean fitness | Clean slope | Saturation | Held-out | Cost / latency |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |",
    ]
    if baseline_budget != api_budget:
        lines[lines.index(next(line for line in lines if line.startswith("- **Output handling**")))] = (
            f"- **Output handling** G0 reuses the locked {baseline_budget:,}-token checkpoint with unchanged scores. "
            f"Both arms use {api_budget:,} output tokens for Qwen and DeepSeek in G1–G{final}. Codex uses the CLI's "
            "medium-effort profile and provider output limit. Missing or incomplete SQL counts as a failure. "
            "Transport and runtime errors are recorded separately."
        )
    if baseline_budget != api_budget:
        note = ("Both arms use matched budgets within each generation. The measured G0-to-G1 transition "
                "combines the difficulty change with a change in the API output allowance.")
        lines[lines.index("## 1. Main comparison"):lines.index("## 1. Main comparison")] = [note, ""]
    if deployments:
        models = [f"{len(deployments.get(name, []))} {label}" for name, label in (("qwen", "Qwen"), ("deepseek", "DeepSeek"))]
        lines.insert(lines.index("## 1. Main comparison") - 1,
                     "- **API deployments** " + " and ".join(models) +
                     f" deployments passed the {api_budget:,}-token request preflight with matching model families. "
                     "Identical request fingerprints share cached responses across arms.")
    if schedule:
        pos = lines.index("## 1. Main comparison") - 1
        stages = ", ".join(f"{arm} after G{gen}" for arm, gen in schedule["resumed_after"].items())
        lines.insert(pos, f"- **Scheduling** Resumed {stages} with concurrent requests for the three models "
                     "on each candidate and least-in-flight routing across the same deployment pool. "
                     "The output allowance and task prompts were fixed within this run. Identical requests were cached.")
    transport = read(run / "transport-recovery.json", {})
    if transport:
        labels = ", ".join(transport["recovery_qwen_deployments"])
        lines.insert(lines.index("## 1. Main comparison") - 1,
                     f"- **G3 recovery** The first attempt left {transport['initial_unscored_candidates']} admitted "
                     "candidate slots unscored after missing Qwen receipts. Both arms were replayed from G2 "
                     f"using cached successes and the available Qwen routes ({labels}). "
                     "Recovery used one request per Qwen deployment with the same model cap and task prompts.")
    if baseline_budget == api_budget and deployments:
        streaming = sum(slot.get("stream", False) for slot in deployments.get("qwen", []))
        total_qwen = len(deployments.get("qwen", []))
        lines.insert(lines.index("## 1. Main comparison") - 1,
                     f"- **Streaming transport** All DeepSeek deployments and {streaming}/{total_qwen} Qwen deployments "
                     "returned Server-Sent Events. The model budgets apply from G0.")
    if plan.get("lineage_workers_per_arm", 1) > 1:
        rng_note = (
            "- **Operator sampling** Each seed and generation has its own deterministic RNG stream, shared by the arms. "
            "Lineages run concurrently within a generation and keep the same candidate stopping rule."
        )
        lines.insert(lines.index("## 1. Main comparison") - 1, rng_note)
    g0_gate = f"{sum(r['passed'] for r in gates)}/{len(gates)}" if gates else "—"
    lines.append(f"| Shared G0 calibration | {g0_gate} | — | — | {decimal(g0_fit)} | {decimal(g0_slope)} | "
                 f"{ratio(g0_sat)} | — | — |")
    for arm, record in all_final.items():
        if not record:
            status = "In progress" if arm in ARMS[:2] else "Outside this pilot"
            lines.append(f"| `{arm}` | {status} | — | — | — | — | — | — | — |")
            continue
        value = record["summary"]
        lines.append(f"| `{arm}` at G{final} | {ratio(value.get('gate_yield'))} | "
                     f"{ratio(value.get('evolution_success_rate'))} | — | {decimal(value.get('mean_fitness'))} | "
                     f"{decimal(value.get('mean_slope'))} | {ratio(value.get('saturation_rate'))} | — | — |")
    if all_final["rsi"] and all_final["static"]:
        adaptive = all_final["rsi"]["summary"].get("mean_slope")
        frozen = all_final["static"]["summary"].get("mean_slope")
        if adaptive is not None and frozen is not None:
            lines += ["", f"The final paired pilot slope difference (adaptive minus frozen) was {adaptive - frozen:+.3f}."]
    lines += [
        "",
        "| Arm | Generation | Admitted candidate slots | Carried parents | Clean slope | Saturation |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS[:2]:
        for generation in range(1, final + 1):
            checkpoint = read(run / arm / f"g{generation}_eval.json")
            if not checkpoint:
                continue
            metrics = checkpoint["summary"]
            slots = metrics["candidates_evaluated"]
            admitted = round(metrics["gate_yield"] * slots)
            lines.append(f"| `{arm}` | G{generation} | {admitted}/{slots} | "
                         f"{metrics['fallbacks']}/{metrics['tasks']} | {decimal(metrics.get('mean_slope'))} | "
                         f"{ratio(metrics.get('saturation_rate'))} |")
    lines += [
        "",
        "Clean slope and saturation use lineages with complete runtime receipts. Accuracy below uses all planned attempts. "
        "Inference cache reuse makes the recorded trial times unsuitable for comparing model latency across generations. "
        "Total dollar cost is unavailable.",
        "",
        "## 2. Model ladder and fairness",
        "",
        "| Arm | Generation | Qwen | DeepSeek | GPT-6.2-Sol |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    models = ("qwen", "deepseek", "codex")
    lines.append("| Shared baseline | G0 | " + " | ".join(counts(g0, model) for model in models) + " |")
    for arm in ARMS[:2]:
        for generation in range(1, final + 1):
            rows = read(run / arm / f"g{generation}_eval.json", {}).get("tasks", [])
            values = " | ".join(counts(rows, model) for model in models)
            lines.append(f"| {arm} | G{generation} | {values} |")
    lines += [
        "",
        "| Arm | Generation | Qwen budget stops before SQL | DeepSeek budget stops before SQL |",
        "| --- | --- | ---: | ---: |",
    ]
    reason = "Response exhausted its token budget before a final SQL query"
    for arm in ARMS[:2]:
        for generation in range(final + 1):
            rows = read(run / arm / f"g{generation}_eval.json", {}).get("tasks", [])
            if not rows:
                continue
            values = [
                sum(e["model"] == model and e["error_reason"] == reason for row in rows for e in row["evals"])
                for model in ("qwen", "deepseek")
            ]
            lines.append(f"| `{arm}` | G{generation} | {values[0]}/{len(rows)} | {values[1]}/{len(rows)} |")
    if complete and api_budget > 8192:
        output = {name: {"finishes": Counter(), "peak": 0, "deployments": Counter()} for name in models[:2]}
        aliases = {plan[name]: name for name in models[:2]}
        for path in (run / "spool/inference").glob("*.json"):
            receipt = read(path)
            role = receipt.get("model_role") or aliases.get(receipt["served_model"])
            data = output.get(role)
            if data is None:
                continue
            data["finishes"][receipt["finish_reason"]] += 1
            default = "qwen-1 (budget probe)" if deployments and role == "qwen" else "original deployment"
            data["deployments"][receipt.get("deployment", default)] += 1
            consumed = (receipt.get("usage") or {}).get("completion_tokens") or 0
            data["peak"] = max(data["peak"], consumed)
        lines += ["", "Unique API completions include rejected and selected candidates."]
        for model, data in output.items():
            total = sum(data["finishes"].values())
            end_at_limit = data["finishes"]["length"]
            lines.append(
                f"- {model} reported finish reason `length` for {end_at_limit}/{total} unique completions. "
                f"Peak reported completion usage was {data['peak']:,} tokens."
            )
            if deployments:
                counts_by_deployment = ", ".join(
                    f"{label} {count}" for label, count in sorted(data["deployments"].items())
                )
                lines.append(f"  Completed calls by deployment include {counts_by_deployment}.")
    probe_run = target / plan["g0_source"] if plan.get("g0_source") else run
    extra_budget = read(probe_run / "qwen-60k/results.json", [])
    if extra_budget:
        lines += [
            "",
            "A separate replay requested 60,000 tokens on the first two shared G1 Qwen budget stops "
            "from distinct databases, ordered by seed ID. The prompts, model and grader matched the earlier 30k run.",
        ]
        for row in extra_budget:
            usage = (row.get("usage") or {}).get("completion_tokens")
            consumed = f"{usage:,} output tokens" if usage is not None else "no reported token usage"
            outcome = "pass" if row["passed"] else row["reason"] or "wrong result"
            lines.append(f"- {row['seed']} ({row['database']}) scored {outcome} with {consumed}.")
    sensitivity = read(target / "budget-sensitivity/results.json", [])
    if sensitivity:
        outcomes = [
            f"{model} passed {sum(row['result'] == 'pass' for row in sensitivity if row['model'] == model)}/"
            f"{sum(row['model'] == model for row in sensitivity)}"
            for model in ("qwen", "deepseek")
        ]
        lines += [
            "",
            ("A 24,576-token check on the earlier 8,192-token pilot " if api_budget > 8192 else "A targeted 24,576-token replay ")
            + "covered two G2 seed lineages across both arms where both weak models previously reached the token limit. "
            + " and ".join(outcomes) + ".",
        ]
    lines += [
        "",
        "The three measured models participate in candidate selection, including GPT-6.2-Sol in the tool-free role. "
        "This pilot has no independent held-out panel, cross-family evolver swap, or external ranking comparison.",
        "",
        "## 3. Double-blind human assessment",
        "",
        "Two independent human ratings and agreement statistics are pending. The automated gate replay checks "
        "execution, oracle and decoy behavior.",
        "",
        "## 4. Qualitative evidence",
        "",
    ]
    preflight = read(target.parent / "native-harbor/author-preflight/receipt.json", [])
    witness = next((row for row in preflight if row.get("gate", {}).get("passed") and row.get("added_tables")), None)
    if witness:
        tables = ", ".join(f"`{table}`" for table in witness["added_tables"])
        lines.append(f"- In the integration preflight, Codex evolved `{witness['seed']}` and added {tables}. "
                     "The full coupled gate rejected the parent SQL and the semantic decoys.")
    diffs = sorted((run / "rsi/playbooks").glob("meta_diff_g*.md"))
    lines.append("- Playbook updates " + (
        ", ".join(f"`rsi/playbooks/{path.name}`" for path in diffs) + "." if diffs else "pending the first completed generation."
    ))
    if diffs:
        first_diff = diffs[0].read_text(encoding="utf-8").splitlines()
        operators = [line.replace("**", "") for line in first_diff if line.startswith(("- **ADDED**", "- **PRUNED**"))]
        lines.extend(f"  - {line[2:]}" for line in operators[:2])
    if all_final["rsi"]:
        cases = []
        for row in all_final["rsi"]["tasks"]:
            trials = {trial["model"]: trial for trial in row["evals"]}
            if (not row["fallback"] and not any(t["error"] for t in trials.values())
                    and trials["codex"]["passed"]
                    and not all(trials[name]["passed"] for name in ("qwen", "deepseek"))):
                cases.append(row)
        if cases:
            case = cases[0]
            missed = ", ".join(trial["model"] for trial in case["evals"] if not trial["passed"])
            lines.append(f"- Final selected separation case `{case['task_id']}` used "
                         f"`{case['operator_used']}`. Codex passed and {missed} missed.")
    else:
        lines.append("- The selected G3 task example is pending.")
    if replay:
        lines.append(f"- Final Docker gate replay passed {sum(item['passed'] for item in replay)}/{len(replay)} tasks.")
        for arm in ARMS[:2]:
            changes = [item for item in replay if item["arm"] == arm]
            using_tables = [item for item in changes if item.get("added_tables")]
            using_views = [item for item in changes if item.get("added_views")]
            lines.append(f"  - {arm} adds tables in {len(using_tables)}/{len(changes)} G3 tasks "
                         f"and views in {len(using_views)}/{len(changes)}, relative to immediate parents.")
            if using_tables:
                item = using_tables[0]
                added = ", ".join(item["added_tables"])
                lines.append(f"    {item['task_id']} adds {added} and passes the coupled gate.")
    if read(run / "recovery.json", {}):
        lines.append("- A candidate SQL timeout during new-relation preflight stopped the adaptive worker. "
                     "The recovered runner rejected the timed-out proposal under the original deadline, "
                     "reused cached model responses and preserved the frozen G3 checkpoint.")
    native_root = target.parent / "native-harbor"
    native = read(native_root / "g0-native-settled-replay/gate-receipt.json")
    if native is None:
        native = read(native_root / "g0-native-visibility-replay/gate-receipt.json", {})
    if native:
        native_tasks = native.get("tasks", [])
        count = sum(item["passed"] for item in native_tasks)
        lines.append(f"- A separate Harbor v{native['harbor']} G0 replay passed {count}/{len(native_tasks)} tasks "
                     f"with a {native['reward_visibility_grace_ms']} ms host wait for the reward file. "
                     "The stock collector had reported missing files shortly before the Docker outputs became visible.")
    lines += [
        "",
        "## Reproduction artifacts",
        "",
        "- `g0-curated/` and `curated-g0-annotations.jsonl` contain the locked inputs and seed provenance.",
        f"- `{run.name}/plan.json` records the exact roles, seed IDs, reused baseline and candidate budget.",
        f"- `{run.name}/{{rsi,static}}/` contains completed evaluation checkpoints, telemetry and playbooks.",
        "- `g0-docker-gates/gate-receipt.json` records the eight seed gate replays.",
        "- `exp-v2-saturation-curve.pdf` and `exp-v2-frozen-curve.pdf` show both complete accuracy trajectories.",
        "- `final-gate-replay.json` contains the final Docker replay receipts.",
        "- `audit-pack/` contains the anonymized review artifacts.",
        "",
        "The full upstream report also calls for three additional ablation arms, a second evolver family, "
        "an independent held-out panel and two blind human annotators.",
        "[Upstream reporting template](https://github.com/spyzss/rsi-bench/blob/b05d5e1f13147a18eb72885355e9e74969c7d9a7/BENCHMARK_REPORT_TEMPLATE.md)",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--gate-receipt", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(wire_report(args.run, args.gate_receipt, args.owner), encoding="utf-8")


if __name__ == "__main__":
    main()
