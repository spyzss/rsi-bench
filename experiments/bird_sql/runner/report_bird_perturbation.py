"""Validate and report the 120k BIRD-SQL single-operator control."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from docker_gate_probe import DockerFixtureBackend
from plot_saturation_curve import MODELS as STYLES, PercentFormatter, plt
from rsi_harbor.gate import run_coupled_gate
from run_bird_exp_v2 import write_json
from run_bird_perturbation import ARM, read


NAMES = {"qwen": "Qwen3.8-Flash-Next", "deepseek": "DeepSeek V4.1 Flash 1017", "codex": "GPT-6.2-Sol"}
LABELS = {"rsi": "Adaptive playbook", "static": "Frozen playbook", ARM: "Fixed operator"}


def validate(run, reference):
    plan = read(run / "plan.json")
    arm = run / ARM
    assert (arm / "g0_eval.json").read_bytes() == (reference / "rsi/g0_eval.json").read_bytes()
    assert (arm / "playbooks/playbook_g0.json").read_bytes() == (
        reference / "rsi/playbooks/playbook_g0.json").read_bytes()
    assert sorted(p.name for p in (arm / "playbooks").glob("playbook_g*.json")) == ["playbook_g0.json"]
    telemetry = [json.loads(line) for line in (arm / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in telemetry:
        assert row["operator"] == plan["operator"], row
        assert not row["gate_passed"] or row["metrics"] is not None, row
    summary = read(arm / "summary.json")["by_generation"]
    selected, data = [], []
    tasks = {}
    for generation in range(4):
        checkpoint = read(arm / f"g{generation}_eval.json")
        tasks[generation] = checkpoint["tasks"]
        assert [item["seed_id"] for item in tasks[generation]] == plan["seed_ids"]
        trials = {model: Counter() for model in NAMES}
        for task in tasks[generation]:
            outcomes = {}
            assert sorted(e["model"] for e in task["evals"]) == sorted(NAMES)
            for e in task["evals"]:
                assert not e["error"], e
                status = "pass" if e["passed"] else "fail"
                truncated = "exhausted its token budget" in e["error_reason"].lower()
                trials[e["model"]][status] += 1
                outcomes[e["model"]] = {"status": status, "truncated_before_sql": truncated}
            selected.append({"arm": ARM, "generation": generation, "seed_id": task["seed_id"],
                             "task_id": task["task_id"], "fallback": task["fallback"], "outcomes": outcomes})
        data.append({"generation": generation, "counts": trials, **summary[f"g{generation}"]})
    parents = {task["seed_id"]: task["task_id"] for task in tasks[2]}
    backend = DockerFixtureBackend(run / "final-replay", plan["image"])

    def replay(item):
        task = arm / "g3_selected" / item["task_id"]
        parent = None if item["fallback"] else arm / "g2_selected" / parents[item["seed_id"]]
        return {"seed_id": item["seed_id"], "task_id": item["task_id"], "fallback": item["fallback"],
                **run_coupled_gate(task, backend, parent_task_dir=parent).to_dict()}

    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(replay, tasks[3]))
    write_json(run / "final-gate-replay.json", receipts)
    if not all(receipt["passed"] for receipt in receipts):
        raise RuntimeError("A selected G3 task failed Docker replay.")
    (run / "selected-suites.jsonl").write_text(
        "".join(json.dumps(task) + "\n" for task in selected), encoding="utf-8")
    return plan, data, selected


def draw(run, arms):
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "text.color": "#173047", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.970, bottom=.26, top=.75, wspace=.17)
    fig.text(.075, .91, "BIRD-SQL accuracy under three evolution policies", fontsize=22, fontweight="bold")
    fig.text(.075, .845, "Shared 120k G0  ·  Codex author  ·  Eight seeded lineages", color="#4c657b")
    for ax, (arm, rows) in zip(axes, arms.items(), strict=True):
        for model, style in STYLES.items():
            rate = [row["counts"][model].get("pass", 0) / 8 for row in rows]
            ax.plot(range(4), rate, label=NAMES[model], linewidth=2.3, markersize=6, **style)
        ax.set(title=LABELS[arm], xlim=(-.16, 3.16), ylim=(-.04, 1.04), xticks=range(4),
               xticklabels=[f"G{i}" for i in range(4)], xlabel="RSI generation")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d7e2eb")
        ax.tick_params(axis="both", length=0, pad=7)
        ax.spines[["left", "top", "right", "bottom"]].set_visible(False)
    axes[0].set_ylabel("Task accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.52, .07), frameon=False, ncol=3)
    for suffix in ("png", "pdf"):
        fig.savefig(run / f"perturbation-comparison.{suffix}", dpi=220, facecolor="white")
    plt.close(fig)


def report(run, control, plan, selected):
    lines = [
        "# BIRD-SQL 120k single-operator control", "",
        "This pilot reuses the exact eight G0 evaluations from the 120k Codex study. "
        "GPT-6.2-Sol with Python scratch tools authors tasks. Qwen, DeepSeek and tool-free GPT-6.2-Sol form the solver ladder. "
        "This control uses the same Docker verifier, 120k Qwen and DeepSeek allowance, and five-second SQLite deadline.", "",
        f"The upstream `perturbation` arm always uses `{plan['operator']}`, the first BIRD operator in the initial playbook. "
        "All three arms have two candidate slots per lineage with the same adaptive stopping rule. "
        "Actual proposal counts differ with early stopping. Identical request fingerprints can reuse prior completions. "
        "New Qwen calls used the deployment that remained available after the reference recovery.", "",
        "| Arm | Generation | Qwen | DeepSeek | GPT-6.2-Sol | Clean slope | Gate yield | Carried parents |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, rows in control.items():
        for row in rows:
            outcomes = " | ".join(f"{row['counts'][m].get('pass', 0)}/8" for m in NAMES)
            proposed = row.get("candidates_evaluated", 0)
            gate = f"{round(proposed * row['gate_yield'])}/{proposed}" if proposed else "—"
            lines.append(f"| {arm} | G{row['generation']} | {outcomes} | {row['mean_slope']:.1%} | {gate} | {row['fallbacks']}/8 |")
    costs = {m: sum(row["generation"] == 3 and row["outcomes"][m]["truncated_before_sql"]
                    for row in selected) for m in NAMES}
    lines += ["", f"G3 truncations before a complete SQL query in the single-operator arm were "
              f"{costs['qwen']}/8 for Qwen and {costs['deepseek']}/8 for DeepSeek. "
              "All eight final selections passed Docker gate replay.", "",
              "[G0–G3 comparison](perturbation-comparison.png) · [Per-task results](selected-suites.jsonl) "
              "· [Gate receipts](final-gate-replay.json) · [Comparison data](results.json)", ""]
    (run / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    args = parser.parse_args()
    plan, results, selected = validate(args.run, args.reference)
    arms = {**read(args.reference / "results.json")["comparison"], ARM: results}
    write_json(args.run / "results.json", {"plan": plan, "comparison": arms})
    draw(args.run, arms)
    report(args.run, arms, plan, selected)
