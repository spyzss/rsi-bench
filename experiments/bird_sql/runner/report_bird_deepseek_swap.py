"""Verify the DeepSeek author swap and compare with the matched 120k pilot."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from docker_gate_probe import DockerFixtureBackend
from plot_saturation_curve import MODELS as STYLES, plt, PercentFormatter
from rsi_harbor.gate import run_coupled_gate
from rsi_harbor.psychometrics import kendall_tau, spearman_rho


NAMES = {"qwen": "Qwen3.8-Flash-Next", "deepseek": "DeepSeek V4.1 Flash 1017", "codex": "GPT-6.2-Sol"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate(run, reference):
    arm = run / "rsi"
    plan = read(run / "plan.json")
    original = read(reference / "plan.json")
    assert plan["seed_ids"] == original["seed_ids"] and len(plan["seed_ids"]) == 8
    assert plan["api_output_tokens"] == original["api_output_tokens"] == 120000
    assert plan["author"] == plan["meta"] == plan["deepseek"]
    assert (arm / "g0_eval.json").read_bytes() == (reference / "rsi/g0_eval.json").read_bytes()
    for row in map(json.loads, (arm / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()):
        if row["gate_passed"] and row["metrics"] is None:
            raise ValueError(f"Unscored admitted candidate {row['seed_id']} G{row['generation']}")
    for g in range(4):
        evals = read(arm / f"g{g}_eval.json")["tasks"]
        assert [item["seed_id"] for item in evals] == plan["seed_ids"]
        for item in evals:
            trials = item["evals"]
            assert sorted(trial["model"] for trial in trials) == sorted(NAMES)
            assert all(not trial["error"] for trial in trials)
        if g:
            assert (arm / "playbooks" / f"playbook_g{g}.json").is_file()
            assert (arm / "playbooks" / f"meta_diff_g{g}.md").is_file()
    parent = {item["seed_id"]: item["task_id"] for item in read(arm / "g2_eval.json")["tasks"]}
    selected = read(arm / "g3_eval.json")["tasks"]
    backend = DockerFixtureBackend(run / "final-replay", plan["image"])

    def check(item):
        task = arm / "g3_selected" / item["task_id"]
        previous = None if item["fallback"] else arm / "g2_selected" / parent[item["seed_id"]]
        return {"seed_id": item["seed_id"], "task_id": item["task_id"], "fallback": item["fallback"],
                **run_coupled_gate(task, backend, parent_task_dir=previous).to_dict()}

    with ThreadPoolExecutor(max_workers=4) as workers:
        receipts = list(workers.map(check, selected))
    (run / "final-gate-replay.json").write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
    passed = sum(row["passed"] for row in receipts)
    if passed != 8:
        raise RuntimeError(f"Final Docker replay passed {passed}/8")
    print("Matched G0 and replayed 8/8 final Docker gates.", flush=True)


def draw(run, series):
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "text.color": "#173047", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.965, bottom=.26, top=.77, wspace=.20)
    fig.text(.09, .91, "BIRD-SQL accuracy by evolver family", fontsize=22, fontweight="bold")
    fig.text(.09, .85, "Adaptive playbooks  ·  Shared 120k G0  ·  Eight seed lineages", color="#4c657b")
    for ax, (author, rows) in zip(axes, series.items()):
        for model, style in STYLES.items():
            rates = [row["counts"][model].get("pass", 0) / 8 for row in rows]
            ax.plot(range(4), rates, label=NAMES[model], linewidth=2.4, markersize=6, **style)
        ax.set(title=author, xlim=(-.15, 3.15), ylim=(-.04, 1.04),
               xticks=range(4), xticklabels=[f"G{g}" for g in range(4)], xlabel="RSI generation")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d7e2eb")
        ax.tick_params(axis="both", length=0, pad=7)
        ax.spines[["left", "top", "right", "bottom"]].set_visible(False)
    axes[0].set_ylabel("Task accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.52, .085), frameon=False, ncol=3)
    for suffix in ("png", "pdf"):
        fig.savefig(run / f"author-comparison.{suffix}", dpi=240, facecolor="white")
    plt.close(fig)


def report(run, series):
    scores = [[row[-1]["counts"][model].get("pass", 0) for model in NAMES] for row in series.values()]
    tau, rho = kendall_tau(*scores), spearman_rho(*scores)
    protocol = read(run / "meta-protocol.json")
    (run / "comparison.json").write_text(json.dumps({
        "adaptive_arms": series, "meta_protocol": protocol,
        "g3_in_loop_rank_agreement": {"kendall_tau_b": tau, "spearman_rho": rho},
    }, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# DeepSeek cross-family evolver swap", "",
        "The two adaptive arms share the same eight G0 seeds and locked 120k checkpoint. "
        "The solver ladder, per-seed operator sampling, candidate limit and Docker verifier match. "
        "Qwen and DeepSeek solvers use 120,000 output tokens and GPT-6.2-Sol uses its CLI limit.", "",
        "DeepSeek V4.1 Flash 1017 authors tasks and updates the playbook using text-only API calls "
        "with a 120,000-token output allowance. It uses high reasoning for authoring. "
        f"The completed playbook updates used reasoning effort `{protocol['reasoning_effort']}`. "
        "The Codex reference had Python scratch tools available to its author. "
        "The swap uses the Qwen deployment that remained available after the earlier pilot. "
        "Both authors participate as solvers in the same ladder.", "",
        "| Evolver and meta-evolver | Generation | Qwen | DeepSeek | GPT-6.2-Sol | Gate yield | Mean fitness | Clean slope | Saturation | Carried parents |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for author, rows in series.items():
        for row in rows:
            counts = " | ".join(f"{row['counts'][m].get('pass', 0)}/8" for m in NAMES)
            yield_cell = "—" if row['generation'] == 0 else f"{row['gate_yield']:.1%}"
            lines.append(f"| {author} | G{row['generation']} | {counts} | {yield_cell} | "
                         f"{row['mean_fitness']:.4f} | {row['mean_slope']:.4f} | "
                         f"{row['saturation_rate']:.1%} | {row['fallbacks']}/8 |")
    ref, swap = [rows[-1] for rows in series.values()]
    lines += [
        "",
        f"The G3 clean-slope difference (DeepSeek author minus Codex author) is {swap['mean_slope'] - ref['mean_slope']:+.4f}.",
        f"G3 in-loop rank agreement across the three solvers gives Kendall tau-b {tau} and Spearman rho {rho}. ",
        "An independent held-out panel was outside this run. All eight DeepSeek G3 selections passed Docker gate replay.",
        "",
        "## DeepSeek API receipts",
        "",
        "| Role | Completed requests | Output-limit finishes | Deployments |",
        "| --- | ---: | ---: | --- |",
    ]
    roles = [("Author", "author"), ("Meta-evolver, high reasoning", "meta"),
             ("Qwen solver", "spool"), ("DeepSeek solver", "spool")]
    if protocol["reasoning_effort"] == "none":
        roles.insert(2, ("Meta-evolver, direct output", protocol["inference_directory"]))
    for label, folder in roles:
        records = [read(p) for p in sorted((run / folder / "inference").glob("*.json"))]
        if label in ("Qwen solver", "DeepSeek solver"):
            records = [row for row in records if row["model_role"] == label.split()[0].lower()]
        routes = Counter(row["deployment"] for row in records)
        stops = sum(row["finish_reason"] == "length" for row in records)
        detail = ", ".join(f"{route} ({count})" for route, count in sorted(routes.items()))
        lines.append(f"| {label} | {len(records)} | {stops} | {detail} |")
    if (run / "recovery-g1-meta" / "exit-code").is_file():
        lines += ["", "The initial G1 meta-evolver attempts exhausted the full output cap twice without "
                  "a playbook JSON. Recovery resumed the scored G1 checkpoint and used direct output for "
                  "all three playbook updates, keeping the same DeepSeek model, prompts and output cap."]
    cap_check = run / "author-200k-preflight.json"
    if cap_check.is_file():
        cap = read(cap_check)
        accepted = sum(item["accepted"] for item in cap["deployments"])
        retries = sum(read(path).get("requested_max_tokens") == cap["requested_max_tokens"]
                      for path in (run / "author" / "inference").glob("*.json"))
        lines += ["", f"An author-only {cap['requested_max_tokens']:,}-token retry was available on "
                  f"{accepted}/{len(cap['deployments'])} deployments after a 120,000-token length stop. "
                  f"The author receipts contain {retries} such retries."]
    diffs = " · ".join(f"[G{g} playbook diff](rsi/playbooks/meta_diff_g{g}.md)" for g in range(1, 4))
    lines += ["", "Solver receipt counts include cached G0 responses and rejected candidates.", "",
              "[Final gate receipts](final-gate-replay.json) · [Plot](author-comparison.png) · [Comparison JSON](comparison.json)",
              "", diffs, ""]
    (run / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    validate(args.run, args.reference)
    series = {
        "Codex authors": read(args.reference / "results.json")["comparison"]["rsi"],
        "DeepSeek authors": read(args.run / "results.json")["comparison"]["rsi"],
    }
    draw(args.run, series)
    report(args.run, series)


if __name__ == "__main__":
    main()
