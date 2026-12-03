"""Render the BIRD accuracy curve from the matched run's results.json."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


MODELS = {
    "qwen": {"color": "#0072B2", "marker": "o", "linestyle": "--"},
    "deepseek": {"color": "#008270", "marker": "D", "linestyle": "-"},
    "codex": {"color": "#9A6100", "marker": "X", "linestyle": "-."},
}


def plot(data, arm, target):
    plan = data["plan"]
    rows = data["comparison"][arm]
    generations = [row["generation"] for row in rows]
    if generations != list(range(plan["generations"] + 1)):
        raise ValueError("The run must contain every generation in its plan.")
    label = "Adaptive playbook" if arm == "rsi" else "Frozen playbook"
    codex = "gpt-6.2-sol"
    if plan.get("codex_in_ladder"):
        codex += " (tool-free, in-loop)"
    elif plan["author"] == "gpt-6.2-sol":
        codex += " (author-model readout)"
    deepseek_fleet = data.get("deployments", {}).get("deepseek", [])
    mixed_deployments = plan.get("g0_source") or len({row["model"] for row in deepseek_fleet}) > 1
    deepseek = plan["deepseek"].removesuffix("-h20") if mixed_deployments else plan["deepseek"]
    names = {"qwen": plan["qwen"], "deepseek": deepseek, "codex": codex}
    expected = len(plan["seed_ids"])
    attempts = {"qwen": expected * plan["replicates_per_model"],
                "deepseek": expected * plan["replicates_per_model"], "codex": expected}
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "text.color": "#173047",
        "axes.labelcolor": "#173047", "xtick.color": "#173047", "ytick.color": "#173047",
        "pdf.fonttype": 42, "savefig.dpi": 300,
    })
    fig, ax = plt.subplots(figsize=(9.6, 5.25))
    fig.subplots_adjust(left=.115, right=.95, top=.765, bottom=.245)
    fig.text(.115, .925, "BIRD-SQL saturation-to-separation curve",
             fontsize=23, fontweight="bold")
    backend = {"harbor-cli": "Harbor Docker", "docker-sql": "containerized SQL"}.get(
        plan.get("backend"), "local-backend pilot",
    )
    api_budget = plan.get("api_output_tokens")
    baseline_budget = plan.get("g0_api_output_tokens", api_budget)
    if baseline_budget != api_budget:
        budget_label = f"  ·  API tokens {baseline_budget:,} at G0, {api_budget:,} from G1"
    else:
        budget_label = f"  ·  {api_budget:,} API tokens" if api_budget else ""
    fig.text(.115, .855, f"{label}  ·  {expected} seed lineages  ·  {backend}{budget_label}",
             color="#4c657b", fontsize=11)
    for name, style in MODELS.items():
        rates = []
        for row in rows:
            counts = row["counts"][name]
            total = sum(counts.values())
            if total != attempts[name]:
                raise ValueError(f"G{row['generation']} {name}: expected {attempts[name]} trials, got {total}")
            rates.append(counts.get("pass", 0) / total)
        ax.plot(generations, rates, label=names[name], linewidth=2.6, markersize=7, **style)

    ax.set(xlim=(-.17, generations[-1] + .17), ylim=(-.035, 1.035), ylabel="Task accuracy",
           xlabel="RSI generation", xticks=generations, xticklabels=[f"G{g}" for g in generations])
    ax.set_yticks([0, .2, .4, .6, .8, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(axis="both", length=0, pad=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d7e2eb", linewidth=1)
    ax.spines[["left", "top", "right", "bottom"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.205), ncol=3,
              frameon=False, fontsize=9, handlelength=2.65, columnspacing=1.25)
    fig.text(.115, .045,
             f"Each generation includes {attempts['qwen']} attempts per API model and {attempts['codex']} for Codex. "
             f"At G{generations[-1]}, {rows[-1]['fallbacks']}/{expected} lineages retained their parent.",
             color="#4c657b", fontsize=8.8)
    for extension in ("png", "pdf"):
        fig.savefig(target.with_suffix(f".{extension}"), facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output path without extension")
    parser.add_argument("--arm", choices=("rsi", "static"), default="rsi")
    args = parser.parse_args()
    plot(json.loads(args.results.read_text(encoding="utf-8")), args.arm, args.out)


if __name__ == "__main__":
    main()
