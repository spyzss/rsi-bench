# DeepSeek cross-family evolver swap

The two adaptive arms share the same eight G0 seeds and locked 120k checkpoint. The solver ladder, per-seed operator sampling, candidate limit and Docker verifier match. Qwen and DeepSeek solvers use 120,000 output tokens and GPT-6.2-Sol uses its CLI limit.

DeepSeek V4.1 Flash 1017 authors tasks and updates the playbook using text-only API calls with a 120,000-token output allowance. It uses high reasoning for authoring. The completed playbook updates used reasoning effort `none`. The Codex reference had Python scratch tools available to its author. The swap uses the Qwen deployment that remained available after the earlier pilot. Both authors participate as solvers in the same ladder.

| Evolver and meta-evolver | Generation | Qwen | DeepSeek | GPT-6.2-Sol | Gate yield | Mean fitness | Clean slope | Saturation | Carried parents |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Codex authors | G0 | 8/8 | 7/8 | 8/8 | — | 0.2003 | 0.0625 | 87.5% | 0/8 |
| Codex authors | G1 | 3/8 | 6/8 | 8/8 | 100.0% | 0.5759 | 0.4375 | 12.5% | 0/8 |
| Codex authors | G2 | 2/8 | 4/8 | 8/8 | 100.0% | 0.5898 | 0.6250 | 12.5% | 0/8 |
| Codex authors | G3 | 2/8 | 6/8 | 7/8 | 78.6% | 0.5151 | 0.3750 | 12.5% | 0/8 |
| DeepSeek authors | G0 | 8/8 | 7/8 | 8/8 | — | 0.2003 | 0.0625 | 87.5% | 0/8 |
| DeepSeek authors | G1 | 6/8 | 7/8 | 8/8 | 50.0% | 0.3500 | 0.1875 | 62.5% | 3/8 |
| DeepSeek authors | G2 | 7/8 | 7/8 | 8/8 | 37.5% | 0.2770 | 0.1250 | 75.0% | 4/8 |
| DeepSeek authors | G3 | 6/8 | 8/8 | 8/8 | 40.0% | 0.2722 | 0.1250 | 75.0% | 3/8 |

The G3 clean-slope difference (DeepSeek author minus Codex author) is -0.2500.
G3 in-loop rank agreement across the three solvers gives Kendall tau-b 0.8165 and Spearman rho 0.866.
These descriptive rank statistics use three in-loop solvers and include a tie at the top. The tool and reasoning settings differ between the two authoring configurations. All eight DeepSeek G3 selections passed Docker gate replay.

Both Qwen failures on the DeepSeek G3 suite reached the output cap before producing SQL. Three DeepSeek G3 lineages carried their parent forward, compared with zero in the Codex authoring reference.

## DeepSeek API receipts

| Role | Completed requests | Output-limit finishes | Deployments |
| --- | ---: | ---: | --- |
| Author | 78 | 0 | deepseek-h20 (37), deepseek-sm120-1 (23), deepseek-sm120-2 (18) |
| Meta-evolver, high reasoning | 2 | 2 | deepseek-h20 (1), deepseek-sm120-1 (1) |
| Meta-evolver, direct output | 3 | 0 | deepseek-h20 (2), deepseek-sm120-1 (1) |
| Qwen solver | 27 | 4 | qwen-2 (4), qwen-6 (23) |
| DeepSeek solver | 27 | 0 | deepseek-h20 (9), deepseek-sm120-1 (6), deepseek-sm120-2 (12) |

The initial G1 meta-evolver attempts exhausted the full output cap twice without a playbook JSON. Recovery resumed the scored G1 checkpoint and used direct output for all three playbook updates, keeping the same DeepSeek model, prompts and output cap.

An author-only 200,000-token retry was available on 3/3 deployments after a 120,000-token length stop. The author receipts contain 0 such retries.

Solver receipt counts include cached G0 responses and rejected candidates.

[Final gate receipts](final-gate-replay.json) · [Plot](author-comparison.png) · [Comparison JSON](comparison.json)

[Per-task selected outcomes](selected-suites.jsonl) · [Candidate telemetry](telemetry.jsonl) · [Run plan](plan.json)

[G1 playbook diff](playbooks/meta_diff_g1.md) · [G2 playbook diff](playbooks/meta_diff_g2.md) · [G3 playbook diff](playbooks/meta_diff_g3.md)
