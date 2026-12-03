# BIRD-SQL 120k single-operator control

This pilot reuses the exact eight G0 evaluations from the 120k Codex study. GPT-6.2-Sol with Python scratch tools authors tasks. Qwen, DeepSeek and tool-free GPT-6.2-Sol form the solver ladder. This control uses the same Docker verifier, 120k Qwen and DeepSeek allowance, and five-second SQLite deadline.

The upstream `perturbation` arm always uses `null_outer_join_semantics`, the first BIRD operator in the initial playbook. All three arms have two candidate slots per lineage with the same adaptive stopping rule. Actual proposal counts differ with early stopping. Identical request fingerprints can reuse prior completions. New Qwen calls used the deployment that remained available after the reference recovery.

| Arm | Generation | Qwen | DeepSeek | GPT-6.2-Sol | Clean slope | Gate yield | Carried parents |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rsi | G0 | 8/8 | 7/8 | 8/8 | 6.2% | — | 0/8 |
| rsi | G1 | 3/8 | 6/8 | 8/8 | 43.8% | 11/11 | 0/8 |
| rsi | G2 | 2/8 | 4/8 | 8/8 | 62.5% | 9/9 | 0/8 |
| rsi | G3 | 2/8 | 6/8 | 7/8 | 37.5% | 11/14 | 0/8 |
| static | G0 | 8/8 | 7/8 | 8/8 | 6.2% | — | 0/8 |
| static | G1 | 3/8 | 6/8 | 8/8 | 43.8% | 11/11 | 0/8 |
| static | G2 | 3/8 | 4/8 | 8/8 | 56.2% | 11/11 | 0/8 |
| static | G3 | 1/8 | 6/8 | 8/8 | 56.2% | 11/11 | 0/8 |
| perturbation | G0 | 8/8 | 7/8 | 8/8 | 6.2% | — | 0/8 |
| perturbation | G1 | 4/8 | 4/8 | 8/8 | 50.0% | 11/11 | 0/8 |
| perturbation | G2 | 3/8 | 5/8 | 8/8 | 50.0% | 9/9 | 0/8 |
| perturbation | G3 | 5/8 | 3/8 | 8/8 | 50.0% | 10/11 | 0/8 |

G3 truncations before a complete SQL query in the single-operator arm were 1/8 for Qwen and 4/8 for DeepSeek. All eight final selections passed Docker gate replay.

[G0–G3 comparison](perturbation-comparison.png) · [Per-task results](selected-suites.jsonl) · [Gate receipts](final-gate-replay.json) · [Comparison data](results.json) · [Candidate telemetry](telemetry.jsonl) · [Arm summary](summary.json)

## SQLite deadline check

The matched comparison retains the original five-second scoring deadline. At ten seconds per query, the remaining three failed SQL responses still fail the suite. The DeepSeek answer for `bird_0004` runs out of time on the original snapshot and matches on the mutation. The Qwen answer for `bird_100003` runs out of time on both snapshots, and its answer for `bird_100011` references an unavailable column. These were replays of saved SQL.

The reference adaptive arm's G3 failure on bird_200005 passes both snapshots when the original GPT-6.2-Sol SQL is replayed with a ten-second deadline. Across the saved adaptive G2 and G3 answers that is the only score change. Under that replay the adaptive arm and this single-operator arm each have a G3 slope of 0.500. The main table records the original five-second scores.
