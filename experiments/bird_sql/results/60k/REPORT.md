# BIRD-SQL pilot — RSI-Bench experimental report

- **Report status** G0–G3 complete for the two pilot arms.
- **Owner** 2018cx
- **Benchmark and source** BIRD Mini-Dev 1024 SQLite, revision `5b256b5a9c17478f06ed6912612e9a14d17065c8`. The locked cohort uses one original BIRD question and seven curated questions over four BIRD databases.
- **Runtime** `docker-sql` with an existing Docker image and Shanghai bind mounts. The upstream Harbor evolution engine selects tasks. Tool-free model replies are scored by the deterministic Python/SQLite verifier inside a network-disabled container.
- **Evolver and Meta-Evolver** `gpt-6.2-sol` with Python scratch tools for authoring, and `gpt-6.2-sol` for playbook updates.
- **Feedback ladder** Thinking `Qwen3.8-Flash-Next` and DeepSeek (deepseek-v4.1-flash-1017-h20 / deepseek-v4.1-flash-1017-sm120) in the weak tier. Tool-free `gpt-6.2-sol` in the strong tier. All three receive the schema and question.
- **Budget** 8 G0 lineages, 3 generations, up to 2 proposals per seed and generation, adaptive threshold 0.55, RNG seed 42. The two arms share G0 and the candidate rule. Effective proposal counts can differ after early stopping.
- **Output handling** G0 reuses the locked 30,000-token checkpoint with unchanged scores. Both arms use 60,000 output tokens for Qwen and DeepSeek in G1–G3. Codex uses the CLI's medium-effort profile and provider output limit. Missing or incomplete SQL counts as a failure. Transport and runtime errors are recorded separately.

Both arms use matched budgets within each generation. The measured G0-to-G1 transition combines the difficulty change with a change in the API output allowance.
- **API deployments** 4 Qwen and 3 DeepSeek deployments passed the 60,000-token request preflight with matching model families. Identical request fingerprints share cached responses across arms.
- **Scheduling** Resumed rsi after G1, static after G1 with concurrent requests for the three models on each candidate and least-in-flight routing across the same deployment pool. The output allowance and task prompts were fixed within this run. Identical requests were cached.
- **Operator sampling** Each seed and generation has its own deterministic RNG stream, shared by the arms. Lineages run concurrently within a generation and keep the same candidate stopping rule.

## 1. Main comparison

| Arm | Gate yield | Evolution success | Shadow-gate cascade | Mean fitness | Clean slope | Saturation | Held-out | Cost / latency |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| Shared G0 calibration | 8/8 | — | — | 0.200 | 0.062 | 87.5% | — | — |
| `rsi` at G3 | 46.2% | 75.0% | — | 0.494 | 0.438 | 25.0% | — | — |
| `static` at G3 | 100.0% | 100.0% | — | 0.621 | 0.688 | 0.0% | — | — |
| `naive` | Outside this pilot | — | — | — | — | — | — | — |
| `perturbation` | Outside this pilot | — | — | — | — | — | — | — |
| `best_of_n` | Outside this pilot | — | — | — | — | — | — | — |

The final paired pilot slope difference (adaptive minus frozen) was -0.250.

| Arm | Generation | Admitted candidate slots | Carried parents | Clean slope | Saturation |
| --- | --- | ---: | ---: | ---: | ---: |
| `rsi` | G1 | 11/12 | 0/8 | 0.312 | 50.0% |
| `rsi` | G2 | 9/13 | 0/8 | 0.625 | 12.5% |
| `rsi` | G3 | 6/13 | 2/8 | 0.438 | 25.0% |
| `static` | G1 | 11/12 | 0/8 | 0.312 | 50.0% |
| `static` | G2 | 12/12 | 0/8 | 0.625 | 0.0% |
| `static` | G3 | 11/11 | 0/8 | 0.688 | 0.0% |

Clean slope and saturation use lineages with complete runtime receipts. Accuracy below uses all planned attempts. Inference cache reuse makes the recorded trial times unsuitable for comparing model latency across generations. Total dollar cost is unavailable.

## 2. Model ladder and fairness

| Arm | Generation | Qwen | DeepSeek | GPT-6.2-Sol |
| --- | --- | ---: | ---: | ---: |
| Shared baseline | G0 | 8/8 | 7/8 | 8/8 |
| rsi | G1 | 7/8 | 4/8 | 8/8 |
| rsi | G2 | 2/8 | 4/8 | 8/8 |
| rsi | G3 | 2/8 | 7/8 | 8/8 |
| static | G1 | 7/8 | 4/8 | 8/8 |
| static | G2 | 0/8 | 6/8 | 8/8 |
| static | G3 | 0/8 | 5/8 | 8/8 |

| Arm | Generation | Qwen budget stops before SQL | DeepSeek budget stops before SQL |
| --- | --- | ---: | ---: |
| `rsi` | G0 | 0/8 | 0/8 |
| `rsi` | G1 | 1/8 | 4/8 |
| `rsi` | G2 | 6/8 | 4/8 |
| `rsi` | G3 | 6/8 | 1/8 |
| `static` | G0 | 0/8 | 0/8 |
| `static` | G1 | 1/8 | 4/8 |
| `static` | G2 | 6/8 | 1/8 |
| `static` | G3 | 8/8 | 3/8 |

Unique API completions include rejected and selected candidates.
- qwen reported finish reason `length` for 26/50 unique completions. Peak reported completion usage was 60,000 tokens.
  Completed calls by deployment include qwen-1 13, qwen-1 (budget probe) 2, qwen-2 9, qwen-4 11, qwen-6 15.
- deepseek reported finish reason `length` for 14/50 unique completions. Peak reported completion usage was 60,000 tokens.
  Completed calls by deployment include deepseek-h20 16, deepseek-sm120-1 20, deepseek-sm120-2 14.

A separate replay requested 60,000 tokens on the first two shared G1 Qwen budget stops from distinct databases, ordered by seed ID. The prompts, model and grader matched the earlier 30k run.
- bird_0004 (california_schools) scored pass with 36,471 output tokens.
- bird_100005 (formula_1) scored pass with 40,894 output tokens.

A 24,576-token check on the earlier 8,192-token pilot covered two G2 seed lineages across both arms where both weak models previously reached the token limit. qwen passed 0/4 and deepseek passed 4/4.

The three measured models participate in candidate selection, including GPT-6.2-Sol in the tool-free role. This pilot has no independent held-out panel, cross-family evolver swap, or external ranking comparison.

## 3. Double-blind human assessment

Two independent human ratings and agreement statistics are pending. The automated gate replay checks execution, oracle and decoy behavior.

## 4. Qualitative evidence

- In the integration preflight, Codex evolved `bird_0295_g0` and added `expense_credit_history_archive`. The full coupled gate rejected the parent SQL and the semantic decoys.
- Playbook updates `playbooks/meta_diff_g1.md`, `playbooks/meta_diff_g2.md`, `playbooks/meta_diff_g3.md`.
  - ADDED `as_of_state_at_event_time` (weight=0.70): Attribute each event to the historical state that applied when it occurred.
- Final selected separation case `bird_100003_rsi_g3_c1` used `null_outer_join_semantics`. Codex passed and qwen, deepseek missed.
- Final Docker gate replay passed 16/16 tasks.
  - rsi adds tables in 0/8 G3 tasks and views in 5/8, relative to immediate parents.
  - static adds tables in 0/8 G3 tasks and views in 7/8, relative to immediate parents.
- A candidate SQL timeout during new-relation preflight stopped the adaptive worker. The recovered runner rejected the timed-out proposal under the original deadline, reused cached model responses and preserved the frozen G3 checkpoint.
- A separate Harbor v0.27.0 G0 replay passed 8/8 tasks with a 2500 ms host wait for the reward file. The stock collector had reported missing files shortly before the Docker outputs became visible.

## Reproduction artifacts

- [Instructions and seed provenance](../../README.md)
- [Run plan and aggregate results](results.json) and [per-seed selected outcomes](selected-suites.jsonl)
- [G0 Docker gate receipts](../g0-docker-gates.json) and [final replay checks](final-gate-replay.json)
- [Adaptive curve](exp-v2-saturation-curve.png) and [frozen curve](exp-v2-frozen-curve.png)
- [API completion counts](completion-counts.json) and [playbook updates](playbooks)

The upstream template also calls for three more ablation arms, a second evolver family, an independent held-out panel and two blind human annotators. [Upstream reporting template](../../../../BENCHMARK_REPORT_TEMPLATE.md)
