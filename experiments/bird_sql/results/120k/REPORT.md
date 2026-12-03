# BIRD-SQL pilot — RSI-Bench experimental report

- **Report status** G0–G3 complete for the adaptive, frozen and fixed-operator arms.
- **Owner** 2018cx
- **Benchmark and source** BIRD Mini-Dev 1024 SQLite, revision `5b256b5a9c17478f06ed6912612e9a14d17065c8`. The locked cohort uses one original BIRD question and seven curated questions over four BIRD databases.
- **Runtime** `docker-sql` with an existing Docker image and Shanghai bind mounts. The upstream Harbor evolution engine selects tasks. Tool-free model replies are scored by the deterministic Python/SQLite verifier inside a network-disabled container.
- **Evolver and Meta-Evolver** `gpt-6.2-sol` with Python scratch tools for authoring, and `gpt-6.2-sol` for playbook updates.
- **Feedback ladder** Thinking `Qwen3.8-Flash-Next` and DeepSeek (deepseek-v4.1-flash-1017-h20 / deepseek-v4.1-flash-1017-sm120) in the weak tier. Tool-free `gpt-6.2-sol` in the strong tier. All three receive the schema and question.
- **Budget** 8 G0 lineages, 3 generations, up to 2 proposals per seed and generation, adaptive threshold 0.55, RNG seed 42. The three arms share G0 and the candidate rule. Effective proposal counts can differ after early stopping.
- **Output handling** Qwen and DeepSeek use a 120,000-token output budget. Codex uses the local CLI's medium-effort profile and provider output limit. Empty or incomplete answers and SQL execution timeouts count as failures. API and infrastructure failures are tracked separately.
- **API deployments** 2 Qwen and 3 DeepSeek deployments passed the 120,000-token request preflight with matching model families. Identical request fingerprints share cached responses across arms.
- **G3 recovery** The first attempt left 12 admitted candidate slots unscored after missing Qwen receipts. Both arms were replayed from G2 using cached successes and the available Qwen routes (qwen-6). Recovery used one request per Qwen deployment with the same model cap and task prompts.
- **Streaming transport** All DeepSeek deployments and 2/2 Qwen deployments returned Server-Sent Events. The model budgets apply from G0.
- **Operator sampling** Each seed and generation has its own deterministic RNG stream, shared by the arms. Lineages run concurrently within a generation and keep the same candidate stopping rule.

## 1. Main comparison

| Arm | Gate yield | Evolution success | Shadow-gate cascade | Mean fitness | Clean slope | Saturation | Held-out | Cost / latency |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| Shared G0 calibration | 8/8 | — | — | 0.200 | 0.062 | 87.5% | — | — |
| `rsi` at G3 | 78.6% | 100.0% | — | 0.515 | 0.375 | 12.5% | — | — |
| `static` at G3 | 100.0% | 100.0% | — | 0.561 | 0.562 | 12.5% | — | — |
| `naive` | Outside this pilot | — | — | — | — | — | — | — |
| `perturbation` at G3 | 90.9% | 100.0% | — | 0.545 | 0.500 | 12.5% | — | — |
| `best_of_n` | Outside this pilot | — | — | — | — | — | — | — |

The final paired pilot slope difference (adaptive minus frozen) was -0.188.

| Arm | Generation | Admitted candidate slots | Carried parents | Clean slope | Saturation |
| --- | --- | ---: | ---: | ---: | ---: |
| `rsi` | G1 | 11/11 | 0/8 | 0.438 | 12.5% |
| `rsi` | G2 | 9/9 | 0/8 | 0.625 | 12.5% |
| `rsi` | G3 | 11/14 | 0/8 | 0.375 | 12.5% |
| `static` | G1 | 11/11 | 0/8 | 0.438 | 12.5% |
| `static` | G2 | 11/11 | 0/8 | 0.562 | 25.0% |
| `static` | G3 | 11/11 | 0/8 | 0.562 | 12.5% |
| `perturbation` | G1 | 11/11 | 0/8 | 0.500 | 12.5% |
| `perturbation` | G2 | 9/9 | 0/8 | 0.500 | 12.5% |
| `perturbation` | G3 | 10/11 | 0/8 | 0.500 | 12.5% |

Clean slope and saturation use lineages with complete runtime receipts. Accuracy below uses all planned attempts. Inference cache reuse makes the recorded trial times unsuitable for comparing model latency across generations. Total dollar cost is unavailable.

## 2. Model ladder and fairness

| Arm | Generation | Qwen | DeepSeek | GPT-6.2-Sol |
| --- | --- | ---: | ---: | ---: |
| Shared baseline | G0 | 8/8 | 7/8 | 8/8 |
| rsi | G1 | 3/8 | 6/8 | 8/8 |
| rsi | G2 | 2/8 | 4/8 | 8/8 |
| rsi | G3 | 2/8 | 6/8 | 7/8 |
| static | G1 | 3/8 | 6/8 | 8/8 |
| static | G2 | 3/8 | 4/8 | 8/8 |
| static | G3 | 1/8 | 6/8 | 8/8 |
| perturbation | G1 | 4/8 | 4/8 | 8/8 |
| perturbation | G2 | 3/8 | 5/8 | 8/8 |
| perturbation | G3 | 5/8 | 3/8 | 8/8 |

| Arm | Generation | Qwen budget stops before SQL | DeepSeek budget stops before SQL |
| --- | --- | ---: | ---: |
| `rsi` | G0 | 0/8 | 0/8 |
| `rsi` | G1 | 4/8 | 2/8 |
| `rsi` | G2 | 5/8 | 4/8 |
| `rsi` | G3 | 5/8 | 2/8 |
| `static` | G0 | 0/8 | 0/8 |
| `static` | G1 | 4/8 | 2/8 |
| `static` | G2 | 5/8 | 3/8 |
| `static` | G3 | 6/8 | 2/8 |

The adaptive and frozen API completion counts include rejected and selected candidates.
- qwen reported finish reason `length` for 25/61 unique completions. Peak reported completion usage was 120,000 tokens.
  Completed calls by deployment include qwen-2 26, qwen-6 35.
- deepseek reported finish reason `length` for 13/63 unique completions. Peak reported completion usage was 120,000 tokens.
  Completed calls by deployment include deepseek-h20 23, deepseek-sm120-1 22, deepseek-sm120-2 18.

A 24,576-token check on the earlier 8,192-token pilot covered two G2 seed lineages across both arms where both weak models previously reached the token limit. qwen passed 0/4 and deepseek passed 4/4.

The three measured models participate in candidate selection, including GPT-6.2-Sol in the tool-free role. The [companion DeepSeek author swap](../deepseek-swap-120k/REPORT.md) reuses this pilot's G0 checkpoint and solver ladder. Independent held-out evaluation and external ranking comparison remain outside this pilot.

## 3. Double-blind human assessment

Two independent human ratings and agreement statistics are pending. The automated gate replay checks execution, oracle and decoy behavior.

## 4. Qualitative evidence

- In the integration preflight, Codex evolved `bird_0295_g0` and added `expense_credit_history_archive`. The full coupled gate rejected the parent SQL and the semantic decoys.
- Playbook updates `playbooks/meta_diff_g1.md`, `playbooks/meta_diff_g2.md`, `playbooks/meta_diff_g3.md`.
  - ADDED `as_of_state_attribution` (weight=0.65): Attribute each event to the applicable historical state before aggregating.
- Final selected separation case `bird_0004_rsi_g3_c2` used `as_of_state_attribution`. Codex passed and qwen missed.
- Final Docker gate replay passed 16/16 adaptive and frozen selections and 8/8 fixed-operator selections.
  - rsi adds tables in 0/8 G3 tasks and views in 7/8, relative to immediate parents.
  - static adds tables in 0/8 G3 tasks and views in 2/8, relative to immediate parents.
- A separate Harbor v0.27.0 G0 replay passed 8/8 tasks with a 2500 ms host wait for the reward file. The stock collector had reported missing files shortly before the Docker outputs became visible.

## Reproduction artifacts

- [Instructions and seed provenance](../../README.md)
- [Run plan and aggregate results](results.json) and [per-seed selected outcomes](selected-suites.jsonl)
- [G0 Docker gate receipts](../g0-docker-gates.json) and [final replay checks](final-gate-replay.json)
- [Adaptive curve](exp-v2-saturation-curve.png) and [frozen curve](exp-v2-frozen-curve.png)
- [API completion counts](completion-counts.json) and [playbook updates](playbooks)
- [G3 recovery record](transport-recovery.json)
- [Fixed-operator report and deadline sensitivity check](../perturbation-120k/REPORT.md) · [Three-arm curve](../perturbation-120k/perturbation-comparison.png)

The upstream template also calls for the `naive` and `best_of_n` arms, an independent held-out panel and two blind human annotators. [Upstream reporting template](../../../../BENCHMARK_REPORT_TEMPLATE.md)
