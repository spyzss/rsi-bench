# RSI-Bench × Harbor Collaborator Guide

`rsi_harbor/` is a **Harbor-native dual-loop self-evolving benchmark engine** built on top of `harbor-framework/harbor` (`schema_version = "1.4"`, verified against Harbor v0.27.0).

Collaborators work **vertically by benchmark domain** (`bird_sql`, `tool_policy`, `ops_terminal`, `Terminal-Bench`, etc.) while sharing **one unified 7-stage harness-coupled gate, 5-arm ablation engine, 2PL-IRT psychometrics suite, and double-blind audit pipeline**.

---

## 1. Standard Harbor Task Layout

Every G0 seed and evolved G(t) task is materialized atomically as a standard Harbor task directory runnable directly with `harbor run -p <task_dir>` (Docker/Daytona/Modal) OR our zero-Docker `LocalSandboxBackend` (for offline fixtures & seed validation):

```text
<task_id>/
├── task.toml               # Harbor schema_version = "1.4" (default shared mode; tests/ mounted post-agent)
├── instruction.md          # Task prompt shown to evaluated agents
├── environment/
│   ├── Dockerfile          # Harbor-ready Dockerfile (pre-creates /logs/verifier, CMD tail -f /dev/null)
│   └── workspace/          # Clean initial workspace files/DBs/configs copied into every trial
├── solution/
│   └── solve.sh            # Oracle solution (executable)
├── tests/
│   └── test.sh             # Verifier writing numeric-only reward.json & scalar reward.txt to /logs/verifier/
├── decoys/
│   ├── decoy_01.sh         # Plausible wrong solution #1 (MUST score exact 0.0)
│   └── decoy_02.sh         # Plausible wrong solution #2 (MUST score exact 0.0)
└── rsi_meta.json           # Lineage metadata (seed_id, domain, generation, arm, parent_id, fallback, operator_used)
```

> **Harbor v0.27.0 Reward Contract:** Harbor reads `reward.json` before `reward.txt` and requires **every value in `reward.json` to be numeric** (`{"reward": 1.0}`). Put human-readable string diagnostics into `diagnostics.json`, never into `reward.json`. Also note that Harbor itself does not inject `$VERIFIER_LOG_DIR`; scripts use `${VERIFIER_LOG_DIR:-/logs/verifier}` so both Harbor containers (`/logs/verifier`) and `LocalSandboxBackend` work identically.

---

## 2. Quickstart

### Offline Seed Validation & Mock Dry-Run (Zero Docker / Zero API Cost)
```bash
# 1. Materialize all 6 built-in Harbor starter seeds (bird_sql, tool_policy, ops_terminal)
.venv/bin/python -m rsi_harbor init-seeds --out runs/pilot_g0

# 2. Run the 7-stage End-to-End Harness-Coupled Gate on all 6 tasks
.venv/bin/python -m rsi_harbor validate --dataset runs/pilot_g0 --backend local

# 3. Smoke-test the full RSI evolution loop offline (zero API cost)
.venv/bin/python -m rsi_harbor run \
  --dataset runs/pilot_g0 \
  --outdir runs/pilot_mock_rsi \
  --arm rsi \
  --generations 2 \
  --candidates-per-seed 2 \
  --mock
```

### Real Containerized Evolution with Harbor CLI (Docker / Daytona / Modal)
> **Security Note:** `LocalSandboxBackend` is a lightweight subprocess runner for trusted fixtures and `--mock` tests only—it does NOT provide OS container isolation. All non-mock agent runs require `--backend harbor-cli` (`uv tool install harbor`, Python ≥ 3.12) and explicit `--weak-models` + `--strong-models`:

```bash
.venv/bin/python -m rsi_harbor run \
  --dataset runs/pilot_g0 \
  --outdir runs/exp_rsi_harbor \
  --arm rsi \
  --backend harbor-cli \
  --env-type docker \
  --agent codex \
  --evolver-model codex-evolver/gpt-6.2-sol:medium \
  --meta-model codex-evolver/gpt-6.2-sol:medium \
  --weak-models openai/gpt-4.1-mini anthropic/claude-3-5-haiku \
  --strong-models openai/gpt-5.2 anthropic/claude-sonnet-4 \
  --held-out-models google/gemini-2.5-pro \
  --generations 3 \
  --candidates-per-seed 2 \
  --keep-jobs
```

*(Add `--resume` with the same `--outdir` to safely resume from per-generation checkpoints without re-running completed generations or duplicating telemetry.)*

---

## 3. Onboarding Your Benchmark Vertical

### Option A: Pure-Python / SQL / Stateful API Benchmark (`BIRD-SQL`, `tau2-bench`, `BFCL`)
1. Copy `rsi_harbor/adapters/bird_sql.py` or `tool_policy.py` into `rsi_harbor/adapters/<your_domain>.py`.
2. Subclass `BaseBenchmarkAdapter` implementing `build_starter_seeds()` / `load_external_seeds()`, `default_operators()`, and `default_difficulty_guidance()`.
3. Register it in `rsi_harbor/adapters/__init__.py` and validate with `python -m rsi_harbor validate`.

#### BIRD Mini-Dev with SQLite databases

```bash
python -m rsi_harbor import-bird-sql \
  --source /path/to/mini_dev_sqlite.json \
  --databases /path/to/dev_databases \
  --out runs/bird_g0 \
  --limit 12
python -m rsi_harbor validate --dataset runs/bird_g0 --backend local
```

Use `--question-ids` to select examples and `--ordered-ids` when the question
requires row order. The import receipt lists source hashes and rejected
examples. The verifier checks each SQL query on the original and a private
answer-changing SQLite snapshot. The co-evolver can add views and materialized
distractor tables. It must supply a second reference query and executable
semantic decoys. Use the containerized command above with
`--dataset runs/bird_g0` for model evaluation.

See the [BIRD-SQL Meta-RSI pilot](experiments/bird_sql/README.md) for
the eight-seed cohort, runner and adaptive-versus-frozen results.

### Option B: External Harbor Dataset (`terminal-bench@2.0`, Harbor Hub)
```bash
.venv/bin/python -m rsi_harbor import-harbor \
  --source /path/to/terminal-bench-tasks \
  --out runs/terminal_g0 \
  --domain terminal_bench \
  --limit 30

# External TB2 tests often install `uv` in test.sh; pass --allow-verifier-network when validating them:
.venv/bin/python -m rsi_harbor validate \
  --dataset runs/terminal_g0 \
  --backend harbor-cli \
  --env-type docker \
  --allow-verifier-network
```

---

## 4. The 5 Built-In ICML Experimental Arms

| Arm | Playbook | Gate | Purpose |
| :--- | :--- | :--- | :--- |
| `rsi` | Weighted + Outer-Loop `LLMMetaEvolver` (writes `meta_diff_g*.md`) | 7-stage Coupled Gate | **Full Dual-Loop RSI-Bench** |
| `static` | Frozen G0 Playbook | 7-stage Coupled Gate | Ablates outer-loop Meta-Evolver |
| `naive` | Frozen Playbook | Uncoupled Naive Gate + **Shadow Coupled Gate** | Measures **Goodhart Cascade Rate** |
| `perturbation` | Fixed single operator (`operators[0]`) | 7-stage Coupled Gate | Single-operator ablation |
| `best_of_n` | Uniform random operators (fixed full candidate budget, no early stop) | 7-stage Coupled Gate | Ablates operator selection vs. brute sampling *(pass `--no-adaptive` to match budgets across arms)* |

---

## 5. Double-Blind Human Audit & 2PL-IRT Analysis

Export an anonymized mixed review packet across arms (excludes fallbacks by default, includes workspace file previews, runs an automatic arm-leak scan, and saves `sealed_answer_key.json` separately inside `private/`):
```bash
.venv/bin/python -m rsi_harbor export-audit \
  --arm-dir rsi=runs/exp_rsi/g3_selected \
  --arm-dir naive=runs/exp_naive/g3_selected \
  --out runs/audit_pack \
  --samples-per-arm 20
```

Once two independent annotators complete copies of `blind_review_sheet.json` (with strict boolean `grind_flag` and `spec_clear`):
```bash
.venv/bin/python -m rsi_harbor score-audit \
  --key runs/audit_pack/private/sealed_answer_key.json \
  --annotator-a runs/audit_pack/annotator_1.json \
  --annotator-b runs/audit_pack/annotator_2.json
```

For joint 2PL-IRT calibration (`fit_irt_2pl` with anchor-connectivity validation), Fisher Test Information Curves, Spearman $\rho$, Kendall $\tau$, and exact sign-flip randomization tests (`paired_bootstrap_ci`), import directly from `rsi_harbor.psychometrics`.

---

## 6. Per-Benchmark Runbook & Reporting Template

See **[BENCHMARK_REPORT_TEMPLATE.md](BENCHMARK_REPORT_TEMPLATE.md)** for the copy-paste command checklist and standardized `REPORT.md` template every vertical owner fills in so all benchmark results merge directly into the main paper tables.
