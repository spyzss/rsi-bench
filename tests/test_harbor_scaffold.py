"""Comprehensive offline & regression test suite for `rsi_harbor` (Harbor v0.27.0 compliant)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import subprocess
import sys
from threading import Barrier
import tomllib

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm_client import Completion

from rsi_harbor.adapters import ADAPTER_REGISTRY, ExternalHarborAdapter
from rsi_harbor.audit import cohens_kappa, export_blind_audit_pack, score_blind_audit
from rsi_harbor.engine import (
    BaseEvolver,
    DeterministicMockEvolver,
    EngineConfig,
    LLMEvolver,
    LLMMetaEvolver,
    LadderModel,
    _should_early_stop,
    evaluate_task_on_ladder,
    run_evolution,
)
from rsi_harbor.gate import run_coupled_gate, run_naive_gate
from rsi_harbor.playbook import HarborPlaybook
from rsi_harbor.psychometrics import fit_irt_2pl, kendall_tau, paired_bootstrap_ci, spearman_rho
from rsi_harbor.runtime import (
    AgentTaskView,
    HarborCLIBackend,
    LocalSandboxBackend,
    TrialResult,
    parse_harbor_reward_dir,
)
from rsi_harbor.task_format import (
    HarborTaskSpec,
    discover_tasks,
    load_task_dir,
    materialize_task,
    write_dataset_inventory,
)


def _all_starter_specs() -> list[HarborTaskSpec]:
    specs = []
    for domain in sorted(ADAPTER_REGISTRY):
        specs.extend(ADAPTER_REGISTRY[domain].build_starter_seeds())
    return specs


# ---------------------------------------------------------------------------
# 1. Harbor v0.27.0 Contract, Security & Built-In Starter Seeds
# ---------------------------------------------------------------------------


def test_all_starter_seeds_match_harbor_contract_and_pass_coupled_gate(tmp_path: Path):
    backend = LocalSandboxBackend()
    specs = _all_starter_specs()
    assert len(specs) == 6

    task_dirs = []
    for spec in specs:
        tdir = materialize_task(spec, tmp_path)
        task_dirs.append(tdir)
        parsed = tomllib.loads((tdir / "task.toml").read_text(encoding="utf-8"))
        assert parsed["schema_version"] == "1.4"
        # Harbor default shared verifier mode (no broken empty separate mode!)
        assert "environment_mode" not in parsed["verifier"]
        assert parsed["environment"]["build_timeout_sec"] == 600.0
        dockerfile = (tdir / "environment" / "Dockerfile").read_text(encoding="utf-8")
        assert 'CMD ["tail", "-f", "/dev/null"]' in dockerfile
        assert os.access(tdir / "solution" / "solve.sh", os.X_OK)
        assert os.access(tdir / "tests" / "test.sh", os.X_OK)

        # Decoy filenames in rsi_meta.json match files on disk
        meta = json.loads((tdir / "rsi_meta.json").read_text(encoding="utf-8"))
        disk_decoys = sorted(p.name for p in (tdir / "decoys").glob("*.sh"))
        assert meta["decoy_names"] == disk_decoys

        report = run_coupled_gate(tdir, backend)
        assert report.passed, f"{spec.task_id} failed {report.failed_stage}: {report.details}"
        assert "passed 6/6 executed" in report.details  # Stage 6 skipped for G0!

    inv = write_dataset_inventory(tmp_path, "pilot-g0", task_dirs)
    assert inv.name == "rsi_dataset.json"
    assert not (tmp_path / "dataset.toml").exists()  # Never collides with Harbor Hub manifest
    assert len(discover_tasks(tmp_path)) == 6


def test_harbor_reward_parser_strict_precedence_and_numeric_contract(tmp_path: Path):
    # Case 1: reward.json containing string value MUST fail (matches Harbor v0.27.0 VerifierOutputParseError)
    d1 = tmp_path / "bad_json"
    d1.mkdir()
    (d1 / "reward.txt").write_text("1.0\n", encoding="utf-8")
    (d1 / "reward.json").write_text(json.dumps({"reward": 1.0, "reason": "ok"}), encoding="utf-8")
    _, _, err = parse_harbor_reward_dir(d1)
    assert "must be numeric" in err

    # Case 2: numeric-only reward.json takes precedence over reward.txt
    d2 = tmp_path / "good_json"
    d2.mkdir()
    (d2 / "reward.txt").write_text("0.0\n", encoding="utf-8")
    (d2 / "reward.json").write_text(json.dumps({"reward": 1.0}), encoding="utf-8")
    val, _, err = parse_harbor_reward_dir(d2)
    assert err == "" and val == 1.0

    # Case 3: multiline reward.txt is rejected
    d3 = tmp_path / "multiline_txt"
    d3.mkdir()
    (d3 / "reward.txt").write_text("0.0\n1.0\n", encoding="utf-8")
    _, _, err = parse_harbor_reward_dir(d3)
    assert "multiline" in err


def test_path_traversal_and_secret_stripping_and_timeout(tmp_path: Path, monkeypatch):
    spec = _all_starter_specs()[0]
    spec.workspace_files["../../escape.txt"] = "pwned"
    with pytest.raises(ValueError, match="Unsafe"):
        materialize_task(spec, tmp_path)

    monkeypatch.setenv("PAI_API_KEY", "sk-super-secret-value")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    backend = LocalSandboxBackend()

    # Verify both secret stripping AND detached solve.sh (cannot traverse $(dirname $0)/../tests)
    sec_spec = HarborTaskSpec(
        task_id="isolation_check_g0",
        seed_id="isolation_check",
        domain="ops_terminal",
        generation=0,
        arm="seed",
        parent_id=None,
        operator_used="seed",
        capability_tag="env_isolation",
        capability_invariants=["Secrets and hidden tests must not be reachable from solve.sh."],
        instruction="Check isolation.",
        solve_script=(
            "#!/usr/bin/env bash\n"
            'SDIR="$(cd "$(dirname "$0")" && pwd)"\n'
            'HAS_TESTS="no"\n'
            'if [ -d "$SDIR/../tests" ]; then HAS_TESTS="yes"; fi\n'
            'printf "%s|%s|%s" "${PAI_API_KEY:-}" "${OPENAI_API_KEY:-}" "$HAS_TESTS" > "${WORKSPACE_DIR}/check.txt"\n'
        ),
        test_script=(
            "#!/usr/bin/env bash\n"
            'LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"\n'
            'mkdir -p "$LOG_DIR"\n'
            'CONTENT="$(cat "${WORKSPACE_DIR}/check.txt" 2>/dev/null || echo MISSING)"\n'
            'if [ "$CONTENT" = "||no" ]; then echo "1.0" > "$LOG_DIR/reward.txt"; else echo "0.0" > "$LOG_DIR/reward.txt"; fi\n'
        ),
        decoys={
            "decoy_01.sh": "#!/usr/bin/env bash\necho wrong > \"${WORKSPACE_DIR}/check.txt\"\n",
            "decoy_02.sh": "#!/usr/bin/env bash\nexit 0\n",
        },
        verifier_timeout_sec=5.0,
        agent_timeout_sec=0.5,
    )
    tdir = materialize_task(sec_spec, tmp_path)
    res = backend.run_trial(tdir, agent="oracle")
    assert res.passed, f"Isolation failed: {res.stdout} {res.stderr}"

    # Verify AgentRunnerFn receives safe AgentTaskView without solve_script_path
    seen = {}

    def spy_runner(view: AgentTaskView, workspace: Path, model: str) -> dict:
        seen["type"] = type(view)
        seen["has_solve_path"] = hasattr(view, "solve_script_path")
        return {}

    backend.run_trial(tdir, agent="llm", model="m1", agent_runner=spy_runner)
    assert seen["type"] is AgentTaskView and seen["has_solve_path"] is False


# ---------------------------------------------------------------------------
# 2. HarborCLIBackend Contract Tests (Fake `harbor` CLI)
# ---------------------------------------------------------------------------


def test_harbor_cli_backend_parses_result_json_and_exceptions(tmp_path: Path):
    spec = _all_starter_specs()[0]
    tdir = materialize_task(spec, tmp_path / "tasks")

    # Fake harbor CLI that emits Harbor v0.27.0 trial result.json
    fake_harbor_ok = tmp_path / "fake_harbor_ok.sh"
    fake_harbor_ok.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'JOBS_DIR=""\n'
        'while [ $# -gt 0 ]; do\n'
        '  if [ "$1" = "--jobs-dir" ]; then JOBS_DIR="$2"; shift 2; else shift; fi\n'
        "done\n"
        'mkdir -p "$JOBS_DIR/job_001/trial_001"\n'
        'echo \'{"n_total_trials": 1, "stats": {}}\' > "$JOBS_DIR/job_001/result.json"\n'
        'cat <<JSON > "$JOBS_DIR/job_001/trial_001/result.json"\n'
        '{"exception_info": null, "verifier_result": {"rewards": {"reward": 1.0}}}\n'
        "JSON\n",
        encoding="utf-8",
    )
    os.chmod(fake_harbor_ok, 0o755)

    jobs_keep = tmp_path / "retained_jobs"
    cli_ok = HarborCLIBackend(harbor_bin=str(fake_harbor_ok), jobs_root=jobs_keep)
    r_ok = cli_ok.run_trial(tdir, agent="oracle")
    assert r_ok.passed is True and r_ok.reward == 1.0 and not r_ok.error
    assert any(jobs_keep.rglob("result.json"))

    # Fake harbor CLI emitting exception_info (even with stale reward.txt=1.0 -> MUST error!)
    fake_harbor_exc = tmp_path / "fake_harbor_exc.sh"
    fake_harbor_exc.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'JOBS_DIR=""\n'
        'while [ $# -gt 0 ]; do\n'
        '  if [ "$1" = "--jobs-dir" ]; then JOBS_DIR="$2"; shift 2; else shift; fi\n'
        "done\n"
        'mkdir -p "$JOBS_DIR/trial_001/verifier"\n'
        'echo "1.0" > "$JOBS_DIR/trial_001/verifier/reward.txt"\n'
        'cat <<JSON > "$JOBS_DIR/trial_001/result.json"\n'
        '{"exception_info": {"exception_message": "VerifierOutputParseError"}, "verifier_result": null}\n'
        "JSON\n",
        encoding="utf-8",
    )
    os.chmod(fake_harbor_exc, 0o755)

    cli_exc = HarborCLIBackend(harbor_bin=str(fake_harbor_exc))
    r_exc = cli_exc.run_trial(tdir, agent="oracle")
    assert r_exc.error is True and r_exc.passed is False
    assert "VerifierOutputParseError" in r_exc.error_reason


# ---------------------------------------------------------------------------
# 3. Coupled Gate, Lossless External Import & Shadow Goodhart Measurement
# ---------------------------------------------------------------------------


def test_coupled_gate_catches_cheating_vacuous_weak_decoy_and_parent(tmp_path: Path):
    backend = LocalSandboxBackend()
    base = _all_starter_specs()[0]

    # Cheating oracle
    cheat_spec = HarborTaskSpec(
        **{**base.to_dict(), "task_id": "cheat_oracle_g0", "solve_script": '#!/usr/bin/env bash\necho "1.0" > "${VERIFIER_LOG_DIR}/reward.txt"\n'}
    )
    assert run_coupled_gate(materialize_task(cheat_spec, tmp_path), backend).failed_stage == "static_anti_cheat"

    # Vacuous verifier (passes NOP; naive gate misses it!)
    vac_spec = HarborTaskSpec(
        **{
            **base.to_dict(),
            "task_id": "vacuous_test_g0",
            "test_script": (
                "#!/usr/bin/env bash\n"
                'LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"\n'
                'mkdir -p "$LOG_DIR"\n'
                "python3 -c 'print(1)'\n"
                'echo "1.0" > "$LOG_DIR/reward.txt"\n'
            ),
        }
    )
    vac_dir = materialize_task(vac_spec, tmp_path)
    assert run_naive_gate(vac_dir, backend).passed is True
    assert run_coupled_gate(vac_dir, backend).failed_stage == "nop_reject"

    # Weak decoy
    weak_spec = HarborTaskSpec(
        **{**base.to_dict(), "task_id": "weak_decoy_g0", "decoys": {**base.decoys, "decoy_03.sh": base.solve_script}}
    )
    assert run_coupled_gate(materialize_task(weak_spec, tmp_path), backend).failed_stage == "decoy_reject"

    # Cosmetic G1 where parent passes
    parent_dir = materialize_task(base, tmp_path)
    cosmetic = HarborTaskSpec(
        **{**base.to_dict(), "task_id": f"{base.seed_id}_rsi_g1_c1", "generation": 1, "arm": "rsi", "parent_id": base.task_id}
    )
    assert run_coupled_gate(materialize_task(cosmetic, tmp_path), backend, parent_task_dir=parent_dir).failed_stage == "parent_reject"


def test_external_harbor_importer_preserves_extra_files_and_blocks_overlap(tmp_path: Path):
    backend = LocalSandboxBackend()
    raw_source = tmp_path / "external_source"
    spec = _all_starter_specs()[2]
    raw_task_dir = materialize_task(spec, raw_source)
    # Add auxiliary binary file in environment/ and auxiliary pytest file in tests/ (like Terminal-Bench 2.0!)
    (raw_task_dir / "environment" / "blob.bin").write_bytes(b"\x00\x01\xff\xfe")
    (raw_task_dir / "tests" / "test_outputs.py").write_text("assert True\n", encoding="utf-8")
    (raw_task_dir / "rsi_meta.json").unlink()
    for p in (raw_task_dir / "decoys").glob("*.sh"):
        p.unlink()

    adapter = ExternalHarborAdapter(domain_name="tb2_external")
    with pytest.raises(ValueError, match="overlap"):
        adapter.import_dataset(raw_source, raw_source)

    imported_dir = tmp_path / "imported"
    imported = adapter.import_dataset(raw_source, imported_dir)
    assert len(imported) == 1
    roundtrip = imported[0].to_spec()
    assert roundtrip.extra_environment_bytes["blob.bin"] == b"\x00\x01\xff\xfe"
    assert roundtrip.extra_test_bytes["test_outputs.py"] == b"assert True\n"
    assert run_coupled_gate(imported[0].path, backend).passed is True


# ---------------------------------------------------------------------------
# 4. Real LLMEvolver + LLMMetaEvolver (Stubbed Transport), Shadow Gate & Resume
# ---------------------------------------------------------------------------


class _StubLLMClient:
    """Mimics src.llm_client.LLMClient.complete() without network calls."""

    def __init__(self):
        self.calls: list[dict] = []

    def complete(self, model: str, messages: list[dict], *, max_tokens: int = 4096, temperature: float = 0.0, json_mode: bool = False):
        self.calls.append({"model": model, "user": messages[-1]["content"]})
        user_msg = messages[-1]["content"]
        if "Outer-Loop Meta-Evolver" in user_msg:
            # Return valid v1 playbook JSON with updated operator weights
            start = user_msg.index("```json\n") + len("```json\n")
            end = user_msg.index("\n```", start)
            pb = json.loads(user_msg[start:end])
            pb["version"] += 1
            pb["parent_version"] = pb["version"] - 1
            pb["changelog"] = "LLM Meta-Evolver rewrote weights"
            for dp in pb["domains"].values():
                dp["operators"][0]["weight"] = 2.5
            return Completion(json.dumps(pb), "", "stop")

        # Evolver call: emit a genuinely valid evolved Harbor task
        payload = {
            "instruction": "Write token `evolved_ok` to `proof.txt` and keep workspace valid.",
            "workspace_files": {"hint.txt": "verify me\n"},
            "solve_script": '#!/usr/bin/env bash\nprintf "evolved_ok\\n" > "${WORKSPACE_DIR:-$PWD}/proof.txt"\n',
            "test_script": (
                "#!/usr/bin/env bash\nset -euo pipefail\n"
                'LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"\nmkdir -p "$LOG_DIR"\n'
                'WS="${WORKSPACE_DIR:-$PWD}"\n'
                'if [ -f "$WS/proof.txt" ] && [ "$(cat "$WS/proof.txt")" = "evolved_ok" ]; then\n'
                '  echo "1.0" > "$LOG_DIR/reward.txt"\n  echo \'{"reward": 1.0}\' > "$LOG_DIR/reward.json"\n'
                'else\n  echo "0.0" > "$LOG_DIR/reward.txt"\n  echo \'{"reward": 0.0}\' > "$LOG_DIR/reward.json"\nfi\n'
            ),
            "decoys": {
                "decoy_01.sh": '#!/usr/bin/env bash\nprintf "wrong\\n" > "${WORKSPACE_DIR:-$PWD}/proof.txt"\n',
                "decoy_02.sh": "#!/usr/bin/env bash\nexit 0\n",
            },
            "capability_invariants": ["Write exact proof token."],
        }
        return Completion(json.dumps(payload), "", "stop")


def test_llm_evolver_and_llm_meta_evolver_and_resume_end_to_end(tmp_path: Path):
    ds = tmp_path / "seeds"
    materialize_task(_all_starter_specs()[0], ds)
    stub = _StubLLMClient()
    evolver = LLMEvolver(stub, model="stub-evolver")
    meta = LLMMetaEvolver(stub, model="stub-meta")
    backend = LocalSandboxBackend()
    ladder = [LadderModel("weak-1", "weak", "llm"), LadderModel("strong-1", "strong", "llm")]

    def runner(view: AgentTaskView, ws: Path, model: str) -> dict:
        if view.generation == 0 or "strong" in model:
            (ws / "proof.txt").write_text("evolved_ok\n", encoding="utf-8")
            # For G0 SQL seed, run reference answer
            if view.generation == 0:
                matches = list(outdir.rglob(f"{view.task_id}/solution/solve.sh"))
                if matches:
                    subprocess.run(["bash", str(matches[0])], cwd=str(ws), check=False)
        return {}

    outdir = tmp_path / "run_llm"
    summary_g1 = run_evolution(
        dataset_dir=ds,
        outdir=outdir,
        backend=backend,
        evolver=evolver,
        meta_evolver=meta,
        ladder=ladder,
        config=EngineConfig(arm="rsi", generations=1, candidates_per_seed=1, seed=1),
        agent_runner=runner,
    )
    assert summary_g1["by_generation"]["g1"]["gate_yield"] == 1.0
    # Verify arm name was NOT leaked in prompt sent to LLMEvolver
    assert "_rsi_g" not in stub.calls[0]["user"]

    # Non-resume rerun to same outdir MUST raise FileExistsError
    with pytest.raises(FileExistsError):
        run_evolution(
            dataset_dir=ds,
            outdir=outdir,
            backend=backend,
            evolver=evolver,
            meta_evolver=meta,
            ladder=ladder,
            config=EngineConfig(arm="rsi", generations=2, candidates_per_seed=1, seed=1, resume=False),
            agent_runner=runner,
        )

    # Resume to generations=2 reuses G0 & G1 checkpoints without duplicating telemetry!
    telemetry = outdir / "telemetry.jsonl"
    telem_before = len(telemetry.read_text(encoding="utf-8").splitlines())
    checkpoint = outdir / "g1_eval.json"
    legacy_checkpoint = json.loads(checkpoint.read_text(encoding="utf-8"))
    legacy_checkpoint.pop("operator_rng_state")
    checkpoint.write_text(json.dumps(legacy_checkpoint), encoding="utf-8")
    with telemetry.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"generation": 2, "partial": True}) + "\n")
    (outdir / "playbooks" / "playbook_g1.json").unlink()
    summary_g2 = run_evolution(
        dataset_dir=ds,
        outdir=outdir,
        backend=backend,
        evolver=evolver,
        meta_evolver=meta,
        ladder=ladder,
        config=EngineConfig(arm="rsi", generations=2, candidates_per_seed=1, seed=1, resume=True),
        agent_runner=runner,
        held_out_ladder=[LadderModel("strong-heldout", "held_out", "llm")],
    )
    telem_after = len((outdir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines())
    assert telem_after == telem_before + 1
    assert (outdir / "playbooks" / "playbook_g1.json").is_file()
    assert (outdir / "playbooks" / "meta_diff_g1.md").is_file()
    assert summary_g2["held_out_final_pass_rate"]["strong-heldout"] == 1.0
    expected_rng = random.Random(1)
    expected_rng.random()
    expected_rng.random()
    actual = json.loads((outdir / "g2_eval.json").read_text(encoding="utf-8"))["operator_rng_state"]
    assert actual == json.loads(json.dumps(expected_rng.getstate()))


def test_parallel_ladder_starts_both_models_and_returns_configured_order(tmp_path: Path):
    started = Barrier(2)

    class ConcurrentTrials:
        def run_trial(self, task_dir, agent, model, agent_runner):
            started.wait(timeout=3)
            return TrialResult(task_dir.name, agent, model, "test", 1.0, True, 0.0, 0)

    ladder = [LadderModel("qwen", "weak"), LadderModel("deepseek", "weak")]
    results = evaluate_task_on_ladder(tmp_path, ladder, ConcurrentTrials(), workers=2)
    assert [row["model"] for row in results] == ["qwen", "deepseek"]
    assert all(row["passed"] for row in results)


def test_parallel_lineage_streams_match_across_arms_and_resume(tmp_path: Path):
    dataset = tmp_path / "seeds"
    for spec in ADAPTER_REGISTRY["bird_sql"].build_starter_seeds():
        materialize_task(spec, dataset)
    ladder = [LadderModel("weak", "weak"), LadderModel("strong", "strong")]

    def run(arm, out, generations, resume=False):
        run_evolution(
            dataset, out, LocalSandboxBackend(), DeterministicMockEvolver(), ladder,
            EngineConfig(
                arm=arm, generations=generations, candidates_per_seed=2,
                adaptive_candidates=False, lineage_workers=2, resume=resume,
            ),
            agent_runner=lambda view, workspace, model: {},
        )
        telemetry = (out / "telemetry.jsonl").read_text(encoding="utf-8")
        fields = ("generation", "seed_id", "candidate_idx", "operator")
        return [tuple(row[key] for key in fields) for row in map(json.loads, telemetry.splitlines())]

    adaptive = run("rsi", tmp_path / "adaptive", 1)
    frozen_prefix = run("static", tmp_path / "frozen", 1)
    resumed = run("static", tmp_path / "frozen", 2, resume=True)
    complete = run("static", tmp_path / "direct", 2)
    assert len(adaptive) == 4
    assert adaptive == frozen_prefix == complete[:4]
    assert resumed == complete
    assert len(resumed) == 8


def test_naive_arm_shadow_coupled_gate_measures_goodhart_cascade(tmp_path: Path):
    ds = tmp_path / "seeds"
    materialize_task(_all_starter_specs()[0], ds)

    class VacuousGoodhartEvolver(BaseEvolver):
        def evolve(self, parent, operator, playbook, generation, arm, candidate_idx, repair_feedback=""):
            base = parent.to_spec()
            return HarborTaskSpec(
                **{
                    **base.to_dict(),
                    "task_id": f"{base.seed_id}_{arm}_g{generation}_c{candidate_idx}",
                    "generation": generation,
                    "arm": arm,
                    "parent_id": parent.task_id,
                    "operator_used": operator.name,
                    # Vacuous test passes oracle AND NOP -> slips past naive gate, caught by shadow coupled gate!
                    "test_script": (
                        "#!/usr/bin/env bash\n"
                        'LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"\nmkdir -p "$LOG_DIR"\n'
                        "python3 -c 'print(1)'\n"
                        'echo "1.0" > "$LOG_DIR/reward.txt"\n'
                    ),
                }
            )

    outdir = tmp_path / "naive_goodhart"
    summary = run_evolution(
        dataset_dir=ds,
        outdir=outdir,
        backend=LocalSandboxBackend(),
        evolver=VacuousGoodhartEvolver(),
        ladder=[LadderModel("w1", "weak", "llm"), LadderModel("s1", "strong", "llm")],
        config=EngineConfig(arm="naive", generations=1, candidates_per_seed=1, seed=1),
        agent_runner=lambda view, ws, model: {},
    )
    assert summary["by_generation"]["g1"]["gate_yield"] == 1.0
    assert summary["by_generation"]["g1"]["goodhart_cascade_rate"] == 1.0


def test_all_fail_never_triggers_early_stop():
    from src.metrics import score_task

    all_fail = score_task(p_weak=0.0, p_strong=0.0, fidelity=1.0, novelty=0.3)
    assert all_fail.fitness >= 0.55  # Raw score clears 0.55, but early stop MUST reject it!
    assert _should_early_stop(all_fail, threshold=0.55) is False

    good = score_task(p_weak=0.25, p_strong=0.75, fidelity=1.0, novelty=0.3)
    assert _should_early_stop(good, threshold=0.55) is True


# ---------------------------------------------------------------------------
# 5. Psychometrics (2PL-IRT Validation + Exact Sign-Flip) & Double-Blind Audit
# ---------------------------------------------------------------------------


def test_irt_2pl_validation_and_calibration():
    # Reject all-missing item and disconnected blocks
    with pytest.raises(ValueError, match="All-missing item"):
        fit_irt_2pl(np.array([[1.0, np.nan], [0.0, np.nan]]), ["m1", "m2"], ["i1", "i2"])
    with pytest.raises(ValueError, match="Disconnected"):
        fit_irt_2pl(
            np.array([[1.0, np.nan], [np.nan, 0.0]]),
            ["m1", "m2"],
            ["i1", "i2"],
            require_connected=True,
        )

    rng = np.random.default_rng(123)
    true_theta = np.linspace(-2.0, 2.0, 10)
    b_all = np.concatenate([np.full(25, -2.0), np.linspace(0.0, 2.0, 25)])
    a_all = np.concatenate([np.full(25, 0.8), np.full(25, 2.0)])
    probs = 1.0 / (1.0 + np.exp(-a_all[None, :] * (true_theta[:, None] - b_all[None, :])))
    Y = (rng.random(probs.shape) < probs).astype(float)
    Y[0, 35] = np.nan
    Y[9, 2] = np.nan

    models = [f"m{i}" for i in range(10)]
    items = [f"easy_{i}" for i in range(25)] + [f"hard_{i}" for i in range(25)]
    res = fit_irt_2pl(Y, models, items, max_iter=500)
    assert res.connected is True and res.n_components == 1
    assert spearman_rho(list(true_theta), [res.theta[m] for m in models]) >= 0.90
    assert kendall_tau(list(true_theta), [res.theta[m] for m in models]) >= 0.75
    assert res.test_information_curve(items[25:])["high_ability_area"] > res.test_information_curve(items[:25])["high_ability_area"]


def test_paired_bootstrap_exact_sign_flip_p_value():
    res = paired_bootstrap_ci([0.8, 0.75, 0.9, 0.85, 0.7, 0.88], [0.3, 0.35, 0.4, 0.25, 0.3, 0.32])
    assert res["p_value_method"] == "exact_sign_flip"
    assert res["ci_low"] > 0.0
    # Exact two-sided p-value for n=6 all positive is 2 / 2^6 = 0.03125 (never 0.0!)
    assert res["p_value"] == pytest.approx(0.0312, abs=0.0002)


def test_double_blind_audit_zero_leaks_fallback_exclusion_and_strict_scoring(tmp_path: Path):
    # Evolve mock G1 tasks for rsi & naive; verify ZERO arm leaks in BOTH packet.md AND sheet.json!
    ds = tmp_path / "seeds"
    for s in _all_starter_specs()[:2]:
        materialize_task(s, ds)

    def runner(view: AgentTaskView, ws: Path, model: str) -> dict:
        if view.generation == 0 or "strong" in model:
            matches = list(tmp_path.rglob(f"{view.task_id}/solution/solve.sh"))
            if matches:
                subprocess.run(["bash", str(matches[0])], cwd=str(ws), check=False)
        return {}

    for arm in ("rsi", "naive"):
        run_evolution(
            dataset_dir=ds,
            outdir=tmp_path / f"run_{arm}",
            backend=LocalSandboxBackend(),
            evolver=DeterministicMockEvolver(),
            ladder=[LadderModel("w1", "weak", "llm"), LadderModel("s1", "strong", "llm")],
            config=EngineConfig(arm=arm, generations=1, candidates_per_seed=1, seed=42),
            agent_runner=runner,
        )

    audit_dir = tmp_path / "audit_pack"
    meta = export_blind_audit_pack(
        {"rsi": tmp_path / "run_rsi" / "g1_selected", "naive": tmp_path / "run_naive" / "g1_selected"},
        audit_dir,
        samples_per_arm=2,
        seed=99,
    )
    assert meta["total_items"] == 4
    assert meta["leak_warnings"] == []
    packet_md = (audit_dir / "blind_review_packet.md").read_text(encoding="utf-8")
    assert ":naive:" not in packet_md and ":rsi:" not in packet_md
    assert "### Workspace Assets" in packet_md
    # Key is stored inside private/, not alongside reviewer files
    key_path = Path(meta["sealed_key_path"])
    assert key_path.parent.name == "private"

    # Strict scoring rejects string booleans and incomplete sheets
    rows = json.loads((audit_dir / "blind_review_sheet.json").read_text(encoding="utf-8"))
    bad_rows = [{**r, "verdict": "SOUND", "grind_flag": "false", "spec_clear": True} for r in rows]
    bad_path = audit_dir / "bad.json"
    bad_path.write_text(json.dumps(bad_rows), encoding="utf-8")
    with pytest.raises(ValueError, match="strict bool"):
        score_blind_audit(key_path, bad_path, bad_path)

    key_items = json.loads(key_path.read_text(encoding="utf-8"))["items"]
    ann_a = [
        {**r, "verdict": "SOUND" if key_items[r["blind_id"]]["arm"] == "rsi" else "FLAWED", "grind_flag": False, "spec_clear": True}
        for r in rows
    ]
    a_path = audit_dir / "ann_a.json"
    a_path.write_text(json.dumps(ann_a), encoding="utf-8")
    scored = score_blind_audit(key_path, a_path, a_path)
    assert scored["cohens_kappa"] == 1.0
    assert scored["by_arm"]["rsi"]["both_spec_clear"] == 2
    assert cohens_kappa(["SOUND", "SOUND"], ["SOUND", "SOUND"]) is None  # Degenerate kappa reported as None


# ---------------------------------------------------------------------------
# 6. CLI Smoke & Preflight Guard Tests
# ---------------------------------------------------------------------------


def test_cli_init_validate_mock_run_and_non_mock_preflight(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    seeds_dir = tmp_path / "pilot_g0"
    run_dir = tmp_path / "mock_rsi_run"

    assert subprocess.run(
        [sys.executable, "-m", "rsi_harbor", "init-seeds", "--out", str(seeds_dir)],
        cwd=str(repo_root), capture_output=True, text=True, check=False,
    ).returncode == 0

    p_val = subprocess.run(
        [sys.executable, "-m", "rsi_harbor", "validate", "--dataset", str(seeds_dir), "--backend", "local"],
        cwd=str(repo_root), capture_output=True, text=True, check=False,
    )
    assert p_val.returncode == 0 and "6/6 tasks passed coupled gate" in p_val.stdout

    # Non-mock local run MUST fail preflight immediately!
    p_bad = subprocess.run(
        [sys.executable, "-m", "rsi_harbor", "run", "--dataset", str(seeds_dir), "--outdir", str(tmp_path / "bad_out"), "--backend", "local"],
        cwd=str(repo_root), capture_output=True, text=True, check=False,
    )
    assert p_bad.returncode != 0 and "harbor-cli" in (p_bad.stderr + p_bad.stdout)
    assert not (tmp_path / "bad_out").exists()

    p_run = subprocess.run(
        [
            sys.executable, "-m", "rsi_harbor", "run",
            "--dataset", str(seeds_dir), "--outdir", str(run_dir),
            "--arm", "rsi", "--generations", "1", "--candidates-per-seed", "2", "--mock",
        ],
        cwd=str(repo_root), capture_output=True, text=True, check=False,
    )
    assert p_run.returncode == 0, p_run.stdout + p_run.stderr
    assert (run_dir / "summary.json").is_file()
