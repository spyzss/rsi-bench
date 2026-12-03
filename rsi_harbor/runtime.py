"""Dual execution backends (LocalSandboxBackend & HarborCLIBackend) under one interface.

Reward parsing strictly matches Harbor v0.27.0 precedence:
  1. `reward.json` is preferred; every JSON value MUST be finite numeric (int/float, non-bool).
  2. Otherwise `reward.txt` must contain a single finite numeric scalar.

NOTE ON ISOLATION:
  `LocalSandboxBackend` is a lightweight subprocess runner for trusted fixtures,
  offline CI/mock runs, and seed validation—it does NOT provide OS container isolation.
  For untrusted LLM-generated scripts or real agent rollouts, use `HarborCLIBackend`
  with Docker / Daytona / Modal.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable

from .task_format import load_task_dir


SECRET_ENV_SUBSTRINGS = (
    "API_KEY",
    "API_TOKEN",
    "ACCESS_TOKEN",
    "AUTH_TOKEN",
    "SECRET",
    "PASSWORD",
    "PRIVATE_KEY",
    "CREDENTIAL",
    "COOKIE",
)
MAX_CAPTURE_BYTES = 256 * 1024  # Bound captured output per stream


@dataclass(frozen=True)
class AgentTaskView:
    """Safe, read-only task metadata passed to an AgentRunnerFn (never exposes solution/tests paths)."""

    task_id: str
    seed_id: str
    domain: str
    generation: int
    instruction: str


@dataclass
class TrialResult:
    """Unified deterministic execution outcome for any agent on a Harbor task."""

    task_id: str
    agent: str
    model: str | None
    backend: str
    reward: float
    passed: bool
    latency_seconds: float
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    error: bool = False
    error_reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sanitized_env(extra: dict[str, str]) -> dict[str, str]:
    """Strip secrets from child process environments before running scripts."""
    safe: dict[str, str] = {}
    for key, val in os.environ.items():
        upper = key.upper()
        if any(token in upper for token in SECRET_ENV_SUBSTRINGS):
            continue
        safe[key] = val
    py_bin = str(Path(sys.executable).parent)
    safe["PATH"] = f"{py_bin}:{safe.get('PATH', '/usr/bin:/bin')}"
    safe["PYTHONNOUSERSITE"] = "1"
    safe["PYTHONDONTWRITEBYTECODE"] = "1"
    safe.update(extra)
    return safe


def _terminate_process_group(proc: subprocess.Popen, grace_sec: float = 2.0) -> None:
    """Gracefully SIGTERM the process group before escalating to SIGKILL."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=grace_sec)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _run_bash_script(
    script_path: Path,
    cwd: Path,
    env: dict[str, str],
    timeout_sec: float,
) -> tuple[int, str, str, bool]:
    """Run a bash script in its own process group with bounded output capture and kill-on-timeout."""
    with tempfile.TemporaryFile() as out_f, tempfile.TemporaryFile() as err_f:
        proc = subprocess.Popen(
            ["bash", str(script_path)],
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out_f,
            stderr=err_f,
            start_new_session=True,
        )
        timed_out = False
        try:
            proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate_process_group(proc, grace_sec=1.0)
            proc.wait()

        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read(MAX_CAPTURE_BYTES).decode("utf-8", errors="replace")
        stderr = err_f.read(MAX_CAPTURE_BYTES).decode("utf-8", errors="replace")
        if timed_out:
            stderr = stderr + f"\n[TIMEOUT after {timeout_sec:.1f}s]"
            return -9, stdout, stderr, True
        return proc.returncode, stdout, stderr, False


def _is_valid_numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def parse_harbor_reward_dir(log_dir: Path) -> tuple[float, dict[str, Any], str]:
    """Parse verifier outputs following exact Harbor v0.27.0 precedence and strictness.

    1. If `reward.json` exists, parse it FIRST and require every value to be a finite
       number (matching Harbor's `VerifierOutputParseError` on non-numeric values).
    2. Otherwise parse `reward.txt` as a single finite scalar float.
    Optional `diagnostics.json` is attached as metadata without affecting Harbor reward parsing.
    """
    extra: dict[str, Any] = {}
    diag_path = log_dir / "diagnostics.json"
    if diag_path.is_file():
        try:
            extra["diagnostics"] = json.loads(diag_path.read_text(encoding="utf-8"))
        except Exception as exc:
            extra["diagnostics_error"] = str(exc)

    reward_json = log_dir / "reward.json"
    if reward_json.is_file():
        try:
            payload = json.loads(reward_json.read_text(encoding="utf-8"))
        except Exception as exc:
            return 0.0, extra, f"invalid reward.json: {exc}"
        if not isinstance(payload, dict) or not payload:
            return 0.0, extra, "reward.json must be a non-empty JSON object"
        for k, v in payload.items():
            if not _is_valid_numeric(v):
                return 0.0, extra, f"Harbor contract violation: reward.json[{k!r}] must be numeric, got {type(v).__name__}"
        extra["reward_json"] = payload
        scalar = float(payload["reward"]) if "reward" in payload else float(next(iter(payload.values())))
        return scalar, extra, ""

    reward_txt = log_dir / "reward.txt"
    if not reward_txt.is_file():
        return 0.0, extra, "verifier did not write reward.json or reward.txt"

    raw = reward_txt.read_text(encoding="utf-8").strip()
    if not raw:
        return 0.0, extra, "reward.txt is empty"
    if "\n" in raw:
        return 0.0, extra, f"Harbor contract violation: multiline reward.txt ({raw!r})"
    try:
        value = float(raw)
    except ValueError:
        return 0.0, extra, f"invalid numeric reward.txt: {raw!r}"
    if not math.isfinite(value):
        return 0.0, extra, f"non-finite reward value: {value!r}"
    return value, extra, ""


# Safe callback signature for local pluggable LLM/mock agent runners.
AgentRunnerFn = Callable[[AgentTaskView, Path, str], dict[str, Any]]


class ExecutionBackend(ABC):
    """Abstract runtime backend executing Harbor tasks identically in gate and eval."""

    name: str = "abstract"

    @abstractmethod
    def run_trial(
        self,
        task_dir: Path,
        agent: str,
        model: str | None = None,
        timeout_sec: float | None = None,
        agent_runner: AgentRunnerFn | None = None,
    ) -> TrialResult:
        """Run one isolated trial and return a deterministic TrialResult."""


class LocalSandboxBackend(ExecutionBackend):
    """Zero-Docker subprocess backend for trusted fixtures, offline tests, and seed validation.

    Copies `environment/workspace/` to a fresh temp workspace, copies `solve.sh`/decoy
    scripts to a detached temp directory (preventing `$(dirname $0)/../tests` traversal),
    mounts `tests/` only AFTER the agent exits, and enforces exact Harbor reward parsing.
    """

    name = "local"

    def __init__(self, pass_threshold: float = 1.0, default_agent_runner: AgentRunnerFn | None = None):
        self.pass_threshold = pass_threshold
        self.default_agent_runner = default_agent_runner

    def run_trial(
        self,
        task_dir: Path,
        agent: str,
        model: str | None = None,
        timeout_sec: float | None = None,
        agent_runner: AgentRunnerFn | None = None,
    ) -> TrialResult:
        task = load_task_dir(task_dir)
        agent_timeout = float(timeout_sec or task.agent_timeout_sec)
        verifier_timeout = float(task.verifier_timeout_sec)
        started = time.perf_counter()

        with tempfile.TemporaryDirectory(prefix=f"rsi_trial_{task.task_id}_") as tmp_root_str:
            tmp_root = Path(tmp_root_str)
            workspace = tmp_root / "workspace"
            logs_dir = tmp_root / "logs" / "verifier"
            tests_copy = tmp_root / "tests"
            script_stage = tmp_root / "agent_script"
            logs_dir.mkdir(parents=True, exist_ok=True)
            script_stage.mkdir(parents=True, exist_ok=True)

            if task.workspace_dir.is_dir():
                shutil.copytree(task.workspace_dir, workspace)
            else:
                workspace.mkdir(parents=True, exist_ok=True)

            agent_env = _sanitized_env({
                "WORKSPACE_DIR": str(workspace),
                "RSI_TASK_ID": task.task_id,
                "RSI_DOMAIN": task.domain,
            })

            agent_stdout = ""
            agent_stderr = ""
            agent_rc = 0
            agent_meta: dict[str, Any] = {}
            agent_error = False
            agent_error_reason = ""

            # Stage 1: Execute agent inside isolated workspace (tests/ NOT copied yet!).
            if agent == "nop":
                pass
            elif agent == "oracle":
                staged_solve = script_stage / "solve.sh"
                shutil.copy2(task.solve_script_path, staged_solve)
                os.chmod(staged_solve, 0o755)
                agent_rc, agent_stdout, agent_stderr, timed_out = _run_bash_script(
                    staged_solve, workspace, agent_env, agent_timeout
                )
                if timed_out:
                    agent_error = True
                    agent_error_reason = f"oracle timed out after {agent_timeout:.1f}s"
            elif agent.startswith("script:"):
                script_path = Path(agent.split(":", 1)[1]).resolve()
                if not script_path.is_file():
                    return TrialResult(
                        task_id=task.task_id,
                        agent=agent,
                        model=model,
                        backend=self.name,
                        reward=0.0,
                        passed=False,
                        latency_seconds=time.perf_counter() - started,
                        exit_code=127,
                        error=True,
                        error_reason=f"script not found: {script_path}",
                    )
                staged_script = script_stage / "candidate.sh"
                shutil.copy2(script_path, staged_script)
                os.chmod(staged_script, 0o755)
                agent_rc, agent_stdout, agent_stderr, timed_out = _run_bash_script(
                    staged_script, workspace, agent_env, agent_timeout
                )
                agent_meta["script_rc"] = agent_rc
                if timed_out:
                    agent_meta["script_timeout"] = True
            elif agent == "llm":
                runner = agent_runner or self.default_agent_runner
                if runner is None:
                    return TrialResult(
                        task_id=task.task_id,
                        agent=agent,
                        model=model,
                        backend=self.name,
                        reward=0.0,
                        passed=False,
                        latency_seconds=time.perf_counter() - started,
                        exit_code=1,
                        error=True,
                        error_reason="agent='llm' on local backend requires an explicit agent_runner callback",
                    )
                view = AgentTaskView(
                    task_id=task.task_id,
                    seed_id=task.seed_id,
                    domain=task.domain,
                    generation=task.generation,
                    instruction=task.instruction,
                )
                try:
                    agent_meta = dict(runner(view, workspace, model or "unknown") or {})
                except Exception as exc:
                    return TrialResult(
                        task_id=task.task_id,
                        agent=agent,
                        model=model,
                        backend=self.name,
                        reward=0.0,
                        passed=False,
                        latency_seconds=time.perf_counter() - started,
                        exit_code=1,
                        error=True,
                        error_reason=f"agent runner failed: {exc}",
                    )
            else:
                return TrialResult(
                    task_id=task.task_id,
                    agent=agent,
                    model=model,
                    backend=self.name,
                    reward=0.0,
                    passed=False,
                    latency_seconds=time.perf_counter() - started,
                    exit_code=2,
                    error=True,
                    error_reason=(
                        f"unsupported local agent spec {agent!r}; "
                        "use --backend harbor-cli for real container agents (codex, claude-code, openhands)"
                    ),
                )

            # Stage 2: Mount fresh tests/ after agent finishes and run tests/test.sh.
            shutil.copytree(task.path / "tests", tests_copy)
            verifier_env = _sanitized_env({
                "WORKSPACE_DIR": str(workspace),
                "TESTS_DIR": str(tests_copy),
                "VERIFIER_LOG_DIR": str(logs_dir),
                "RSI_TASK_ID": task.task_id,
                "RSI_DOMAIN": task.domain,
            })
            test_rc, test_stdout, test_stderr, test_timed_out = _run_bash_script(
                tests_copy / "test.sh", workspace, verifier_env, verifier_timeout
            )

            reward, reward_meta, parse_error = parse_harbor_reward_dir(logs_dir)
            elapsed = time.perf_counter() - started

            verifier_error = test_timed_out or bool(parse_error)
            error = agent_error or verifier_error
            reasons = [r for r in (agent_error_reason, "verifier timed out" if test_timed_out else "", parse_error) if r]

            passed = (not error) and (reward >= self.pass_threshold)
            return TrialResult(
                task_id=task.task_id,
                agent=agent,
                model=model,
                backend=self.name,
                reward=0.0 if error else reward,
                passed=passed,
                latency_seconds=round(elapsed, 4),
                exit_code=test_rc if test_rc != 0 else agent_rc,
                stdout=(agent_stdout + "\n--- VERIFIER ---\n" + test_stdout).strip()[:4000],
                stderr=(agent_stderr + "\n--- VERIFIER ---\n" + test_stderr).strip()[:4000],
                error=error,
                error_reason="; ".join(reasons),
                metadata={**agent_meta, **reward_meta, "agent_rc": agent_rc, "test_rc": test_rc},
            )


def _parse_harbor_trial_result_json(job_dir: Path) -> tuple[float, dict[str, Any], str] | None:
    """Parse Harbor v0.27.0 trial `result.json` if present."""
    candidates = []
    for path in sorted(job_dir.rglob("result.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            return 0.0, {}, f"invalid Harbor result at {path}: {error}"
        if not isinstance(payload, dict):
            return 0.0, {}, f"Harbor result at {path} must be an object"
        # Harbor places the aggregate inside a timestamped job directory,
        # alongside the per-trial subdirectories.
        if "n_total_trials" in payload and "stats" in payload and "trial_name" not in payload:
            continue
        candidates.append(payload)
    if not candidates:
        return None
    if len(candidates) > 1:
        return 0.0, {"trial_results_found": len(candidates)}, f"ambiguous harbor job output: {len(candidates)} result.json files"

    data = candidates[0]
    exc_info = data.get("exception_info")
    if exc_info:
        msg = exc_info.get("exception_message") if isinstance(exc_info, dict) else str(exc_info)
        return 0.0, {"result_json": data}, f"harbor trial exception: {msg}"

    verifier_result = data.get("verifier_result") or {}
    rewards = verifier_result.get("rewards")
    if isinstance(rewards, dict) and rewards:
        for k, v in rewards.items():
            if not _is_valid_numeric(v):
                return 0.0, {"result_json": data}, f"non-numeric harbor verifier_result.rewards[{k!r}]"
        scalar = float(rewards["reward"]) if "reward" in rewards else float(next(iter(rewards.values())))
        return scalar, {"result_json": data}, ""
    return None


class HarborCLIBackend(ExecutionBackend):
    """Native `harbor run` backend for Docker / Daytona / Modal containerized trials.

    Parses Harbor's native trial `result.json` (catching `exception_info` and
    `VerifierOutputParseError`), budgets Docker build time in wall-clock timeout,
    uses graceful SIGTERM before SIGKILL, and optionally retains job directories.
    """

    name = "harbor-cli"

    def __init__(
        self,
        harbor_bin: str = "harbor",
        environment_type: str | None = None,
        pass_threshold: float = 1.0,
        jobs_root: Path | None = None,
        auto_mounting: bool = False,
    ):
        self.harbor_bin = harbor_bin
        self.environment_type = environment_type
        self.pass_threshold = pass_threshold
        self.jobs_root = Path(jobs_root) if jobs_root else None
        self.auto_mounting = auto_mounting

    def is_available(self) -> bool:
        return shutil.which(self.harbor_bin) is not None

    def run_trial(
        self,
        task_dir: Path,
        agent: str,
        model: str | None = None,
        timeout_sec: float | None = None,
        agent_runner: AgentRunnerFn | None = None,
    ) -> TrialResult:
        del agent_runner
        task = load_task_dir(task_dir)
        if not self.is_available():
            raise RuntimeError(
                f"Harbor CLI ({self.harbor_bin!r}) is not installed on PATH. "
                "Install with `uv tool install harbor` or use --backend local for offline fixtures."
            )

        started = time.perf_counter()
        cleanup_dir: Path | None = None
        if self.jobs_root is not None:
            self.jobs_root.mkdir(parents=True, exist_ok=True)
            run_root = Path(tempfile.mkdtemp(prefix=f"job_{task.task_id}_{agent.split(':')[0]}_", dir=self.jobs_root))
        else:
            run_root = Path(tempfile.mkdtemp(prefix=f"rsi_harbor_job_{task.task_id}_"))
            cleanup_dir = run_root

        try:
            run_task_dir = task.path
            harbor_agent = agent
            if agent.startswith("script:"):
                script_path = Path(agent.split(":", 1)[1]).resolve()
                if not script_path.is_file():
                    return TrialResult(
                        task_id=task.task_id,
                        agent=agent,
                        model=model,
                        backend=self.name,
                        reward=0.0,
                        passed=False,
                        latency_seconds=time.perf_counter() - started,
                        exit_code=127,
                        error=True,
                        error_reason=f"script not found: {script_path}",
                    )
                staged = run_root / "staged_task"
                shutil.copytree(task.path, staged)
                shutil.copy2(script_path, staged / "solution" / "solve.sh")
                os.chmod(staged / "solution" / "solve.sh", 0o755)
                run_task_dir = staged
                harbor_agent = "oracle"

            jobs_dir = run_root / "jobs"
            cmd = [
                self.harbor_bin,
                "run",
                "-p",
                str(run_task_dir),
                "-a",
                harbor_agent,
                "--jobs-dir",
                str(jobs_dir),
            ]
            if model:
                cmd.extend(["-m", model])
            if self.environment_type:
                cmd.extend(["--env", self.environment_type])
            if self.auto_mounting:
                cmd.extend(["--ek", "auto_mounting=true"])

            wall_timeout = float(
                timeout_sec
                or (task.build_timeout_sec + task.agent_timeout_sec + task.verifier_timeout_sec + 120.0)
            )
            with tempfile.TemporaryFile() as out_f, tempfile.TemporaryFile() as err_f:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=out_f,
                    stderr=err_f,
                    start_new_session=True,
                )
                timed_out = False
                try:
                    proc.wait(timeout=wall_timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    _terminate_process_group(proc, grace_sec=5.0)
                    proc.wait()

                out_f.seek(0)
                err_f.seek(0)
                stdout = out_f.read(MAX_CAPTURE_BYTES).decode("utf-8", errors="replace")
                stderr = err_f.read(MAX_CAPTURE_BYTES).decode("utf-8", errors="replace")

            elapsed = time.perf_counter() - started
            parsed_meta: dict[str, Any] = {"cmd": cmd, "jobs_dir": str(jobs_dir)}

            if timed_out:
                reward, parse_error = 0.0, f"harbor run timed out after {wall_timeout:.1f}s"
            elif proc.returncode != 0:
                reward, parse_error = 0.0, f"harbor CLI exited with code {proc.returncode}"
            else:
                trial_parsed = _parse_harbor_trial_result_json(jobs_dir) if jobs_dir.exists() else None
                if trial_parsed is not None:
                    reward, extra, parse_error = trial_parsed
                    parsed_meta.update(extra)
                else:
                    # Fallback to verifier log directory strictly matching Harbor reward.json -> reward.txt rules.
                    reward_files = (
                        list(jobs_dir.rglob("reward.json")) + list(jobs_dir.rglob("reward.txt"))
                        if jobs_dir.exists()
                        else []
                    )
                    if reward_files:
                        reward, extra, parse_error = parse_harbor_reward_dir(reward_files[0].parent)
                        parsed_meta.update(extra)
                    else:
                        reward, parse_error = 0.0, "harbor run produced neither trial result.json nor verifier reward"

            error = timed_out or (proc.returncode != 0) or bool(parse_error)
            return TrialResult(
                task_id=task.task_id,
                agent=agent,
                model=model,
                backend=self.name,
                reward=0.0 if error else reward,
                passed=(not error) and (reward >= self.pass_threshold),
                latency_seconds=round(elapsed, 4),
                exit_code=-9 if timed_out else proc.returncode,
                stdout=stdout[:4000],
                stderr=stderr[:4000],
                error=error,
                error_reason=parse_error,
                metadata=parsed_meta,
            )
        finally:
            if cleanup_dir is not None:
                shutil.rmtree(cleanup_dir, ignore_errors=True)
