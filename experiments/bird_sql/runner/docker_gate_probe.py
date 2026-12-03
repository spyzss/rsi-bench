"""Replay trusted, generated BIRD fixtures in read-only Docker containers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import time
from uuid import uuid4

from rsi_harbor.gate import run_coupled_gate
from rsi_harbor.runtime import ExecutionBackend, TrialResult, parse_harbor_reward_dir
from rsi_harbor.task_format import discover_tasks


DRIVER = """#!/bin/bash
exec > /logs/verifier/probe.log 2>&1
set -euo pipefail
bash /probe/answer.sh
bash /tests/test.sh
"""


class DockerFixtureBackend(ExecutionBackend):
    name = "docker-fixture-probe"

    def __init__(self, root, image):
        self.root = root
        self.image = image

    def run_trial(self, task_dir, agent, model=None, timeout_sec=None, agent_runner=None):
        if model or agent_runner:
            raise ValueError("The fixture probe accepts deterministic scripts only.")
        if agent == "oracle":
            solution = task_dir / "solution/solve.sh"
        elif agent.startswith("script:"):
            solution = Path(agent.split(":", 1)[1])
        elif agent == "nop":
            solution = None
        else:
            raise ValueError(f"Unknown fixture agent {agent}.")

        name = "rsi-bird-fixture-" + uuid4().hex[:12]
        trial = self.root / task_dir.name / name
        inputs = trial / "inputs"
        logs = trial / "logs"
        inputs.mkdir(parents=True)
        logs.mkdir()
        (inputs / "run.sh").write_text(DRIVER, encoding="utf-8")
        if solution is None:
            (inputs / "answer.sh").write_text("exit 0\n", encoding="utf-8")
        else:
            shutil.copyfile(solution, inputs / "answer.sh")
        mounted = (
            (inputs, "/probe", True),
            (task_dir / "tests", "/tests", True),
            (logs, "/logs/verifier", False),
        )
        args = [
            "docker", "run", "--name", name, "--rm", "--pull=never", "--read-only",
            "--network", "none", "--log-driver", "none", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--tmpfs",
            "/workspace:rw,noexec,nosuid,size=16m", "--env", "WORKSPACE_DIR=/workspace",
            "--workdir", "/workspace", "--entrypoint", "/bin/bash",
        ]
        for path, target, readonly in mounted:
            args.extend(("--mount", f"type=bind,src={path},dst={target}" + (",readonly" if readonly else "")))
        args.extend((self.image, "/probe/run.sh"))
        start = time.monotonic()
        try:
            result = subprocess.run(args, capture_output=True, text=True, timeout=timeout_sec or 60)
            returncode, stderr = result.returncode, result.stderr
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=15, check=False)
            returncode, stderr = 124, "Container verification timed out"
        reward, meta, error = parse_harbor_reward_dir(logs)
        error = stderr.strip() or f"Docker returned {returncode}" if returncode else error
        meta["trial"] = str(trial)
        return TrialResult(task_dir.name, agent, model, self.name, 0 if error else reward,
                           not error and reward == 1, time.monotonic() - start, returncode,
                           error=bool(error), error_reason=error, metadata=meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    tasks = discover_tasks(args.dataset)
    if not tasks:
        raise ValueError("Expected at least one task.")
    backend = DockerFixtureBackend(args.out, args.image)

    def check(task):
        receipt = run_coupled_gate(task.path, backend).to_dict()
        print(f"{task.task_id} {receipt['details']}", flush=True)
        return {"task": task.task_id, **receipt}

    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(check, tasks))
    (args.out / "gate-receipt.json").write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
    return 0 if all(item["passed"] for item in receipts) else 1


if __name__ == "__main__":
    raise SystemExit(main())
