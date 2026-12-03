"""Stage a BIRD task for Harbor using an existing image and Shanghai bind mounts."""

import argparse
import json
from math import ceil
from pathlib import Path
import re
import shutil


def stage(task, root, image):
    root.mkdir(parents=True, exist_ok=False)
    trial = root / task.name
    trial.mkdir()
    work = root / "workspace"
    shutil.copytree(task / "environment/workspace", work)
    for name in ("instruction.md", "rsi_meta.json"):
        shutil.copyfile(task / name, trial / name)
    for name in ("solution", "tests", "decoys"):
        shutil.copytree(task / name, trial / name)
    task_toml = (task / "task.toml").read_text(encoding="utf-8")
    test_bytes = sum(path.stat().st_size for path in (trial / "tests").rglob("*") if path.is_file())
    tests_mib = ceil(test_bytes / (1024 * 1024)) + 32
    memory = max(1024, tests_mib + 512)
    task_toml = re.sub(r"(?m)^memory_mb = \d+$", f"memory_mb = {memory}", task_toml)
    fields = [
        "[environment]",
        f"docker_image = {json.dumps(image)}",
        'workdir = "/workspace"',
    ]
    (trial / "task.toml").write_text(task_toml.replace("[environment]", "\n".join(fields), 1), encoding="utf-8")
    config = {
        "services": {
            "main": {
                "read_only": True,
                "network_mode": "none",
                "pull_policy": "never",
                "working_dir": "/workspace",
                "logging": {"driver": "none"},
                "cap_drop": ["ALL"],
                "security_opt": ["no-new-privileges:true"],
                "environment": {"WORKSPACE_DIR": "/workspace", "PYTHONDONTWRITEBYTECODE": "1"},
                "volumes": [{"type": "bind", "source": str(work), "target": "/workspace"}],
                "tmpfs": ["/solution:rw,exec,nosuid,size=16m", f"/tests:rw,exec,nosuid,size={tests_mib}m",
                          "/tmp:rw,exec,nosuid,size=128m"],
            }
        }
    }
    (trial / "environment").mkdir()
    (trial / "environment/docker-compose.yaml").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    print(stage(args.task.resolve(), args.out.resolve(), args.image))


if __name__ == "__main__":
    main()
