"""Serve the screenshot's three Codex roles from an authenticated Codex CLI."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
from pathlib import PurePosixPath
from shlex import quote
import subprocess
import time

from src.frontier_eval import _call_codex, _call_codex_evolver


MODEL = "gpt-6.2-sol"


def complete(entry):
    used = _call_codex_evolver if entry["role"] == "author" else _call_codex
    started = time.monotonic()
    content, error = used(entry["prompt"], MODEL, "medium", 180)
    if not content:
        content, error = used(entry["prompt"], MODEL, "medium", 180)
    return {"model": MODEL, "role": entry["role"], "content": content,
            "error": "" if content else (error or "empty completion"), "seconds": time.monotonic() - started}


def run(root, ssh, workers):
    request_dir, response_dir = root / "spool/requests", root / "spool/responses"
    queue = (
        "from pathlib import Path\n"
        f"requests=Path({str(request_dir)!r})\n"
        f"responses=Path({str(response_dir)!r})\n"
        "for p in sorted(requests.glob('*.json')):\n"
        "    if not (responses/p.name).is_file(): print(p.read_text().strip().replace(chr(10),' '))\n"
    )

    def remote(cmd, payload=None):
        for i in range(3):
            try:
                result = subprocess.run([*ssh, cmd], input=payload, text=True, encoding="utf-8",
                                        capture_output=True, timeout=40)
                if result.returncode == 0:
                    return result.stdout
                if result.returncode != 255:
                    raise RuntimeError(result.stderr.strip())
            except subprocess.TimeoutExpired:
                pass
            time.sleep(2 ** i)
        raise RuntimeError("SSH bridge transport failed")

    status_path = quote(str(root / "exit-code"))
    active = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            status = remote(f"test ! -f {status_path} || cat {status_path}").strip()
            if status:
                if status != "0":
                    raise RuntimeError(f"Experiment exited with code {status}")
                return
            pending = remote("python3 -B -c " + quote(queue))
            for line in pending.splitlines():
                if len(active) >= workers:
                    break
                entry = json.loads(line)
                identifier, role = entry["id"], entry["role"]
                fingerprint = hashlib.sha256(f"{role}\n{entry['prompt']}".encode()).hexdigest()
                if identifier != fingerprint or role not in ("author", "meta", "solve"):
                    raise ValueError("Unexpected Codex request")
                if identifier not in active.values():
                    active[pool.submit(complete, entry)] = identifier
            if not active:
                time.sleep(4)
                continue
            done, _ = wait(active, timeout=3, return_when=FIRST_COMPLETED)
            for job in done:
                destination = str(response_dir / (active.pop(job) + ".json"))
                receipt = job.result()
                remote(f"umask 077; cat > {quote(destination + '.incoming')} && "
                       f"mv {quote(destination + '.incoming')} {quote(destination)}",
                       json.dumps(receipt, ensure_ascii=True) + "\n")
                print(receipt["role"], round(receipt["seconds"], 1), receipt["error"] or "saved", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=PurePosixPath, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.run_dir, ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
                       "-i", args.identity, "-p", str(args.port), args.host], args.workers)


if __name__ == "__main__":
    main()
