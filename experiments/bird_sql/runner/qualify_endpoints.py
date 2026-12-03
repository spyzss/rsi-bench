
"""Verify that each configured deployment accepts the 120,000-token evaluation request."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from urllib.parse import urlsplit

from run_bird_exp_v2 import Client, write_json


BUDGET = 120000


def main(key, run):
    if not key:
        raise SystemExit("Missing authorized API credential")
    candidates = json.loads((run / "endpoint-candidates.json").read_text(encoding="utf-8"))
    client = Client(run / "preflight", key, BUDGET)
    question = [{"role": "user", "content": "Output only the SQLite query SELECT 42; Do not explain."}]

    def probe(entry):
        model, original = entry
        modes = (True, False) if model == "qwen" else (None,)
        failures = []
        for stream in modes:
            deployment = original if stream is None else {**original, "stream": stream}
            try:
                reply = client.request_api(model, client.api_payload(model, question), deployment, timeout=40, attempts=1)
                if reply["finish_reason"] == "stop" and "42" in reply["content"]:
                    return model, deployment, {
                        "passed": True, "max_tokens": BUDGET, "served_model": reply["served_model"],
                        "finish_reason": reply["finish_reason"], "usage": reply["usage"],
                    }
                failures.append(f"Unexpected preflight finish {reply['finish_reason']}")
            except (RuntimeError, OSError, ValueError, KeyError) as error:
                failures.append(str(error))
        return model, original, {"passed": False, "max_tokens": BUDGET, "errors": failures}

    jobs = [(model, deployment) for model, deployments in candidates.items() for deployment in deployments]
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        replies = list(pool.map(probe, jobs))
    active = {"qwen": [], "deepseek": []}
    qwen_hosts = set()
    for model, deployment, result in replies:
        hostname = urlsplit(deployment["url"]).hostname
        if result["passed"] and (
            model != "qwen" or (hostname not in qwen_hosts and len(active[model]) < 4)
        ):
            active[model].append(deployment)
            if model == "qwen":
                qwen_hosts.add(hostname)
        print(model, deployment["label"], result["passed"], result.get("served_model", result.get("errors")),
              "stream", deployment.get("stream", True), flush=True)
    write_json(run / "endpoint-preflight.json", [
        {"model_role": model, **deployment, **result} for model, deployment, result in replies
    ])
    if not all(active.values()):
        raise RuntimeError("A solver family has no verified deployment that accepts max_tokens=120000.")
    write_json(run / "endpoints.json", active)
    print("Qualified deployment counts", {model: len(pool) for model, pool in active.items()}, flush=True)


if __name__ == "__main__":
    main(sys.stdin.readline().strip(), Path(sys.argv[1]))
