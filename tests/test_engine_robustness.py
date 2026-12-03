"""Regression test: a malformed LLMMetaEvolver reply keeps the current playbook instead of ending the run."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm_client import Completion

from rsi_harbor.adapters import ADAPTER_REGISTRY
from rsi_harbor.engine import LLMMetaEvolver
from rsi_harbor.playbook import build_default_playbook


class _ReplyClient:
    def __init__(self, reply: str):
        self.reply = reply

    def complete(self, model, messages, **kwargs):
        return Completion(self.reply, "", "stop")


def test_malformed_meta_reply_keeps_current_playbook():
    current = build_default_playbook(sorted(ADAPTER_REGISTRY))
    replies = [
        "not json at all",
        json.dumps({"version": 9, "parent_version": 8, "global_guardrails": [], "changelog": "no domains"}),
        json.dumps({"version": 9, "parent_version": 8, "global_guardrails": [], "changelog": "x", "domains": []}),
        json.dumps({"version": 9, "parent_version": 8, "global_guardrails": [], "changelog": "x",
                    "domains": {"unknown_domain": {}}}),
    ]
    for reply in replies:
        pb, diff = LLMMetaEvolver(_ReplyClient(reply), model="stub").update_playbook(current, [], 1)
        assert pb is current
        assert "skipped" in diff
