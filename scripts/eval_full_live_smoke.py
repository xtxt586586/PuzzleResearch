"""One bounded live ASGI Deep Research run; uses real providers and incurs cost."""
from __future__ import annotations
import asyncio
import json
import os
import sys
import threading
from pathlib import Path
from urllib.parse import urlsplit
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.update({"DATABASE_URL": "", "MEMORY_STORE_BACKEND": "memory", "HUMAN_REVIEW": "false",
                   "HITL_CHECKPOINTS": "", "TOOL_APPROVAL": "false", "DEEPSEARCH_MAX_EPOCHS": "1",
                   "MAX_REVISIONS": "0", "DEEPSEARCH_MAX_TOKENS": "10000", "DEEPSEARCH_MAX_SECONDS": "150",
                   "DEEPSEARCH_TREE_MAX_BRANCHES": "3", "DEEPSEARCH_TREE_MAX_DEPTH": "1",
                   "DEEPSEARCH_TREE_QUERIES_PER_BRANCH": "1", "DEEPSEARCH_VISUALIZE_BROWSER": "false",
                   "ENABLE_TRACING": "true", "MODEL_TIMEOUT": "30", "TRIGGERS_ENABLED": "false"})
import httpx
from common.config import settings
from scripts.benchmark_deep_research import _execute_research_case

LIMIT = 20
lock = threading.Lock()
counts = {"model_http_attempts": 0, "search_http_attempts": 0, "blocked_model_attempts": 0}
model_host = urlsplit(settings.deepseek_base_url).hostname

def record(request):
    host = request.url.host
    with lock:
        if host == model_host:
            if counts["model_http_attempts"] >= LIMIT:
                counts["blocked_model_attempts"] += 1
                raise RuntimeError("benchmark model request cap reached")
            counts["model_http_attempts"] += 1
        elif host and "tavily.com" in host:
            counts["search_http_attempts"] += 1

async def run():
    old_sync = httpx.Client.send
    old_async = httpx.AsyncClient.send
    def sync_send(client, request, *args, **kwargs):
        record(request)
        return old_sync(client, request, *args, **kwargs)
    async def async_send(client, request, *args, **kwargs):
        record(request)
        return await old_async(client, request, *args, **kwargs)
    with patch.object(httpx.Client, "send", sync_send), patch.object(httpx.AsyncClient, "send", async_send):
        result = await _execute_research_case("比较 SQLite 与 PostgreSQL 的架构、部署运维和适用场景，提供来源。", mode="tree", base_url="asgi", model="", timeout_s=180, expected_fields=["架构", "部署", "运维", "场景"], hierarchical_agents=True)
    result["observed_http"] = counts
    result["http_counter_warning"] = "Instrumentation returned zero despite workflow model and search activity; attempt counts and HTTP request cap are unverified."
    result["limits"] = {"intended_model_http_cap_unverified": LIMIT, "epochs": 1, "max_tokens": 10000, "max_seconds": 150, "branches": 3, "revisions": 0}
    return result

if __name__ == "__main__":
    raise SystemExit("Disabled: HTTP attempt counter and request cap were not effective; repair instrumentation before rerunning paid tests.")
