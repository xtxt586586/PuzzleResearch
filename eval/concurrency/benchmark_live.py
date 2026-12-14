"""Compare fixed research workers with real model calls and fixture evidence.

Paid: exactly three attempted model requests per complete run, no retries.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from agent.core.model_factory import ModelFactory
from agent.workflows.coordinator import _build_research_tasks
from agent.workflows.research_agent import ResearchAgent, ResearchTask
from common.config import settings
from eval.concurrency.benchmark import SUBTOPICS, TOPIC, build_graph

FIXTURES = {
    SUBTOPICS[0]: "SQLite 是进程内数据库，PostgreSQL 使用客户端服务端架构。",
    SUBTOPICS[1]: "SQLite 通常无需独立服务；PostgreSQL 需要管理数据库服务。",
    SUBTOPICS[2]: "SQLite 适合简单本地部署；PostgreSQL 运维更复杂但具备更多服务端能力。",
}


def run_case(limit: int, iteration: int, model, search_provider=None) -> dict:
    lock = threading.Lock()
    active = peak = requests = searches = 0
    observations = []
    search_observations = []
    task_state = {"input": TOPIC, "research_plan": SUBTOPICS, "deepsearch_epoch": 1}
    tasks = _build_research_tasks(task_state, SUBTOPICS)
    if len(tasks) != 3:
        raise RuntimeError("fixed task construction failed")

    def search(*, query, max_results):
        nonlocal searches
        with lock:
            searches += 1
        if search_provider is not None:
            results = search_provider.search(TOPIC + " " + query, max_results=2)
            with lock:
                search_observations.append({"topic": query, "result_count": len(results),
                                            "urls": [item.get("url", "") for item in results]})
            return {"results": results}
        return {"results": [{"query": query, "title": query,
                "url": f"https://example.test/{SUBTOPICS.index(query)}", "snippet": FIXTURES[query]}]}

    def branch(state, config):
        nonlocal active, peak, requests
        task = ResearchTask.model_validate(state["active_research_task"])
        agent = ResearchAgent({"web_search": search})
        def execute(context):
            nonlocal active, peak, requests
            search_results = context.call_tool("web_search", query=task.topic, max_results=1)["results"]
            if not search_results:
                raise RuntimeError("search returned no results")
            evidence = str(search_results[0].get("snippet", ""))[:800]
            prompt = f"研究主题：{TOPIC}。子问题：{task.topic}。仅依据以下资料，用两句话概括并说明不确定性：{evidence}"
            with lock:
                requests += 1
                active += 1
                peak = max(peak, active)
            try:
                response = model.invoke([HumanMessage(content=prompt)])
                usage = getattr(response, "usage_metadata", None)
                with lock:
                    observations.append({"task_id": task.task_id, "outcome": "ok", "usage": dict(usage) if isinstance(usage, dict) else None,
                                         "nonempty": bool(str(response.content or "").strip())})
                return {"summary": str(response.content or "")}
            except Exception as exc:
                with lock:
                    observations.append({"task_id": task.task_id, "outcome": "error", "error_type": type(exc).__name__})
                raise
            finally:
                with lock:
                    active -= 1
        outcome = agent.run(task, execute).model_dump(mode="json")
        return {"research_agent_results": [outcome], "search_results": outcome["findings"], "sources": outcome["findings"],
                "research_tree": {}, "summary_notes": [], "deepsearch_artifacts": {}}

    initial = {**task_state, "research_tasks": tasks, "research_task_parallel_limit": limit,
               "deepsearch_artifacts": {"research_budget": {"max_tokens": 50000, "tokens_used": 0,
                   "max_seconds": 300, "elapsed_seconds": 0, "searches_used": 0, "stop_reason": ""}}}
    graph = build_graph()
    started = time.perf_counter()
    with patch("agent.core.graph.deep_tree_search_node", side_effect=branch):
        result = graph.invoke(initial, {"configurable": {"thread_id": f"live-{limit}-{iteration}"}})
    elapsed = (time.perf_counter() - started) * 1000
    outcomes = result.get("research_agent_results", [])
    expected = {task["task_id"] for task in tasks}
    actual = {item.get("task_id") for item in outcomes}
    usages = [item.get("usage") for item in observations if item.get("outcome") == "ok"]
    totals = {key: sum(int(u.get(key, 0) or 0) for u in usages) if usages and all(isinstance(u, dict) and key in u for u in usages) else None
              for key in ("input_tokens", "output_tokens", "total_tokens")}
    return {"limit": limit, "iteration": iteration, "elapsed_ms": round(elapsed, 2), "peak_model_requests": peak,
            "tasks_expected": 3, "completed": sum(o.get("status") == "completed" for o in outcomes),
            "failed": sum(o.get("status") in ("failed", "partial", "empty") for o in outcomes),
            "missing": len(expected - actual), "result_ids_match": expected == actual,
            "fixture_evidence_count": len(result.get("search_results", [])), "fixture_tool_calls": searches,
            "search_provider": "tavily" if search_provider is not None else "fixture",
            "search_observations": search_observations,
            "model_requests_attempted": requests, "model_observations": observations, "tokens": totals,
            "retries": 0, "budget_stop_reason": result.get("budget_stop_reason", ""), "cost": None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--confirm-paid", action="store_true")
    p.add_argument("--real-search", action="store_true")
    args = p.parse_args()
    if not args.confirm_paid:
        p.error("--confirm-paid is required: up to 18 model requests")
    if args.output.exists():
        p.error("output already exists")
    model = ChatOpenAI(model=settings.primary_model, api_key=ModelFactory._get_api_key(),
                       base_url=settings.deepseek_base_url, temperature=0, timeout=45,
                       max_retries=0, max_tokens=128)
    if args.real_search:
        from tools.search.tavily_provider import TavilyProvider
        search_provider = TavilyProvider()
        if not search_provider.is_available():
            p.error("Tavily is not configured")
    else:
        search_provider = None
    report = {"mode": "real_model_real_search" if args.real_search else "real_model_fixture_evidence", "model": settings.primary_model, "max_requests": 18,
              "max_output_tokens_per_request": 128, "temperature": 0, "automatic_retries": 0,
              "topic": TOPIC, "subtopics": SUBTOPICS, "budget": {"max_tokens": 50000, "max_seconds": 300},
              "budget_note": "Graph dispatch budget only; fixture branch does not enforce or record per-worker token budget.",
              "git_head": subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              "source_sha256": {str(x): hashlib.sha256((ROOT/x).read_bytes()).hexdigest() for x in [Path('agent/core/graph.py'),Path('agent/workflows/coordinator.py'),Path('agent/workflows/research_agent.py'),Path('eval/concurrency/benchmark_live.py')]},
              "platform": platform.platform(), "python": sys.version, "langgraph": importlib.metadata.version('langgraph'), "runs": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with patch.object(settings, "deepsearch_tree_max_branches", 3), patch.object(settings, "deepsearch_tree_max_searches", 0):
        for iteration, order in [(1,(1,2,3)), (2,(3,2,1))]:
            for limit in order:
                report["runs"].append(run_case(limit, iteration, model, search_provider))
                args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                print(json.dumps(report["runs"][-1], ensure_ascii=False), flush=True)
    for limit in (1,2,3):
        rows = [r["elapsed_ms"] for r in report["runs"] if r["limit"] == limit]
        report.setdefault("summary", {})[str(limit)] = {"samples": len(rows), "median_ms": statistics.median(rows), "min_ms": min(rows), "max_ms": max(rows)}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
