"""Fixed-task, offline benchmark of the project's LangGraph research dispatch."""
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

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from agent.core.graph import fan_out_research_tasks, research_task_aggregate_node, research_task_worker_node
from agent.core.state import AgentState
from agent.workflows.coordinator import _build_research_tasks
from agent.workflows.research_agent import ResearchAgent, ResearchTask
from common.config import settings

TOPIC = "比较 SQLite 与 PostgreSQL 的选型"
SUBTOPICS = ["功能和架构", "部署运维", "成本和限制"]
FILES = ["agent/core/graph.py", "agent/workflows/coordinator.py", "agent/workflows/research_agent.py"]


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("research_task_worker", research_task_worker_node)
    graph.add_node("research_task_aggregate", research_task_aggregate_node, defer=True)
    graph.add_node("sources_review", lambda state: {})
    graph.add_conditional_edges(START, fan_out_research_tasks, ["research_task_worker", "sources_review"])
    graph.add_edge("research_task_worker", "research_task_aggregate")
    graph.add_conditional_edges("research_task_aggregate", fan_out_research_tasks, ["research_task_worker", "sources_review"])
    graph.add_edge("sources_review", END)
    return graph.compile(checkpointer=InMemorySaver())


def one_run(limit: int, iteration: int, delay_ms: float) -> dict:
    lock = threading.Lock()
    active = peak = calls = 0
    task_state = {"input": TOPIC, "research_plan": SUBTOPICS, "deepsearch_epoch": 1}
    tasks = _build_research_tasks(task_state, SUBTOPICS)
    if len(tasks) != len(SUBTOPICS):
        raise RuntimeError("Coordinator did not construct all fixed tasks")

    def search(*, query, max_results):
        nonlocal active, peak, calls
        with lock:
            active += 1
            calls += 1
            peak = max(peak, active)
        try:
            time.sleep(delay_ms / 1000)
            return {"results": [{"query": query, "title": query, "url": "https://example.test/" + str(SUBTOPICS.index(query)), "snippet": "fixture evidence"}]}
        finally:
            with lock:
                active -= 1

    def execute_branch(state, config):
        task = ResearchTask.model_validate(state["active_research_task"])
        agent = ResearchAgent({"web_search": search})
        def execute(context):
            context.call_tool("web_search", query=task.topic, max_results=5)
            return {"summary": "fixture complete"}
        result = agent.run(task, execute).model_dump(mode="json")
        findings = result["findings"]
        return {"research_agent_results": [result], "search_results": findings, "sources": findings,
                "research_tree": {}, "summary_notes": [], "deepsearch_artifacts": {}}

    initial = {**task_state, "research_tasks": tasks, "research_task_parallel_limit": limit,
               "deepsearch_artifacts": {"research_budget": {"max_tokens": 50000, "tokens_used": 0,
                   "max_seconds": 300, "elapsed_seconds": 0, "searches_used": 0, "stop_reason": ""}}}
    graph = build_graph()
    start = time.perf_counter()
    with patch("agent.core.graph.deep_tree_search_node", side_effect=execute_branch):
        result = graph.invoke(initial, {"configurable": {"thread_id": f"offline-{limit}-{iteration}"}})
    elapsed = (time.perf_counter() - start) * 1000
    results = result.get("research_agent_results", [])
    ids = {item.get("task_id") for item in results}
    expected = {task["task_id"] for task in tasks}
    return {"concurrency_limit": limit, "iteration": iteration, "elapsed_ms": round(elapsed, 3),
            "observed_peak_workers": peak, "tasks_expected": len(tasks),
            "tasks_completed": sum(item.get("status") == "completed" for item in results),
            "tasks_failed": sum(item.get("status") == "failed" for item in results),
            "tasks_missing": len(expected - ids), "result_ids_match": ids == expected,
            "search_results_count": len(result.get("search_results", [])), "tool_calls": calls,
            "model_calls": 0, "real_search_calls": 0, "provider_tokens": None,
            "cost": 0, "retries": 0, "timeout_tasks": 0,
            "budget_stop_reason": result.get("budget_stop_reason", "")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--delay-ms", type=float, default=100.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 100 or not 0 <= args.delay_ms <= 5000:
        parser.error("repeats must be 1..100 and delay-ms 0..5000")
    runs = []
    with patch.object(settings, "deepsearch_tree_max_branches", 3), patch.object(settings, "deepsearch_tree_max_searches", 0):
        for i in range(args.repeats):
            for limit in (1, 2, 3) if i % 2 == 0 else (3, 2, 1):
                runs.append(one_run(limit, i + 1, args.delay_ms))
    summary = {}
    for limit in (1, 2, 3):
        samples = [r["elapsed_ms"] for r in runs if r["concurrency_limit"] == limit]
        summary[str(limit)] = {"samples": len(samples), "median_ms": round(statistics.median(samples), 3),
                               "min_ms": min(samples), "max_ms": max(samples)}
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in FILES}
    report = {"kind": "offline_fixture", "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "working_tree_source_sha256": hashes, "python": sys.version, "platform": platform.platform(),
              "langgraph": importlib.metadata.version("langgraph"), "topic": TOPIC, "subtopics": SUBTOPICS,
              "planner": "fixed fixture; real model planner not called", "coordinator": "fixed task constructor",
              "delay_ms_per_fixture_search": args.delay_ms, "budget": {"max_tokens": 50000, "max_seconds": 300},
              "usage_limitations": "No provider, LLM, writer, verifier or real report. Provider tokens and CPU/memory not measured.",
              "runs": runs, "summary": summary}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
