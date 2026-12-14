"""Offline benchmark of real LangGraph dispatch with simulated external services.

Set BENCHMARK_POSTGRES_DSN to an isolated test database to test durable recovery.
No production data or paid services are used. See --help for options.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import os
import platform
import random
import statistics
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from agent.core.checkpointer import close_checkpointer, create_checkpointer
from agent.core.graph import fan_out_research_tasks, research_task_aggregate_node, research_task_worker_node
from agent.core.state import AgentState
from agent.workflows.coordinator import _build_research_tasks
from agent.workflows.research_agent import ResearchAgent, ResearchTask
from common.config import settings

CASES = [
    ("比较向量数据库选型", ["检索能力", "部署运维", "成本与限制"]),
    ("比较关系数据库选型", ["架构与功能", "部署运维", "成本与扩展"]),
    ("设计企业知识库检索方案", ["文档处理", "检索与排序", "安全与评测"]),
    ("比较微服务消息队列方案", ["可靠性", "吞吐和延迟", "运维与成本"]),
]
TOKEN_PER_SUMMARY = 100  # synthetic accounting unit, not provider usage


def build_graph(checkpointer):
    graph = StateGraph(AgentState)
    graph.add_node("research_task_worker", research_task_worker_node)
    graph.add_node("research_task_aggregate", research_task_aggregate_node, defer=True)
    graph.add_node("sources_review", lambda state: {})
    graph.add_conditional_edges(START, fan_out_research_tasks, ["research_task_worker", "sources_review"])
    graph.add_edge("research_task_worker", "research_task_aggregate")
    graph.add_conditional_edges("research_task_aggregate", fan_out_research_tasks, ["research_task_worker", "sources_review"])
    graph.add_edge("sources_review", END)
    return graph.compile(checkpointer=checkpointer)


def initial_state(topic, subtopics, limit):
    state = {"input": topic, "research_plan": subtopics, "deepsearch_epoch": 1}
    tasks = _build_research_tasks(state, subtopics)
    if len(tasks) != 3:
        raise RuntimeError("Coordinator did not create three tasks")
    return {**state, "research_tasks": tasks, "research_task_parallel_limit": limit,
            "deepsearch_artifacts": {"research_budget": {"max_tokens": 50000, "tokens_used": 0,
                                    "max_seconds": 300, "elapsed_seconds": 0, "searches_used": 0, "stop_reason": ""}}}


class Fixture:
    def __init__(self, delay, fail_topic=None, interrupt_topic=None):
        self.delay, self.fail_topic, self.interrupt_topic = delay, fail_topic, interrupt_topic
        self.lock = threading.Lock()
        self.search_calls = self.summary_calls = self.active = self.peak = 0
        self.calls = {}
        self.completed = threading.Event()
        self.done_count = 0

    def branch(self, state, config):
        task = ResearchTask.model_validate(state["active_research_task"])
        with self.lock:
            self.calls[task.task_id] = self.calls.get(task.task_id, 0) + 1
            attempt = self.calls[task.task_id]
        if task.topic == self.interrupt_topic and attempt == 1:
            if not self.completed.wait(timeout=15):
                raise RuntimeError("other fixture branches did not finish")
            time.sleep(0.1)
            with self.lock:
                self.search_calls += 1
            raise TimeoutError("injected unhandled network timeout")

        def search(*, query, max_results):
            with self.lock:
                self.search_calls += 1
                self.active += 1
                self.peak = max(self.peak, self.active)
            try:
                time.sleep(self.delay)
                if task.topic == self.fail_topic:
                    raise TimeoutError("injected handled search failure")
                return [{"title": query, "query": query, "url": "https://example.test/" + task.task_id,
                         "snippet": "simulated evidence", "provider": "fixture"}]
            finally:
                with self.lock:
                    self.active -= 1

        def execute(context):
            context.call_tool("web_search", query=task.topic, max_results=1)
            time.sleep(self.delay)
            with self.lock:
                self.summary_calls += 1
            return {"summary": "fixture summary: " + task.topic}

        result = ResearchAgent({"web_search": search}).run(task, execute).model_dump(mode="json")
        with self.lock:
            self.done_count += 1
            if self.done_count >= 2:
                self.completed.set()
        findings = result["findings"]
        return {"research_agent_results": [result], "search_results": findings, "sources": findings,
                "research_tree": {}, "summary_notes": [], "deepsearch_artifacts": {}}


def invoke_case(topic, subtopics, limit, delay, fail_topic=None):
    fixture = Fixture(delay, fail_topic=fail_topic)
    graph = build_graph(InMemorySaver())
    state = initial_state(topic, subtopics, limit)
    start = time.perf_counter()
    with patch("agent.core.graph.deep_tree_search_node", side_effect=fixture.branch):
        result = graph.invoke(state, {"configurable": {"thread_id": uuid.uuid4().hex}})
    elapsed = time.perf_counter() - start
    outcomes = result.get("research_agent_results", [])
    return {"elapsed": elapsed, "completed": sum(x.get("status") == "completed" for x in outcomes),
            "failed": sum(x.get("status") == "failed" for x in outcomes),
            "ids": {x.get("task_id") for x in outcomes}, "expected": {x["task_id"] for x in state["research_tasks"]},
            "sources": len(result.get("sources", [])), "peak": fixture.peak,
            "search_calls": fixture.search_calls, "summary_calls": fixture.summary_calls,
            "outcomes": outcomes}


def recovery(dsn, delay):
    if not dsn:
        return None, "未配置隔离测试数据库 BENCHMARK_POSTGRES_DSN"
    saver = None
    thread_id = "benchmark-" + uuid.uuid4().hex
    try:
        saver = create_checkpointer(dsn, fallback_to_memory=False)
        graph = build_graph(saver)
        topic, subtopics = CASES[0]
        state = initial_state(topic, subtopics, 3)
        cfg = {"configurable": {"thread_id": thread_id}}
        fixture = Fixture(delay, interrupt_topic=subtopics[2])
        with patch("agent.core.graph.deep_tree_search_node", side_effect=fixture.branch):
            try:
                graph.invoke(state, cfg)
            except TimeoutError:
                pass
            else:
                raise AssertionError("expected injected interruption")
            before = dict(fixture.calls)
            before_search, before_summary = fixture.search_calls, fixture.summary_calls
            # Recompile against the same PostgreSQL saver to demonstrate persisted writes.
            result = build_graph(saver).invoke(None, cfg)
        after = fixture.calls
        skipped = sum(before.get(t["task_id"], 0) == 1 and after.get(t["task_id"], 0) == 1
                      for t in state["research_tasks"])
        completed = sum(x.get("status") == "completed" for x in result.get("research_agent_results", []))
        resume_search = fixture.search_calls - before_search
        resume_summary = fixture.summary_calls - before_summary
        return {"skipped": skipped, "completed": completed, "resume_search": resume_search,
                "resume_summary": resume_summary, "saved_search": 3 - resume_search,
                "estimated_saved_tokens": (3 - resume_summary) * TOKEN_PER_SUMMARY,
                "estimated_baseline_tokens": 3 * TOKEN_PER_SUMMARY,
                "initial_search": before_search, "initial_summary": before_summary}, None
    except Exception as exc:
        return None, f"PostgreSQL 恢复测试失败：{type(exc).__name__}（未输出连接详情）"
    finally:
        if saver is not None:
            try:
                saver.delete_thread(thread_id)
            finally:
                close_checkpointer(saver)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--delay-ms", type=float, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=ROOT / "reports" / "agent-benchmark.md")
    args = p.parse_args()
    if not 1 <= args.repeats <= 100 or not 0 <= args.delay_ms <= 5000:
        p.error("repeats must be 1..100 and delay-ms 0..5000")
    delay = args.delay_ms / 1000
    rows = []
    with patch.object(settings, "deepsearch_tree_max_branches", 3), patch.object(settings, "deepsearch_tree_max_searches", 0):
        for idx, (topic, subtopics) in enumerate(CASES):
            for iteration in range(args.repeats):
                for limit in ((1, 3) if iteration % 2 == 0 else (3, 1)):
                    row = invoke_case(topic, subtopics, limit, delay)
                    rows.append((idx, iteration + 1, limit, row))
        recovered, recovery_error = recovery(os.environ.get("BENCHMARK_POSTGRES_DSN"), delay)
        rng = random.Random(args.seed)
        failures = []
        for iteration in range(10):
            topic, subs = CASES[iteration % len(CASES)]
            bad = rng.choice(subs)
            row = invoke_case(topic, subs, 3, delay, fail_topic=bad)
            # A bounded fixture report explicitly exposes the missing subtask; no LLM writer is run.
            report = "\n".join(f"{item['task_id']}: {item.get('summary') or '研究失败，待补充'}" for item in row["outcomes"])
            ok = row["completed"] == 2 and row["failed"] == 1 and row["sources"] == 2 and row["ids"] == row["expected"] and "研究失败，待补充" in report
            failures.append((iteration + 1, bad, row, ok))
    serial = [r[3]["elapsed"] for r in rows if r[2] == 1]
    parallel = [r[3]["elapsed"] for r in rows if r[2] == 3]
    avg_s, avg_p = statistics.mean(serial), statistics.mean(parallel)
    src = ["agent/core/graph.py", "agent/core/state.py", "agent/workflows/research_agent.py"]
    hashes = ", ".join(f"{f}: {hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:12]}" for f in src)
    head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    lines = ["# 多 Agent 调度与容错评测", "", f"环境：{platform.platform()}；Python {platform.python_version()}；LangGraph {importlib.metadata.version('langgraph')}；Git HEAD `{head}`（可能含未提交修改）。",
             f"核心代码 SHA-256 前 12 位：{hashes}。", "", f"4 个固定主题，各 3 个固定子任务；每档每主题 {args.repeats} 次，交错执行；搜索和摘要各模拟延时 {args.delay_ms:g} ms。",
             "复用项目 Coordinator 任务构造、LangGraph Send、worker、ResearchAgent 和汇总节点；替换深度研究分支，搜索、摘要及报告均为 fixture。未调用真实搜索、真实模型、Planner、Writer 或 Verifier，不能作为真实端到端性能、事实质量或 API 费用。", "",
             "| 主题 | 次数 | worker 上限 | 耗时（秒） | 完成/失败 | 搜索/摘要调用 | 搜索峰值 |", "|---|---:|---:|---:|---|---|---:|"]
    for idx, iteration, limit, row in rows:
        lines.append(f"| {CASES[idx][0]} | {iteration} | {limit} | {row['elapsed']:.4f} | {row['completed']}/{row['failed']} | {row['search_calls']}/{row['summary_calls']} | {row['peak']} |")
    lines += ["", f"串行平均 {avg_s:.4f} 秒，并发平均 {avg_p:.4f} 秒，耗时缩短 `(串行均值 - 并发均值) / 串行均值` = {(avg_s-avg_p)/avg_s*100:.2f}%。此值主要反映固定模拟等待的重叠，不代表真实服务加速比。", "", "## PostgreSQL 断点恢复", ""]
    if recovered:
        lines += ["| 指标 | 实测值 |", "|---|---:|", f"| 恢复后完成子任务 | {recovered['completed']}/3 |", f"| 已完成且恢复时跳过 | {recovered['skipped']}/2 |", f"| 恢复阶段模拟搜索调用（从头运行基线 3 次） | {recovered['resume_search']} |", f"| 恢复阶段节省的模拟搜索调用 | {recovered['saved_search']} |", f"| 恢复阶段模拟摘要调用（从头运行基线 3 次） | {recovered['resume_summary']} |", f"| 估算避免的重复 Token（每次摘要假设 {TOKEN_PER_SUMMARY}） | {recovered['estimated_saved_tokens']}/{recovered['estimated_baseline_tokens']}（{recovered['estimated_saved_tokens']/recovered['estimated_baseline_tokens']*100:.2f}%） |", "", f"中断前模拟搜索 {recovered['initial_search']} 次、摘要 {recovered['initial_summary']} 次；节省率仅比较中断后的恢复阶段与从头重跑，不是整个任务的总费用节省。Token 为固定假设，不是模型返回值。"]
    else:
        lines += [f"未完成：{recovery_error}。没有用内存 checkpoint 冒充 PostgreSQL。"]
    lines += ["", "## 单分支搜索失败注入", "", "随机种子固定；每次随机选择一个子任务注入已捕获的搜索超时。报告为基于汇总结果的简易 fixture 文本，明确标注失败项；不是生产 Writer 输出，也不代表三项研究内容完整。", "", "| 次数 | 注入失败主题 | 成功/失败 | 成功分支来源数 | 降级汇总及缺失提示 |", "|---:|---|---|---:|---|"]
    for i, bad, row, ok in failures:
        lines.append(f"| {i} | {bad} | {row['completed']}/{row['failed']} | {row['sources']} | {'通过' if ok else '失败'} |")
    lines += ["", f"降级汇总成功：{sum(x[3] for x in failures)}/10；实际完整研究报告成功率未测量。", "", "## 复现", "", "```powershell", ".venv\\Scripts\\python.exe scripts\\eval_agent_benchmark.py --output reports\\agent-benchmark.md", "```", "", "PostgreSQL 测试需在当前进程环境中设置指向独立测试数据库的 `BENCHMARK_POSTGRES_DSN`。脚本仅删除自己生成的随机 thread_id 对应 checkpoint；不要将连接字符串写入报告。", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    args.output.write_text(text, encoding="utf-8")
    print(text)
    if any(r[3]["completed"] != 3 or r[3]["ids"] != r[3]["expected"] for r in rows) or not all(x[3] for x in failures):
        raise SystemExit(1)
    if recovered and (recovered["skipped"] != 2 or recovered["completed"] != 3):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
