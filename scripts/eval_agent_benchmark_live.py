"""Bounded paid live-search/model comparison; see --help for costs and scope."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from langchain_openai import ChatOpenAI
from common.config import settings
from agent.core.model_factory import ModelFactory
from eval.concurrency import benchmark_live as live
from tools.search.tavily_provider import TavilyProvider

CASES = [
    ("比较向量数据库选型", ["检索能力", "部署运维", "成本与限制"]),
    ("比较关系数据库选型", ["架构与功能", "部署运维", "成本与扩展"]),
    ("设计企业知识库检索方案", ["文档处理", "检索与排序", "安全与评测"]),
]


def main():
    p = argparse.ArgumentParser(description="Real Tavily and model calls: exactly 3 tasks x 3 cases x 2 settings, at most 18 model and 18 search calls (excluding SDK-internal retries).")
    p.add_argument("--confirm-paid", action="store_true")
    p.add_argument("--output", required=True, type=Path, help="new JSON output path")
    args = p.parse_args()
    if not args.confirm_paid:
        p.error("--confirm-paid required")
    md_path = args.output.with_suffix(".md")
    if args.output.exists() or md_path.exists():
        p.error("output already exists")
    search = TavilyProvider()
    if not search.is_available():
        p.error("Tavily unavailable")
    model = ChatOpenAI(model=settings.primary_model, api_key=ModelFactory._get_api_key(),
                       base_url=settings.deepseek_base_url, temperature=0, timeout=45, max_retries=0, max_tokens=128)
    report = {"model": settings.primary_model, "provider": "Tavily basic", "python": platform.python_version(),
              "platform": platform.platform(), "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "source_hashes": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in ["scripts/eval_agent_benchmark_live.py", "eval/concurrency/benchmark_live.py", "agent/core/graph.py", "agent/core/state.py", "agent/workflows/research_agent.py"]},
              "cases": CASES, "runs": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with patch.object(settings, "deepsearch_tree_max_branches", 3), patch.object(settings, "deepsearch_tree_max_searches", 0):
        for idx, (topic, subs) in enumerate(CASES):
            live.TOPIC, live.SUBTOPICS = topic, subs
            for limit in ((1, 3) if idx % 2 == 0 else (3, 1)):
                try:
                    row = live.run_case(limit, 1, model, search)
                    row["case"] = topic
                except Exception as exc:
                    row = {"case": topic, "limit": limit, "run_error_type": type(exc).__name__}
                report["runs"].append(row)
                args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
                print(f"已完成 {len(report['runs'])}/6：{topic}，{limit} 路，成功 {row.get('completed', 0)}/3", flush=True)
    lines = ["# PuzzleResearch 真实搜索与模型并发评测", "", f"模型：{settings.primary_model}；搜索：Tavily basic；环境：{report['platform']}，Python {report['python']}；Git HEAD `{report['git_head'][:12]}`，工作区可能有未提交修改，完整哈希见 JSON。", "", "三项固定研究主题，每项固定三个子问题；每档各一次，运行顺序交错。每个子任务最多一次搜索和一次模型请求，模型 temperature=0、max_tokens=128、超时 45 秒、客户端重试 0。搜索 SDK 内部重试次数未测量。", "", "复用 Coordinator 任务构造、LangGraph Send、worker、ResearchAgent 和汇总；替换深度研究分支，每项搜索获取至多两条，只把首条摘要最多 800 字交给模型。没有运行真正 Planner、完整研究树、Writer、Verifier、最终报告或预算记账；这不是完整链路评测。", "", "| 主题 | 并发 | 耗时（秒） | 完成/未完成/缺失 | 搜索/模型调用 | 输入/输出/总 Token | 唯一来源 |", "|---|---:|---:|---|---|---|---:|"]
    for r in report["runs"]:
        if "run_error_type" in r:
            lines.append(f"| {r['case']} | {r['limit']} | 未测量 | 图异常 {r['run_error_type']} | 未测量 | 未测量 | 未测量 |")
            continue
        t=r['tokens']
        lines.append(f"| {r['case']} | {r['limit']} | {r['elapsed_ms']/1000:.3f} | {r['completed']}/{r['failed']}/{r['missing']} | {r['fixture_tool_calls']}/{r['model_requests_attempted']} | {t['input_tokens']}/{t['output_tokens']}/{t['total_tokens']} | {r['fixture_evidence_count']} |")
    valid = [r for r in report['runs'] if 'run_error_type' not in r and r['completed']==3 and r['failed']==0 and r['missing']==0 and r['result_ids_match']]
    if len(valid)==6:
        a=statistics.mean(r['elapsed_ms'] for r in valid if r['limit']==1)
        b=statistics.mean(r['elapsed_ms'] for r in valid if r['limit']==3)
        lines += ["",f"三个主题的串行平均 {a/1000:.3f} 秒，三路平均 {b/1000:.3f} 秒；均值降幅 {(a-b)/a*100:.1f}%。每个主题各档仅一次，且网络、缓存、模型输出与搜索摘要可能变化，不能归因于并发或视为稳定性能。"]
    else:
        lines += ["", "存在失败或缺失，本次不计算整体加速比例。"]
    lines += ["", "模型 API 实际费用未测量；Token 为服务返回的 usage，搜索真实计费、CPU/内存、事实准确性、来源质量和完整报告质量未测量。模型调用成功但搜索证据已收集时项目可能返回 partial，表中将 partial 计入未完成。3 路是单任务 worker 上限，不是用户并发或 QPS。", "", "原始 JSON 中 `fixture_tool_calls` 在本模式是实际搜索调用次数，`fixture_evidence_count` 是汇总去重后来源数。JSON 记录了来源 URL、模型响应状态和用量；未保存搜索摘要和生成文本，不能独立验证内容与事实。", "", "复现（会产生费用，输出路径需不存在）：", "", "```powershell", ".venv\\Scripts\\python.exe scripts\\eval_agent_benchmark_live.py --confirm-paid --output reports\\agent-benchmark-live-NEW.json", "```", ""]
    md_path.write_text("\n".join(lines), encoding="utf8")
    print("报告已生成。", flush=True)


if __name__ == "__main__":
    main()
