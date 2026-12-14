from __future__ import annotations

import json
import hashlib
import time
import re
import asyncio
import logging
import random
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from typing import Dict,Any
from collections.abc import Mapping

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage,HumanMessage,SystemMessage
from langgraph.types import interrupt
from langchain_core.runnables import RunnableConfig

from agent.core.model_factory import ModelFactory
from agent.core.middleware import clear_tool_results_for_context
from agent.core.state import AgentState,QueryState
from agent.parsers import XMLToolParser
from agent.core.profile import AgentProfile
from agent.core.smart_router import smart_route
from agent.prompts import get_prompt_manager
from common.config import settings
from tools.search import (
    SearchManager,
    get_default_search_runtime_state,
)
from tools.registry import ToolRegistry
from tools.builtin import create_default_registry
from agent.core.event_stream import (
    get_emitter_sync,
)
from agent.workflows.stuck_middleware import detect_stuck, inject_stuck_hint
from agent.workflows.research_tree import (
    ResearchTree,
    ResearchNodeStatus,
    TreeExplorationBudgetExceeded,
    TreeExplorer,
)

from agent.workflows.knowledge_gap import (
    analyze_research_quality,
    normalize_knowledge_gap_analysis,
)
from agent.workflows.research_budget import (
    add_budget_tokens,
    budget_state_fields,
    estimate_tokens,
    model_call_tokens,
    new_research_budget,
    refresh_research_budget,
    set_budget_elapsed,
)
from agent.workflows.domain_router import (
    DomainClassifier,
    ResearchDomain,
    build_provider_profile,
)
from agent.workflows.result_aggregator import ResultAggregator
from agent.workflows.evidence_passages import passages_from_fetched_pages
from agent.workflows.query_strategy import (
    analyze_query_coverage,
    backfill_diverse_queries,
    build_quality_diagnostics,
    merge_query_history,
    new_query_history_entries,
)
from agent.workflows.compressor import ResearchCompressor
from agent.workflows.viz_planner import (
    finalize_report_visualizations,
)
from agent.workflows.claim_verifier import ClaimStatus, ClaimVerifier
from agent.workflows.planner_agent import PlannerAgent, PlannerTask
from agent.workflows.role_agents import (
    EvaluatorAgent,
    EvaluatorTask,
    VerifierAgent,
    VerifierTask,
    WriterAgent,
    WriterTask,
)
from agent.workflows import quality_assessor
from tools.research import ContentFetcher


from agent.workflows.node_shared import (
    _TODO_TOOL_NAMES,
    _DEFAULT_TODO_SYSTEM_PROMPT,
    logger,
    _build_model_user_content,
    _research_budget_for,
    _store_research_budget,
    _record_research_model_usage,
    _research_budget_allows_call,
    _budget_limited_research_report,
    _compact_report_for_evaluation,
    _extract_response_text,
    _parse_json_object,
    _parse_plan_response,
    _normalize_planner_query,
    _append_source_references,
    _select_deep_search_results,
    _get_agent_profile,
    _profile_allows_rag_search,
    _apply_agent_system_prompt,
    _get_agent_tool_registry,
    nodes_attr,
)


def writer_node(
        state: AgentState,
        config: RunnableConfig,
) -> Dict[str,Any]:
    """
    根据搜索结果生成最终研究回答。
    """

    user_input = state.get("input","").strip()
    search_results = state.get("search_results") or []

    if not user_input:
        raise ValueError("AgentState.input 不能为空")

    if not search_results:
        raise ValueError("Writer 没有收到搜索结果")

    context_blocks: list[str] = []

    for index,item in enumerate(
        search_results[:12],
        start=1,
    ):
        title = str(item.get("title","")).strip()
        url = str(item.get("url","")).strip()
        snippet = str(item.get("snippet","")).strip()
        content = str(
            item.get("fetched_content")
            or item.get("content", "")
        ).strip()

        excerpt = content or snippet
        excerpt = excerpt[:2000]

        context_blocks.append(
            f"【来源 {index}】\n"
            f"标题：{title}\n"
            f"链接：{url}\n"
            f"内容：{excerpt}\n"
        )

    search_context = "\n\n".join(context_blocks)
    human_guidance = str(state.get("human_guidance", "") or "").strip()

    llm = nodes_attr("ModelFactory", ModelFactory).for_task(
        "writing",
        temperature=0.4,
        config=config,
    )

    messages = [
        SystemMessage(
            content=(
                f"{nodes_attr('get_prompt_manager', get_prompt_manager)(config).get_prompt('web_writer')}"
                "引用来源时使用 [来源1]、[来源2] 这样的格式。"
                "仅根据提供的搜索材料作答；如果来源信息冲突，明确指出。"
                "回答直接解决用户问题，不描述内部工作流程。"
            )
        ),
        HumanMessage(
            content=_build_model_user_content(
                (
                    f"用户问题：\n{user_input}\n"
                    f"搜索结果：\n{search_context}\n"
                    f"人工补充要求：\n{human_guidance or '无'}\n"
                ),
                state.get("images"),
            )
        ),
    ]

    messages = _apply_agent_system_prompt(
        messages,
        config,
    )

    if isinstance(llm, BaseChatModel):
        answer = "".join(
            _extract_response_text(chunk)
            for chunk in llm.stream(
                messages,
                config=config,
            )
        ).strip()
    else:
        response = llm.invoke(
            messages,
            config=config,
        )
        answer = _extract_response_text(response).strip()

    if not answer:
        raise ValueError("Writer 模型返回了空回答")

    answer = _append_source_references(
        answer,
        search_results,
    )

    return {
        "draft_report": answer,
        "final_report": answer,
        "messages": [
            AIMessage(content=answer)
        ],
        "current_step": 3,
        "is_complete": False,
        "status": "running",
    }


def _writer_evidence_ledger(results, passages, knowledge, question, char_budget):
    """Distribute a bounded context across sources, prioritising relevant passages."""
    terms = set(re.findall(r"[a-z0-9]{3,}|[\u4e00-\u9fff]{2,}", question.lower()))
    by_url = {}
    for passage in passages:
        if isinstance(passage, Mapping) and passage.get("url") and passage.get("text"):
            by_url.setdefault(str(passage["url"]).rstrip("/"), []).append(passage)
    evidence = []
    budget = max(0, int(char_budget or 0))

    def priority(item):
        url = str(item.get("url") or "").lower()
        text = " ".join(str(item.get(key) or "") for key in ("title", "snippet", "content")).lower()
        relevance = sum(term in text for term in terms)
        score = float(item.get("score") or 0.0)
        return (url.startswith("rag://"), relevance, score, bool(by_url.get(url.rstrip("/"))))

    # When the budget is tight, keep fewer complete excerpts rather than
    # emitting a ledger full of sentence fragments.  RAG passages are given
    # priority because they are usually the user's highest-value evidence.
    ranked = sorted(enumerate(results), key=lambda pair: priority(pair[1]), reverse=True)
    if budget and ranked:
        min_chars = 220
        keep_count = max(1, min(len(ranked), budget // min_chars))
        keep = {index for index, _ in ranked[:keep_count]}
    else:
        keep = set()
    per_source = max(0, budget // max(1, len(keep))) if keep else 0

    for index, item in enumerate(results):
        url = str(item.get("url") or "")
        if keep and index not in keep:
            evidence.append({"title": item.get("title", ""), "url": url, "query": item.get("query", ""), "passages": []})
            continue
        candidates = by_url.get(url.rstrip("/"), [])
        candidates = sorted(candidates, key=lambda p: -sum(t in (str(p.get("heading", "")) + str(p.get("text", ""))).lower() for t in terms))
        excerpts = []
        allocation = per_source
        if url.lower().startswith("rag://"):
            allocation = max(allocation, min(320, budget))
        remaining = allocation
        for passage in candidates:
            if remaining <= 0:
                break
            raw_text = str(passage["text"])
            leading = len(raw_text) - len(raw_text.lstrip())
            text = raw_text.strip()[:remaining]
            if text:
                start = passage.get("start_char")
                start = start + leading if isinstance(start, int) else None
                excerpts.append({"text": text, "heading_path": passage.get("heading_path", []), "start_char": start, "end_char": start + len(text) if start is not None else None})
                remaining -= len(text)
        if remaining > 0:
            text = str(item.get("content") or item.get("snippet") or "").strip()[:remaining]
            if text:
                excerpts.append({"text": text})
        evidence.append({"title": item.get("title", ""), "url": url, "query": item.get("query", ""), "passages": excerpts})
    return evidence


def deep_writer_node(
        state: AgentState,
        config: RunnableConfig,
) -> Dict[str, Any]:
    """
    Deep Research 综合写作节点。

    负责：
    - 综合多个查询返回的搜索结果；
    - 对不同来源进行交叉比较；
    - 明确指出来源之间的差异；
    - 生成结构化的深度报告。
    """

    user_input = state.get("input","").strip()
    search_results = state.get("search_results") or []

    if not user_input:
        raise ValueError("Deep Writer 缺少用户问题")

    research_budget = _research_budget_for(state, config)
    budget_mode = str(
        state.get("deepsearch_mode")
        or (state.get("deepsearch_artifacts") or {}).get("mode", "")
    ).strip().lower()
    if budget_mode not in {"linear", "tree"}:
        budget_mode = None

    if not search_results:
        artifacts = _store_research_budget(
            state.get("deepsearch_artifacts"),
            research_budget,
            mode=budget_mode,
        )
        stop_reason = str(research_budget.get("stop_reason", ""))
        answer = "本轮没有获得可验证的搜索结果，因此无法生成有来源支持的研究结论。"
        if stop_reason:
            answer += f"研究已因预算限制提前停止（{stop_reason}）。"
        elif state.get("errors"):
            answer += "请检查搜索服务后重试。"

        quality_diagnostics = build_quality_diagnostics(
            user_input,
            list(state.get("research_plan") or []),
            [],
        )
        quality_summary = {
            **quality_diagnostics,
            "result_count": 0,
            "source_count": 0,
            "budget_stop_reason": stop_reason,
            "tokens_used": research_budget.get("tokens_used", 0),
            "elapsed_seconds": research_budget.get("elapsed_seconds", 0.0),
            "searches_used": research_budget.get("searches_used", 0),
            "max_seconds": research_budget.get("max_seconds", 0.0),
            "max_tokens": research_budget.get("max_tokens", 0),
        }
        artifacts.update({
            "phase": "synthesized",
            "result_count": 0,
            "quality_summary": quality_summary,
        })
        return {
            "draft_report": answer,
            "final_report": answer,
            "messages": [AIMessage(content=answer)],
            "quality_summary": quality_summary,
            "deepsearch_artifacts": artifacts,
            **budget_state_fields(research_budget),
            "current_step": 3,
            "is_complete": False,
            "status": "running",
        }


    aggregated = ResultAggregator(
        max_results_per_query=10,
    ).aggregate(
        search_results,
        original_query=user_input,
    )
    remaining_tokens = max(0, int(research_budget.get("max_tokens", 0)) - int(research_budget.get("tokens_used", 0)))
    source_limit = min(15, max(6, remaining_tokens // 500))
    selected_results = aggregated.to_dicts(limit=source_limit)
    if not selected_results:
        selected_results = _select_deep_search_results(
            search_results,
            max_sources=source_limit,
        )

    # Rule compression is deterministic and consumes no additional model budget.
    selected_urls = {str(item.get("url", "")).rstrip("/") for item in selected_results}
    passage_results = [
        {"url": p.get("url"), "title": p.get("page_title", ""), "content": p.get("text", "")}
        for p in (state.get("passages") or []) if isinstance(p, Mapping) and str(p.get("url", "")).rstrip("/") in selected_urls
    ]
    compressed = nodes_attr("ResearchCompressor", ResearchCompressor)().compress(
        user_input, [{"results": selected_results + passage_results}],
        summary_notes=list(state.get("summary_notes") or []),
    )
    compressed_dict = compressed.to_dict()
    prior_artifacts = state.get("deepsearch_artifacts") or {}
    verifier = state.get("verifier_agent_result") or prior_artifacts.get("verifier_agent") or {}
    compressed_dict["conflicts"] = ([item for item in verifier.get("claims", []) if isinstance(item, Mapping) and str(item.get("status", "")).lower() == "contradicted"] or list(verifier.get("contradictions") or verifier.get("conflicts") or [])) if isinstance(verifier, Mapping) else []
    max_tokens_for_reserve = int(research_budget.get("max_tokens", 0) or 0)
    reserve = min(8000, max(3072, int(max_tokens_for_reserve * .45))) if max_tokens_for_reserve >= 4096 else 0
    # A character is at most one estimated token for normal text; retain room for
    # system instructions, output and the evaluator rather than fill the budget.
    evidence_chars = max(0, min(18000, (remaining_tokens - reserve - 1800) // 2))
    ledger = _writer_evidence_ledger(selected_results, state.get("passages") or [], compressed_dict, user_input, evidence_chars)
    knowledge_limit = max(0, min(4000, evidence_chars // 3))
    knowledge_view = {"facts": [], "statistics": [], "key_entities": [], "conflicts": []}
    for key in knowledge_view:
        for item in compressed_dict.get(key, []):
            knowledge_view[key].append(item)
            if len(json.dumps(knowledge_view, ensure_ascii=False, default=str)) > knowledge_limit:
                knowledge_view[key].pop()
                break
    knowledge_context = json.dumps(knowledge_view, ensure_ascii=False, default=str) if knowledge_limit >= 100 else ""
    tree_summary = str(
        (state.get("deepsearch_artifacts") or {}).get("tree_summary", "")
    ).strip()[:min(1200, max(100, evidence_chars // 2))]
    human_guidance = str(state.get("human_guidance", "") or "").strip()
    budget_skip_reason = ""
    if research_budget.get("stop_reason"):
        answer = _budget_limited_research_report(
            user_input,
            selected_results,
            str(research_budget["stop_reason"]),
        )
        writer_agent_result = {
            "task_id": f"writer-{state.get('thread_id') or 'session'}-{state.get('deepsearch_epoch', 1)}",
            "status": "skipped",
            "report": answer,
            "tools_used": [],
            "error": str(research_budget["stop_reason"]),
            "elapsed_seconds": 0.0,
        }
    else:
        budget_limited = False
        max_tokens = max(int(research_budget.get("max_tokens", 0) or 0), 0)
        evaluator_token_reserve = (
            min(8000, max(3072, int(max_tokens * 0.45)))
            if max_tokens >= 4096
            else 0
        )
        evaluator_time_reserve = min(
            25.0,
            max(1.0, float(research_budget.get("max_seconds", 0) or 0) * 0.2),
        )
        remaining_seconds = max(
            0.0,
            float(research_budget.get("max_seconds", 0) or 0)
            - float(research_budget.get("elapsed_seconds", 0) or 0),
        )
        writer_timeout = max(
            1,
            min(
                int(getattr(settings, "model_timeout", 60) or 60),
                int(remaining_seconds - evaluator_time_reserve),
            ),
        )
        llm = nodes_attr("ModelFactory", ModelFactory).for_task(
            "writing",
            temperature=0.3,
            timeout=writer_timeout,
            config=config,
        )
        writer_task = WriterTask(
            task_id=f"writer-{state.get('thread_id') or 'session'}-{state.get('deepsearch_epoch', 1)}",
            question=user_input,
            evidence=ledger,
            research_summary=tree_summary,
            guidance=human_guidance,
            images=[item for item in (state.get("images") or []) if isinstance(item, dict)],
        )

        def generate_report(task: WriterTask) -> str:
            nonlocal research_budget, budget_limited, budget_skip_reason
            task_context_blocks: list[str] = []
            if task.research_summary:
                task_context_blocks.append(
                    f"【树状研究合并摘要】\n{task.research_summary}"
                )
            if knowledge_context:
                task_context_blocks.append(f"【结构化证据账本：未经独立核实】\n{knowledge_context}")
            for index, item in enumerate(task.evidence, start=1):
                title = str(item.get("title", "")).strip()
                url = str(item.get("url", "")).strip()
                query = str(item.get("query", "")).strip()
                excerpts = []
                for passage in item.get("passages", []):
                    heading = " / ".join(str(part) for part in passage.get("heading_path", []))
                    offsets = f"字符 {passage.get('start_char')}–{passage.get('end_char')}" if passage.get("start_char") is not None else "搜索摘要"
                    excerpts.append(f"{heading}（{offsets}）：{passage.get('text', '')}")
                task_context_blocks.append(
                    f"【来源 {index}】\n"
                    f"所属查询：{query}\n"
                    f"标题：{title}\n"
                    f"链接：{url}\n"
                    f"内容：{' '.join(excerpts)}"
                )
            task_evidence_context = "\n\n".join(task_context_blocks)
            messages = [
                SystemMessage(
                    content=(
                        f"{nodes_attr('get_prompt_manager', get_prompt_manager)(config).get_prompt('deep_writer')}"
                        "引用来源时使用 [来源1]、[来源2] 格式。"
                        "建议使用清晰的标题和小节。"
                        "报告控制在约 2500 个中文字符，优先保留结论、证据、限制和选型建议。"
                        "避免重复转述来源原文。"
                        "直接输出完整报告，不要描述内部工作流程。"
                    )
                ),
                HumanMessage(
                    content=_build_model_user_content(
                        (
                            f"用户问题：\n{task.question}\n"
                            f"多来源研究材料：\n{task_evidence_context}\n"
                            f"人工补充要求：\n{task.guidance or '无'}\n"
                        ),
                        task.images,
                    )
                ),
            ]
            messages = _apply_agent_system_prompt(messages, config)
            research_budget, can_call_model = _research_budget_allows_call(
                research_budget,
                messages,
                reserve_tokens=evaluator_token_reserve,
            )
            current_remaining_seconds = max(
                0.0,
                float(research_budget.get("max_seconds", 0) or 0)
                - float(research_budget.get("elapsed_seconds", 0) or 0),
            )
            if current_remaining_seconds <= evaluator_time_reserve + 1:
                can_call_model = False
                budget_skip_reason = "evaluator_time_reserved"
            if not can_call_model:
                budget_limited = True
                budget_skip_reason = budget_skip_reason or "evaluator_budget_reserved"
                return _budget_limited_research_report(
                    user_input,
                    selected_results,
                    str(research_budget.get("stop_reason") or budget_skip_reason),
                )
            remaining_tokens = max(
                0,
                int(research_budget["max_tokens"])
                - int(research_budget["tokens_used"])
                - estimate_tokens(messages)
                - evaluator_token_reserve
                - max(128, int(max_tokens * 0.03)),
            )
            if remaining_tokens <= 0:
                budget_limited = True
                budget_skip_reason = "evaluator_budget_reserved"
                return _budget_limited_research_report(
                    user_input,
                    selected_results,
                    budget_skip_reason,
                )
            bounded_llm = llm
            bind = getattr(llm, "bind", None)
            if callable(bind):
                bounded_llm = bind(max_tokens=min(1024, remaining_tokens))
            response = bounded_llm.invoke(messages, config=config)
            research_budget = _record_research_model_usage(
                research_budget,
                messages,
                response,
                stage="writer",
            )
            return _extract_response_text(response)

        writer_result = WriterAgent(generate_report).run(writer_task)
        writer_agent_result = writer_result.model_dump(mode="json")
        if budget_limited:
            writer_agent_result.update({
                "status": "skipped",
                "error": str(
                    research_budget.get("stop_reason")
                    or budget_skip_reason
                    or "token_budget_exceeded"
                ),
            })
        if writer_result.status != "completed":
            raise RuntimeError(writer_result.error or "Writer Agent failed")
        answer = writer_result.report

    if not answer:
        raise ValueError("Deep Writer 模型返回了空回答")

    answer = _append_source_references(
        answer,
        selected_results,
        max_sources=20,
    )

    research_tree = ResearchTree.from_dict(
        state.get("research_tree")
    )

    research_tree.record_results(
        search_results
    )
    research_tree.finalize()

    tree_payload = research_tree.to_dict()

    runs_by_query: dict[str, list[dict[str, Any]]] = {}
    for item in search_results:
        if not isinstance(item, dict):
            continue
        query = str(item.get("query", "")).strip()
        if query:
            runs_by_query.setdefault(query, []).append(item)
    quality_diagnostics = build_quality_diagnostics(
        user_input,
        list(state.get("research_plan") or []),
        [{"query": query, "results": items} for query, items in runs_by_query.items()],
        min_known_results=getattr(
            settings,
            "deepsearch_freshness_warning_min_known",
            3,
        ),
        min_fresh_ratio=getattr(
            settings,
            "deepsearch_freshness_warning_min_ratio",
            0.4,
        ),
    )
    quality_summary = dict(quality_diagnostics)
    quality_summary.update({
        "budget_stop_reason": research_budget.get("stop_reason", ""),
        "tokens_used": research_budget.get("tokens_used", 0),
        "token_usage_by_stage": dict(research_budget.get("token_usage_by_stage") or {}),
        "elapsed_seconds": research_budget.get("elapsed_seconds", 0.0),
        "searches_used": research_budget.get("searches_used", 0),
        "max_seconds": research_budget.get("max_seconds", 0.0),
        "max_tokens": research_budget.get("max_tokens", 0),
    })
    existing_artifacts = dict(state.get("deepsearch_artifacts") or {})
    artifacts = {
        **existing_artifacts,
        "phase": "synthesized",
        "epoch": state.get("deepsearch_epoch", 1),
        "result_count": len(search_results),
        "context_result_count": len(selected_results),
        "research_tree": tree_payload,
        "fetched_pages": list(state.get("fetched_pages") or []),
        "passages": list(state.get("passages") or []),
        "query_coverage": quality_diagnostics["query_coverage"],
        "freshness_summary": quality_diagnostics["freshness_summary"],
        "quality_summary": quality_summary,
        "compressed_knowledge": compressed_dict,
        "writer_agent": writer_agent_result,
    }
    artifacts = _store_research_budget(
        artifacts,
        research_budget,
        mode=budget_mode,
    )

    return {
        "draft_report": answer,
        "final_report": answer,
        "writer_agent_result": writer_agent_result,
        "messages": [
            AIMessage(content=answer)
        ],
        "research_tree": tree_payload,
        "deepsearch_artifacts": artifacts,
        **budget_state_fields(research_budget),
        "quality_summary": quality_summary,
        "compressed_knowledge": compressed_dict,
        "current_step": 3,
        "is_complete": False,
        "status": "running",
    }


def verifier_agent_node(
    state: AgentState,
    config: RunnableConfig,
) -> Dict[str, Any]:
    """Verify report claims in a read-only role before evaluation."""
    epoch = max(int(state.get("deepsearch_epoch", 1) or 1), 1)
    task_id = f"verifier-{state.get('thread_id') or 'session'}-{epoch}"
    report = str(state.get("draft_report") or state.get("final_report") or "").strip()
    scraped_content = list(state.get("scraped_content") or [])
    search_results = list(state.get("search_results") or [])
    if not scraped_content and search_results:
        scraped_content = [{"results": search_results}]

    if not report:
        result = {
            "task_id": task_id,
            "status": "empty",
            "claims": [],
            "verified_count": 0,
            "unsupported_count": 0,
            "contradicted_count": 0,
            "tools_used": [],
            "error": "没有可核查的研究报告。",
            "elapsed_seconds": 0.0,
        }
    else:
        research_budget = _research_budget_for(state, config)
        semantic_enabled = bool(
            getattr(settings, "deepsearch_semantic_claim_verifier", False)
        )
        semantic_llm = None
        if semantic_enabled and not research_budget.get("stop_reason"):
            remaining_seconds = max(
                1.0,
                float(research_budget.get("max_seconds", 60) or 60)
                - float(research_budget.get("elapsed_seconds", 0) or 0),
            )
            try:
                semantic_llm = nodes_attr("ModelFactory", ModelFactory).for_task(
                    "evaluation",
                    temperature=0.0,
                    timeout=min(int(getattr(settings, "model_timeout", 60) or 60), int(remaining_seconds)),
                    config=config,
                    max_retries=0,
                )
            except Exception as exc:
                logger.warning("[verifier_agent_node] semantic verifier unavailable: %s", exc)
                semantic_llm = None

        def semantic_invoke(messages):
            nonlocal research_budget, semantic_llm
            if semantic_llm is None:
                raise RuntimeError("语义核验未启用或预算不足")
            research_budget, allowed = _research_budget_allows_call(
                research_budget, messages, reserve_tokens=0
            )
            remaining_tokens = (
                int(research_budget.get("max_tokens", 0) or 0)
                - int(research_budget.get("tokens_used", 0) or 0)
                - estimate_tokens(messages)
            )
            if not allowed or (
                research_budget.get("max_tokens")
                and remaining_tokens < 128
            ):
                raise RuntimeError("语义核验预算不足")
            candidate = semantic_llm
            bind = getattr(candidate, "bind", None)
            if callable(bind):
                candidate = bind(max_tokens=min(1024, remaining_tokens))
            response = candidate.invoke(messages, config=config)
            research_budget = _record_research_model_usage(
                research_budget, messages, response, stage="claim_verifier"
            )
            return response

        verifier = ClaimVerifier(
            min_overlap_tokens=int(
                getattr(settings, "deepsearch_claim_verifier_min_overlap_tokens", 2)
            ),
            max_evidence_per_claim=int(
                getattr(settings, "deepsearch_claim_verifier_max_evidence_per_claim", 3)
            ),
        )
        verifier_task = VerifierTask(
            task_id=task_id,
            report=report,
            scraped_content=scraped_content,
            passages=(
                list(state.get("passages") or [])
                if bool(getattr(settings, "deepsearch_claim_verifier_use_passages", True))
                else []
            ),
        )
        result = VerifierAgent(
            verifier,
            semantic_invoke=(
                semantic_invoke
                if semantic_enabled and semantic_llm is not None
                else None
            ),
        ).run(verifier_task).model_dump(mode="json")
        result["semantic_enabled"] = semantic_enabled
        result["semantic_model_called"] = bool(
            research_budget.get("token_usage_by_stage", {}).get("claim_verifier")
        )
        result["research_budget"] = research_budget

    artifacts = dict(state.get("deepsearch_artifacts") or {})
    artifacts["claims"] = list(result.get("claims") or [])
    artifacts["verifier_agent"] = dict(result)
    artifacts["claim_verifier"] = {
        "contradicted_count": int(result.get("contradicted_count", 0) or 0),
        "unsupported_count": int(result.get("unsupported_count", 0) or 0),
        "verified_count": int(result.get("verified_count", 0) or 0),
        "semantic_enabled": bool(result.get("semantic_enabled", False)),
        "semantic_model_called": bool(result.get("semantic_model_called", False)),
    }
    if isinstance(result.get("research_budget"), Mapping):
        artifacts = _store_research_budget(
            artifacts, result["research_budget"],
            mode=(
                str(state.get("deepsearch_mode") or "").strip().lower()
                if str(state.get("deepsearch_mode") or "").strip().lower()
                in {"linear", "tree"} else None
            ),
        )
    return {
        "verifier_agent_result": result,
        "deepsearch_artifacts": artifacts,
    }


def _budget_exhausted_evaluation_result(
    state: AgentState,
    artifacts: dict[str, Any],
    research_budget: dict[str, Any],
    message: str,
) -> Dict[str, Any]:
    """Build a consistent state update when budget halts report evaluation."""
    quality_summary = dict(state.get("quality_summary") or {})
    quality_summary.update({
        **budget_state_fields(research_budget),
        "budget_stop_reason": research_budget["stop_reason"],
        "evaluation_skipped": True,
    })
    artifacts["quality_summary"] = quality_summary
    return {
        "evaluation": message,
        "verdict": "budget_exhausted",
        "eval_dimensions": {},
        "missing_topics": [],
        "knowledge_gap_analysis": None,
        "quality_summary": quality_summary,
        "deepsearch_artifacts": artifacts,
        **budget_state_fields(research_budget),
        "current_step": 4,
        "status": "running",
    }


def _build_evaluator_messages(
    user_input: str,
    report: str,
    source_context: str,
    state: AgentState,
    config: RunnableConfig,
) -> list[Any]:
    """Assemble prompt messages for the report evaluator LLM."""
    prompt_prefix = nodes_attr("get_prompt_manager", get_prompt_manager)(config).get_prompt(
        "report_evaluator"
    )
    messages = [
        SystemMessage(
            content=(
                f"{prompt_prefix}"
                "请只返回 JSON，不要输出 Markdown 代码块。"
                "\n\n"
                "JSON 格式："
                "\n"
                "{"
                '"verdict": "pass", '
                '"evaluation": "总体评价", '
                '"eval_dimensions": {'
                '"accuracy": 0.0, '
                '"completeness": 0.0, '
                '"citation": 0.0'
                "}, "
                '"missing_topics": [], '
                '"knowledge_gap_analysis": {'
                '"overall_coverage": 0.0, '
                '"confidence": 0.0, '
                '"gaps": [], '
                '"suggested_queries": [], '
                '"covered_aspects": [], '
                '"analysis": ""'
                "}"
                "}"
                "\n\n"
                "verdict 只能是 pass 或 revise。"
                "各项评分必须是 0 到 1 之间的数字。"
                "knowledge_gap_analysis 用于评估主题覆盖率、缺口优先级和补查查询；"
                "coverage 与 confidence 均为 0 到 1。"
                "请按主题相关性检查定义、背景、核心内容、应用案例、优缺点、"
                "相关比较、趋势以及专家观点或数据证据；不相关方面不强行补充。"
                "gaps 中 importance 只能是 high、medium 或 low。"
                "请保持输出简洁：evaluation 和 analysis 各不超过100字；"
                "missing_topics、gaps、suggested_queries、covered_aspects 各最多3项，"
                "每项简短明确，确保 JSON 完整闭合。"
            )
        ),
        HumanMessage(
            content=_build_model_user_content(
                (
                    f"用户问题：\n{user_input}\n"
                    f"报告（章节摘要）：\n{_compact_report_for_evaluation(report)}\n"
                    f"可用来源：\n{source_context}\n"
                ),
                state.get("images"),
            )
        ),
    ]
    return _apply_agent_system_prompt(messages, config)


def _parse_evaluator_payload(
    data: Mapping[str, Any],
    state: AgentState,
) -> tuple[str, str, Dict[str, float], list[str], dict[str, Any] | None]:
    """Normalize verdict, dimension scores, missing topics, and gap analysis."""
    raw_verdict = str(data.get("verdict", "revise")).strip().lower()
    verdict = "pass" if raw_verdict in {"pass", "通过", "合格", "ok"} else "revise"
    evaluation = str(data.get("evaluation", "")).strip()

    dimensions: Dict[str, float] = {}
    raw_dimensions = data.get("eval_dimensions", {})
    if isinstance(raw_dimensions, dict):
        for name, value in raw_dimensions.items():
            try:
                score = float(value)
            except (ValueError, TypeError):
                continue
            dimensions[str(name)] = max(0.0, min(1.0, score))

    raw_missing_topics = data.get("missing_topics", [])
    if isinstance(raw_missing_topics, str):
        raw_missing_topics = [raw_missing_topics]
    missing_topics = [
        str(item).strip()
        for item in raw_missing_topics
        if str(item).strip()
    ]

    knowledge_gap_analysis = None
    current_deep_epoch = max(int(state.get("deepsearch_epoch", 1) or 1), 1)
    max_deep_epochs = max(
        int(
            state.get(
                "deepsearch_max_epochs",
                getattr(settings, "deepsearch_max_epochs", 3),
            )
            or 1
        ),
        1,
    )
    if (
        state.get("route") == "deep"
        and bool(getattr(settings, "deepsearch_use_gap_analysis", True))
        and current_deep_epoch < max_deep_epochs
    ):
        knowledge_gap_analysis = normalize_knowledge_gap_analysis(
            data.get("knowledge_gap_analysis"),
            coverage_threshold=float(
                getattr(settings, "deepsearch_gap_coverage_threshold", 0.8) or 0.8
            ),
        )
        if knowledge_gap_analysis is not None:
            high_priority_aspects = [
                gap["aspect"]
                for gap in knowledge_gap_analysis["gaps"]
                if gap["importance"] == "high"
            ]
            missing_topics = list(dict.fromkeys([*missing_topics, *high_priority_aspects]))
            if not knowledge_gap_analysis["is_sufficient"]:
                verdict = "revise"

    # 评估器不能同时声称通过并报告已知遗漏。
    if verdict == "pass" and missing_topics:
        verdict = "revise"

    return verdict, evaluation, dimensions, missing_topics, knowledge_gap_analysis


def _apply_verifier_quality_gate(
    state: AgentState,
    config: RunnableConfig,
    verdict: str,
    evaluation: str,
    missing_topics: list[str],
) -> tuple[str, str, list[str], dict[str, Any], list[dict[str, Any]], int, int]:
    """Run or reuse claim verification for deep research and enforce thresholds."""
    expected_task_id = (
        f"verifier-{state.get('thread_id') or 'session'}-"
        f"{max(int(state.get('deepsearch_epoch', 1) or 1), 1)}"
    )
    existing = state.get("verifier_agent_result")
    has_current = (
        isinstance(existing, Mapping)
        and existing.get("task_id") == expected_task_id
    )
    verifier_result = (
        dict(existing)
        if has_current
        else {
            "task_id": expected_task_id,
            "status": "empty",
            "claims": [],
            "verified_count": 0,
            "unsupported_count": 0,
            "contradicted_count": 0,
            "tools_used": [],
            "error": "",
            "elapsed_seconds": 0.0,
        }
    )

    if state.get("route") != "deep":
        return verdict, evaluation, missing_topics, verifier_result, [], 0, 0

    if not has_current:
        verifier_result = verifier_agent_node(state, config)["verifier_agent_result"]

    claim_payloads = list(verifier_result["claims"])
    contradicted_count = int(verifier_result["contradicted_count"])
    unsupported_count = int(verifier_result["unsupported_count"])

    if verifier_result["status"] == "failed":
        verdict = "revise"
        missing_topics = list(dict.fromkeys([*missing_topics, "引用证据核查失败"]))
        evaluation = f"{evaluation} Verifier Agent 执行失败，不能确认报告主张均有证据支持。".strip()

    max_contradicted = max(
        0,
        int(getattr(settings, "claim_verifier_gate_max_contradicted", 0)),
    )
    max_unsupported = max(
        0,
        int(getattr(settings, "claim_verifier_gate_max_unsupported", 0)),
    )
    if contradicted_count > max_contradicted or unsupported_count > max_unsupported:
        verdict = "revise"
        evaluation = (
            f"{evaluation} Claim verifier 检测到"
            f" {contradicted_count} 条矛盾主张和"
            f" {unsupported_count} 条缺少证据的主张。"
        ).strip()
        gap_candidates: list[str] = []
        for claim in claim_payloads:
            status = str(claim.get("status") or "").strip().lower()
            if status not in {
                ClaimStatus.CONTRADICTED.value,
                ClaimStatus.UNSUPPORTED.value,
            }:
                continue
            text = str(claim.get("claim") or "").strip()
            notes = str(claim.get("notes") or "").strip()
            if not text:
                continue
            label = "冲突主张" if status == ClaimStatus.CONTRADICTED.value else "缺少证据主张"
            gap = f"{label}：{text[:180]}"
            if notes:
                gap += f"（核查：{notes[:180]}）"
            gap_candidates.append(gap[:420])
            if len(gap_candidates) >= 3:
                break
        missing_topics = list(dict.fromkeys([
            *missing_topics,
            *gap_candidates,
        ]))[:20]

    return (
        verdict,
        evaluation,
        missing_topics,
        verifier_result,
        claim_payloads,
        contradicted_count,
        unsupported_count,
    )


def _apply_quality_assessor_gate(
    llm: Any,
    config: RunnableConfig,
    report: str,
    state: AgentState,
    sources: list[Any],
    verdict: str,
    evaluation: str,
    dimensions: Dict[str, float],
    quality: Any,
) -> tuple[str, str, Any]:
    """Run deterministic QualityAssessor checks and apply overall/citation gates."""
    try:
        scraped_content = list(state.get("scraped_content") or [])
        if not scraped_content and state.get("search_results"):
            scraped_content = [{"results": list(state.get("search_results") or [])}]
        known_sources = [
            item.get("url")
            for item in sources
            if isinstance(item, dict) and item.get("url")
        ]
        enhanced_quality = quality_assessor.QualityAssessor(
            llm=llm,
            config=dict(config or {}),
        ).assess(report, scraped_content, known_sources)

        dimensions.update({
            "claim_support": enhanced_quality.claim_support_score,
            "source_diversity": enhanced_quality.source_diversity_score,
            "contradiction_free": enhanced_quality.contradiction_free_score,
            "citation_accuracy": enhanced_quality.citation_accuracy_score,
            "citation_coverage": enhanced_quality.citation_coverage_score,
        })
        quality = enhanced_quality
        if enhanced_quality.overall_score < 0.5 and verdict == "pass":
            verdict = "revise"

        citation_gate = float(
            getattr(
                settings,
                "citation_gate_min_coverage",
                getattr(settings, "deepsearch_citation_threshold", 0.6),
            )
            or 0.6
        )
        if verdict == "pass" and enhanced_quality.citation_coverage_score < citation_gate:
            verdict = "revise"
            evaluation = (
                f"{evaluation} Citation gate: coverage "
                f"{enhanced_quality.citation_coverage_score:.2f} "
                f"below threshold {citation_gate:.2f}."
            ).strip()
        if enhanced_quality.recommendations:
            evaluation = (
                f"{evaluation} Quality recommendations: "
                f"{'; '.join(enhanced_quality.recommendations)}"
            ).strip()
    except Exception as exc:
        logger.warning("[evaluator_node] 质量评估扩展跳过：%s", exc)

    return verdict, evaluation, quality


def _evaluate_report_node(
    state: AgentState,
    config: RunnableConfig,
) -> Dict[str, Any]:
    """
    报告评估 Agent。

    负责检查 Writer 生成的报告是否回答了用户问题、覆盖主要内容、
    具有足够的来源支持且无明显遗漏。
    """
    user_input = state.get("input", "").strip()
    report = (
        state.get("draft_report", "")
        or state.get("final_report", "")
        or ""
    ).strip()

    if not user_input:
        raise ValueError("Evaluator 缺少用户问题")
    if not report:
        raise ValueError("Evaluator 没有收到报告")

    research_budget = _research_budget_for(state, config)
    budget_mode = str(
        state.get("deepsearch_mode")
        or (state.get("deepsearch_artifacts") or {}).get("mode", "")
    ).strip().lower()
    if budget_mode not in {"linear", "tree"}:
        budget_mode = None
    artifacts = _store_research_budget(
        state.get("deepsearch_artifacts"),
        research_budget,
        mode=budget_mode,
    )

    if state.get("route") == "deep" and research_budget.get("stop_reason"):
        return _budget_exhausted_evaluation_result(
            state,
            artifacts,
            research_budget,
            "研究预算已耗尽，跳过模型评估与自动修订；当前报告仅包含已收集证据。",
        )

    sources = state.get("sources") or []
    source_items = (
        _select_deep_search_results(sources, max_sources=6)
        if state.get("route") == "deep"
        else list(sources[:12])
    )
    source_context = "\n".join(
        f"[来源 {index}] {str(source.get('title', '')).strip()}:{str(source.get('url', '')).strip()}"
        for index, source in enumerate(source_items, start=1)
    )

    remaining_seconds = max(
        0.0,
        float(research_budget.get("max_seconds", 0) or 0)
        - float(research_budget.get("elapsed_seconds", 0) or 0),
    )
    evaluator_timeout = max(
        1,
        min(
            int(getattr(settings, "model_timeout", 60) or 60),
            int(remaining_seconds),
        ),
    )
    llm = nodes_attr("ModelFactory", ModelFactory).for_task(
        "evaluation",
        temperature=0.0,
        timeout=evaluator_timeout,
        config=config,
    )
    messages = _build_evaluator_messages(user_input, report, source_context, state, config)

    evaluator_llm = llm
    if state.get("route") == "deep":
        max_tokens = max(int(research_budget.get("max_tokens", 0) or 0), 0)
        revision_count = max(int(state.get("revision_count", 0) or 0), 0)
        max_revisions = max(int(state.get("max_revisions", 0) or 0), 0)
        revision_cycle_reserve = (
            min(5000, max(2048, int(max_tokens * 0.3)))
            if max_tokens >= 4096 and revision_count < max_revisions
            else 0
        )
        research_budget, evaluator_call_allowed = _research_budget_allows_call(
            research_budget,
            messages,
            reserve_tokens=revision_cycle_reserve,
        )
        remaining_seconds = max(
            0.0,
            float(research_budget.get("max_seconds", 0) or 0)
            - float(research_budget.get("elapsed_seconds", 0) or 0),
        )
        time_exhausted = bool(research_budget.get("max_seconds") and remaining_seconds < 1)
        remaining_output_tokens = (
            max_tokens
            - int(research_budget.get("tokens_used", 0) or 0)
            - estimate_tokens(messages)
            - revision_cycle_reserve
        )
        if time_exhausted or not evaluator_call_allowed or (max_tokens and remaining_output_tokens < 256):
            if not research_budget.get("stop_reason"):
                research_budget["stop_reason"] = (
                    "time_budget_exceeded" if time_exhausted else "token_budget_exceeded"
                )
            artifacts = _store_research_budget(artifacts, research_budget, mode=budget_mode)
            return _budget_exhausted_evaluation_result(
                state,
                artifacts,
                research_budget,
                "剩余研究预算不足以完成评估，已跳过模型评估与自动修订；当前报告仅包含已收集证据。",
            )

        bind = getattr(llm, "bind", None)
        if callable(bind):
            evaluator_llm = bind(max_tokens=min(1536, remaining_output_tokens))

    try:
        response = evaluator_llm.invoke(messages, config=config)
        research_budget = _record_research_model_usage(
            research_budget,
            messages,
            response,
            stage="evaluator",
        )
        artifacts = _store_research_budget(artifacts, research_budget, mode=budget_mode)

        data = _parse_json_object(_extract_response_text(response))
        verdict, evaluation, dimensions, missing_topics, knowledge_gap_analysis = (
            _parse_evaluator_payload(data, state)
        )

        quality = analyze_research_quality(
            report=report,
            sources=source_items,
            missing_topics=missing_topics,
            model_dimensions=dimensions,
            citation_threshold=float(
                getattr(settings, "deepsearch_citation_threshold", 0.6) or 0.6
            ),
        )
        missing_topics = list(dict.fromkeys([*missing_topics, *quality.missing_topics]))
        if missing_topics:
            verdict = "revise"

        (
            verdict,
            evaluation,
            missing_topics,
            verifier_agent_result,
            claim_payloads,
            contradicted_count,
            unsupported_count,
        ) = _apply_verifier_quality_gate(state, config, verdict, evaluation, missing_topics)

        if not evaluation:
            evaluation = "评估模型没有提供文字说明。"

        logger.info("[evaluator_node] verdict=%s missing_topics=%s", verdict, missing_topics)

        verdict, evaluation, quality = _apply_quality_assessor_gate(
            llm,
            config,
            report,
            state,
            sources,
            verdict,
            evaluation,
            dimensions,
            quality,
        )

        artifacts = _store_research_budget(artifacts, research_budget, mode=budget_mode)
        if knowledge_gap_analysis is not None:
            artifacts["knowledge_gap_analysis"] = knowledge_gap_analysis
        artifacts["claims"] = claim_payloads
        artifacts["verifier_agent"] = verifier_agent_result
        artifacts["claim_verifier"] = {
            "contradicted_count": contradicted_count,
            "unsupported_count": unsupported_count,
            "verified_count": sum(
                item.get("status") == ClaimStatus.VERIFIED.value
                for item in claim_payloads
            ),
        }
        previous_quality = artifacts.get("quality_summary")
        quality_summary = {
            **(previous_quality if isinstance(previous_quality, dict) else {}),
            **quality.to_dict(),
            "budget_stop_reason": research_budget["stop_reason"],
            "tokens_used": research_budget["tokens_used"],
            "elapsed_seconds": research_budget["elapsed_seconds"],
            "searches_used": research_budget["searches_used"],
            "max_seconds": research_budget["max_seconds"],
            "max_tokens": research_budget["max_tokens"],
        }
        artifacts["quality_summary"] = quality_summary

        return {
            "evaluation": evaluation,
            "verdict": verdict,
            "eval_dimensions": dimensions,
            "missing_topics": missing_topics,
            "knowledge_gap_analysis": knowledge_gap_analysis,
            "quality_overall_score": quality.overall_score,
            "quality_gap_count": (
                quality.gap_count
                if hasattr(quality, "gap_count")
                else len(missing_topics)
                + len(getattr(quality, "missing_citations", []) or [])
                + len(getattr(quality, "contradictions", []) or [])
            ),
            "citation_coverage_score": (
                quality.citation_coverage
                if hasattr(quality, "citation_coverage")
                else quality.citation_coverage_score
            ),
            "quality_summary": quality_summary,
            "deepsearch_artifacts": artifacts,
            "verifier_agent_result": verifier_agent_result,
            **budget_state_fields(research_budget),
            "current_step": 4,
            "status": "running",
        }
    except Exception as exc:
        error_message = f"报告评估失败： {exc}"
        logger.warning("[evaluator_node] 报告评估失败：%s", exc)
        artifacts = _store_research_budget(artifacts, research_budget, mode=budget_mode)
        return {
            "evaluation": "自动评估失败；报告未通过评估，不会作为已验证结果返回。",
            "verdict": "evaluation_failed",
            "eval_dimensions": {},
            "missing_topics": [],
            "knowledge_gap_analysis": None,
            "deepsearch_artifacts": artifacts,
            **budget_state_fields(research_budget),
            "errors": [error_message],
            "last_error": error_message,
            "current_step": 4,
            "status": "running",
        }


def evaluator_node(
    state: AgentState,
    config: RunnableConfig,
) -> Dict[str, Any]:
    epoch = max(int(state.get("deepsearch_epoch", 1) or 1), 1)
    revision = max(int(state.get("revision_count", 0) or 0), 0)
    task = EvaluatorTask(
        task_id=(
            f"evaluator-{state.get('thread_id') or 'session'}-"
            f"{epoch}-{revision}"
        ),
        question=str(state.get("input", "") or "")[:4000],
        report=str(state.get("draft_report") or state.get("final_report") or "")[:50000],
        evidence_count=len(state.get("search_results") or []),
    )
    allowed_state_keys = {
        "input",
        "draft_report",
        "final_report",
        "route",
        "deepsearch_mode",
        "deepsearch_artifacts",
        "quality_summary",
        "sources",
        "search_results",
        "images",
        "deepsearch_epoch",
        "deepsearch_max_epochs",
        "deepsearch_query_history",
        "verifier_agent_result",
        "scraped_content",
        "passages",
        "revision_count",
        "max_revisions",
        "missing_topics",
    }
    evaluator_state = {
        key: state[key]
        for key in allowed_state_keys
        if key in state
    }
    evaluator = EvaluatorAgent(
        lambda _task: _evaluate_report_node(evaluator_state, config)
    )
    agent_result, output = evaluator.run(task)
    output = dict(output)
    output["evaluator_agent_result"] = agent_result.model_dump(mode="json")
    artifacts = dict(state.get("deepsearch_artifacts") or {})
    artifacts.update(output.get("deepsearch_artifacts") or {})
    artifacts["evaluator_agent"] = output["evaluator_agent_result"]
    output["deepsearch_artifacts"] = artifacts
    return output


def revise_node(
        state: AgentState,
        config: RunnableConfig,
) -> Dict[str,Any]:
    """
    根据评估结果修订研究报告。

    Revision Agent 不重新搜索，而是：
    - 保留原报告中的正确内容；
    - 补充评估器指出的遗漏主题；
    - 修正不准确的表述；
    - 继续使用已有搜索来源。
    """

    user_input = state.get("input","").strip()
    report = (
        state.get("draft_report","")
        or state.get("final_report","")
        or ""
    ).strip()

    search_results = state.get("search_results") or []
    missing_topics = state.get("missing_topics") or []

    if not user_input:
        raise ValueError("Revision Agent 缺少用户问题")

    if not report:
        raise ValueError("Revision Agent 缺少收到原始报告")

    research_budget = _research_budget_for(state, config)
    budget_mode = str(
        state.get("deepsearch_mode")
        or (state.get("deepsearch_artifacts") or {}).get("mode", "")
    ).strip().lower()
    if budget_mode not in {"linear", "tree"}:
        budget_mode = None

    revision_count = int(
        state.get("revision_count", 0)
    ) + 1

    context_blocks: list[str] = []

    if state.get("route") == "deep":
        source_items = _select_deep_search_results(
            search_results,
            max_sources=20,
        )
    else:
        source_items = list(search_results[:12])

    for index, item in enumerate(
            source_items,
            start=1,
    ):
        title = str(item.get("title","")).strip()
        url = str(item.get("url","")).strip()
        snippet = str(item.get("snippet","")).strip()
        content = str(item.get("content","")).strip()

        excerpt = (content or snippet)[:2000]

        context_blocks.append(
            f"【来源 {index}】\n"
            f"标题：{title}\n"
            f"链接：{url}\n"
            f"内容：{excerpt}\n"
        )

    source_context = "\n\n".join(context_blocks)

    verifier_payload = state.get("verifier_agent_result")
    if not isinstance(verifier_payload, Mapping):
        verifier_payload = (state.get("deepsearch_artifacts") or {}).get("verifier_agent")
    verifier_gaps: list[str] = []
    if isinstance(verifier_payload, Mapping):
        for claim in list(verifier_payload.get("claims") or []):
            if not isinstance(claim, Mapping):
                continue
            if str(claim.get("status") or "").lower() not in {
                ClaimStatus.CONTRADICTED.value,
                ClaimStatus.UNSUPPORTED.value,
            }:
                continue
            evidence_text = "\n".join(
                str(item.get("quote") or item.get("text") or "").strip()
                for item in (claim.get("evidence_passages") or [])
                if isinstance(item, Mapping)
            )
            verifier_gaps.append(
                f"主张：{str(claim.get('claim') or '')[:350]}\n"
                f"状态：{claim.get('status')}\n"
                f"核查原因：{str(claim.get('notes') or '')[:350]}\n"
                f"证据摘录：{evidence_text[:1200]}\n"
                f"证据来源：{', '.join(str(url) for url in (claim.get('evidence_urls') or [])[:4])}"
            )
            if len(verifier_gaps) >= 3:
                break

    passage_context = "\n\n".join(
        f"【证据段落 {index}】\n"
        f"来源：{str(item.get('url') or '').strip()}\n"
        f"标题路径：{' > '.join(str(value) for value in (item.get('heading_path') or []))}\n"
        f"摘录：{str(item.get('text') or item.get('quote') or '').strip()[:1800]}"
        for index, item in enumerate(
            [item for item in (state.get("passages") or []) if isinstance(item, Mapping)][:12],
            start=1,
        )
    )

    missing_topic_text = "\n".join(
        f"- {str(topic).strip()}"
        for topic in missing_topics
        if str(topic).strip()
    )

    llm = nodes_attr("ModelFactory", ModelFactory).for_task(
        "writing",
        temperature=0.3,
        config=config,
    )

    messages = [
        SystemMessage(
            content=(
                f"{nodes_attr('get_prompt_manager', get_prompt_manager)(config).get_prompt('report_reviser')}"
                "只能使用提供的搜索来源，不能编造事实。"
                "引用来源时使用 [来源1]、[来源2] 格式。"
                "请直接返回修订后的完整报告正文。"
                "不要输出修订说明。"
                "不要单独添加参考来源列表，程序会自动追加。"
            )
        ),
        HumanMessage(
            content=_build_model_user_content(
                (
                    f"用户问题：\n{user_input}\n\n"
                    f"原始报告：\n{report}\n\n"
                    f"评估指出的遗漏主题：\n"
                    f"{missing_topic_text or '无明确遗漏主题'}\n\n"
                    f"人工补充要求：\n"
                    f"{str(state.get('human_guidance', '') or '').strip() or '无'}\n\n"
                    f"事实核验待修正项：\n"
                    f"{chr(10).join(verifier_gaps) or '无'}\n\n"
                    f"可复用的网页/知识库证据段落：\n"
                    f"{passage_context or '无'}\n\n"
                    f"搜索来源：\n{source_context}"
                ),
                state.get("images"),
            )
        ),
    ]

    messages = _apply_agent_system_prompt(
        messages,
        config,
    )

    max_tokens = max(int(research_budget.get("max_tokens", 0) or 0), 0)
    reevaluation_reserve = (
        min(1024, max(512, int(max_tokens * 0.1)))
        if state.get("route") == "deep" and max_tokens >= 4096
        else 0
    )
    if state.get("route") == "deep":
        research_budget, can_call_revision = _research_budget_allows_call(
            research_budget,
            messages,
            reserve_tokens=reevaluation_reserve,
        )
        remaining_output_tokens = (
            max_tokens
            - int(research_budget.get("tokens_used", 0) or 0)
            - estimate_tokens(messages)
            - reevaluation_reserve
        )
        if not can_call_revision or remaining_output_tokens <= 0:
            if not research_budget.get("stop_reason"):
                research_budget["stop_reason"] = "token_budget_exceeded"
            artifacts = _store_research_budget(
                state.get("deepsearch_artifacts"),
                research_budget,
                mode=budget_mode,
            )
            return {
                "revision_agent_result": {
                    "task_id": f"reviser-{state.get('thread_id') or 'session'}-{revision_count}",
                    "status": "skipped",
                    "error": "剩余预算不足以修订并保留复评额度。",
                },
                "revision_count": max(int(state.get("revision_count", 0) or 0), 0),
                "deepsearch_artifacts": artifacts,
                **budget_state_fields(research_budget),
                "status": "running",
            }
        bind = getattr(llm, "bind", None)
        if callable(bind):
            llm = bind(max_tokens=min(1024, remaining_output_tokens))

    response = llm.invoke(
        messages,
        config=config,
    )
    research_budget = _record_research_model_usage(
        research_budget,
        messages,
        response,
        stage="revision",
    )

    revised_report = _extract_response_text(
        response
    ).strip()

    if not revised_report:
        raise ValueError("Revision Agent 返回了空报告")

    revised_report = _append_source_references(
        revised_report,
        source_items,
        max_sources=len(source_items),
    )

    logger.info(
        "[revise_node] revision_count=%s missing_topics=%s",
        revision_count,
        missing_topics,
    )

    return {
        "draft_report": revised_report,
        "final_report": revised_report,
        "revision_count": revision_count,
        "deepsearch_artifacts": _store_research_budget(
            state.get("deepsearch_artifacts"),
            research_budget,
            mode=budget_mode,
        ),
        **budget_state_fields(research_budget),
        "status": "running",
    }
