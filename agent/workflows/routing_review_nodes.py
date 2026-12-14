from __future__ import annotations

import json
import hashlib
import time
import re
import asyncio
import logging
import random
from urllib.parse import quote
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
from tools.workspace_files import get_session_workspace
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


def _configured_route(
        config: RunnableConfig,
) -> str | None:
    if not isinstance(config,Mapping):
        return None

    configurable = config.get("configurable",{})

    if not isinstance(configurable,Mapping):
        return None

    search_mode = configurable.get("search_mode")

    if isinstance(search_mode,Mapping):
        mode = str(
            search_mode.get("mode","")
        ).strip().lower()

        if mode in {
            "direct",
            "web",
            "deep",
            "agent",
            "clarify",
        }:
            return mode

        if bool(search_mode.get("useDeepSearch")):
            return "deep"

        if bool(search_mode.get("useAgent")):
            return "agent"

        if bool(search_mode.get("useWebSearch")):
            return "web"

    if isinstance(search_mode,str):
        mode = str(search_mode).strip().lower()

        if mode in {
            "direct",
            "web",
            "deep",
            "agent",
            "clarify",
        }:
            return mode

    return None


def router_node(
    state: AgentState,
    config: RunnableConfig,
) -> Dict[str, Any]:
    """
    路由节点。

    读取用户问题，调用 SmartRouter，
    把路由结果写入共享 AgentState。
    """

    user_input = state.get("input","").strip()

    forced_route = _configured_route(config)

    if state.get("is_cancelled"):
        result = {
            "route": "direct",
            "routing_reasoning": "请求已取消，跳过模型路由。",
            "routing_confidence": 1.0,
            "suggested_queries": [],
            "clarification_question": "",
            "needs_clarification": False,
        }
    elif forced_route is not None:
        result = {
            "route": forced_route,
            "routing_reasoning": (
                "客户端通过 search_mode 明确指定执行路径。"
            ),
            "routing_confidence": 1.0,
            "suggested_queries": [],
            "clarification_question": "",
            "needs_clarification": (
                forced_route == "clarify"
            ),
        }
    else:
        result = nodes_attr("smart_route", smart_route)(
            user_input,
            config=config,
        )

    logger.info(
        "[router_node] route=%s confidence=%.2f",
        result["route"],
        result["routing_confidence"],
    )

    domain_result: dict[str, Any] = {}
    if bool(getattr(settings, "domain_routing_enabled", False)) and result["route"] in {"web", "deep"}:
        domain_llm = None
        try:
            domain_llm = nodes_attr("ModelFactory", ModelFactory).for_task(
                "routing",
                temperature=0.3,
                config=config,
            )
        except Exception:
            domain_llm = None
        classification = DomainClassifier(
            llm=domain_llm,
            config=config,
        ).classify(user_input, state.get("images"))
        domain_result = {
            "domain": classification.domain.value,
            "domain_config": classification.to_dict(),
        }
        logger.info(
            "[domain_router] domain=%s confidence=%.2f",
            classification.domain.value,
            classification.confidence,
        )

    return {
        **result,
        **domain_result,
        "messages": [
            HumanMessage(
                content=_build_model_user_content(
                    user_input,
                    state.get("images"),
                )
            )
        ],
    }


def _hitl_checkpoint_enabled(
    config: RunnableConfig | None,
    checkpoint: str,
) -> bool:
    configurable = (
        config.get("configurable", {})
        if isinstance(config, Mapping)
        else {}
    )
    if not isinstance(configurable, Mapping):
        configurable = {}

    configured = configurable.get(
        "hitl_checkpoints",
        getattr(settings, "hitl_checkpoints", ""),
    )
    if isinstance(configured, str):
        checkpoints = {
            item.strip().lower()
            for item in configured.split(",")
            if item.strip()
        }
    elif isinstance(configured, (list, tuple, set)):
        checkpoints = {
            str(item).strip().lower()
            for item in configured
            if str(item).strip()
        }
    else:
        checkpoints = set()
    return checkpoint.strip().lower() in checkpoints


def _normalize_reviewed_queries(
    value: Any,
    *,
    max_queries: int,
) -> list[str]:
    candidate = value
    if isinstance(candidate, Mapping):
        candidate = candidate.get(
            "queries",
            candidate.get("content", []),
        )

    if isinstance(candidate, str):
        text = candidate.strip()
        if text.startswith(("[", "{")):
            try:
                parsed = json.loads(text)
            except (TypeError, ValueError):
                parsed = None
            if parsed is not None:
                return _normalize_reviewed_queries(
                    parsed,
                    max_queries=max_queries,
                )
        values = text.splitlines()
    elif isinstance(candidate, (list, tuple)):
        values = list(candidate)
    else:
        values = []

    queries: list[str] = []
    seen: set[str] = set()
    for item in values:
        query = re.sub(r"^\s*(?:(?:[-*+])|(?:\d+[.)]))\s*", "", str(item)).strip()
        key = query.casefold()
        if query and key not in seen:
            queries.append(query)
            seen.add(key)
        if len(queries) >= max(max_queries, 1):
            break
    return queries


def _reviewed_tree_fields(
    state: AgentState,
    queries: list[str],
) -> dict[str, Any]:
    if (
        state.get("route") != "deep"
        or str(state.get("deepsearch_mode", "")).strip().lower() != "tree"
    ):
        return {}

    tree = ResearchTree.from_dict(state.get("research_tree"))
    epoch = max(int(state.get("deepsearch_epoch", 1) or 1), 1)
    removed_ids = {
        node.id
        for node in tree.nodes.values()
        if node.depth > 0
        and node.epoch == epoch
        and str(getattr(node.status, "value", node.status)).lower() == "pending"
    }
    for node_id in removed_ids:
        tree.nodes.pop(node_id, None)
    for node in tree.nodes.values():
        node.children_ids = [
            child_id
            for child_id in node.children_ids
            if child_id not in removed_ids
        ]

    branch_limit = max(
        len(queries),
        int(getattr(settings, "deepsearch_tree_max_branches", 4) or 4),
        1,
    )
    tree.max_branches = branch_limit
    added = tree.add_queries(
        queries,
        epoch=epoch,
        max_branches=branch_limit,
    )
    if not added:
        return {
            "tree_exploration_enabled": False,
            "deepsearch_mode": "linear",
        }
    return {
        "research_tree": tree.to_dict(),
        "tree_exploration_enabled": True,
        "deepsearch_mode": "tree",
    }


def _content_review_decision(value: Any) -> tuple[str, str | None]:
    if value is True:
        return "approve", None
    if value is False:
        return "reject", None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"approve", "approved", "accept"}:
            return "approve", None
        if normalized in {"reject", "rejected", "deny", "cancel"}:
            return "reject", None
        return "edit", value
    if isinstance(value, Mapping):
        action = str(
            value.get("type")
            or value.get("action")
            or value.get("decision")
            or ""
        ).strip().lower()
        if value.get("approved") is True or action in {
            "approve", "approved", "accept"
        }:
            return "approve", None
        if value.get("approved") is False or action in {
            "reject", "rejected", "deny", "cancel"
        }:
            return "reject", None
        if "content" in value and isinstance(value.get("content"), str):
            return "edit", value["content"]
    return "invalid", None


def _format_source_review_snapshot(state: AgentState) -> str:
    raw_sources = state.get("search_results") or state.get("sources") or []
    lines: list[str] = []
    seen_urls: set[str] = set()
    for item in raw_sources:
        if not isinstance(item, Mapping):
            continue
        url = str(item.get("url", "")).strip()
        key = url.rstrip("/").casefold()
        if key and key in seen_urls:
            continue
        if key:
            seen_urls.add(key)
        title = str(item.get("title", "")).strip() or "未命名来源"
        query = str(item.get("query", "")).strip()
        excerpt = str(
            item.get("fetched_content")
            or item.get("content")
            or item.get("snippet")
            or ""
        ).strip()
        entry = [f"- {title}"]
        if query:
            entry.append(f"  查询：{query}")
        if url:
            entry.append(f"  链接：{url}")
        if excerpt:
            entry.append(f"  摘要：{excerpt[:500]}")
        lines.extend(entry)
        if len(seen_urls) >= 12 or len(lines) >= 72:
            break
    return "\n".join(lines)[:6000]


def sources_review_node(
    state: AgentState,
    config: RunnableConfig,
) -> Dict[str, Any]:
    """Pause after retrieval so a person can inspect sources and guide writing."""
    if not _hitl_checkpoint_enabled(config, "sources"):
        return {}

    snapshot = _format_source_review_snapshot(state)
    if not snapshot:
        return {}

    result = nodes_attr("interrupt", interrupt)(
        {
            "type": "sources_review",
            "checkpoint": "sources",
            "message": "请检查已收集的来源；可补充写作要求后继续，或取消本次研究。",
            "content": str(state.get("human_guidance", "") or ""),
            "snapshot": snapshot,
            "available_actions": ["approve", "edit", "reject"],
        }
    )
    decision, guidance = _content_review_decision(result)
    if decision == "reject":
        return {
            "is_cancelled": True,
            "is_complete": False,
            "status": "cancelled",
            "final_report": "来源审核后取消了本次研究。",
        }
    if decision == "approve":
        return {"status": "running"}
    if decision == "edit" and guidance is not None:
        return {"human_guidance": guidance, "status": "running"}
    message = "来源审核响应无效，已停止执行。"
    return {
        "is_complete": False,
        "status": "failed",
        "final_report": message,
        "last_error": message,
        "errors": [message],
    }


def draft_review_node(
    state: AgentState,
    config: RunnableConfig,
) -> Dict[str, Any]:
    """Pause after writing so a person can approve or edit the draft."""
    if not _hitl_checkpoint_enabled(config, "draft"):
        return {}

    draft = str(state.get("draft_report") or state.get("final_report") or "").strip()
    if not draft:
        return {}

    result = nodes_attr("interrupt", interrupt)(
        {
            "type": "draft_review",
            "checkpoint": "draft",
            "message": "请审核初稿，可直接修改正文后交给评估器，或取消本次研究。",
            "content": draft,
            "available_actions": ["approve", "edit", "reject"],
        }
    )
    decision, revised_draft = _content_review_decision(result)
    if decision == "reject":
        return {
            "is_cancelled": True,
            "is_complete": False,
            "status": "cancelled",
            "final_report": "初稿审核后取消了本次研究。",
        }
    if decision == "approve":
        return {"status": "running"}
    if decision == "edit" and revised_draft and revised_draft.strip():
        return {
            "draft_report": revised_draft.strip(),
            "final_report": revised_draft.strip(),
            "status": "running",
        }
    message = "初稿审核响应无效或内容为空，已停止执行。"
    return {
        "is_complete": False,
        "status": "failed",
        "final_report": message,
        "last_error": message,
        "errors": [message],
    }


def plan_review_node(
    state: AgentState,
    config: RunnableConfig,
) -> Dict[str, Any]:
    """Optionally pause before search so a person can approve or edit the plan."""
    queries = _normalize_reviewed_queries(
        state.get("research_plan") or [state.get("input", "")],
        max_queries=(
            int(getattr(settings, "web_max_queries", 3))
            if state.get("route") == "web"
            else int(getattr(settings, "deepsearch_query_num", 5))
        ),
    )
    if not _hitl_checkpoint_enabled(config, "plan"):
        return {"research_plan": queries}

    review_result = nodes_attr("interrupt", interrupt)(
        {
            "type": "plan_review",
            "checkpoint": "plan",
            "message": "请审核研究计划。每行一条查询，可批准、修改或取消研究。",
            "content": "\n".join(queries),
            "queries": queries,
            "available_actions": ["approve", "edit", "reject"],
        }
    )

    decision = ""
    edited_plan: Any = None
    if review_result is True:
        decision = "approve"
    elif review_result is False or review_result == "reject":
        decision = "reject"
    elif isinstance(review_result, str):
        normalized = review_result.strip().lower()
        if normalized in {"reject", "rejected", "deny", "cancel"}:
            decision = "reject"
        elif normalized in {"approve", "approved", "accept"}:
            decision = "approve"
        elif review_result.strip():
            decision = "edit"
            edited_plan = review_result
    elif isinstance(review_result, Mapping):
        action = str(
            review_result.get("type")
            or review_result.get("action")
            or review_result.get("decision")
            or ""
        ).strip().lower()
        if review_result.get("approved") is False or action in {
            "reject", "rejected", "deny", "cancel"
        }:
            decision = "reject"
        elif "queries" in review_result or "content" in review_result or action in {
            "edit", "edit_plan", "modify"
        }:
            decision = "edit"
            edited_plan = review_result
        elif review_result.get("approved") is True or action in {
            "approve", "approved", "accept"
        }:
            decision = "approve"

    if decision not in {"approve", "edit", "reject"}:
        message = "研究计划审核响应无效，已停止执行。"
        return {
            "is_complete": False,
            "status": "failed",
            "final_report": message,
            "last_error": message,
            "errors": [message],
        }

    if decision == "reject":
        return {
            "is_cancelled": True,
            "is_complete": False,
            "status": "cancelled",
            "final_report": "研究计划已取消，未执行搜索。",
        }

    if decision == "edit":
        queries = _normalize_reviewed_queries(
            edited_plan,
            max_queries=(
                int(getattr(settings, "web_max_queries", 3))
                if state.get("route") == "web"
                else int(getattr(settings, "deepsearch_query_num", 5))
            ),
        )
        if not queries:
            return {
                "is_complete": False,
                "status": "failed",
                "final_report": "修改后的研究计划不能为空。",
                "last_error": "修改后的研究计划不能为空。",
                "errors": ["修改后的研究计划不能为空。"],
            }

    return {
        "research_plan": queries,
        "plan_reviewed": True,
        "status": "running",
        **_reviewed_tree_fields(state, queries),
    }


def clarify_node(
    state: AgentState,
    config: RunnableConfig,
) -> Dict[str, Any]:
    """
    澄清节点。

    当 Router 判断用户请求信息不足时，
    生成一个简洁的澄清问题。

    当前阶段：
    - 生成澄清问题；
    - 将问题返回给用户；
    - 结束本次图执行。

    后续阶段会通过 interrupt 和 thread resume
    支持用户回答后继续执行原任务。
    """

    user_input = state.get("input","").strip()

    #空输入不需要再次调用模型，直接返回固定问题。
    if not user_input:
        question = "请告诉我你希望完成什么任务？"

        return {
            "clarification_question": question,
            "draft_report": question,
            "final_report": question,
            "messages": [
                AIMessage(content=question),
            ],
            "is_complete": False,
            "status": "running",
        }

    llm = nodes_attr("ModelFactory", ModelFactory).for_task(
        "clarification",
        temperature=0.0,
        config=config,
    )

    messages = [
        SystemMessage(
            content=(
                f"{nodes_attr('get_prompt_manager', get_prompt_manager)(config).get_prompt('clarifier')}"
                "只输出一个问题，不要解释原因。"
            )
        ),
        HumanMessage(
            content=_build_model_user_content(
                f"用户原始提问：\n{user_input}",
                state.get("images"),
            )
        ),
    ]

    messages = _apply_agent_system_prompt(
        messages,
        config,
    )

    try:
        response = llm.invoke(
            messages,
            config=config,
        )

        question = _extract_response_text(response).strip()

    except Exception as exc:
        logger.warning("[clarify_node] 澄清问题生成失败：%s", exc)
        question = "请补充说明你希望处理的具体内容和目标。"

    if not question:
        question = "请补充说明你希望处理的具体内容和目标。"

    return {
        "clarification_question": question,
        "draft_report": question,
        "final_report": question,
        "messages": [
            AIMessage(content=question),
        ],
        "is_complete": False,
        "status": "running",
    }


def direct_answer_node(
    state: AgentState,
    config: RunnableConfig,
) -> Dict[str, Any]:
    """
    直接回答节点。

    这个节点不联网、不搜索、不调用工具，
    只使用 LLM 根据用户输入生成回答。
    """
    user_input = state.get("input","").strip()

    if not user_input:
        raise ValueError("AgentState.input 不能为空")

    llm = nodes_attr("ModelFactory", ModelFactory).for_task(
        "writing",
        temperature=0.7,
        config=config,
    )

    user_content = _build_model_user_content(
        user_input,
        state.get("images"),
    )
    image_prompt = ""
    if isinstance(user_content, list) and any(
        isinstance(part, Mapping) and part.get("type") == "image_url"
        for part in user_content
    ):
        image_prompt = (
            f"\n\n{nodes_attr('get_prompt_manager', get_prompt_manager)(config).get_prompt('multimodal_image_analyzer')}"
        )

    state_messages = list(state.get("messages") or [])
    if state_messages and getattr(state_messages[-1], "type", "") == "human":
        state_messages = state_messages[:-1]
    conversation_messages = [
        message
        for message in state_messages
        if getattr(message, "type", "") in {"human", "ai"}
    ]

    messages = [
        SystemMessage(
            content=(
                f"{nodes_attr('get_prompt_manager', get_prompt_manager)(config).get_prompt('direct_answer')}"
                "当前节点不联网、不搜索、不调用外部工具。"
                f"{image_prompt}"
            )
        ),
        *conversation_messages,
        HumanMessage(content=user_content),
    ]

    messages = _apply_agent_system_prompt(
        messages,
        config,
    )

    generation_started_at = time.perf_counter()
    generation_first_token_ms = None
    answer_parts: list[str] = []
    stream_method = getattr(llm, "stream", None)
    if callable(stream_method):
        for chunk in stream_method(messages, config=config):
            chunk_text = _extract_response_text(chunk)
            if chunk_text:
                if generation_first_token_ms is None:
                    generation_first_token_ms = round(
                        (time.perf_counter() - generation_started_at) * 1000,
                        2,
                    )
                answer_parts.append(chunk_text)

    if answer_parts:
        answer = "".join(answer_parts).strip()
        generation_duration_ms = (
            time.perf_counter() - generation_started_at
        ) * 1000
    elif not callable(stream_method):
        response = llm.invoke(
            messages,
            config=config,
        )
        answer = _extract_response_text(response).strip()
        generation_duration_ms = (
            time.perf_counter() - generation_started_at
        ) * 1000
        generation_first_token_ms = round(generation_duration_ms, 2)
    else:
        raise ValueError("模型流式接口未返回文本")
    if not answer:
        raise ValueError("模型返回了空回答")

    return {
        "draft_report": answer,
        "final_report": answer,
        "messages": [
            AIMessage(content=answer)
        ],
        "agent_performance": {
            "generation_duration_ms": round(generation_duration_ms, 2),
            "generation_first_token_ms": generation_first_token_ms,
        },
        "is_complete": False,
        "status": "running",
    }


def finalize_node(
    state: AgentState,
) -> Dict[str, Any]:
    """
    结束节点。

    根据当前状态保留失败、取消和暂停语义，
    并将正常完成的执行标记为 completed。

    工具审批的 interrupt/resume 由 agent_tool_node 负责；
    本节点暂不负责完整的 human review 流程。
    """
    report = state.get("final_report") or state.get("draft_report","")

    current_status = state.get("status")

    is_paused = (
        current_status == "paused"
        or state.get("route") == "clarify"
        or bool(state.get("needs_clarification"))
    )

    if current_status == "failed":
        return {
            "final_report": report,
            "is_complete": False,
            "status": "failed",
        }

    if (
        current_status == "cancelled"
        or state.get("is_cancelled")
    ):
        return {
            "final_report": report,
            "is_complete": False,
            "status": "cancelled",
        }

    deepsearch_artifacts = state.get("deepsearch_artifacts") or {}
    if state.get("route") == "deep" and not is_paused:
        deepsearch_artifacts = dict(deepsearch_artifacts)
        existing_artifacts = [
            dict(item)
            for item in (deepsearch_artifacts.get("generated_artifacts") or [])
            if isinstance(item, Mapping)
        ]
        try:
            report, charts = finalize_report_visualizations(
                report,
                deepsearch_artifacts.get("compressed_knowledge")
            )
            existing_artifacts.extend(
                dict(item) for item in charts if isinstance(item, Mapping)
            )
        except Exception as exc:
            logger.warning(
                "[finalize] Report visualization skipped (%s)",
                type(exc).__name__,
            )

        thread_id = str(state.get("thread_id") or "").strip()
        if (
            bool(getattr(settings, "deepsearch_auto_deliver_artifacts", True))
            and thread_id
            and str(report or "").strip()
            and not state.get("is_cancelled")
        ):
            try:
                workspace = get_session_workspace(thread_id)
                delivered: list[dict[str, Any]] = []

                def artifact(path: str, *, artifact_type: str, title: str, mime_type: str) -> dict[str, Any]:
                    encoded_thread = quote(thread_id, safe="")
                    encoded_path = quote(path, safe="/")
                    return {
                        "id": f"workspace-{hashlib.sha1(f'{thread_id}:{path}'.encode('utf-8')).hexdigest()[:16]}",
                        "type": artifact_type,
                        "title": title,
                        "url": f"/api/sessions/{encoded_thread}/workspace/files/{encoded_path}",
                        "mime_type": mime_type,
                        "path": path,
                    }

                workspace.write_file(
                    "reports/final_report.md",
                    str(report),
                    overwrite=True,
                )
                delivered.append(
                    artifact(
                        "reports/final_report.md",
                        artifact_type="report",
                        title="研究报告",
                        mime_type="text/markdown",
                    )
                )

                knowledge = deepsearch_artifacts.get("compressed_knowledge")
                statistics = knowledge.get("statistics") if isinstance(knowledge, Mapping) else None
                if isinstance(statistics, (list, dict)) and statistics:
                    statistics_text = json.dumps(
                        statistics,
                        ensure_ascii=False,
                        indent=2,
                        default=str,
                    )
                    workspace.write_file(
                        "reports/statistics.json",
                        statistics_text,
                        overwrite=True,
                    )
                    delivered.append(
                        artifact(
                            "reports/statistics.json",
                            artifact_type="file",
                            title="研究统计摘要",
                            mime_type="application/json",
                        )
                    )

                existing_artifacts = [
                    item for item in existing_artifacts
                    if str(item.get("id") or "") not in {
                        str(item.get("id") or "") for item in delivered
                    }
                ]
                existing_artifacts.extend(delivered)
            except Exception as exc:
                logger.warning(
                    "[finalize] Workspace artifact delivery skipped (%s)",
                    type(exc).__name__,
                )
                deepsearch_artifacts["artifact_delivery_error"] = (
                    "工作区交付失败，最终报告仍已生成。"
                )

        if existing_artifacts:
            deepsearch_artifacts["generated_artifacts"] = existing_artifacts

    result = {
        "final_report": report,
        "is_complete": not is_paused,
        "status": "paused" if is_paused else "completed",
    }
    if state.get("route") == "deep":
        result["deepsearch_artifacts"] = deepsearch_artifacts
    return result


def human_review_node(
    state: AgentState,
    config: RunnableConfig,
) -> Dict[str, Any]:
    """
    最终人工审核节点。

    human_review 未启用时直接放行。
    human_review 启用时通过 LangGraph interrupt 暂停，
    等待人工批准或修改报告。
    """

    configurable = {}

    if isinstance(config,Mapping):
        configurable = (
            config.get("configurable", {})
            or {}
        )

    review_required = _hitl_checkpoint_enabled(config, "final") or bool(
        configurable.get(
            "human_review",
            getattr(
                settings,
                "human_review",
                False,
            ),
        )
    )

    report = str(
        state.get("final_report")
        or state.get("draft_report")
        or ""
    ).strip()

    if not review_required:
        return {
            "final_report": report,
            "status": "running",
        }

    review_result = nodes_attr("interrupt", interrupt)(
        {
            "type": "human_review",
            "checkpoint": "final",
            "instruction":(
                "请审核最终报告。"
                "可以直接批准，也可以返回修改后的内容。"
            ),
            "content": report,
            "available_actions": [
                "approve",
                "edit",
                "reject",
            ],
        }
    )

    if isinstance(review_result, str):
        decision = review_result.strip().lower()
        if decision in {"reject", "rejected", "deny"}:
            return {
                "final_report": "报告未通过人工审核。",
                "is_complete": False,
                "status": "cancelled",
            }
        if (
            decision not in {"approve", "approved", "accept"}
            and review_result.strip()
        ):
            report = review_result.strip()
        return {
            "final_report": report,
            "draft_report": report,
            "status": "running",
        }

    if review_result is False:
        return {
            "final_report": "报告未通过人工审核。",
            "is_complete": False,
            "status": "cancelled",
        }

    if review_result is True:
        return {
            "final_report": report,
            "draft_report": report,
            "status": "running",
        }

    if isinstance(review_result, Mapping):
        decision = str(
            review_result.get("type")
            or review_result.get("action")
            or ""
        ).strip().lower()
        if (
            review_result.get("approved") is False
            or decision in {"reject", "rejected", "deny"}
        ):
            message = review_result.get("message")
            return {
                "final_report": (
                    message.strip()
                    if isinstance(message, str) and message.strip()
                    else "报告未通过人工审核。"
                ),
                "is_complete": False,
                "status": "cancelled",
            }

        edited_content = review_result.get("content")

        if isinstance(
            edited_content, str
        ) and edited_content.strip():
            report = edited_content.strip()

        elif isinstance(review_result,str):
            if review_result.strip():
                report = review_result.strip()

        return {
            "final_report": report,
            "draft_report": report,
            "status": "running",
        }

    raise ValueError("人工审核结果必须是布尔值、文本或对象。")
