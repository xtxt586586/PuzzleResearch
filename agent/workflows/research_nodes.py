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
from urllib.parse import urlsplit
import threading

from common.cancellation import check_state_cancellation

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


def web_plan_node(
    state: AgentState,
    config: RunnableConfig,
) -> Dict[str,Any]:
    """
    Web Research 规划节点。

    优先使用 Router 提供的 suggested_queries。
    如果 Router 没有提供查询建议，则调用规划模型生成查询。
    """

    user_input = state.get("input","").strip()

    if not user_input:
        raise ValueError("AgentState.input 不能为空")

    max_queries = max(
        int(getattr(settings,"web_max_queries",3)),
        1,
    )

    suggested_queries = state.get("suggested_queries") or []

    queries: list[str] = []
    seen: set[str] = set()

    for item in suggested_queries:
        query = _normalize_planner_query(item)
        query_key = query.casefold()

        if query and query_key not in seen:
            queries.append(query)
            seen.add(query_key)

    reasoning = ""
    planner_agent_result: dict[str, Any] = {
        "task_id": f"web-plan-{hashlib.sha1(user_input.encode('utf-8')).hexdigest()[:12]}",
        "status": "completed",
        "queries": [],
        "reasoning": "",
        "error": "",
        "model_tokens": 0,
    }

    # Router 已经给出搜索建议时，优先复用，减少一次模型调用。
    if queries:
        queries = queries[:max_queries]
        reasoning = "复用 Router 提供的搜索建议。"
        planner_agent_result.update({
            "queries": [{"query": query, "priority": max(1, max_queries - index)}
                        for index, query in enumerate(queries)],
            "reasoning": reasoning,
        })

    else:
        messages = [
            SystemMessage(
                content=(
                    f"{nodes_attr('get_prompt_manager', get_prompt_manager)(config).get_prompt('web_planner')}"
                    f"最多生成 {max_queries} 个查询。"
                    "查询应该互补，不要重复。"
                    "只返回 JSON，不要输出 Markdown 代码块或解释文字。"
                    "\n\n"
                    "JSON 格式："
                    "\n"
                    "{"
                    '"queries": ["查询一", "查询二"], '
                    '"reasoning": "规划原因"'
                    "}"
                )
            ),
            HumanMessage(
                content=_build_model_user_content(
                    f"用户问题：\n{user_input}",
                    state.get("images"),
                )
            ),
        ]

        messages = _apply_agent_system_prompt(
            messages,
            config,
        )

        try:
            planned = PlannerAgent(nodes_attr("ModelFactory", ModelFactory).for_task).run(
                PlannerTask(
                    task_id=f"web-plan-{hashlib.sha1(user_input.encode('utf-8')).hexdigest()[:12]}",
                    goal=user_input,
                    mode="web",
                    instructions="将用户问题拆解为互补、可搜索的研究查询。",
                    context=user_input,
                    max_queries=max_queries,
                    messages=messages,
                ),
                config=config,
            )
            if planned.status != "completed":
                raise ValueError(planned.error or "PlannerAgent failed")
            queries = [item.query for item in planned.queries]
            reasoning = planned.reasoning
            planner_agent_result = planned.model_dump(mode="json")

        except Exception as exc:
            logger.warning("[web_plan_node] 查询规划失败，使用原问题：%s", exc)
            queries = [user_input]
            reasoning = "规划模型失败，直接使用用户原始问题搜索。"
            planner_agent_result.update({
                "status": "failed",
                "queries": [{"query": user_input, "priority": 1}],
                "reasoning": reasoning,
                "error": str(exc)[:1000],
            })

    if not queries:
        queries = [user_input]
        reasoning = "没有生成有效查询，直接使用用户原始问题搜索。"
        planner_agent_result["queries"] = [{"query": user_input, "priority": 1}]
        planner_agent_result["reasoning"] = reasoning

    logger.info(
        "[web_plan_node] queries=%s reasoning=%s",
        queries,
        reasoning,
    )

    return {
        "research_plan": queries,
        "planner_agent_result": planner_agent_result,
        "revision_count": 0,
        "max_revisions": max(
            int(getattr(settings,"max_revisions",2)),
            0,
        ),
        "current_step": 1,
        "status": "running",
    }


def deep_plan_node(
    state: AgentState,
    config: RunnableConfig,
) -> Dict[str,Any]:
    """
    Deep Research 规划节点。

    与 Web Research 的区别：
    - 查询数量更多；
    - 查询角度更加互补；
    - 目标是多来源综合研究；
    - 结果会交给专门的 Deep Writer。
    """
    user_input = state.get("input","").strip()

    if not user_input:
        raise ValueError("AgentState.input 不能为空")

    research_budget = _research_budget_for(
        state,
        config,
        initial_tokens=estimate_tokens(user_input),
    )

    max_queries = max(
        int(getattr(settings,"deepsearch_query_num",5)),
        1,
    )

    suggested_queries = state.get("suggested_queries") or []

    queries: list[str] = []
    seen: set[str] = set()
    for item in suggested_queries:
        query = _normalize_planner_query(item)
        query_key = query.casefold()

        if query and query_key not in seen:
            queries.append(query)
            seen.add(query_key)

    reasoning = ""
    planner_agent_result: dict[str, Any] = {
        "task_id": f"deep-plan-{hashlib.sha1(user_input.encode('utf-8')).hexdigest()[:12]}",
        "status": "completed",
        "queries": [],
        "reasoning": "",
        "error": "",
        "model_tokens": 0,
    }

    if queries:
        queries = queries[:max_queries]
        reasoning = "复用 Router 提供的深度研究查询建议。"
        planner_agent_result.update({
            "queries": [{"query": query, "priority": max(1, max_queries - index)}
                        for index, query in enumerate(queries)],
            "reasoning": reasoning,
        })
        research_budget = add_budget_tokens(
            research_budget,
            estimate_tokens(queries),
            stage="planner_input",
        )

    else:
        messages = [
            SystemMessage(
                content=(
                    f"{nodes_attr('get_prompt_manager', get_prompt_manager)(config).get_prompt('deep_research_planner')}"
                    f"最多生成 {max_queries} 个查询。"
                    "只返回 JSON，不要输出 Markdown 代码块。"
                    "\n\n"
                    "JSON 格式："
                    "\n"
                    "{"
                    '"queries": ["查询一", "查询二"], '
                    '"reasoning": "研究规划原因"'
                    "}"
                )
            ),
            HumanMessage(
                content=_build_model_user_content(
                    f"用户问题：\n{user_input}",
                    state.get("images"),
                )
            ),
        ]

        messages = _apply_agent_system_prompt(
            messages,
            config,
        )

        research_budget = refresh_research_budget(research_budget)
        prompt_tokens = estimate_tokens(messages)
        max_tokens = int(research_budget["max_tokens"] or 0)
        if research_budget["stop_reason"]:
            queries = [user_input]
            reasoning = "研究预算在规划前已耗尽，使用原始问题并停止后续研究。"
            planner_agent_result.update({
                "status": "failed",
                "queries": [{"query": user_input, "priority": 1}],
                "reasoning": reasoning,
                "error": research_budget["stop_reason"],
            })
        elif max_tokens and int(research_budget["tokens_used"]) + prompt_tokens >= max_tokens:
            research_budget["stop_reason"] = "token_budget_exceeded"
            queries = [user_input]
            reasoning = "规划请求将超出 token 预算，使用原始问题并停止后续研究。"
            planner_agent_result.update({
                "status": "failed",
                "queries": [{"query": user_input, "priority": 1}],
                "reasoning": reasoning,
                "error": research_budget["stop_reason"],
            })
        else:
            try:
                planned = PlannerAgent(nodes_attr("ModelFactory", ModelFactory).for_task).run(
                    PlannerTask(
                        task_id=f"deep-plan-{hashlib.sha1(user_input.encode('utf-8')).hexdigest()[:12]}",
                        goal=user_input,
                        mode="deep",
                        instructions="拆解深度研究主题，提出覆盖互补角度的可搜索问题。",
                        context=user_input,
                        max_queries=max_queries,
                        max_output_tokens=max(
                            1,
                            min(
                                1024,
                                max_tokens
                                - int(research_budget["tokens_used"])
                                - prompt_tokens,
                            ) // 2,
                        ),
                        messages=messages,
                    ),
                    config=config,
                )
                if planned.status != "completed":
                    raise ValueError(planned.error or "PlannerAgent failed")
                research_budget = add_budget_tokens(
                    research_budget,
                    planned.model_tokens,
                    stage="planner",
                )
                queries = [item.query for item in planned.queries]
                reasoning = planned.reasoning
                planner_agent_result = planned.model_dump(mode="json")

            except Exception as exc:
                logger.warning("[deep_plan_node] 规划失败，使用原问题：%s", exc)
                queries = [user_input]
                reasoning = "深度规划失败，使用用户原始问题搜索。"
                planner_agent_result.update({
                    "status": "failed",
                    "queries": [{"query": user_input, "priority": 1}],
                    "reasoning": reasoning,
                    "error": str(exc)[:1000],
                })

    if not queries:
        queries = [user_input]
        reasoning = "没有生成有效查询，使用用户原始问题搜索。"

    queries = backfill_diverse_queries(
        topic=user_input,
        existing_queries=queries,
        historical_queries=list(state.get("deepsearch_query_history") or []),
        query_num=max_queries,
    )
    query_coverage = analyze_query_coverage(queries)


    max_epochs = max(
        int(getattr(settings,"deepsearch_max_epochs",3)),
        1,
    )

    runtime_config = (
        config.get("configurable", {})
        if isinstance(config, Mapping)
        else {}
    )

    requested_mode = str(
        runtime_config.get(
            "deepsearch_mode",
            getattr(
                settings,
                "deepsearch_mode",
                "auto",
            ),
        )
        or "auto"
    ).strip().lower()

    tree_enabled = (
        bool(
            getattr(
                settings,
                "deepsearch_tree_enabled",
                True,
            )
        )
        and requested_mode
        in {
            "auto",
            "tree",
        }
    )

    research_tree = ResearchTree.from_queries(
        user_input,
        queries,
        epoch=1,
        max_branches=int(
            getattr(
                settings,
                "deepsearch_tree_max_branches",
                4,
            )
            or 4
        ),
    )


    logger.info(
        "[deep_plan_node] queries=%s reasoning=%s",
        queries,
        reasoning,
    )
    return {
        "research_plan": queries,
        "planner_agent_result": planner_agent_result,
        "revision_count": 0,
        "max_revisions": max(
            int(getattr(settings,"max_revisions",2)),
            0,
        ),
        "research_tree": research_tree.to_dict(),
        "current_branch_id": research_tree.root_id,
        "tree_exploration_enabled": tree_enabled,
        "deepsearch_mode": (
            "tree"
            if tree_enabled
            else "linear"
        ),
        "deepsearch_epoch": 1,
        "deepsearch_max_epochs": max_epochs,
        "deepsearch_query_history": queries,
        "deepsearch_artifacts": _store_research_budget({
            "phase": "planned",
            "query_count": len(queries),
            "reasoning": reasoning,
            "query_coverage": query_coverage,
        }, research_budget),
        **budget_state_fields(research_budget),
        "current_step": 1,
        "status": "running",
    }


def deep_followup_plan_node(
    state: AgentState,
    config: RunnableConfig,
) -> Dict[str,Any]:
    """
    根据 Evaluator 发现的知识缺口，生成下一轮研究查询。
    """

    user_input = state.get("input","").strip()

    if not user_input:
        raise ValueError("AgentState.input 不能为空")

    missing_topics = [
        str(item).strip()
        for item in (state.get("missing_topics") or [])
        if str(item).strip()
    ]

    if not missing_topics:
        evaluation = str(
            state.get("evaluation","")
        ).strip()

        missing_topics = [
            evaluation or "补充验证当前报告中的关键事实"
        ]

    current_epoch = max(
        int(state.get("deepsearch_epoch", 1)),
        1,
    )

    research_budget = _research_budget_for(state, config)

    max_epochs = max(
        int(getattr(settings,"deepsearch_max_epochs",3)),
        1,
    )

    if current_epoch >= max_epochs:
        raise ValueError("已经达到 Deep Research 的最大轮数")

    max_queries = max(
        int(getattr(settings,"deepsearch_query_num",5)),
        1,
    )

    query_history = merge_query_history(
        [],
        [
            _normalize_planner_query(query)
            for query in (state.get("deepsearch_query_history") or [])
        ],
    )
    query_history_keys = {query.casefold() for query in query_history}

    missing_topic_context = "\n".join(
        f"- {topic}"
        for topic in missing_topics
    )

    gap_analysis = state.get("knowledge_gap_analysis")
    suggested_gap_queries = (
        gap_analysis.get("suggested_queries", [])
        if isinstance(gap_analysis, dict)
        else []
    )
    if not isinstance(suggested_gap_queries, list):
        suggested_gap_queries = []
    suggested_query_context = "\n".join(
        f"- {query}"
        for query in suggested_gap_queries
        if str(query).strip()
    ) or "无"

    history_text = "\n".join(
        f"- {query}"
        for query in query_history
    )

    messages = [
        SystemMessage(
            content=(
                f"{nodes_attr('get_prompt_manager', get_prompt_manager)(config).get_prompt('deep_followup_planner')}"
                f"最多生成 {max_queries} 个查询。"
                "只返回 JSON，不要输出 Markdown 代码块。"
                "\n\n"
                "JSON 格式："
                "\n"
                "{"
                '"queries": ["查询一", "查询二"], '
                '"reasoning": "后续研究原因"'
                "}"
            )
        ),
        HumanMessage(
            content=_build_model_user_content(
                (
                    f"用户问题：\n{user_input}\n\n"
                    f"缺失主题：\n{missing_topic_context}\n\n"
                    f"知识缺口分析建议查询：\n{suggested_query_context}\n\n"
                    f"历史查询：\n{history_text}"
                ),
                state.get("images"),
            )
        ),
    ]

    messages = _apply_agent_system_prompt(
        messages,
        config,
    )

    candidates: list[str] = []
    reasoning = ""
    planner_agent_result: dict[str, Any] = {
        "task_id": f"followup-plan-{current_epoch}-{hashlib.sha1(user_input.encode('utf-8')).hexdigest()[:12]}",
        "status": "completed",
        "queries": [],
        "reasoning": "",
        "error": "",
        "model_tokens": 0,
    }

    research_budget, can_call_model = _research_budget_allows_call(
        research_budget,
        messages,
    )
    if can_call_model:
        try:
            planned = PlannerAgent(nodes_attr("ModelFactory", ModelFactory).for_task).run(
                PlannerTask(
                    task_id=(
                        f"followup-plan-{current_epoch}-"
                        f"{hashlib.sha1(user_input.encode('utf-8')).hexdigest()[:12]}"
                    ),
                    goal=user_input,
                    mode="followup",
                    instructions="根据知识缺口生成尚未搜索过的补充研究查询。",
                    context="\n".join(
                        [
                            f"研究问题：{user_input}",
                            f"知识缺口：{missing_topic_context}",
                            f"已有查询：{history_text}",
                        ]
                    ),
                    max_queries=max_queries,
                    messages=messages,
                ),
                config=config,
            )
            if planned.status != "completed":
                raise ValueError(planned.error or "PlannerAgent failed")
            research_budget = add_budget_tokens(
                research_budget,
                planned.model_tokens,
                stage="followup_planner",
            )
            candidates = [item.query for item in planned.queries]
            reasoning = planned.reasoning
            planner_agent_result = planned.model_dump(mode="json")

        except Exception as exc:
            logger.warning("[deep_followup_plan_node] 规划失败，使用缺口生成查询：%s", exc)
            planner_agent_result.update({"status": "failed", "error": str(exc)[:1000]})
    else:
        reasoning = "研究预算已耗尽，跳过后续规划模型调用。"
        planner_agent_result.update({"status": "failed", "error": research_budget.get("stop_reason", "token_budget_exceeded")})


    queries: list[str] = []

    for query in candidates:
        normalized_query = _normalize_planner_query(query)
        query_key = normalized_query.casefold()
        if normalized_query and query_key not in query_history_keys:
            queries.append(normalized_query)
            query_history_keys.add(query_key)

        if len(queries) >= max_queries:
            break


    if not queries:
        for suggested_query in suggested_gap_queries:
            fallback_query = _normalize_planner_query(suggested_query)
            query_key = fallback_query.casefold()
            if fallback_query and query_key not in query_history_keys:
                queries.append(fallback_query)
                query_history_keys.add(query_key)

            if len(queries) >= max_queries:
                break

    if not queries:
        for topic in missing_topics:
            fallback_query = _normalize_planner_query(
                f"{user_input} {topic}"
            )

            query_key = fallback_query.casefold()
            if fallback_query and query_key not in query_history_keys:
                queries.append(fallback_query)
                query_history_keys.add(query_key)

            if len(queries) >= max_queries:
                break

    queries = backfill_diverse_queries(
        topic=user_input,
        existing_queries=queries,
        historical_queries=query_history,
        query_num=max_queries,
    )

    if not queries:
        if research_budget.get("stop_reason"):
            artifacts = _store_research_budget(
                state.get("deepsearch_artifacts"),
                research_budget,
            )
            artifacts.update({
                "phase": "followup_skipped",
                "epoch": current_epoch,
                "missing_topics": missing_topics,
                "reasoning": reasoning,
            })
            return {
                "research_plan": [],
                "planner_agent_result": {
                    **planner_agent_result,
                    "status": "failed",
                    "error": research_budget.get("stop_reason", "token_budget_exceeded"),
                },
                "deepsearch_artifacts": artifacts,
                **budget_state_fields(research_budget),
                "current_step": 2,
                "status": "running",
            }
        raise ValueError(
            "后续研究没有生成新的查询。"
        )

    planner_agent_result["queries"] = [
        {"query": query, "priority": max(1, len(queries) - index)}
        for index, query in enumerate(queries)
    ]
    planner_agent_result["reasoning"] = reasoning

    next_query_history = merge_query_history(query_history, queries)

    next_epoch = current_epoch + 1

    research_tree = ResearchTree.from_dict(
        state.get("research_tree")
    )

    research_tree.epoch = next_epoch

    research_tree.add_queries(
        queries,
        epoch=next_epoch,
        max_branches=int(
            getattr(
                settings,
                "deepsearch_tree_max_branches",
                4,
            )
            or 4
        ),
    )

    artifacts = dict(state.get("deepsearch_artifacts") or {})
    artifacts = _store_research_budget(artifacts, research_budget)
    artifacts.update({
        "phase": "followup_planned",
        "epoch": next_epoch,
        "query_count": len(queries),
        "query_history_count": len(next_query_history),
        "queries": queries,
        "missing_topics": missing_topics,
        "reasoning": reasoning,
    })

    logger.info(
        "[deep_followup_plan_node] epoch=%s queries=%s reasoning=%s",
        next_epoch,
        queries,
        reasoning,
    )

    return {
        "research_plan": queries,
        "planner_agent_result": planner_agent_result,
        "research_tree": research_tree.to_dict(),
        "current_branch_id": research_tree.root_id,
        "deepsearch_epoch": next_epoch,
        "deepsearch_query_history": queries,
        "deepsearch_artifacts": artifacts,
        **budget_state_fields(research_budget),
        "current_step": 2,
        "status": "running",
    }


def _select_fetch_urls(results: list[dict[str, Any]], query: str, limit: int) -> list[str]:
    """Rank useful pages and avoid fetching several pages from the same host."""
    terms = set(re.findall(r"[a-z0-9]{3,}|[\u4e00-\u9fff]{2,}", query.lower()))
    ranked = []
    for index, item in enumerate(results):
        url = str(item.get("url") or "").strip()
        try:
            parsed = urlsplit(url)
            host = (parsed.hostname or "").lower().removeprefix("www.")
        except ValueError:
            continue
        if parsed.scheme not in {"http", "https"} or not host or parsed.username or parsed.password:
            continue
        path = parsed.path.lower()
        if re.search(r"/(login|signin|signup|register|tag|search|share)(/|$)", path):
            continue
        text = " ".join(str(item.get(k) or "") for k in ("title", "snippet", "content")).lower()
        authority = 3 if (host.endswith((".gov", ".edu", ".gov.cn", ".edu.cn")) or host in {"arxiv.org", "doi.org", "pubmed.ncbi.nlm.nih.gov"} or host.startswith("docs.")) else 0
        authority += 2 if any(word in text + " " + path for word in ("official documentation", "官方文档", "standard", "标准", "论文", "paper", "/docs/")) else 0
        score = authority + sum(term in text for term in terms) + min(len(text), 1000) / 1000
        ranked.append((-score, index, host, url))
    selected, seen = [], set()
    for _, _, host, url in sorted(ranked):
        if host not in seen:
            selected.append(url)
            seen.add(host)
            if len(selected) >= limit:
                break
    return selected


def _fetch_with_deadline(urls, state, seconds):
    """Bound the node's wait, including reader/render fallbacks and cancellation."""
    done = threading.Event()
    outcome = {}

    def run():
        try:
            outcome["pages"] = nodes_attr("ContentFetcher", ContentFetcher)().fetch_many(urls)
        except Exception as exc:
            outcome["error"] = exc
        finally:
            done.set()

    threading.Thread(target=run, daemon=True, name="research-fetch").start()
    deadline = time.monotonic() + seconds
    while not done.wait(min(0.1, max(0, deadline - time.monotonic()))):
        check_state_cancellation(state, "selective_fetch_wait")
        if time.monotonic() >= deadline:
            raise TimeoutError("selective fetch deadline exceeded")
    check_state_cancellation(state, "selective_fetch_complete")
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("pages", [])


def search_node(
        state: QueryState,
) -> Dict[str,Any]:
    """
    执行单个查询的搜索任务。

    该节点由 LangGraph Send 分发执行。
    每个节点实例只处理一个 query。
    """


    query = state.get("query","").strip()

    if not query:
        return {
            "errors": ["搜索分支没有收到有效 query"]
        }

    search_mode = str(
        state.get("search_mode", "web")
    ).strip().lower()

    if search_mode == "deep":
        result_limit = getattr(
            settings,
            "deepsearch_results_per_query",
            5,
        )
    else:
        result_limit = getattr(
            settings,
            "web_results_per_query",
            5,
        )

    max_results = max(int(result_limit), 1)

    domain_value = str(state.get("domain", "general") or "general").strip().lower()
    try:
        domain = ResearchDomain(domain_value)
    except ValueError:
        domain = ResearchDomain.GENERAL
    domain_config = state.get("domain_config") or {}
    provider_profile = build_provider_profile(
        domain_config.get("suggested_sources", [])
        if isinstance(domain_config, dict)
        else [],
        domain=domain,
    )

    manager = nodes_attr("SearchManager", SearchManager)(
        runtime_state=get_default_search_runtime_state()
    )

    try:
        results = manager.search(
            query,
            max_results=max_results,
            strategy=(
                str(getattr(settings, "search_strategy", "fallback"))
                if search_mode == "deep"
                else None
            ),
            provider_profile=(provider_profile if search_mode == "deep" else None),
        )

    except Exception as exc:
        error_message = (
            f"查询「{query}」失败：{exc}"
        )
        logger.warning("[search_node] %s", error_message)

        return {
            "errors": [error_message],
        }

    if not results:
        error_message = f"查询「{query}」没有得到任何结果"
        logger.warning("[search_node] %s", error_message)

        return {
            "errors": [error_message],
        }

    search_results: list[Dict[str,Any]] = []
    sources: list[Dict[str,str]] = []

    for item in results:
        normalized_item = {
            "query": query,
            "title": str(item.get("title","")),
            "url": str(item.get("url","")),
            "snippet": str(item.get("snippet","")),
            "content": str(item.get("content","")),
            "provider": str(item.get("provider","")),
            "score": float(item.get("score") or 0.0),
            "published_date": item.get("published_date"),
        }

        search_results.append(normalized_item)

        sources.append(
            {
                "title": normalized_item["title"],
                "url": normalized_item["url"],
                "provider": normalized_item["provider"],
                "query": query,
            }
        )

    fetched_pages: list[Dict[str, Any]] = []
    passages: list[Dict[str, Any]] = []
    if search_mode == "deep" and bool(
        getattr(settings, "deepsearch_enable_research_fetcher", False)
    ):
        check_state_cancellation(state, "selective_fetch")
        budget = state.get("research_budget") or (state.get("deepsearch_artifacts") or {}).get("research_budget")
        budget = refresh_research_budget(budget) if isinstance(budget, Mapping) else None
        timeout = float(getattr(settings, "research_fetch_timeout_s", 25.0) or 25.0)
        remaining = float(budget.get("max_seconds", 0) or 0) - float(budget.get("elapsed_seconds", 0) or 0) if budget else None
        limit = max(0, int(getattr(settings, "deepsearch_selective_fetch_max_urls", 3)))
        urls = _select_fetch_urls(search_results, query, limit) if limit else []
        # A tree worker may receive only a fraction of the global time budget.
        # Do not discard every fetch merely because the remaining branch budget
        # is below the full reader timeout.  Reserve a small safety window and
        # shrink the fetch deadline to the time actually available.
        if budget and (budget.get("stop_reason") or (remaining is not None and remaining <= 3.0)):
            urls = []
        try:
            if urls:
                fetch_deadline = timeout
                if remaining is not None:
                    fetch_deadline = min(timeout, max(3.0, remaining * 0.5))
                pages = _fetch_with_deadline(urls, state, max(0.1, fetch_deadline))
                fetched_pages = [page.to_dict() for page in pages]
                passages = passages_from_fetched_pages(fetched_pages)
        except Exception:
            logger.warning("Selective research fetch failed for query %s", query, exc_info=True)
        page_by_url = {
            str(page.get("url", "")): page
            for page in fetched_pages
        }
        for item in search_results:
            page = page_by_url.get(str(item.get("url", "")))
            if page and page.get("text"):
                item["fetched_content"] = str(page["text"])

    logger.info(
        "[search_node] query=%s results=%d",
        query,
        len(search_results),
    )

    return {
        "search_results": search_results,
        "sources": sources,
        "fetched_pages": fetched_pages,
        "passages": passages,
    }


def deep_linear_search_node(
    state: AgentState,
    config: RunnableConfig,
) -> Dict[str, Any]:
    """Run linear Deep Research queries sequentially under a shared budget."""
    topic = str(state.get("input", "") or "").strip()
    queries = list(state.get("research_plan") or []) or [topic]
    queries = list(dict.fromkeys(
        str(query or "").strip()
        for query in queries
        if str(query or "").strip()
    ))

    artifacts = dict(state.get("deepsearch_artifacts") or {})
    budget = _research_budget_for(state, config)
    searches_used = int(budget.get("searches_used", 0) or 0)
    search_results: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    fetched_pages: list[dict[str, Any]] = []
    passages: list[dict[str, Any]] = []
    errors: list[str] = []

    for query in queries:
        budget = refresh_research_budget(budget)
        if budget["stop_reason"]:
            break

        budget = add_budget_tokens(
            budget,
            _estimate_deepsearch_tokens(query),
            stage="search_context",
        )
        if budget["stop_reason"]:
            break

        result = nodes_attr("search_node", search_node)({
            "query": query,
            "search_mode": "deep",
            "domain": state.get("domain", "general"),
            "domain_config": state.get("domain_config", {}),
            "research_budget": budget,
            "is_cancelled": state.get("is_cancelled", False),
            "cancel_token_id": state.get("cancel_token_id"),
        })
        try:
            from agent.workflows.browser_visualizer import visualize_urls_from_results

            visualize_urls_from_results(
                state=state,
                config=config,
                results=result.get("search_results", []),
                max_urls=1,
                reason="deepsearch:linear",
            )
        except Exception:
            logger.debug("Deep Research 浏览器预览启动失败", exc_info=True)
        errors.extend(str(item) for item in result.get("errors", []) or [])
        search_results.extend(
            dict(item)
            for item in result.get("search_results", []) or []
            if isinstance(item, Mapping)
        )
        sources.extend(
            dict(item)
            for item in result.get("sources", []) or []
            if isinstance(item, Mapping)
        )
        fetched_pages.extend(
            dict(item)
            for item in result.get("fetched_pages", []) or []
            if isinstance(item, Mapping)
        )
        passages.extend(
            dict(item)
            for item in result.get("passages", []) or []
            if isinstance(item, Mapping)
        )
        searches_used += 1
        budget["searches_used"] = searches_used
        budget = add_budget_tokens(
            budget,
            _estimate_search_result_tokens(result.get("search_results", []) or []),
            stage="search_context",
        )

        budget = refresh_research_budget(budget)
        if budget["stop_reason"]:
            break

    budget["searches_used"] = searches_used
    budget = refresh_research_budget(budget)
    artifacts.update({
        "phase": "linear_searched",
        "mode": "linear",
        "result_count": len(search_results),
    })
    artifacts = _store_research_budget(
        artifacts,
        budget,
        mode="linear",
    )
    if errors:
        artifacts["search_errors"] = errors

    return {
        "research_plan": queries,
        "search_results": search_results,
        "sources": sources,
        "fetched_pages": fetched_pages,
        "passages": passages,
        "errors": errors,
        "deepsearch_artifacts": artifacts,
        **budget_state_fields(budget),
        "quality_summary": dict(artifacts.get("quality_summary") or {}),
        "current_step": 2,
        "status": "running",
    }


def _estimate_deepsearch_tokens(text: Any) -> int:
    value = str(text or "")
    return max(1, len(value) // 4) if value else 0


def _normalize_research_topic(value: Any) -> str:
    return " ".join(str(value or "").split())


def _estimate_search_result_tokens(results: list[Any]) -> int:
    total = 0
    for result in results:
        if not isinstance(result, Mapping):
            continue
        total += _estimate_deepsearch_tokens(result.get("title", ""))
        excerpt = (
            result.get("content")
            or result.get("snippet")
            or result.get("summary")
            or ""
        )
        total += _estimate_deepsearch_tokens(str(excerpt)[:600])
    return total


def deep_tree_search_node(
        state: AgentState,
        config: RunnableConfig,
) -> Dict[str, Any]:
    """执行树状 Deep Research，并输出与线性搜索相同的结果契约。"""

    user_input = str(state.get("input", "")).strip()
    if not user_input:
        raise ValueError("树状 Deep Research 缺少用户问题")
    assigned_tasks = [
        item for item in (state.get("research_tasks") or [])
        if isinstance(item, Mapping) and str(item.get("topic", "")).strip()
    ]

    configurable = (
        config.get("configurable", {})
        if isinstance(config, Mapping)
        else {}
    )
    if not isinstance(configurable, Mapping):
        configurable = {}

    thread_id = str(
        configurable.get("thread_id")
        or state.get("thread_id")
        or ""
    ).strip()
    event_emitter = None
    if thread_id:
        try:
            event_emitter = get_emitter_sync(thread_id)
        except Exception:
            event_emitter = None

    def publish_tree_event(
        event_type: str,
        data: dict[str, Any],
    ) -> None:
        if event_emitter is None:
            return
        event_emitter.emit_sync(event_type, data)

    def configured_int(name: str, default: int) -> int:
        try:
            value = configurable.get(name, getattr(settings, name, default))
            return int(value)
        except (TypeError, ValueError):
            return default

    def configured_float(name: str, default: float) -> float:
        try:
            value = configurable.get(name, getattr(settings, name, default))
            return float(value)
        except (TypeError, ValueError):
            return default

    max_depth = max(
        configured_int("deepsearch_tree_max_depth", 2),
        0,
    )
    max_branches = max(
        configured_int("deepsearch_tree_max_branches", 4),
        1,
    )
    queries_per_branch = max(
        configured_int("deepsearch_tree_queries_per_branch", 3),
        1,
    )
    parallel_branches = max(
        configured_int("deepsearch_tree_parallel_branches", 3),
        0,
    )
    per_query_results = max(
        configured_int("deepsearch_results_per_query", 5),
        1,
    )
    max_searches = max(
        configured_int("deepsearch_tree_max_searches", 0),
        0,
    )
    research_budget = _research_budget_for(
        state,
        config,
        initial_tokens=estimate_tokens(user_input),
    )
    max_seconds = float(research_budget["max_seconds"])
    max_tokens = int(research_budget["max_tokens"])
    if research_budget["stop_reason"]:
        artifacts = _store_research_budget(
            state.get("deepsearch_artifacts"),
            research_budget,
            mode="tree",
        )
        artifacts.update({
            "phase": "tree_skipped",
            "mode": "tree",
        })
        return {
            "search_results": list(state.get("search_results") or []),
            "sources": list(state.get("sources") or []),
            "fetched_pages": list(state.get("fetched_pages") or []),
            "passages": list(state.get("passages") or []),
            "research_tree": state.get("research_tree") or {},
            "deepsearch_artifacts": artifacts,
            **budget_state_fields(research_budget),
            "quality_summary": dict(artifacts.get("quality_summary") or {}),
            "deepsearch_mode": "tree",
            "current_step": 2,
            "status": "running",
        }

    initial_elapsed_seconds = max(
        float(research_budget.get("elapsed_seconds", 0.0) or 0.0),
        0.0,
    )
    initial_tokens_used = max(
        int(research_budget.get("tokens_used", 0) or 0),
        0,
    )

    search_runs: list[dict[str, Any]] = []

    def tree_search(
        payload: dict[str, Any],
        config_payload: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        query = str(payload.get("query", "")).strip()
        if not query:
            return []

        result = nodes_attr("search_node", search_node)(
            {
                "query": query,
                "search_mode": "deep",
                "domain": state.get("domain", "general"),
                "domain_config": state.get("domain_config", {}),
                "research_budget": refresh_research_budget(research_budget),
                "is_cancelled": state.get("is_cancelled", False),
                "cancel_token_id": state.get("cancel_token_id"),
            }
        )
        errors = result.get("errors") or []
        if errors:
            raise RuntimeError("；".join(str(item) for item in errors))

        results = [
            dict(item)
            for item in (result.get("search_results") or [])
            if isinstance(item, Mapping)
        ]
        try:
            from agent.workflows.browser_visualizer import visualize_urls_from_results

            visualize_urls_from_results(
                state=state,
                config=config_payload or config,
                results=results,
                max_urls=1,
                reason="deepsearch:tree",
            )
        except Exception:
            logger.debug("树状研究浏览器预览启动失败", exc_info=True)
        search_runs.append(
            {
                "query": query,
                "results": results,
                "fetched_pages": list(result.get("fetched_pages") or []),
                "passages": list(result.get("passages") or []),
            }
        )
        return results

    def build_result(
        tree: ResearchTree | None,
        *,
        mode: str,
        error: str = "",
    ) -> Dict[str, Any]:
        findings = tree.get_all_findings() if tree is not None else []
        search_results: list[dict[str, Any]] = []
        sources: list[dict[str, str]] = []
        seen_result_keys: set[str] = set()
        seen_source_urls: set[str] = set()

        for finding in findings:
            if not isinstance(finding, Mapping):
                continue
            raw_result = finding.get("result")
            if not isinstance(raw_result, Mapping):
                continue
            item = dict(raw_result)
            query = str(finding.get("query", "")).strip()
            if query:
                item["query"] = query
            branch_id = str(finding.get("branch_id", "")).strip()
            if branch_id:
                item["branch_id"] = branch_id

            url = str(item.get("url", "")).strip()
            title = str(item.get("title", "")).strip()
            result_key = url.rstrip("/") or title or f"{query}:{len(search_results)}"
            if result_key in seen_result_keys:
                continue
            seen_result_keys.add(result_key)
            search_results.append(item)

            if url and url not in seen_source_urls:
                seen_source_urls.add(url)
                sources.append(
                    {
                        "title": title,
                        "url": url,
                        "provider": str(item.get("provider", "")),
                        "query": query,
                    }
                )

        research_plan: list[str] = []
        if tree is not None:
            for node in tree.nodes.values():
                for query in node.queries or ([node.query] if node.query else []):
                    normalized = str(query).strip()
                    if normalized and normalized not in research_plan:
                        research_plan.append(normalized)
        resolved_plan = (
            [_normalize_research_topic(item["topic"]) for item in assigned_tasks]
            if assigned_tasks
            else research_plan or list(state.get("research_plan") or [])
        )
        query_history_delta = new_query_history_entries(
            state.get("deepsearch_query_history") or [],
            resolved_plan,
        )

        fetched_pages = [
            page
            for run in search_runs
            for page in run.get("fetched_pages", [])
            if isinstance(page, Mapping)
        ]
        passages = [
            passage
            for run in search_runs
            for passage in run.get("passages", [])
            if isinstance(passage, Mapping)
        ]

        tree_payload = tree.to_dict() if tree is not None else {}
        artifacts = dict(state.get("deepsearch_artifacts") or {})
        artifacts.update(
            {
                "phase": "tree_searched",
                "mode": mode,
                "result_count": len(search_results),
                "branch_count": len(tree.nodes) if tree is not None else 0,
                "research_tree": tree_payload,
            }
        )
        if error:
            artifacts["error"] = error

        return {
            "research_plan": resolved_plan,
            "deepsearch_query_history": query_history_delta,
            "search_results": search_results,
            "sources": sources,
            "fetched_pages": fetched_pages,
            "passages": passages,
            "research_tree": tree_payload,
            "current_branch_id": tree.root_id if tree is not None else None,
            "deepsearch_artifacts": artifacts,
            "deepsearch_mode": mode,
            "current_step": 2,
            "status": "running",
        }

    def linear_fallback(reason: str) -> Dict[str, Any]:
        """Use the same bounded linear path if tree models are unavailable."""
        fallback = deep_linear_search_node(state, config)
        artifacts = dict(fallback.get("deepsearch_artifacts") or {})
        artifacts.update({
            "phase": "linear_fallback",
            "mode": "linear",
            "fallback_reason": reason,
        })
        fallback.update({
            "deepsearch_query_history": new_query_history_entries(
                state.get("deepsearch_query_history") or [],
                fallback.get("research_plan") or [],
            ),
            "deepsearch_mode": "linear",
            "deepsearch_artifacts": artifacts,
        })
        return fallback

    try:
        planner_llm = nodes_attr("ModelFactory", ModelFactory).for_task(
            "planning",
            temperature=0.2,
            config=config,
        )
        researcher_llm = nodes_attr("ModelFactory", ModelFactory).for_task(
            "research",
            temperature=0.2,
            config=config,
        )
        writer_llm = nodes_attr("ModelFactory", ModelFactory).for_task(
            "writing",
            temperature=0.3,
            config=config,
        )
    except Exception as exc:
        logger.warning("[deep_tree_search_node] 树模式模型不可用，回退线性搜索：%s", exc)
        return linear_fallback(str(exc))

    explorer = nodes_attr("TreeExplorer", TreeExplorer)(
        planner_llm=planner_llm,
        researcher_llm=researcher_llm,
        writer_llm=writer_llm,
        search_func=tree_search,
        config=config,
        max_depth=max_depth,
        max_branches=max_branches,
        queries_per_branch=queries_per_branch,
        event_callback=publish_tree_event,
        max_searches=max_searches,
        max_seconds=max_seconds,
        max_tokens=max_tokens,
        initial_elapsed_seconds=initial_elapsed_seconds,
        initial_tokens_used=initial_tokens_used,
        count_topic_tokens=False,
    )

    tree: ResearchTree | None = None
    tree_error = ""
    try:
        current_epoch = int(state.get("deepsearch_epoch", 1) or 1)
        previous_tree = state.get("research_tree")
        if assigned_tasks:
            if previous_tree and current_epoch > 1:
                tree = ResearchTree.from_dict(previous_tree)
                explorer.tree = tree
                tree.epoch = current_epoch
                retry_topics = {
                    str(item.get("topic", "")).strip().casefold()
                    for item in assigned_tasks
                    if isinstance(item.get("context"), Mapping)
                    and int(item["context"].get("retry_count", 0) or 0) > 0
                }
                tree.add_queries(
                    [str(item["topic"]) for item in assigned_tasks],
                    epoch=current_epoch,
                    max_branches=max_branches,
                    allow_existing=retry_topics,
                )
            else:
                tree = ResearchTree.from_queries(
                    user_input,
                    [str(item["topic"]) for item in assigned_tasks],
                    epoch=current_epoch,
                    max_branches=max_branches,
                )
            explorer.tree = tree
            for node in tree.get_pending_nodes():
                if node.depth == 1 and node.topic == tree.topic and node.query:
                    node.topic = node.query
            task_by_topic = {
                _normalize_research_topic(item["topic"]).casefold(): {
                    **dict(item),
                    "topic": _normalize_research_topic(item["topic"]),
                }
                for item in assigned_tasks
            }
            pending_nodes = [
                node
                for node in tree.get_pending_nodes()
                if _normalize_research_topic(node.topic).casefold() in task_by_topic
                and node.epoch == current_epoch
            ]
            for node in pending_nodes:
                node_task = task_by_topic.get(
                    _normalize_research_topic(node.topic).casefold()
                )
                if node_task:
                    node.agent_result = {"assigned_task": node_task}
            workers = min(max(parallel_branches, 1), len(pending_nodes))
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = [
                        executor.submit(
                            explorer.explore_branch,
                            node,
                            {
                                **dict(state),
                                "active_research_task": task_by_topic.get(
                                    _normalize_research_topic(node.topic).casefold(),
                                    {},
                                ),
                            },
                            per_query_results,
                        )
                        for node in pending_nodes
                    ]
                    for future in futures:
                        future.result()
            else:
                for node in pending_nodes:
                    explorer.explore_branch(
                        node,
                        {
                            **dict(state),
                            "active_research_task": task_by_topic.get(
                                _normalize_research_topic(node.topic).casefold(),
                                {},
                            ),
                        },
                        per_query_results,
                    )
        elif (current_epoch > 1 or state.get("plan_reviewed")) and previous_tree:
            tree = ResearchTree.from_dict(previous_tree)
            explorer.tree = tree
            pending_nodes = tree.get_pending_nodes()
            if not pending_nodes:
                tree.add_queries(
                    list(state.get("research_plan") or []),
                    epoch=current_epoch,
                    max_branches=max_branches,
                )
                pending_nodes = tree.get_pending_nodes()
            for node in pending_nodes:
                if node.depth == 1 and node.topic == tree.topic and node.query:
                    node.topic = node.query
                explorer.explore_branch(
                    node,
                    dict(state),
                    per_query_results=per_query_results,
                )
        elif parallel_branches > 0:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                tree = asyncio.run(
                    explorer.run_async(user_input, dict(state), decompose_root=True)
                )
            else:
                with ThreadPoolExecutor(max_workers=1) as executor:
                    tree = executor.submit(
                        asyncio.run,
                        explorer.run_async(user_input, dict(state), decompose_root=True),
                    ).result()
        else:
            tree = explorer.run(user_input, dict(state), decompose_root=True)
    except TreeExplorationBudgetExceeded as exc:
        tree = tree or explorer.tree
        tree_error = getattr(exc, "reason", "") or str(exc)
    except Exception as exc:
        tree = tree or explorer.tree
        tree_error = str(exc)

    if tree is None:
        return linear_fallback(tree_error or "树探索没有生成结果")

    logger.info(
        "[deep_tree_search_node] branches=%d results=%d error=%s",
        len(tree.nodes),
        len(explorer.get_all_findings()),
        tree_error,
    )
    payload = build_result(
        tree,
        mode="tree",
        error=tree_error,
    )
    if assigned_tasks:
        merged_summary = "\n\n".join(
            f"## {node.topic}\n{node.summary}"
            for node in tree.nodes.values()
            if node.depth > 0
            and node.status == ResearchNodeStatus.COMPLETED
            and node.summary
        )
    else:
        merged_summary = explorer.get_final_summary()
    budget_stats = explorer.get_budget_stats()
    research_budget["tokens_used"] = max(
        int(research_budget.get("tokens_used", 0) or 0),
        int(budget_stats.get("tokens_used", 0) or 0),
    )
    stage_usage = dict(research_budget.get("token_usage_by_stage") or {})
    for stage, count in (budget_stats.get("token_usage_by_stage") or {}).items():
        try:
            stage_usage[str(stage)] = max(
                int(stage_usage.get(str(stage), 0) or 0),
                0,
            ) + max(int(count or 0), 0)
        except (TypeError, ValueError, OverflowError):
            continue
    if stage_usage:
        research_budget["token_usage_by_stage"] = stage_usage
    research_budget["searches_used"] = (
        int(research_budget.get("searches_used", 0) or 0)
        + int(budget_stats.get("searches_used", 0) or 0)
    )
    if budget_stats.get("stop_reason") and not research_budget.get("stop_reason"):
        research_budget["stop_reason"] = budget_stats["stop_reason"]
    research_budget = set_budget_elapsed(
        research_budget,
        float(budget_stats.get("elapsed_seconds", 0.0) or 0.0),
    )
    payload["deepsearch_artifacts"] = _store_research_budget(
        payload["deepsearch_artifacts"],
        research_budget,
        mode="tree",
    )
    payload["deepsearch_artifacts"]["tree_budget"].update(budget_stats)
    payload["research_agent_results"] = [
        dict(node.agent_result)
        for node in tree.nodes.values()
        if getattr(node, "depth", 0) > 0 and getattr(node, "agent_result", None)
    ]
    budget_stats = research_budget
    payload.update(budget_state_fields(research_budget))
    quality_diagnostics = build_quality_diagnostics(
        user_input,
        payload["research_plan"],
        search_runs,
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
    quality_summary = {
        "branch_count": len(tree.nodes),
        "result_count": len(payload["search_results"]),
        "source_count": len(payload["sources"]),
        "budget_stop_reason": budget_stats["stop_reason"],
        "tokens_used": budget_stats["tokens_used"],
        "elapsed_seconds": budget_stats["elapsed_seconds"],
        "searches_used": budget_stats["searches_used"],
        "max_seconds": budget_stats["max_seconds"],
        "max_tokens": budget_stats["max_tokens"],
        **quality_diagnostics,
    }
    payload["quality_summary"] = quality_summary
    payload["deepsearch_artifacts"].update(
        {
            "query_coverage": quality_diagnostics["query_coverage"],
            "freshness_summary": quality_diagnostics["freshness_summary"],
            "quality_summary": quality_summary,
        }
    )
    if merged_summary:
        payload["summary_notes"] = [
            *list(state.get("summary_notes") or []),
            merged_summary,
        ]
        payload["deepsearch_artifacts"]["tree_summary"] = merged_summary
    publish_tree_event(
        "research_tree_update",
        {
            "tree": payload["research_tree"],
            "quality": {
                "branch_count": len(tree.nodes),
                "result_count": len(payload["search_results"]),
                "source_count": len(payload["sources"]),
                "budget_stop_reason": budget_stats["stop_reason"],
                "tokens_used": budget_stats["tokens_used"],
                "elapsed_seconds": budget_stats["elapsed_seconds"],
                **quality_diagnostics,
            },
            "mode": "tree",
        },
    )
    publish_tree_event(
        "quality_update",
        {
            "stage": "tree_search",
            "branch_count": len(tree.nodes),
            "result_count": len(payload["search_results"]),
            "source_count": len(payload["sources"]),
            "budget_error": tree_error or budget_stats["stop_reason"],
            "budget_stop_reason": budget_stats["stop_reason"],
            "tokens_used": budget_stats["tokens_used"],
            "elapsed_seconds": budget_stats["elapsed_seconds"],
            "searches_used": budget_stats["searches_used"],
            "max_seconds": budget_stats["max_seconds"],
            "max_tokens": budget_stats["max_tokens"],
            **quality_diagnostics,
        },
    )
    return payload
