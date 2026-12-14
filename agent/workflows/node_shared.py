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



import sys as _sys


def nodes_attr(name: str, fallback: Any) -> Any:
    """Resolve overridable attributes from agent.workflows.nodes for test/runtime patching."""
    nodes_mod = _sys.modules.get("agent.workflows.nodes")
    if nodes_mod is not None and hasattr(nodes_mod, name):
        return getattr(nodes_mod, name)
    return fallback


_TODO_TOOL_NAMES = frozenset(
    {"create_tasks", "view_tasks", "update_task", "get_next_task"}
)


_DEFAULT_TODO_SYSTEM_PROMPT = (
    "任务清单仅用于复杂、多步骤或用户明确要求跟踪进度的目标；"
    "简单问题直接回答，不要创建清单。"
    "开始复杂任务时创建清晰、可执行的任务项；执行中及时更新状态，"
    "每完成一项就立即标记完成，遇到阻塞则保留未完成状态并说明原因。"
)


logger = logging.getLogger(__name__)


def _build_model_user_content(
    text: str,
    images: Any,
) -> str | list[dict[str, Any]]:
    """Build OpenAI-compatible text and image content for a user message."""

    normalized_text = str(text or "")
    parts: list[dict[str, Any]] = []

    if normalized_text:
        parts.append({"type": "text", "text": normalized_text})

    if isinstance(images, list):
        for image in images:
            if not isinstance(image, Mapping):
                continue

            data = image.get("data") or image.get("url") or ""
            if not isinstance(data, str) or not data.strip():
                continue

            mime = str(image.get("mime") or "image/png").strip().lower()
            if not mime.startswith("image/"):
                continue

            data = data.strip()
            data_url = (
                data
                if data.startswith("data:")
                else f"data:{mime};base64,{data}"
            )
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": data_url},
                }
            )

    if not parts:
        return normalized_text

    if len(parts) == 1 and parts[0]["type"] == "text":
        return normalized_text

    if not normalized_text:
        parts.insert(
            0,
            {"type": "text", "text": "请分析我上传的图片。"},
        )

    return parts


def _research_budget_for(
    state: Mapping[str, Any],
    config: RunnableConfig | None,
    *,
    initial_tokens: int = 0,
) -> dict[str, Any]:
    configurable = (
        config.get("configurable", {})
        if isinstance(config, Mapping)
        else {}
    )
    if not isinstance(configurable, Mapping):
        configurable = {}

    def configured(name: str, default: Any, cast: Any) -> Any:
        try:
            return cast(configurable.get(name, getattr(settings, name, default)))
        except (TypeError, ValueError):
            return cast(default)

    artifacts = state.get("deepsearch_artifacts") or {}
    if not isinstance(artifacts, Mapping):
        artifacts = {}
    budget = new_research_budget(
        artifacts,
        max_seconds=max(configured("deepsearch_max_seconds", 0.0, float), 0.0),
        max_tokens=max(configured("deepsearch_max_tokens", 0, int), 0),
        initial_tokens=initial_tokens,
    )
    external_reason = str(
        state.get("budget_stop_reason")
        or artifacts.get("budget_stop_reason")
        or ""
    ).strip()
    if external_reason and not budget["stop_reason"]:
        budget["stop_reason"] = external_reason
    return budget


def _store_research_budget(
    artifacts: Mapping[str, Any] | None,
    budget: Mapping[str, Any],
    *,
    mode: str | None = None,
) -> dict[str, Any]:
    result = dict(artifacts or {})
    refreshed = refresh_research_budget(budget)
    result["research_budget"] = refreshed
    result["budget_stop_reason"] = refreshed["stop_reason"]
    existing_quality = result.get("quality_summary")
    quality_summary = (
        dict(existing_quality)
        if isinstance(existing_quality, Mapping)
        else {}
    )
    quality_summary.update({
        **budget_state_fields(refreshed),
        "stop_reason": refreshed["stop_reason"],
        "tokens_used": int(refreshed.get("tokens_used", 0) or 0),
        "token_usage_by_stage": dict(refreshed.get("token_usage_by_stage") or {}),
        "elapsed_seconds": float(refreshed.get("elapsed_seconds", 0.0) or 0.0),
        "searches_used": int(refreshed.get("searches_used", 0) or 0),
        "max_seconds": float(refreshed.get("max_seconds", 0.0) or 0.0),
        "max_tokens": int(refreshed.get("max_tokens", 0) or 0),
    })
    result["quality_summary"] = quality_summary
    if mode in {"linear", "tree"}:
        alias_key = f"{mode}_budget"
        alias = dict(result.get(alias_key) or {})
        alias.update({
            key: value
            for key, value in refreshed.items()
            if key not in {"started_at_epoch", "last_updated_epoch"}
        })
        result[alias_key] = alias
    return result


def _record_research_model_usage(
    budget: Mapping[str, Any],
    messages: Any,
    response: Any,
    *,
    stage: str | None = None,
) -> dict[str, Any]:
    return add_budget_tokens(
        budget,
        model_call_tokens(messages, response),
        stage=stage,
    )


def _research_budget_allows_call(
    budget: Mapping[str, Any],
    messages: Any,
    *,
    reserve_tokens: int = 0,
) -> tuple[dict[str, Any], bool]:
    refreshed = refresh_research_budget(budget)
    if refreshed["stop_reason"]:
        return refreshed, False

    max_tokens = max(int(refreshed.get("max_tokens", 0) or 0), 0)
    reserve = max(0, int(reserve_tokens or 0))
    if max_tokens and (
        int(refreshed.get("tokens_used", 0) or 0)
        + estimate_tokens(messages)
        + reserve
        >= max_tokens
    ):
        if reserve == 0:
            refreshed["stop_reason"] = "token_budget_exceeded"
        return refreshed, False

    return refreshed, True


def _budget_limited_research_report(
    topic: str,
    results: list[Mapping[str, Any]],
    stop_reason: str,
) -> str:
    lines = [
        f"# {topic}",
        "",
        f"研究因预算限制提前停止（{stop_reason}）。以下仅整理当前已获取的证据，不能视为完整研究结论。",
        "",
        "## 已收集证据",
    ]
    for index, item in enumerate(results[:8], start=1):
        title = str(item.get("title", "")).strip() or f"来源 {index}"
        excerpt = str(
            item.get("content")
            or item.get("snippet")
            or item.get("summary")
            or ""
        ).strip()
        if len(excerpt) > 700:
            excerpt = excerpt[:697].rstrip() + "..."
        url = str(item.get("url", "")).strip()
        citation = f"[来源{index}]"
        lines.append(f"### {index}. {title}")
        lines.append(excerpt or "当前来源未提供可用摘要文本。")
        lines.append(citation)
        if url:
            lines.append(url)
        lines.append("")
    if not results:
        lines.append("预算耗尽前没有取得可引用的搜索材料。")
    return "\n".join(lines).strip()


def _compact_report_for_evaluation(report: str, max_chars: int = 2200) -> str:
    """Keep section coverage and conclusions while bounding evaluator input."""
    text = str(report or "").strip()
    if len(text) <= max_chars:
        return text

    headings = list(dict.fromkeys(re.findall(r"(?m)^#{1,3}\s+.+$", text)))
    heading_budget = min(700, max_chars // 3)
    heading_text = "\n".join(headings)[:heading_budget]
    remaining = max_chars - len(heading_text) - 80
    head_size = remaining * 2 // 3
    tail_size = remaining - head_size
    return (
        f"{text[:head_size].rstrip()}\n\n"
        "[中间正文已省略；以下保留报告章节结构及结论片段]\n"
        f"{heading_text}\n\n"
        f"{text[-tail_size:].lstrip()}"
    )


def _extract_response_text(response: Any) -> str:
    """
    从模型响应中提取文本。

    ChatOpenAI 通常返回 AIMessage，
    但保留这个辅助函数可以兼容不同响应对象。
    """
    if isinstance(response, Mapping):
        content = response.get("content")
        if isinstance(content, str):
            return content
        choices = response.get("choices")
        if isinstance(choices, list) and choices:
            choice = choices[0]
            message = choice.get("message") if isinstance(choice, Mapping) else None
            if isinstance(message, Mapping) and isinstance(message.get("content"), str):
                return message["content"]

    if hasattr(response,"content"):
        content = response.content

        if isinstance(content,str):
            return content

        return str(content)

    return str(response)


def _parse_json_object(content: str) -> Dict[str, Any]:
    """
    从模型文本中提取 JSON 对象。

    兼容：
    1. 纯 JSON；
    2. Markdown JSON 代码块；
    3. JSON 前后带少量解释文字。
    """

    content = content.strip()

    fenced_match = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        content,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if fenced_match:
        json_text = fenced_match.group(1)
    else:
        start = content.find("{")
        end = content.rfind("}")

        if start == -1 or end == -1 or start >= end:
            raise ValueError(
                f"模型返回中没有找到有效 JSON：{content}"
            )

        json_text = content[start:end + 1]

    data = json.loads(json_text)

    if not isinstance(data, dict):
        raise ValueError("模型返回的 JSON 不是对象")

    return data


def _parse_plan_response(
    response: Any,
) -> tuple[list[str], str]:
    """
    解析规划模型返回的查询计划。
    """

    content = _extract_response_text(response)
    data = _parse_json_object(content)

    raw_queries = data.get("queries", [])

    if isinstance(raw_queries, str):
        raw_queries = [raw_queries]

    if not isinstance(raw_queries, list):
        raw_queries = []

    queries: list[str] = []
    seen: set[str] = set()

    for item in raw_queries:
        query = _normalize_planner_query(item)
        query_key = query.casefold()

        if query and query_key not in seen:
            queries.append(query)
            seen.add(query_key)

    reasoning = str(
        data.get("reasoning", "")
    ).strip()

    return queries, reasoning


def _normalize_planner_query(value: Any) -> str:
    """Normalize one planner query before it becomes a research branch."""

    return " ".join(str(value or "").strip().split())[:500]


def _append_source_references(
    answer: str,
    search_results: list[Dict[str, Any]],
    max_sources: int = 12,
) -> str:
    """
    为报告追加去重后的来源列表。
    """

    reference_lines: list[str] = []
    seen_urls: set[str] = set()

    for item in search_results[:max_sources]:
        title = str(item.get("title", "")).strip()
        url = str(item.get("url", "")).strip()

        if not url or url in seen_urls:
            continue

        reference_number = len(reference_lines) + 1
        reference_lines.append(
            f"[来源 {reference_number}] {title}：{url}"
        )
        seen_urls.add(url)

    if not reference_lines:
        return answer

    return (
        answer
        + "\n\n参考来源：\n"
        + "\n".join(reference_lines)
    )


def _select_deep_search_results(
    search_results: list[Dict[str, Any]],
    max_sources: int = 20,
) -> list[Dict[str,Any]]:
    """
    从 Deep Research 的全部结果中选择上下文。

    结果较少时全部保留；
    结果较多时保留前半部分和最新一轮结果。
    """

    if max_sources <= 0:
        return []

    if len(search_results) <= max_sources:
        return list(search_results)

    head_count = max_sources // 2
    tail_count = max_sources - head_count

    return (
        list(search_results[:head_count])
        + list(search_results[-tail_count:])
    )


def _get_agent_profile(
        config: RunnableConfig,
) -> AgentProfile | None:
    """
    获取当前 Agent 的运行 Profile。

    没有注入 Profile 时返回 None，
    由旧的 state/config 默认逻辑继续生效。
    """

    configurable = {}

    if config:
        configurable = config.get(
            "configurable",
            {},
        ) or {}

    profile = configurable.get("agent_profile")

    if profile is None:
        return None

    if not isinstance(profile, AgentProfile):
        raise TypeError(
            "configurable.agent_profile 必须是 AgentProfile。"
        )

    return profile


def _profile_allows_rag_search(
        profile: AgentProfile | None,
) -> bool:
    if profile is None or profile.enabled_tools is None:
        return False

    rag_names = {"rag", "rag_search"}
    enabled = bool(profile.enabled_tools & rag_names)
    blocked = bool((profile.blocked_tools or frozenset()) & rag_names)
    return enabled and not blocked


def _apply_agent_system_prompt(
        messages: list[Any],
        config: RunnableConfig,
) -> list[Any]:
    """
    应用当前 Agent 的系统提示。
    """
    profile = _get_agent_profile(config)

    if profile is None:
        return messages

    system_prompt = profile.system_prompt.strip()

    if not system_prompt:
        return messages

    return [
        SystemMessage(
            content=(
                "Agent Profile 系统提示：\n"
                + system_prompt
            )
        ),
        *messages,
    ]


def _get_agent_tool_registry(
        config: RunnableConfig,
) -> ToolRegistry:
    """
    获取当前 Agent 使用的工具注册表。

    未注入自定义注册表时，使用默认工具注册表。
    """

    configurable = {}

    if config:
        configurable = config.get(
            "configurable",
            {},
        ) or {}

    registry = configurable.get("tool_registry")

    if registry is None:
        thread_id = str(
            configurable.get(
                "thread_id",
                "default",
            )
            or "default"
        ).strip()

        return create_default_registry(
            thread_id=thread_id,
            include_browser=True,
            owner_id=(
                str(configurable.get("user_id") or "").strip()
                or None
            ),
            include_mcp=bool(configurable.get("mcp_enabled", False)),
            mcp_tools=(
                configurable.get("mcp_tools", [])
                if isinstance(configurable.get("mcp_tools", []), list)
                else []
            ),
        )

    if not isinstance(registry, ToolRegistry):
        raise TypeError(
            "configurable.tool_registry 必须是 ToolRegistry。"
        )

    return registry
