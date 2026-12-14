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


def should_use_agent_fast_path(state: Mapping[str, Any]) -> bool:
    """Select short, single-question web checks for the reduced-call path."""
    user_input = str(state.get("input", "") or "").strip()
    if not user_input or state.get("images") or len(user_input) > 180:
        return False
    if any(
        cue in user_input.lower()
        for cue in ("详细分析", "深入研究", "研究报告", "全面比较", "comprehensive", "in depth")
    ):
        return False
    return any(
        cue in user_input.lower()
        for cue in (
            "查一下", "查证", "核实", "确认是否", "是真的吗", "最新版本",
            "当前价格", "现在的", "简单对比", "哪个更快", "verify", "fact-check",
            "latest version", "current price", "quick comparison",
        )
    )


def agent_fast_path_node(
        state: AgentState,
        config: RunnableConfig,
) -> Dict[str, Any]:
    """Answer a narrowly scoped web check with one search and one synthesis call."""
    user_input = str(state.get("input", "") or "").strip()
    fallback = {"agent_fast_path_fallback": True}
    if not should_use_agent_fast_path(state):
        return fallback
    base_call_count = max(int(state.get("tool_call_count", 0) or 0), 0)
    recorded_tool_call = None
    recorded_tool_events: list[dict[str, Any]] = []

    try:
        profile = _get_agent_profile(config)
        if profile is not None:
            if profile.enabled_tools is not None and "web_search" not in profile.enabled_tools:
                return fallback
            if profile.blocked_tools and "web_search" in profile.blocked_tools:
                return fallback

        enabled_tools = state.get("enabled_tools")
        if isinstance(enabled_tools, Mapping) and not enabled_tools.get("web_search", True):
            return fallback

        registry = _get_agent_tool_registry(config)
        search_tool = registry.get("web_search")
        if _tool_requires_approval(search_tool, profile):
            return fallback

        call_limit = (
            profile.tool_call_limit
            if profile is not None and profile.tool_call_limit is not None
            else int(state.get("tool_call_limit", getattr(settings, "tool_call_limit", 20)))
        )
        call_count = max(int(state.get("tool_call_count", 0) or 0), 0)
        if call_limit <= call_count:
            return fallback

        started_at = time.perf_counter()
        search_started_at = time.perf_counter()
        nodes_attr("_emit_tool_stream_event", _emit_tool_stream_event)(
            config,
            "tool_started",
            {"tool": "web_search", "attempt": 1, "call_count": call_count + 1},
        )
        try:
            tool_result = registry.invoke(
                "web_search",
                {"query": user_input, "max_results": 3},
            )
        except Exception as exc:
            search_duration_ms = (time.perf_counter() - search_started_at) * 1000
            error_result = {"output": "", "error": str(exc)}
            nodes_attr("_emit_tool_stream_event", _emit_tool_stream_event)(
                config,
                "tool_error",
                {
                    "tool": "web_search",
                    "result": error_result,
                    "success": False,
                    "attempt": 1,
                    "call_count": call_count + 1,
                    "duration_ms": search_duration_ms,
                },
            )
            return {
                **fallback,
                "tool_results": [{
                    "tool_name": "web_search",
                    "arguments": {"query": user_input, "max_results": 3},
                    "result": error_result,
                }],
                "tool_events": [_make_tool_event(
                    "tool_failed",
                    tool_name="web_search",
                    call_count=call_count + 1,
                    attempt=1,
                    error=str(exc),
                    duration_ms=search_duration_ms,
                )],
                "tool_call_count": call_count + 1,
            }
        search_duration_ms = (time.perf_counter() - search_started_at) * 1000
        if not isinstance(tool_result, Mapping):
            tool_result = {"output": str(tool_result), "error": ""}
        tool_result = dict(tool_result)
        result_error = str(tool_result.get("error", "") or "").strip()
        output = str(tool_result.get("output", "") or "").strip()
        results = tool_result.get("results")
        has_evidence = bool(output and isinstance(results, list) and results)
        tool_events = [
            _make_tool_event(
                "tool_failed" if result_error else "tool_completed",
                tool_name="web_search",
                call_count=call_count + 1,
                attempt=1,
                error=result_error,
                duration_ms=search_duration_ms,
            )
        ]
        tool_call = {
            "tool_name": "web_search",
            "arguments": {"query": user_input, "max_results": 3},
            "result": tool_result,
        }
        recorded_tool_call = tool_call
        recorded_tool_events = tool_events
        if not has_evidence or result_error:
            nodes_attr("_emit_tool_stream_event", _emit_tool_stream_event)(
                config,
                "tool_error" if result_error else "tool_result",
                {
                    "tool": "web_search",
                    "result": tool_result,
                    "success": not bool(result_error),
                    "attempt": 1,
                    "call_count": call_count + 1,
                    "duration_ms": search_duration_ms,
                },
            )
            return {
                **fallback,
                "tool_results": [tool_call],
                "tool_events": tool_events,
                "tool_call_count": call_count + 1,
            }
        nodes_attr("_emit_tool_stream_event", _emit_tool_stream_event)(
            config,
            "tool_result",
            {
                "tool": "web_search",
                "result": tool_result,
                "success": True,
                "attempt": 1,
                "call_count": call_count + 1,
                "duration_ms": search_duration_ms,
            },
        )

        messages = [
            SystemMessage(
                content=(
                    "你正在回答一个简短的联网核验问题。仅依据提供的搜索证据回答，"
                    "优先采用可靠且相互印证的来源；明确证据不足之处。"
                    "只回答用户问的范围，保持简洁，不要重复列出搜索摘要。"
                )
            ),
            HumanMessage(
                content=(
                    f"用户问题：\n{user_input}\n\n"
                    f"搜索证据：\n{output[:6000]}"
                )
            ),
        ]
        messages = _apply_agent_system_prompt(messages, config)
        generation_started_at = time.perf_counter()
        llm = nodes_attr("ModelFactory", ModelFactory).for_task(
            "writing",
            temperature=0.2,
            config=config,
        )
        answer_parts: list[str] = []
        first_token_duration_ms = None
        generation_first_token_ms = None
        stream_method = getattr(llm, "stream", None)
        if callable(stream_method):
            try:
                for chunk in stream_method(messages, config=config):
                    chunk_text = _extract_response_text(chunk)
                    if not chunk_text:
                        continue
                    if first_token_duration_ms is None:
                        first_token_duration_ms = round(
                            (time.perf_counter() - started_at) * 1000,
                            2,
                        )
                        generation_first_token_ms = round(
                            (time.perf_counter() - generation_started_at) * 1000,
                            2,
                        )
                    answer_parts.append(chunk_text)
            except Exception as exc:
                if answer_parts:
                    partial_answer = "".join(answer_parts).strip()
                    generation_duration_ms = (
                        time.perf_counter() - generation_started_at
                    ) * 1000
                    return {
                        "agent_fast_path_fallback": False,
                        "agent_fast_path": True,
                        "agent_performance": {
                            "search_duration_ms": round(search_duration_ms, 2),
                            "generation_duration_ms": round(generation_duration_ms, 2),
                            "first_token_duration_ms": first_token_duration_ms,
                            "generation_first_token_ms": generation_first_token_ms,
                            "node_duration_ms": round((time.perf_counter() - started_at) * 1000, 2),
                        },
                        "tool_results": [tool_call],
                        "tool_events": tool_events,
                        "tool_call_count": call_count + 1,
                        "draft_report": partial_answer,
                        "final_report": partial_answer,
                        "messages": [AIMessage(content=partial_answer)],
                        "errors": [f"流式回答中断：{exc}"],
                        "last_error": f"流式回答中断：{exc}",
                        "status": "failed",
                        "is_complete": False,
                    }
                logger.info("Agent fast-path streaming unavailable; using invoke")
        if answer_parts:
            answer = "".join(answer_parts).strip()
        else:
            response = llm.invoke(messages, config=config)
            answer = _extract_response_text(response).strip()
        generation_duration_ms = (time.perf_counter() - generation_started_at) * 1000
        if not answer:
            return {
                **fallback,
                "tool_results": [tool_call],
                "tool_events": tool_events,
                "tool_call_count": call_count + 1,
            }

        nodes_attr("_emit_tool_stream_event", _emit_tool_stream_event)(
            config,
            "tool_progress",
            {
                "tool": "web_search",
                "status": "completed",
                "duration_ms": search_duration_ms,
                "fast_path": True,
            },
        )
        return {
            "agent_fast_path_fallback": False,
            "agent_finished": True,
            "agent_fast_path": True,
            "agent_performance": {
                "search_duration_ms": round(search_duration_ms, 2),
                "generation_duration_ms": round(generation_duration_ms, 2),
                "first_token_duration_ms": first_token_duration_ms,
                "generation_first_token_ms": generation_first_token_ms,
                "node_duration_ms": round((time.perf_counter() - started_at) * 1000, 2),
            },
            "tool_results": [tool_call],
            "tool_events": tool_events,
            "tool_call_count": call_count + 1,
            "draft_report": answer,
            "final_report": answer,
            "messages": [AIMessage(content=answer)],
            "status": "running",
            "is_complete": False,
        }
    except Exception as exc:
        logger.info("Agent fast path failed; using regular tool loop: %s", exc)
        if recorded_tool_call is not None:
            return {
                **fallback,
                "tool_results": [recorded_tool_call],
                "tool_events": recorded_tool_events,
                "tool_call_count": base_call_count + 1,
            }
        return fallback


def _emit_tool_stream_event(
        config: RunnableConfig,
        event_type: str,
        data: dict[str,Any],
) -> None:
    configurable = {}

    if config:
        configurable = config.get(
            "configurable",
            {},
        ) or {}

    thread_id = str(
        configurable.get("thread_id","")
    ).strip()

    if not thread_id:
        return

    try:
        emitter = get_emitter_sync(thread_id)

        emitter.emit_sync(
            event_type,
            data,
        )

    except Exception:
        pass


def _make_tool_event(
        event_type: str,
        *,
        tool_name: str,
        call_count: int,
        attempt: int,
        error: str = "",
        duration_ms: float | None = None,
) -> Dict[str,Any]:
    """
    创建统一格式的工具执行事件。

    事件只保存执行元数据和错误信息，
    具体参数与结果保存在 tool_results 中。
    """

    event = {
        "event_type": event_type,
        "tool_name": tool_name,
        "call_count": call_count,
        "attempt": attempt,
    }

    if error:
        event["error"] = error

    if duration_ms is not None:
        event["duration_ms"] = round(
            max(float(duration_ms), 0.0),
            3,
        )

    return event


def _tool_call_signature(
        tool_name: str,
        arguments: Any,
) -> str:
    """
    创建稳定的工具调用签名。

    sort_keys=True 可以忽略参数字典的插入顺序，
    确保内容相同的调用得到相同签名。
    """

    return json.dumps(
        {
            "tool_name": tool_name,
            "arguments": arguments,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _has_prior_tool_call(
        state: AgentState,
        tool_name: str,
        arguments: Dict[str,Any],
) -> bool:
    """
    判断当前工具调用是否已经执行过。
    """

    current_signature = _tool_call_signature(
        tool_name,
        arguments,
    )

    for item in state.get("tool_results") or []:
        if not isinstance(item,dict):
            continue

        prior_tool_name = str(
            item.get("tool_name","")
        ).strip()

        prior_arguments = item.get(
            "arguments",
            {},
        )

        if _tool_call_signature(
            prior_tool_name,
            prior_arguments,
        ) == current_signature:
            return True

    return False


def _get_cached_tool_results(
        state: AgentState,
        tool_name: str,
        arguments: Dict[str,Any],
) -> Dict[str,Any] | None:
    """
    查找相同工具和参数的成功执行结果。

    失败结果不缓存，避免后续调用永久复用失败信息。
    """

    current_signature = _tool_call_signature(
        tool_name,
        arguments,
    )

    for item in state.get("tool_results") or []:
        if not isinstance(item,dict):
            continue

        prior_tool_name = str(
            item.get("tool_name","")
        ).strip()

        prior_arguments = item.get(
            "arguments",
            {},
        )

        if _tool_call_signature(
            prior_tool_name,
            prior_arguments,
        ) != current_signature:
            continue

        prior_result = item.get("result")

        if not isinstance(prior_result,dict):
            continue

        if str(
            prior_result.get("error","")
        ).strip():
            continue

        return {
            "tool_name": prior_tool_name,
            "arguments": prior_arguments,
            "result": prior_result,
        }


    return None


def _limit_tool_result(
        tool_result: Any,
        max_chars: int | None,
) -> Dict[str, Any]:
    """
    限制工具 output 和 error 文本长度。

    只裁剪结果文本，不修改 return_code、
    timed_out 等结构化字段。
    """

    if isinstance(tool_result,dict):
        normalized_result = dict(tool_result)

    else:
        normalized_result = {
            "output": tool_result,
            "error": "",
        }

    if max_chars is None:
        return normalized_result

    marker = "\n...[工具结果已截断]"

    for field_name in {"output","error"}:
        value = normalized_result.get(field_name)

        if value is None:
            continue

        text = str(value)

        if len(text) <= max_chars:
            normalized_result[field_name] = text
            continue

        if max_chars <= len(marker):
            clipped_text = marker[:max_chars]
        else:
            clipped_text = (
                    text[:max_chars - len(marker)]
                    + marker
            )

        normalized_result[field_name] = clipped_text
        normalized_result["result_truncated"] = True

    return normalized_result


def _tool_definition_to_openai_schema(
    tool: ToolDefinition,
) -> dict[str, Any]:
    """Build a provider-compatible function schema from a registered tool."""
    if tool.parameters_schema is not None:
        parameters = dict(tool.parameters_schema)
        parameters.setdefault("type", "object")
        parameters.setdefault("properties", {})
        parameters.setdefault("required", [])
    else:
        properties: dict[str, Any] = {}
        required: list[str] = []
        json_types = {
            "str": "string",
            "string": "string",
            "int": "integer",
            "integer": "integer",
            "float": "number",
            "number": "number",
            "bool": "boolean",
            "boolean": "boolean",
            "list": "array",
            "array": "array",
            "dict": "object",
            "mapping": "object",
            "object": "object",
        }
        for parameter in tool.argument_schema():
            name = str(parameter["name"])
            definition: dict[str, Any] = {}
            annotation = str(parameter.get("annotation") or "").strip()
            normalized_annotation = annotation.lower().replace("typing.", "")
            json_type = json_types.get(normalized_annotation)
            if json_type:
                definition["type"] = json_type
            if parameter.get("description"):
                definition["description"] = str(parameter["description"])
            if "default" in parameter:
                definition["default"] = parameter["default"]
            properties[name] = definition
            if parameter.get("required"):
                required.append(name)

        parameters = {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }

    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": parameters,
        },
    }


def _extract_native_tool_calls(response: Any) -> list[dict[str, Any]]:
    """Normalize LangChain and OpenAI-compatible tool-call response shapes."""
    raw_calls: Any = None
    additional_kwargs: Mapping[str, Any] = {}

    if isinstance(response, Mapping):
        raw_calls = response.get("tool_calls")
        additional = response.get("additional_kwargs")
        if isinstance(additional, Mapping):
            additional_kwargs = additional
        choices = response.get("choices")
        if not raw_calls and isinstance(choices, list) and choices:
            choice = choices[0]
            message = choice.get("message") if isinstance(choice, Mapping) else None
            if isinstance(message, Mapping):
                raw_calls = message.get("tool_calls")
    else:
        raw_calls = getattr(response, "tool_calls", None)
        additional = getattr(response, "additional_kwargs", None)
        if isinstance(additional, Mapping):
            additional_kwargs = additional

    if not raw_calls:
        raw_calls = additional_kwargs.get("tool_calls")
    if not raw_calls and isinstance(additional_kwargs.get("function_call"), Mapping):
        raw_calls = [{"function": additional_kwargs["function_call"]}]
    if not isinstance(raw_calls, (list, tuple)):
        return []

    normalized_calls: list[dict[str, Any]] = []
    for raw_call in raw_calls:
        if not isinstance(raw_call, Mapping):
            raise ValueError("模型原生工具调用必须是对象")
        function = raw_call.get("function")
        if not isinstance(function, Mapping):
            function = {}
        name = str(raw_call.get("name") or function.get("name") or "").strip()
        raw_arguments = raw_call.get(
            "args",
            raw_call.get("arguments", function.get("arguments", {})),
        )
        if isinstance(raw_arguments, str):
            raw_arguments = json.loads(raw_arguments) if raw_arguments.strip() else {}
        if not name:
            raise ValueError("模型原生工具调用缺少工具名称")
        if not isinstance(raw_arguments, Mapping):
            raise ValueError(f"工具「{name}」的原生调用参数必须是 JSON 对象")
        normalized_calls.append(
            {
                "tool_name": name,
                "arguments": dict(raw_arguments),
            }
        )

    return normalized_calls


def _select_agent_tools(
    llm: Any,
    tools: list[ToolDefinition],
    *,
    user_input: str,
    tool_history: str,
    config: RunnableConfig | None = None,
) -> list[ToolDefinition]:
    """Filter a large enabled toolset, falling back to the complete set."""
    if not bool(getattr(settings, "agent_tool_selector_enabled", True)):
        return tools

    try:
        max_tools = max(
            int(getattr(settings, "agent_tool_selector_max_tools", 3)),
            1,
        )
    except (TypeError, ValueError):
        max_tools = 3

    configured_always_include = getattr(
        settings,
        "agent_tool_selector_always_include_list",
        None,
    )
    if not isinstance(configured_always_include, (list, tuple, set)):
        configured_always_include = str(
            getattr(settings, "agent_tool_selector_always_include", "") or ""
        ).split(",")
    always_include_names = {
        str(name).strip()
        for name in configured_always_include
        if str(name).strip()
    }
    if bool(getattr(settings, "enable_todo_middleware", True)):
        always_include_names.update(_TODO_TOOL_NAMES)
    available_names = {tool.name for tool in tools}
    always_include_names &= available_names
    selectable_tools = [
        tool for tool in tools if tool.name not in always_include_names
    ]
    if len(selectable_tools) <= max_tools:
        return tools

    bind_structured_output = getattr(llm, "with_structured_output", None)
    if not callable(bind_structured_output):
        return tools

    tool_names = [tool.name for tool in selectable_tools]
    schema = {
        "type": "object",
        "title": "AgentToolSelection",
        "properties": {
            "tools": {
                "type": "array",
                "items": {"type": "string", "enum": tool_names},
            }
        },
        "required": ["tools"],
        "additionalProperties": False,
    }
    tool_catalog = [
        {"name": tool.name, "description": tool.description}
        for tool in selectable_tools
    ]
    selection_messages = [
        SystemMessage(
            content=(
                f"{nodes_attr('get_prompt_manager', get_prompt_manager)(config).get_prompt('tool_selector')}"
                "按相关度排序。"
                f"最多选择 {max_tools} 个。只选择工具目录中的名称。"
                '仅输出 JSON 对象：{"tools":["工具名"]}。\n'
                f"工具目录：{json.dumps(tool_catalog, ensure_ascii=False)}"
            )
        ),
        HumanMessage(
            content=(
                f"用户请求：\n{user_input}\n\n"
                f"已执行工具及结果：\n{tool_history}"
            )
        ),
    ]

    base_url = str(getattr(settings, "deepseek_base_url", "") or "").lower()
    methods = (
        ("json_mode", "function_calling", "json_schema")
        if "deepseek" in base_url
        else ("json_schema", "function_calling", "json_mode")
    )
    last_error: Exception | None = None
    for method in methods:
        try:
            selection_model = bind_structured_output(schema, method=method)
            response = selection_model.invoke(selection_messages)
            if isinstance(response, Mapping):
                selection = response
            else:
                selection = _parse_json_object(_extract_response_text(response))

            selected_names = selection.get("tools")
            if not isinstance(selected_names, list):
                raise ValueError("工具选择响应缺少 tools 数组")

            selected = []
            for name in selected_names:
                if not isinstance(name, str) or name not in tool_names:
                    raise ValueError(f"工具选择响应包含无效工具：{name!r}")
                if name not in selected and len(selected) < max_tools:
                    selected.append(name)
            if not selected:
                raise ValueError("工具选择响应没有选出候选工具")

            selected_names_set = set(selected) | always_include_names
            return [tool for tool in tools if tool.name in selected_names_set]
        except Exception as exc:
            last_error = exc

    logger.warning(
        "Agent 工具筛选不可用，改用完整工具集：%s",
        last_error,
    )
    return tools


def _tool_requires_approval(
    tool: Any,
    profile: AgentProfile | None,
) -> bool:
    if getattr(tool, "name", "") in {
        "execute_command",
        "install_package",
    }:
        return True

    if (
        profile is not None
        and profile.require_tool_approval is not None
    ):
        return bool(profile.require_tool_approval)

    return bool(
        getattr(settings, "tool_approval", False)
        and getattr(tool, "requires_approval", False)
    )


def agent_plan_node(
        state: AgentState,
        config: RunnableConfig,
) -> Dict[str,Any]:
    """
    生成并校验工具调用计划。

    该节点只负责规划，不执行工具。
    """

    if state.get("is_cancelled"):
        message = "Agent 任务已取消。"

        return {
            "pending_tool_calls": [],
            "final_report": message,
            "is_complete": False,
            "status": "cancelled",
        }


    user_input = state.get("input","").strip()

    if not user_input:
        raise ValueError("Agent 工具规划节点缺少用户输入。")


    try:
        profile = _get_agent_profile(config)
    except TypeError as exc:
        message = f"Agent Profile 配置无效: {exc}"

        return {
            "final_report": message,
            "errors": [message],
            "last_error": message,
            "is_complete": False,
            "status": "failed",
        }

    tool_call_count = max(
        int(state.get("tool_call_count", 0)),
        0
    )

    configured_tool_call_limit = (
        profile.tool_call_limit
        if profile is not None
        and profile.tool_call_limit is not None
        else state.get(
            "tool_call_limit",
            getattr(settings,"tool_call_limit",20),
        )
    )


    tool_call_limit = max(
        int(configured_tool_call_limit),
        0,
    )

    if tool_call_count >= tool_call_limit:
        message = f"工具调用次数已达到限制： {tool_call_limit}"

        return {
            "final_report": message,
            "errors": [message],
            "last_error": message,
            "is_complete": False,
            "status": "failed",
        }

    try:
        registry = _get_agent_tool_registry(config)
    except TypeError as exc:
        message = f"工具注册表配置无效: {exc}"

        return {
            "final_report": message,
            "errors": [message],
            "last_error": message,
            "is_complete": False,
            "status": "failed",
        }

    available_tools = registry.list_tools()

    state_enabled_tools = state.get("enabled_tools")

    if (
        profile is not None
        and profile.enabled_tools is not None
    ):
        enabled_tools = {
            tool.name: tool.name in profile.enabled_tools
            for tool in available_tools
        }
    elif state_enabled_tools is None:
        enabled_tools = {
            tool.name: True
            for tool in available_tools
        }
    else:
        enabled_tools = state_enabled_tools

    if (
        profile is not None
        and profile.blocked_tools is not None
    ):
        for blocked_tool_name in profile.blocked_tools:
            enabled_tools[blocked_tool_name] = False

    if any(tool.name == "rag_search" for tool in available_tools):
        enabled_tools["rag_search"] = _profile_allows_rag_search(profile)

    enabled_tool_definitions = [
        tool
        for tool in available_tools
        if enabled_tools.get(tool.name, True)
    ]
    todo_enabled = bool(getattr(settings, "enable_todo_middleware", True))
    custom_todo_description = str(
        getattr(settings, "todo_tool_description", "") or ""
    ).strip()
    if todo_enabled and custom_todo_description:
        enabled_tool_definitions = [
            replace(tool, description=custom_todo_description)
            if tool.name == "create_tasks"
            else tool
            for tool in enabled_tool_definitions
        ]

    prior_tool_results = state.get("tool_results") or []

    if prior_tool_results:
        context_tool_results = clear_tool_results_for_context(
            prior_tool_results[-5:]
        )
        tool_history = json.dumps(
            context_tool_results,
            ensure_ascii=False,
            default=str,
        )

    else:
        tool_history = "尚未执行任何工具"

    prior_messages = state.get("messages") or []
    if detect_stuck(prior_messages, threshold=1):
        hinted_messages = inject_stuck_hint(prior_messages)
        tool_history = f"{tool_history}\n\n{hinted_messages[-1].content}"


    xml_tool_calling_enabled = bool(
        getattr(settings, "agent_xml_tool_calling", False)
    )
    if xml_tool_calling_enabled:
        tool_call_instruction = (
            "如果需要调用一个或多个工具，可以使用模型原生工具调用，"
            "也可以返回 XML 格式的工具调用；"
            "每个 invoke 的 name 必须是工具名称，每个 parameter 的 name 必须是参数名。"
            "参数值使用文本，复杂对象使用 JSON 文本。"
            "不要使用 Markdown 代码围栏或在工具调用前后添加解释。"
            "格式示例："
            "<function_calls><invoke name=\"工具名\">"
            "<parameter name=\"参数名\">参数值</parameter>"
            "</invoke></function_calls>。"
            "多个调用可放在同一个 function_calls 中，按顺序执行。"
            "任务完成时返回 JSON finish 动作或直接给出最终回答。"
        )
    else:
        tool_call_instruction = (
            "优先使用模型原生工具调用接口。若不可用，调用工具时只能返回 JSON，"
            "不要输出 Markdown 代码块。格式："
            '{"action": "tool", "tool_name": "工具名称", '
            '"arguments": {"参数名": "参数值"}}。'
            "完成任务时返回 JSON finish 动作或直接给出最终回答："
            '{"action": "finish", "final_report": "最终回答"}。'
        )

    try:
        llm = nodes_attr("ModelFactory", ModelFactory).for_task(
            "planning",
            temperature=0.0,
            config=config,
        )
        planner_tools = nodes_attr("_select_agent_tools", _select_agent_tools)(
            llm,
            enabled_tool_definitions,
            user_input=user_input,
            tool_history=tool_history,
            config=config,
        )
        planner_tool_names = {tool.name for tool in planner_tools}
        tool_descriptions = json.dumps(
            [tool.to_schema() for tool in planner_tools],
            ensure_ascii=False,
            default=str,
        )
        todo_system_prompt = str(
            getattr(settings, "todo_system_prompt", "") or ""
        ).strip()
        if todo_enabled and not todo_system_prompt:
            todo_system_prompt = _DEFAULT_TODO_SYSTEM_PROMPT
        todo_instruction = (
            f"\n\n任务清单规则：\n{todo_system_prompt}"
            if todo_enabled
            else ""
        )
        planner_messages = [
            SystemMessage(
                content=(
                    f"{nodes_attr('get_prompt_manager', get_prompt_manager)(config).get_agent_planner_prompt()}\n\n"
                    "不要选择不在工具列表中的工具。"
                    f"\n当前可用工具（JSON Schema）：\n"
                    f"{tool_descriptions}\n"
                    f"{todo_instruction}\n"
                    f"\n{tool_call_instruction}"
                )
            ),
            HumanMessage(
                content=_build_model_user_content(
                    (
                        f"用户请求：\n{user_input}\n\n"
                        f"工具执行历史：\n{tool_history}"
                    ),
                    state.get("images"),
                )
            ),
        ]
        configurable = (
            config.get("configurable", {})
            if isinstance(config, Mapping)
            else {}
        )
        if not isinstance(configurable, Mapping):
            configurable = {}
        profile = _get_agent_profile(config)
        profile_browser_context = (
            profile.browser_context_helper
            if profile is not None
            else None
        )
        browser_context_enabled = (
            profile_browser_context
            if profile_browser_context is not None
            else configurable.get(
                "enable_browser_context_helper",
                getattr(settings, "enable_browser_context_helper", False),
            )
        )
        if bool(browser_context_enabled):
            thread_id = str(
                configurable.get("thread_id")
                or state.get("thread_id")
                or ""
            ).strip()
            if thread_id:
                try:
                    from agent.workflows.browser_context_helper import (
                        build_browser_context_hint,
                    )

                    browser_hint = build_browser_context_hint(thread_id)
                except Exception:
                    browser_hint = None
                    logger.debug("读取浏览器上下文失败", exc_info=True)
                if browser_hint:
                    planner_messages.insert(
                        1,
                        SystemMessage(content=browser_hint),
                    )
        planner_messages = _apply_agent_system_prompt(
            planner_messages,
            config,
        )
        native_tool_schemas = [
            _tool_definition_to_openai_schema(tool)
            for tool in planner_tools
        ]
        native_tool_calling_available = False
        bind_tools = getattr(llm, "bind_tools", None)
        if native_tool_schemas and callable(bind_tools):
            llm = bind_tools(native_tool_schemas)
            native_tool_calling_available = True

        response = llm.invoke(
            planner_messages,
            config=config,
        )

        response_text = _extract_response_text(response)
        native_calls = _extract_native_tool_calls(response)
        xml_calls = (
            XMLToolParser().parse_content(response_text)
            if xml_tool_calling_enabled and not native_calls
            else []
        )
        xml_tool_calls_detected = bool(xml_calls)

        if native_calls:
            action = "tool"
            proposed_calls = native_calls
        elif xml_calls:
            action = "tool"
            proposed_calls = [
                {
                    "tool_name": call.function_name,
                    "arguments": call.parameters,
                }
                for call in xml_calls
            ]
        else:
            try:
                data = _parse_json_object(response_text)
            except ValueError:
                if not native_tool_calling_available or not response_text.strip():
                    raise
                data = {
                    "action": "finish",
                    "final_report": response_text.strip(),
                }
            action = str(
                data.get("action", "tool")
            ).strip().lower()

        if action == "finish":
            final_report = str(
                data.get("final_report","")
            ).strip()

            if not final_report:
                raise ValueError("完成动作缺少 final_report")

            return {
                "pending_tool_calls": [],
                "final_report": final_report,
                "draft_report": final_report,
                "messages": [
                    AIMessage(content=final_report),
                ],
                "agent_finished": True,
                "is_complete": False,
                "status": "running",
                "xml_tool_calls_detected": False,
            }

        if action != "tool":
            raise ValueError(f"不支持的 Agent action: {action}")

        if not xml_calls and not native_calls:
            tool_name = str(
                data.get("tool_name", "")
            ).strip()
            arguments = data.get("arguments", {})
            if not tool_name:
                raise ValueError("工具规划结果缺少 tool_name")
            if not isinstance(arguments, dict):
                raise ValueError("工具规划结果 arguments 必须是 JSON 对象")
            proposed_calls = [
                {
                    "tool_name": tool_name,
                    "arguments": arguments,
                }
            ]

    except Exception as exc:
        message = f"工具调用规划失败： {exc}"

        return {
            "final_report": message,
            "errors": [message],
            "last_error": message,
            "is_complete": False,
            "status": "failed",
            "xml_tool_calls_detected": False,
        }

    remaining_calls = tool_call_limit - tool_call_count
    if len(proposed_calls) > remaining_calls:
        message = (
            f"本批工具调用数量 {len(proposed_calls)} 超出剩余调用额度 "
            f"{remaining_calls}，已拒绝整批调用。"
        )
        return {
            "final_report": message,
            "errors": [message],
            "last_error": message,
            "is_complete": False,
            "status": "failed",
            "xml_tool_calls_detected": xml_tool_calls_detected,
        }

    pending_calls = []
    seen_signatures = set()
    for proposed_call in proposed_calls:
        tool_name = str(
            proposed_call.get("tool_name", "")
        ).strip()
        arguments = proposed_call.get("arguments", {})

        if not tool_name:
            message = "工具规划结果缺少 tool_name"
            return {
                "final_report": message,
                "errors": [message],
                "last_error": message,
                "is_complete": False,
                "status": "failed",
                "xml_tool_calls_detected": xml_tool_calls_detected,
            }
        if not isinstance(arguments, dict):
            message = f"工具「{tool_name}」arguments 必须是 JSON 对象"
            return {
                "final_report": message,
                "errors": [message],
                "last_error": message,
                "is_complete": False,
                "status": "failed",
                "xml_tool_calls_detected": xml_tool_calls_detected,
            }
        if not enabled_tools.get(tool_name, False):
            message = f"工具未启用：{tool_name}"
            return {
                "final_report": message,
                "errors": [message],
                "last_error": message,
                "is_complete": False,
                "status": "failed",
                "xml_tool_calls_detected": xml_tool_calls_detected,
            }
        if tool_name not in planner_tool_names:
            message = f"工具未进入本轮候选集：{tool_name}"
            return {
                "final_report": message,
                "errors": [message],
                "last_error": message,
                "is_complete": False,
                "status": "failed",
                "xml_tool_calls_detected": xml_tool_calls_detected,
            }

        try:
            tool = registry.get(tool_name)
        except (KeyError, TypeError, ValueError) as exc:
            message = str(exc)
            return {
                "final_report": message,
                "errors": [message],
                "last_error": message,
                "is_complete": False,
                "status": "failed",
                "xml_tool_calls_detected": xml_tool_calls_detected,
            }

        signature = _tool_call_signature(tool.name, arguments)
        if (
            profile is not None
            and profile.deduplicate_tool_calls is True
            and (
                signature in seen_signatures
                or _has_prior_tool_call(state, tool.name, arguments)
            )
        ):
            message = f"检测到重复工具调用：{tool.name}"
            return {
                "final_report": message,
                "errors": [message],
                "last_error": message,
                "is_complete": False,
                "status": "failed",
                "xml_tool_calls_detected": xml_tool_calls_detected,
            }

        try:
            tool.validate_arguments(arguments)
        except (TypeError, ValueError) as exc:
            message = str(exc)
            return {
                "final_report": message,
                "errors": [message],
                "last_error": message,
                "is_complete": False,
                "status": "failed",
                "xml_tool_calls_detected": xml_tool_calls_detected,
            }

        seen_signatures.add(signature)
        pending_calls.append(
            {
                "tool_name": tool.name,
                "arguments": arguments,
            }
        )

    approval_required = bool(
        pending_calls
        and not state.get("tool_approved", False)
        and _tool_requires_approval(
            registry.get(pending_calls[0]["tool_name"]),
            profile,
        )
    )


    return {
        "pending_tool_calls": pending_calls,
        "agent_tool_candidates": sorted(planner_tool_names),
        "tool_call_count": tool_call_count,
        "tool_call_limit": tool_call_limit,
        "agent_finished": False,
        "is_complete": False,
        "status": "paused" if approval_required else "running",
        "xml_tool_calls_detected": xml_tool_calls_detected,
    }


def _agent_tool_candidate_names(state: Mapping[str, Any]) -> set[str]:
    raw_candidates = state.get("agent_tool_candidates")
    if not isinstance(raw_candidates, (list, tuple, set, frozenset)):
        return set()

    return {
        str(candidate).strip()
        for candidate in raw_candidates
        if str(candidate).strip()
    }


def agent_tool_node(
        state: AgentState,
        config: RunnableConfig,
) -> Dict[str, Any]:
    """
    执行已经批准的工具调用。
    """

    if state.get("status") in {
        "failed",
        "cancelled",
    }:
        return {}

    if state.get("is_cancelled"):
        message = "工具调用已取消。"

        return {
            "pending_tool_calls": [],
            "final_report": message,
            "is_complete": False,
            "status": "cancelled",
        }



    try:
        profile = _get_agent_profile(config)
    except TypeError as exc:
        message = f"Agent Profile 配置无效: {exc}"

        return {
            "final_report": message,
            "errors": [message],
            "last_error": message,
            "is_complete": False,
            "status": "failed",
        }

    pending_calls = state.get("pending_tool_calls") or []

    if not pending_calls:
        message = "没有待处理的工具调用。"

        return {
            "final_report": message,
            "errors": [message],
            "last_error": message,
            "is_complete": False,
            "status": "failed",
        }

    pending_call = pending_calls[0]

    tool_name = str(
        pending_call.get("tool_name", "")
    ).strip()

    arguments = pending_call.get("arguments", {})

    if not tool_name:
        raise ValueError("待执行工具缺少 tool_name")

    if not isinstance(arguments, dict):
        raise ValueError("工具 arguments 必须是 JSON 对象")

    tool_call_count = max(
        int(state.get("tool_call_count", 0)),
        0,
    )

    configured_tool_call_limit = (
        profile.tool_call_limit
        if (
            profile is not None
            and profile.tool_call_limit is not None
        )
        else state.get(
            "tool_call_limit",
            getattr(settings, "tool_call_limit", 20),
        )
    )

    tool_call_limit = max(
        int(configured_tool_call_limit),
        0,
    )

    if tool_call_count >= tool_call_limit:
        message = f"工具调用次数已达到限制： {tool_call_limit}"

        return {
            "pending_tool_calls": [],
            "final_report": message,
            "errors": [message],
            "last_error": message,
            "is_complete": False,
            "status": "failed",
        }

    try:
        registry = _get_agent_tool_registry(config)
        tool = registry.get(tool_name)
        tool.validate_arguments(arguments)
    except (KeyError, TypeError,ValueError) as exc:
        message = str(exc)

        return {
            "pending_tool_calls": [],
            "final_report": message,
            "errors": [message],
            "last_error": message,
            "is_complete": False,
            "status": "failed",
        }

    if (
        profile is not None
        and profile.blocked_tools is not None
        and tool_name in profile.blocked_tools
    ):
        message = f"工具被 Agent Profile 禁止：{tool_name}"

        return {
            "pending_tool_calls": [],
            "final_report": message,
            "errors": [message],
            "last_error": message,
            "is_complete": False,
            "status": "failed",
        }

    if (
        tool_name == "rag_search"
        and not _profile_allows_rag_search(profile)
    ):
        message = f"工具未启用：{tool_name}"

        return {
            "pending_tool_calls": [],
            "final_report": message,
            "errors": [message],
            "last_error": message,
            "is_complete": False,
            "status": "failed",
        }

    if (
        profile is not None
        and profile.deduplicate_tool_calls is True
        and _has_prior_tool_call(
            state,
            tool_name,
            arguments,
        )
    ):
        message = f"检测到重复工具调用：{tool_name}"

        return {
            "pending_tool_calls": [],
            "final_report": message,
            "errors": [message],
            "last_error": message,
            "is_complete": False,
            "status": "failed",
        }

    if (
        _tool_requires_approval(tool, profile)
        and not state.get("tool_approved", False)
    ):
        allowed_tool_names = sorted(_agent_tool_candidate_names(state))
        if not allowed_tool_names:
            # Older checkpoints do not contain the candidate list. Keep their
            # approval editable only for the tool already selected.
            allowed_tool_names = [tool_name]

        approval = nodes_attr("interrupt", interrupt)(
            {
                "type": "tool_approval",
                "tool_name": tool_name,
                "arguments": arguments,
                "message": f"是否批准执行工具：{tool_name}?",
                "allowed_decisions": ["approve", "edit", "reject"],
                "allowed_tools": allowed_tool_names,
            }
        )

        decision_type = "approve" if approval is True or approval == "approve" else ""
        if isinstance(approval, Mapping):
            if approval.get("approved") is True:
                decision_type = (
                    "edit"
                    if "edited_action" in approval
                    else "approve"
                )
            else:
                decision_type = str(
                    approval.get("type") or approval.get("action") or ""
                ).strip().lower()

        if decision_type == "reject" or approval is False or approval == "reject":
            message = f"工具调用未获批准：{tool_name}"
            if isinstance(approval, Mapping) and approval.get("message"):
                message = str(approval["message"]).strip() or message

            return {
                "pending_tool_calls": [],
                "final_report": message,
                "is_complete": False,
                "status": "cancelled",
            }

        if decision_type == "edit":
            edited_action = (
                approval.get("edited_action")
                if isinstance(approval, Mapping)
                else None
            )
            if not isinstance(edited_action, Mapping):
                message = "编辑审批缺少 edited_action 对象。"
                return {
                    "pending_tool_calls": [],
                    "final_report": message,
                    "errors": [message],
                    "last_error": message,
                    "is_complete": False,
                    "status": "failed",
                }

            edited_tool_name = str(edited_action.get("name") or "").strip()
            edited_arguments = edited_action.get("args")
            if not edited_tool_name or not isinstance(edited_arguments, Mapping):
                message = "编辑后的工具调用必须包含工具名称和 JSON 对象参数。"
                return {
                    "pending_tool_calls": [],
                    "final_report": message,
                    "errors": [message],
                    "last_error": message,
                    "is_complete": False,
                    "status": "failed",
                }

            allowed_candidates = _agent_tool_candidate_names(state)
            if not allowed_candidates:
                allowed_candidates = {tool_name}
            if edited_tool_name not in allowed_candidates:
                message = f"编辑后的工具未进入本轮候选集：{edited_tool_name}"
                return {
                    "pending_tool_calls": [],
                    "final_report": message,
                    "errors": [message],
                    "last_error": message,
                    "is_complete": False,
                    "status": "failed",
                }

            try:
                edited_tool = registry.get(edited_tool_name)
                edited_tool.validate_arguments(dict(edited_arguments))
            except (KeyError, TypeError, ValueError) as exc:
                message = str(exc)
                return {
                    "pending_tool_calls": [],
                    "final_report": message,
                    "errors": [message],
                    "last_error": message,
                    "is_complete": False,
                    "status": "failed",
                }

            effective_enabled_tools = state.get("enabled_tools") or {}
            if isinstance(effective_enabled_tools, Mapping) and not effective_enabled_tools.get(
                edited_tool_name, True
            ):
                message = f"工具未启用：{edited_tool_name}"
                return {
                    "pending_tool_calls": [],
                    "final_report": message,
                    "errors": [message],
                    "last_error": message,
                    "is_complete": False,
                    "status": "failed",
                }

            if (
                profile is not None
                and profile.enabled_tools is not None
                and edited_tool_name not in profile.enabled_tools
            ):
                message = f"工具未启用：{edited_tool_name}"
                return {
                    "pending_tool_calls": [],
                    "final_report": message,
                    "errors": [message],
                    "last_error": message,
                    "is_complete": False,
                    "status": "failed",
                }
            if (
                profile is not None
                and profile.blocked_tools is not None
                and edited_tool_name in profile.blocked_tools
            ):
                message = f"工具被 Agent Profile 禁止：{edited_tool_name}"
                return {
                    "pending_tool_calls": [],
                    "final_report": message,
                    "errors": [message],
                    "last_error": message,
                    "is_complete": False,
                    "status": "failed",
                }
            if edited_tool_name == "rag_search" and not _profile_allows_rag_search(profile):
                message = f"工具未启用：{edited_tool_name}"
                return {
                    "pending_tool_calls": [],
                    "final_report": message,
                    "errors": [message],
                    "last_error": message,
                    "is_complete": False,
                    "status": "failed",
                }
            if (
                profile is not None
                and profile.deduplicate_tool_calls is True
                and _has_prior_tool_call(state, edited_tool_name, dict(edited_arguments))
            ):
                message = f"检测到重复工具调用：{edited_tool_name}"
                return {
                    "pending_tool_calls": [],
                    "final_report": message,
                    "errors": [message],
                    "last_error": message,
                    "is_complete": False,
                    "status": "failed",
                }

            tool_name = edited_tool_name
            arguments = dict(edited_arguments)
            tool = edited_tool
            pending_call = {
                **pending_call,
                "tool_name": tool_name,
                "arguments": arguments,
            }
        elif decision_type != "approve":
            message = "无法识别的工具审批决定。"
            return {
                "pending_tool_calls": [],
                "final_report": message,
                "errors": [message],
                "last_error": message,
                "is_complete": False,
                "status": "failed",
            }

    # ===== 新增：解析工具结果长度上限 =====
    configured_tool_result_limit = (
        profile.max_tool_result_chars
        if (
            profile is not None
            and profile.max_tool_result_chars is not None
        )
        else None
    )

    if (
        profile is not None
        and profile.cache_tool_results is True
    ):
        cached_call = _get_cached_tool_results(
            state,
            tool_name,
            arguments,
        )

        if cached_call is not None:
            # ===== 修改：对缓存结果重新施加长度限制 =====
            cached_result = _limit_tool_result(
                cached_call["result"],
                configured_tool_result_limit,
            )

            cached_call = {
                **cached_call,
                "result": cached_result,
            }

            output = str(
                cached_result.get("output", "")
            ).strip()

            if not output:
                output = "（缓存结果没有标准输出）"

            report = (
                f"工具「{tool_name}」复用缓存结果 ：\n"
                f"{output}"
            )

            nodes_attr("_emit_tool_stream_event", _emit_tool_stream_event)(
                config,
                "tool_result",
                {
                    "tool": tool.name,
                    "result": cached_result,
                    "success": True,
                    "cached": True,
                    "attempt": 1,
                    "call_count": tool_call_count + 1,
                    "duration_ms": 0.0,
                },
            )

            cache_event = _make_tool_event(
                "tool_cache_hit",
                tool_name=tool_name,
                call_count=tool_call_count + 1,
                attempt=1,
                duration_ms=0.0,
            )

            return {
                "pending_tool_calls": pending_calls[1:],
                "tool_results": [
                    cached_call
                ],
                "tool_events": [cache_event],
                "tool_call_count": tool_call_count + 1,
                "final_report": report,
                "draft_report": report,
                "messages": [
                    AIMessage(content=report)
                ],
                "is_complete": False,
                "status": "running",
            }

    if profile is not None and profile.tool_retry_limit is not None:
        configured_tool_retry_limit = profile.tool_retry_limit
    elif bool(getattr(settings, "tool_retry", True)):
        try:
            configured_tool_retry_limit = max(
                int(getattr(settings, "tool_retry_max_attempts", 3)) - 1,
                0,
            )
        except (TypeError, ValueError):
            configured_tool_retry_limit = 2
    else:
        configured_tool_retry_limit = 0

    retry_limit = max(
        int(configured_tool_retry_limit),
        0,
    )


    nodes_attr("_emit_tool_stream_event", _emit_tool_stream_event)(
        config,
        "tool_start",
        {
            "tool": tool_name,
            "args": arguments,
            "call_count": tool_call_count + 1,
            "attempt": 1,
        },
    )



    retry_count = 0
    attempt = 1
    execution_events = [
        _make_tool_event(
            "tool_started",
            tool_name=tool_name,
            call_count=tool_call_count + 1,
            attempt=attempt,
        )
    ]

    while True:
        attempt_started_at = time.perf_counter()

        try:
            tool_result = registry.invoke(
                tool_name,
                arguments,
            )
            break

        except Exception as exc:
            error_text = str(exc)

            if retry_count >= retry_limit:
                execution_events.append(
                    _make_tool_event(
                        "tool_failed",
                        tool_name=tool_name,
                        call_count=tool_call_count + 1,
                        attempt=attempt,
                        error=error_text,
                        duration_ms=(
                            time.perf_counter() - attempt_started_at
                        ) * 1000,
                    )
                )

                nodes_attr("_emit_tool_stream_event", _emit_tool_stream_event)(
                    config,
                    "tool_error",
                    {
                        "tool": tool.name,
                        "error": error_text,
                        "attempt": attempt,
                        "call_count": tool_call_count + 1,
                    },
                )

                message = (
                    f"工具「{tool_name}」执行失败，"
                    f"已重试 {retry_count} 次：{error_text}"
                )

                return {
                    "pending_tool_calls": [],
                    "tool_results": [
                        {
                            **pending_call,
                            # ===== 修改：对执行失败结果施加长度限制 =====
                            "result": _limit_tool_result(
                                {
                                    "error": str(exc),
                                },
                                configured_tool_result_limit,
                            ),
                        }
                    ],
                    "tool_events": execution_events,
                    "tool_call_count": tool_call_count + 1,
                    "final_report": message,
                    "errors": [message],
                    "last_error": message,
                    "is_complete": False,
                    "status": "failed",
                }

            execution_events.append(
                _make_tool_event(
                    "tool_retry",
                    tool_name=tool_name,
                    call_count=tool_call_count + 1,
                    attempt=attempt,
                    error=error_text,
                    duration_ms=(
                        time.perf_counter() - attempt_started_at
                    ) * 1000,
                )
            )

            nodes_attr("_emit_tool_stream_event", _emit_tool_stream_event)(
                config,
                "tool_progress",
                {
                    "tool": tool.name,
                    "status": "retrying",
                    "attempt": attempt,
                    "call_count": tool_call_count + 1,
                    "error": error_text,
                },
            )

            retry_count += 1
            attempt += 1
            try:
                initial_delay = max(
                    float(getattr(settings, "tool_retry_initial_delay", 1.0)),
                    0.0,
                )
                backoff_factor = max(
                    float(getattr(settings, "tool_retry_backoff", 1.5)),
                    0.0,
                )
                max_delay = max(
                    float(getattr(settings, "tool_retry_max_delay", 60.0)),
                    0.0,
                )
            except (TypeError, ValueError):
                initial_delay, backoff_factor, max_delay = 1.0, 1.5, 60.0
            retry_delay = min(
                initial_delay * max(backoff_factor, 1.0) ** (retry_count - 1),
                max_delay,
            )
            if bool(getattr(settings, "tool_retry_jitter", True)):
                retry_delay = random.uniform(
                    retry_delay * 0.75,
                    retry_delay * 1.25,
                )
            if retry_delay > 0:
                time.sleep(retry_delay)

    if not isinstance(tool_result, dict):
        tool_result = {
            "output": tool_result,
            "error": "",
        }

    # ===== 新增：对成功执行结果施加长度限制 =====
    tool_result = _limit_tool_result(
        tool_result,
        configured_tool_result_limit,
    )

    result_error = str(
        tool_result.get("error", "")
    ).strip()

    execution_events.append(
        _make_tool_event(
            "tool_failed" if result_error else "tool_completed",
            tool_name=tool_name,
            call_count=tool_call_count + 1,
            attempt=attempt,
            error=result_error,
            duration_ms=(
                time.perf_counter() - attempt_started_at
            ) * 1000,
        )
    )

    duration_ms = (
        time.perf_counter() - attempt_started_at
    ) * 1000

    if result_error:
        nodes_attr("_emit_tool_stream_event", _emit_tool_stream_event)(
            config,
            "tool_error",
            {
                "tool": tool.name,
                "error": result_error,
                "result": tool_result,
                "attempt": attempt,
                "call_count": tool_call_count + 1,
                "duration_ms": duration_ms,
            },
        )

    else:
        nodes_attr("_emit_tool_stream_event", _emit_tool_stream_event)(
            config,
            "tool_result",
            {
                "tool": tool.name,
                "result": tool_result,
                "success": True,
                "attempt": attempt,
                "call_count": tool_call_count + 1,
                "duration_ms": duration_ms,
            },
        )

    if isinstance(tool_result, dict):
        result_error = str(tool_result.get("error", "")).strip()

        output = str(tool_result.get("output", "")).strip()

        if not output:
            output = "（工具没有产生标准输出）"

        report = (
            f"工具「{tool_name}」执行结果：\n"
            f"{output}"
        )

        if result_error:
            report += (
                "\n\n错误信息："
                f"{result_error}"
            )

        else:
            # ===== 修改：统一使用 output，而不是整个 tool_result =====
            report = (
                f"工具「{tool_name}」执行结果：\n"
                f"{output}"
            )

        result_state: Dict[str, Any] = {
            "pending_tool_calls": pending_calls[1:],
            "tool_results": [
                {
                    **pending_call,
                    "result": tool_result,
                }
            ],
            "tool_events": execution_events,
            "tool_call_count": tool_call_count + 1,
            "final_report": report,
            "draft_report": report,
            "messages": [
                AIMessage(content=report)
            ],
            "is_complete": False,
            "status": "failed" if result_error else "running",
        }

        if result_error:
            result_state.update(
                {
                    "errors": [result_error],
                    "last_error": result_error,
                }
            )

        logger.info(
            "[agent_tool_node] tool=%s call_count=%d has_error=%s",
            tool_name,
            tool_call_count + 1,
            bool(result_error),
        )

        return result_state
