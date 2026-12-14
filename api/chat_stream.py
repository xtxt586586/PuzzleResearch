from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
import json
from typing import Any
from urllib.parse import unquote

from fastapi import Request

from agent.core.events import RuntimeEvent
from api.deps import main_attr
from common.cancellation import TaskStatus
from common.sse import iter_abort_on_disconnect, iter_with_sse_keepalive
from common.tracing import SpanKind, SpanStatus


_FINAL_RESPONSE_NODES = frozenset(
    {
        "direct_answer",
        "writer",
        "deep_writer",
        "agent_fast_path",
        "finalize",
    }
)


_INTERNAL_RESPONSE_NODES = frozenset(
    {
        "router",
        "web_plan",
        "deep_plan",
        "deep_followup",
        "agent_plan",
        "evaluator",
        "revise",
    }
)


def _runtime_event_node(event: RuntimeEvent) -> str:
    """从 LangGraph 事件中解析实际图节点名称。"""

    metadata = event.metadata

    if isinstance(metadata, Mapping):
        for key in (
            "langgraph_node",
            "graph_node",
            "node",
        ):
            value = metadata.get(key)

            if value is not None and str(value).strip():
                return str(value).strip()

    if event.name in (
        _FINAL_RESPONSE_NODES
        | _INTERNAL_RESPONSE_NODES
    ):
        return event.name

    return ""


def _friendly_runtime_error(error: Any) -> str:
    """将模型服务异常转换为可以直接展示给用户的提示。"""

    if isinstance(error, Mapping):
        nested_error = error.get("error")

        if isinstance(nested_error, Mapping):
            message = nested_error.get("message")

            if message:
                return _friendly_runtime_error(message)

        message = error.get("message")

        if message:
            return _friendly_runtime_error(message)

    text = str(error).strip()
    normalized = text.lower()

    if (
        "insufficient balance" in normalized
        or "insufficient_balance" in normalized
    ):
        return "模型服务余额不足，请更换模型或补充 API Key。"

    if (
        "invalid_api_key" in normalized
        or "incorrect api key" in normalized
    ):
        return "模型 API Key 无效，请检查环境变量配置。"

    if "rate limit" in normalized or "too many requests" in normalized:
        return "模型服务请求过于频繁，请稍后重试。"

    return text or "研究任务执行失败。"


def _safe_generated_artifact(item: Mapping[str, Any]) -> bool:
    artifact_type = str(item.get("type") or "").strip().lower()
    url = str(item.get("url") or "").strip()
    if artifact_type not in {"report", "file", "chart", "code", "image", "text"}:
        return False
    if artifact_type == "chart" and url.startswith("data:image/svg+xml;base64,"):
        return True
    decoded_url = unquote(url)
    return (
        url.startswith("/api/sessions/")
        and "/workspace/files/" in url
        and ".." not in decoded_url
        and "\\" not in decoded_url
        and ":" not in url
        and not any(character.isspace() for character in url)
    )


def _usage_tokens(event_data: Any) -> tuple[int, int]:
    if not isinstance(event_data, Mapping):
        return 0, 0
    candidates = [event_data]
    for key in ("output", "response_metadata", "usage_metadata", "usage"):
        value = event_data.get(key)
        if isinstance(value, Mapping):
            candidates.append(value)
    input_tokens = output_tokens = 0
    for item in candidates:
        input_tokens = max(input_tokens, int(item.get("input_tokens", item.get("prompt_tokens", 0)) or 0))
        output_tokens = max(output_tokens, int(item.get("output_tokens", item.get("completion_tokens", 0)) or 0))
        usage = item.get("usage_metadata")
        if isinstance(usage, Mapping):
            input_tokens = max(input_tokens, int(usage.get("input_tokens", 0) or 0))
            output_tokens = max(output_tokens, int(usage.get("output_tokens", 0) or 0))
    return input_tokens, output_tokens


def _runtime_event_to_legacy_events(
    event: RuntimeEvent,
) -> list[dict[str, Any]]:
    event_data = event.data

    if isinstance(event_data, Mapping):
        data = dict(event_data)

    else:
        data = {"value": event_data}

    if event.event == "on_chain_start":
        node = _runtime_event_node(event) or event.name
        agent_roles = {
            "coordinator": ("协调器", "正在评估研究进展并分配下一阶段任务…"),
            "web_plan": ("规划代理", "正在规划网页研究步骤…"),
            "deep_plan": ("规划代理", "正在拆解深度研究问题…"),
            "deep_followup": ("规划代理", "正在根据研究缺口规划补充查询…"),
            "agent_plan": ("规划代理", "正在规划工具调用…"),
            "agent_fast_path": ("研究代理", "正在快速核验问题并整理来源…"),
            "search": ("研究代理", "正在执行网页搜索…"),
            "deep_search": ("研究代理", "正在执行深度研究搜索…"),
            "deep_tree_search": ("研究代理", "正在并行探索研究分支…"),
            "writer": ("报告代理", "正在综合搜索证据并撰写结果…"),
            "deep_writer": ("报告代理", "正在综合多来源证据并撰写报告…"),
            "evaluator": ("评估代理", "正在评估报告质量、证据和引用…"),
            "revise": ("修订代理", "正在依据评估结果修订报告…"),
        }
        role, role_status = agent_roles.get(node, ("", ""))

        if node in {
            "web_plan",
            "deep_plan",
            "deep_followup",
            "agent_plan",
        }:
            return [
                {
                    "type": "planner_output",
                    "data": {
                        "text": (
                            role_status
                            or (
                                "正在规划工具调用…"
                                if node == "agent_plan"
                                else "正在规划研究步骤…"
                            )
                        ),
                        "node": node,
                        "agent_role": role or "规划代理",
                    },
                }
            ]

        if node in {"search", "deep_search"}:
            query = ""

            if isinstance(data.get("input"), Mapping):
                query = str(
                    data["input"].get("query", "")
                ).strip()

            if not query:
                query = str(data.get("query", "")).strip()

            return [
                {
                    "type": "search",
                    "data": {
                        "query": query,
                        "node": node,
                        "search_mode": (
                            "deep"
                            if node == "deep_search"
                            else "web"
                        ),
                        "agent_role": role or "研究代理",
                    },
                }
            ]

        if node in {"writer", "deep_writer"}:
            return [
                {
                    "type": "status",
                    "data": {
                        "text": role_status or "正在撰写研究结果…",
                        "node": node,
                        "agent_role": role or "报告代理",
                    },
                }
            ]

        if role_status:
            return [
                {
                    "type": "status",
                    "data": {
                        "text": role_status,
                        "node": node,
                        "agent_role": role,
                    },
                }
            ]

        return [
            {
                "type": "status",
                "data": {
                    "text": (
                        f"开始执行：{event.name or 'agent'}"
                    ),
                    "node": event.name,
                },
            }
        ]

    if event.event == "on_chain_error":
        return [
            {
                "type": "error",
                "data": {
                    "message": str(
                        _friendly_runtime_error(
                            data.get(
                                "error",
                                "chain execution failed",
                            )
                        )
                    ),
                    "node": event.name,
                },
            }
        ]

    if event.event == "on_tool_start":
        return [
            {
                "type": "tool_start",
                "data": {
                    **data,
                    "tool_name": event.name,
                },
            }
        ]

    if event.event == "on_tool_end":
        return [
            {
                "type": "tool_end",
                "data": {
                    **data,
                    "tool_name": event.name,
                },
            }
        ]

    if event.event == "on_tool_error":
        return [
            {
                "type": "tool_error",
                "data": {
                    **data,
                    "tool_name": event.name,
                },
            }
        ]

    if event.event == "on_chat_model_stream":
        chunk = data.get("chunk")
        content = getattr(chunk, "content", None)

        if content is None and isinstance(chunk, Mapping):
            content = chunk.get("content")

        if content:
            node = _runtime_event_node(event)
            event_type = (
                "text"
                if node in _FINAL_RESPONSE_NODES
                else "thinking"
            )

            return [
                {
                    "type": event_type,
                    "data": {
                        "content": str(content),
                        "node": node or event.name,
                        "source_event": event.event,
                    },
                }
            ]

    if event.event == "on_chain_end":
        output = data.get("output", data)

        if not isinstance(output, Mapping):
            return []

        converted: list[dict[str, Any]] = []
        terminal_status = str(
            output.get("status", "")
        ).strip().lower()

        if terminal_status == "failed":
            error_message = (
                output.get("last_error")
                or output.get("error")
                or output.get("final_report")
                or "研究任务执行失败。"
            )

            failed_events = [
                {
                    "type": "tool",
                    "data": dict(tool_event),
                }
                for tool_event in output.get("tool_events", [])
                if isinstance(tool_event, Mapping)
            ]
            failed_events.append(
                {
                    "type": "error",
                    "data": {
                        "message": _friendly_runtime_error(
                            error_message
                        ),
                        "node": event.name,
                    },
                }
            )
            return failed_events

        if terminal_status == "cancelled":
            return [
                {
                    "type": "cancelled",
                    "data": {
                        "message": str(
                            output.get(
                                "final_report",
                                "任务已取消",
                            )
                        ),
                        "node": event.name,
                    },
                }
            ]

        artifacts = output.get(
            "deepsearch_artifacts",
            {},
        )

        if not isinstance(artifacts, Mapping):
            artifacts = {}

        raw_tree = (
            output.get("research_tree")
            or artifacts.get("research_tree")
        )

        raw_quality = (
            output.get("quality_summary")
            or artifacts.get("quality_summary")
            or {}
        )

        research_tree = (
            dict(raw_tree)
            if isinstance(raw_tree, Mapping)
            else {}
        )

        quality_summary = (
            dict(raw_quality)
            if isinstance(raw_quality, Mapping)
            else {}
        )

        node = _runtime_event_node(event) or event.name

        raw_plan = output.get("research_plan")
        if isinstance(raw_plan, list) and raw_plan:
            queries = [
                str(item).strip()
                for item in raw_plan
                if str(item).strip()
            ]

            if queries:
                plan_data: dict[str, Any] = {
                    "queries": queries,
                    "node": node,
                }

                artifacts = output.get(
                    "deepsearch_artifacts",
                    {},
                )
                if isinstance(artifacts, Mapping):
                    reasoning = str(
                        artifacts.get("reasoning", "")
                    ).strip()
                    if reasoning:
                        plan_data["reasoning"] = reasoning

                converted.append(
                    {
                        "type": "research_plan",
                        "data": plan_data,
                    }
                )

        pending_tool_calls = output.get(
            "pending_tool_calls"
        )
        if (
            node == "agent_plan"
            and isinstance(pending_tool_calls, list)
            and pending_tool_calls
        ):
            converted.append(
                {
                    "type": "agent_plan",
                    "data": {
                        "pending_tool_calls": pending_tool_calls,
                        "node": node,
                    },
                }
            )

        if research_tree:
            converted.append(
                {
                    "type": "research_tree_update",
                    "data": {
                        "tree": research_tree,
                        "quality": quality_summary,
                        "node": event.name,
                    },
                }
            )

        if quality_summary:
            converted.append(
                {
                    "type": "quality_update",
                    "data": {
                        "stage": event.name
                        or "research",
                        **quality_summary,
                    },
                }
            )

        for tool_event in output.get(
            "tool_events",
            [],
        ):
            if isinstance(tool_event, Mapping):
                converted.append(
                    {
                        "type": "tool",
                        "data": dict(tool_event),
                    }
                )

        sources = output.get("sources")

        if sources:
            converted.append(
                {
                    "type": "sources",
                    "data": {
                        "sources": sources,
                    },
                }
            )

        final_report = (
            output.get("final_report")
            or output.get("draft_report")
        )

        if final_report:
            completion_data: dict[str, Any] = {
                "content": str(final_report),
            }
            generated_artifacts = artifacts.get("generated_artifacts")
            if isinstance(generated_artifacts, list):
                valid_artifacts = [
                    dict(item)
                    for item in generated_artifacts
                    if isinstance(item, Mapping)
                    and _safe_generated_artifact(item)
                ]
                if valid_artifacts:
                    completion_data["artifacts"] = valid_artifacts
            converted.append(
                {
                    "type": "completion",
                    "data": completion_data,
                }
            )

        return converted

    return []


def _stable_tool_event_key(
    value: Mapping[str, Any],
) -> str:
    return json.dumps(
        dict(value),
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )


def _should_publish_tool_event(
    event_data: Mapping[str, Any],
    prior_counts: dict[str, int],
    emitted_keys: set[str],
) -> bool:
    """只发布当前聊天轮次新增的工具事件。"""

    key = _stable_tool_event_key(event_data)
    prior_count = prior_counts.get(key, 0)

    if prior_count > 0:
        if prior_count == 1:
            prior_counts.pop(key, None)
        else:
            prior_counts[key] = prior_count - 1
        return False

    if key in emitted_keys:
        return False

    emitted_keys.add(key)
    return True


def _format_legacy_event(
    payload: dict[str, Any]
) -> str:
    return (
        "0:"
        + json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n"
    )


def _format_sse_event(
    *,
    event: str,
    data: Any,
    event_id: int,
) -> str:
    payload = {
        "type": event,
        "data": data,
    }

    return (
        f"id: {event_id}\n"
        f"event: {event}\n"
        "data: "
        + json.dumps(
            payload,
            ensure_ascii=False,
        )
        + "\n\n"
    )


async def _iter_chat_events(
    *,
    user_input: str,
    history: list[Any],
    conversation_history: list[dict[str, str]] | None = None,
    thread_id: str,
    config: dict[str, Any]
) -> AsyncIterator[dict[str, Any]]:
    configurable = (
        config.get("configurable", {})
        if isinstance(config, Mapping)
        else {}
    )

    suppress_trigger_events = bool(
        configurable.get(
            "suppress_trigger_events",
            False,
        )
    )

    trigger_user_id = str(
        configurable.get(
            "user_id",
            "anonymous",
        )
        or "anonymous"
    )

    trigger_agent_id = str(
        configurable.get(
            "agent_id",
            "default",
        )
        or "default"
    )

    trace_scope = main_attr("trace_request")(
        thread_id,
    )
    trace_context = trace_scope.__enter__()
    trace_root_closed = False
    active_model_spans: dict[str, Any] = {}

    if trace_context is not None:
        trace_context.start_span(
            "agent_run",
            SpanKind.NODE,
            model=str(
                configurable.get("model", "")
            ),
        )

    current_task = asyncio.current_task()

    if current_task is not None:
        main_attr("_active_chat_tasks")[thread_id] = current_task

    cancel_token = await main_attr("cancellation_manager").create_token(
        thread_id,
        metadata={
            "user_id": str(
                configurable.get("user_id")
                or main_attr("_thread_owners").get(
                    thread_id,
                    "anonymous",
                )
            ),
            "model": str(
                configurable.get("model", "")
            ),
        },
    )

    cancel_token.mark_running()

    raw_search_mode = configurable.get(
        "search_mode",
    )

    if isinstance(raw_search_mode, Mapping):
        run_route = str(
            raw_search_mode.get("mode", "")
        )
    else:
        run_route = ""

    run_metrics = main_attr("metrics_registry").start(
        thread_id,
        model=str(
            configurable.get("model", "")
        ),
        route=run_route,
    )

    event_emitter = await main_attr("get_emitter")(thread_id)

    prior_tool_event_counts: dict[str, int] = {}
    prior_conversation_history: list[dict[str, str]] = []

    try:
        prior_snapshot = await main_attr("chat_runtime").aget_state(
            thread_id=thread_id,
            config=config,
        )

        if isinstance(prior_snapshot, Mapping):
            prior_values = (
                prior_snapshot.get("values")
                or prior_snapshot.get("state")
                or {}
            )
        else:
            prior_values = getattr(
                prior_snapshot,
                "values",
                {},
            ) or {}

        prior_tool_events = (
            prior_values.get("tool_events", [])
            if isinstance(prior_values, Mapping)
            else []
        )
        raw_prior_conversation = (
            prior_values.get("conversation_history", [])
            if isinstance(prior_values, Mapping)
            else []
        )

        if isinstance(raw_prior_conversation, list):
            prior_conversation_history = [
                dict(message)
                for message in raw_prior_conversation
                if isinstance(message, Mapping)
                and message.get("role") in {"user", "assistant"}
                and isinstance(message.get("content"), str)
            ]

        if isinstance(prior_tool_events, list):
            for item in prior_tool_events:
                if not isinstance(item, Mapping):
                    continue

                key = _stable_tool_event_key(item)
                prior_tool_event_counts[key] = (
                    prior_tool_event_counts.get(key, 0) + 1
                )
    except Exception:
        # 新线程可能还没有检查点，不能阻塞聊天流。
        prior_tool_event_counts = {}

    if conversation_history is not None:
        conversation_history = main_attr("_merge_conversation_history")(
            prior_conversation_history,
            conversation_history,
        )

    emitted_tool_event_keys: set[str] = set()

    async def publish_event(
        payload: Mapping[str, Any],
    ) -> None:
        try:
            raw_data = payload.get("data", {})

            if isinstance(raw_data, Mapping):
                event_data = dict(raw_data)
            else:
                event_data = {
                    "value": raw_data,
                }

            payload_type = str(
                payload.get(
                    "type",
                    "message",
                )
            )

            await event_emitter.emit(
                payload_type,
                event_data,
            )

            if not suppress_trigger_events:
                await main_attr("_emit_chat_trigger_event")(
                    payload_type,
                    event_data,
                    thread_id=thread_id,
                    user_id=trigger_user_id,
                    agent_id=trigger_agent_id,
                )

        except Exception:
            pass

    emitted_completion: str | None = None
    emitted_observability: set[str] = set()

    try:
        status_payload = {
            "type": "status",
            "data": {
                "text": "开始处理请求...",
                "thread_id": thread_id,
            },
        }

        await publish_event(status_payload)
        yield status_payload

        async for runtime_event in (
            main_attr("chat_runtime").astream_runtime_events(
                user_input,
                messages=await main_attr("_with_chat_memory_async")(
                    history,
                    trigger_user_id,
                    user_input,
                ),
                conversation_history=conversation_history,
                config=config,
            )
        ):
            if not isinstance(runtime_event, RuntimeEvent):
                runtime_event = RuntimeEvent.from_raw(
                    runtime_event
                )

            run_metrics.mark_event(
                runtime_event.event,
                runtime_event.name,
                runtime_event.data,
                runtime_event.run_id,
            )

            if trace_context is not None:
                event_name = (
                    runtime_event.name
                    or runtime_event.event
                )

                event_data = runtime_event.data
                event_name = runtime_event.name or runtime_event.event
                event_run_id = str(runtime_event.run_id or "")

                if runtime_event.event in {"on_chat_model_start", "on_llm_start"}:
                    span = trace_context.start_span(
                        event_name,
                        SpanKind.LLM_CALL,
                        model=str(configurable.get("model", "")),
                        attributes={"event": runtime_event.event, "run_id": event_run_id},
                    )
                    active_model_spans[event_run_id] = span
                elif runtime_event.event in {"on_chat_model_end", "on_llm_end"}:
                    span = active_model_spans.pop(event_run_id, None)
                    if span is not None:
                        input_tokens, output_tokens = _usage_tokens(event_data)
                        span.set_tokens(input_tokens, output_tokens)
                        trace_context.finish_span(span)
                elif runtime_event.event in {"on_chat_model_stream", "on_llm_stream"}:
                    # A stream event is a chunk of an already-counted model
                    # call, not a new LLM invocation.
                    pass
                elif runtime_event.event in {"on_chat_model_error", "on_llm_error"}:
                    span = active_model_spans.pop(event_run_id, None)
                    if span is not None:
                        trace_context.finish_span(span, SpanStatus.ERROR, str(event_data))
                elif runtime_event.event == "on_tool_start":
                    span_kind = SpanKind.TOOL_CALL
                elif "chain" in runtime_event.event:
                    span_kind = SpanKind.NODE
                else:
                    span_kind = SpanKind.CUSTOM
                if runtime_event.event not in {
                    "on_chat_model_start", "on_llm_start",
                    "on_chat_model_end", "on_llm_end",
                    "on_chat_model_stream", "on_llm_stream",
                    "on_chat_model_error", "on_llm_error",
                }:
                    span = trace_context.start_span(
                        event_name,
                        span_kind,
                        model=str(configurable.get("model", "")),
                        attributes={"event": runtime_event.event},
                    )
                    if runtime_event.event.endswith("_error"):
                        trace_context.end_span(SpanStatus.ERROR, str(event_data))
                    else:
                        trace_context.end_span()

            for payload in _runtime_event_to_legacy_events(
                runtime_event
            ):
                payload_type = str(
                    payload.get("type", "")
                )

                if payload_type == "tool":
                    raw_tool_data = payload.get(
                        "data",
                        {},
                    )

                    if not isinstance(raw_tool_data, Mapping):
                        raw_tool_data = {
                            "value": raw_tool_data,
                        }

                    if not _should_publish_tool_event(
                        raw_tool_data,
                        prior_tool_event_counts,
                        emitted_tool_event_keys,
                    ):
                        continue

                if payload_type in {
                    "research_tree_update",
                    "quality_update",
                }:
                    payload_data = payload.get(
                        "data",
                        {},
                    )

                    if not isinstance(
                        payload_data,
                        Mapping,
                    ):
                        payload_data = {
                            "value": payload_data,
                        }

                    payload_data = {
                        **dict(payload_data),
                        "thread_id": thread_id,
                    }

                    payload = {
                        **payload,
                        "data": payload_data,
                    }

                    signature = json.dumps(
                        {
                            "type": payload_type,
                            "data": payload_data,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                        default=str,
                    )

                    if signature in emitted_observability:
                        continue

                    emitted_observability.add(
                        signature
                    )

                if payload["type"] == "completion":
                    run_metrics.mark_first_token()
                    content = str(
                        payload["data"].get(
                            "content",
                            ""
                        )
                    )

                    if (
                        content
                        and content == emitted_completion
                    ):
                        continue

                    emitted_completion = content

                elif payload_type in {"text", "token"}:
                    payload_data = payload.get("data", {})
                    if (
                        isinstance(payload_data, Mapping)
                        and str(payload_data.get("content", "")).strip()
                    ):
                        run_metrics.mark_first_token()

                await publish_event(payload)
                yield payload

        try:
            final_snapshot = await main_attr("chat_runtime").aget_state(
                thread_id=thread_id,
                config=config,
            )
            pending_interrupts = main_attr("chat_runtime")._snap_interrupts(
                final_snapshot
            )
        except Exception:
            # In-memory/no-checkpointer deployments cannot expose resumable
            # interrupts through a persisted snapshot.
            final_snapshot = None
            pending_interrupts = []
        if isinstance(final_snapshot, Mapping):
            final_values = final_snapshot.get("values", {}) or {}
        else:
            final_values = getattr(final_snapshot, "values", {}) or {}
        if not isinstance(final_values, Mapping):
            final_values = {}
        if (
            not pending_interrupts
            and str(final_values.get("status", "")).lower() == "paused"
        ):
            pending_calls = final_values.get("pending_tool_calls", [])
            if isinstance(pending_calls, list):
                pending_interrupts = [
                    {
                        "type": "tool_approval",
                        "tool_name": str(
                            call.get("tool_name") or call.get("name") or ""
                        ),
                        "arguments": call.get("arguments", call.get("args", {})),
                        "message": "等待工具执行审批。",
                        "allowed_decisions": ["approve", "edit", "reject"],
                    }
                    for call in pending_calls
                    if isinstance(call, Mapping)
                ]
        if pending_interrupts:
            cancel_token.mark_paused()
            for interrupt_data in main_attr("_serialize_resume_interrupts")(
                pending_interrupts
            ):
                interrupt_payload = {
                    "type": "interrupt",
                    "data": (
                        dict(interrupt_data)
                        if isinstance(interrupt_data, Mapping)
                        else {"value": interrupt_data}
                    ),
                }
                await publish_event(interrupt_payload)
                yield interrupt_payload

        if conversation_history is not None and not pending_interrupts:
            await main_attr("chat_runtime").aupdate_state(
                thread_id=thread_id,
                config=config,
                values={
                    "conversation_history": main_attr("_append_assistant_message")(
                        conversation_history,
                        emitted_completion or "",
                    ),
                },
            )

        if (
            emitted_completion
            and not pending_interrupts
            and cancel_token.status != TaskStatus.PAUSED
        ):
            main_attr("_remember_chat_turn")(
                trigger_user_id,
                user_input,
                emitted_completion,
            )

        done_payload = {
            "type": "done",
            "data": {
                "thread_id": thread_id,
            },
        }

        if not pending_interrupts and cancel_token.status != TaskStatus.PAUSED:
            cancel_token.mark_completed()

        run_metrics.finish(
            cancelled=False,
        )

        if (
            trace_context is not None
            and not trace_root_closed
        ):
            trace_context.end_span()
            trace_root_closed = True

        await publish_event(done_payload)
        yield done_payload

    except asyncio.CancelledError:
        cancel_token.cancel("任务已取消")

        # A running graph can write a final checkpoint after the cancel API's
        # first state update. Persist cancellation again after graph unwinding.
        await main_attr("_persist_cancelled_thread")(thread_id)

        run_metrics.finish(
            cancelled=True,
        )

        if (
            trace_context is not None
            and not trace_root_closed
        ):
            trace_context.end_span(
                SpanStatus.CANCELLED,
                "任务已取消",
            )
            trace_root_closed = True

        cancelled_payload = {
            "type": "cancelled",
            "data": {
                "thread_id": thread_id,
                "message": "任务已取消",
            },
        }

        await publish_event(cancelled_payload)
        yield cancelled_payload

    except Exception as exc:
        cancel_token.mark_failed(str(exc))

        await main_attr("_persist_failed_thread")(
            thread_id,
            str(exc),
        )

        run_metrics.add_error(str(exc))
        run_metrics.finish(
            cancelled=False,
        )

        if (
            trace_context is not None
            and not trace_root_closed
        ):
            trace_context.end_span(
                SpanStatus.ERROR,
                str(exc),
            )
            trace_root_closed = True

        error_payload = {
            "type": "error",
            "data": {
                "thread_id": thread_id,
                "message": _friendly_runtime_error(exc),
            },
        }

        await publish_event(error_payload)
        yield error_payload

    finally:
        if (
            current_task is not None
            and main_attr("_active_chat_tasks").get(thread_id)
            is current_task
        ):
            main_attr("_active_chat_tasks").pop(
                thread_id,
                None,
            )

        main_attr("_forget_thread_owner")(thread_id)

        await main_attr("_finalize_browser_sessions")(
            thread_id,
            preserve=(cancel_token.status == TaskStatus.PAUSED),
        )

        if (
            trace_context is not None
            and not trace_root_closed
        ):
            trace_context.end_span()
            trace_root_closed = True

        trace_scope.__exit__(
            None,
            None,
            None,
        )


async def _iter_legacy_chat_stream(
    **kwargs: Any
) -> AsyncIterator[str]:
    async for payload in _iter_chat_events(**kwargs):
        yield _format_legacy_event(payload)


async def _iter_sse_chat_stream(
    **kwargs: Any
) -> AsyncIterator[str]:
    yield "retry: 2000\n\n"

    event_id = 0

    async for payload in _iter_chat_events(**kwargs):
        event_id += 1

        yield _format_sse_event(
            event=payload["type"],
            data=payload["data"],
            event_id=event_id,
        )


async def _track_sse_connection(
    source: AsyncIterator[str],
    endpoint: str,
) -> AsyncIterator[str]:
    gauge = main_attr("sse_active_connections").labels(endpoint)
    gauge.inc()
    try:
        async for chunk in source:
            yield chunk
    finally:
        gauge.dec()


def _with_sse_request_lifecycle(
    source: AsyncIterator[str],
    request: Request,
    endpoint: str,
) -> AsyncIterator[str]:
    keepalive_source = iter_with_sse_keepalive(
        source,
        interval_s=15.0,
    )
    disconnect_aware_source = iter_abort_on_disconnect(
        keepalive_source,
        is_disconnected=request.is_disconnected,
        check_interval_s=0.25,
    )
    return _track_sse_connection(
        disconnect_aware_source,
        endpoint,
    )


def _as_message_event(frame: str) -> str:
    if not frame:
        return frame

    if frame.lstrip().startswith(":"):
        return frame

    lines: list[str] = []

    for line in frame.splitlines():
        if line.startswith("event:"):
            continue

        lines.append(line)

    return "\n".join(lines).rstrip("\n") + "\n\n"
