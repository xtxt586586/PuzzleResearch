from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any
import uuid

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage, SystemMessage

from api.deps import main_attr
from api.schemas import (
    CancelRequest,
    ChatRequest,
    ChatResponse,
    GraphInterruptResumeRequest,
    InterruptResumeRequest,
    ResearchRequest,
    SupportChatRequest,
    SupportChatResponse,
    _normalize_search_mode,
)
from common.session_manager import (
    SessionManagerError,
    SessionNotFoundError,
    SessionOwnerError,
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


router = APIRouter()


@router.get(
    "/api/events/{thread_id}",
    response_model=None,
)
async def stream_thread_events(
    thread_id: str,
    request: Request,
    last_event_id: str | None = None,
) -> StreamingResponse:
    principal = main_attr("_resolve_request_principal")(request)
    main_attr("_assert_thread_owner")(thread_id, principal)

    cursor = (
        last_event_id
        or request.headers.get("last-event-id")
    )

    async def event_generator():
        async for frame in main_attr("event_stream_generator")(
            thread_id,
            timeout=300.0,
            last_event_id=cursor,
        ):
            yield main_attr("_as_message_event")(frame)

    return StreamingResponse(
        main_attr("_track_sse_connection")(
            event_generator(),
            "tool_events",
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/api/chat/cancel/{thread_id}")
async def cancel_chat(
    thread_id: str,
    request: Request,
    payload: CancelRequest | None = None,
) -> dict[str, Any]:
    principal = main_attr("_resolve_request_principal")(request)

    main_attr("_assert_thread_owner")(
        thread_id,
        principal,
    )

    reason = (
        payload.reason
        if payload is not None
        else "用户取消"
    )

    cancelled = await main_attr("_cancel_active_thread")(
        thread_id,
        reason,
    )

    if not cancelled:
        return {
            "status": "not_found",
            "thread_id": thread_id,
            "message": "任务已取消或不存在",
        }

    return {
        "status": "cancelled",
        "thread_id": thread_id,
        "reason": reason,
        "timestamp": _timestamp(),
    }


@router.post("/api/chat/cancel-all")
async def cancel_all_chats(
    request: Request,
) -> dict[str, Any]:
    principal = main_attr("_resolve_request_principal")(request)

    candidate_ids = set(
        main_attr("_active_chat_tasks")
    )
    candidate_ids.update(
        main_attr("cancellation_manager").get_active_tasks()
    )

    cancelled_count = 0

    for thread_id in candidate_ids:
        task_info = (
            main_attr("cancellation_manager")
            .get_active_tasks()
            .get(thread_id, {})
        )

        if main_attr("_active_api_key")() and not main_attr("_task_is_visible_to_principal")(
            thread_id,
            task_info,
            principal.user_id,
        ):
            continue

        cancelled = await main_attr("_cancel_active_thread")(
            thread_id,
            "批量取消任务",
        )

        if cancelled:
            cancelled_count += 1

    return {
        "status": "all_cancelled",
        "cancelled_count": cancelled_count,
        "timestamp": _timestamp(),
    }


@router.post(
    "/api/support/chat",
    response_model=SupportChatResponse,
)
async def support_chat(
    request: Request,
    payload: SupportChatRequest,
) -> SupportChatResponse:
    principal = main_attr("_resolve_request_principal")(
        request,
        payload.user_id,
    )

    user_id = principal.user_id

    try:
        memory_store = main_attr("_support_memory_store")()
        memory_enabled = bool(
            getattr(
                main_attr("settings"),
                "enable_memory",
                True,
            )
        )

        memories = []

        if memory_enabled:
            memories = memory_store.search(
                user_id,
                payload.message,
                limit=3,
            )

        system_content = (
            "你是 PuzzleResearch 的支持助手。"
            "请准确、简洁、友好地回答用户问题。"
        )

        if memories:
            memory_lines = []

            for memory in memories:
                memory_lines.append(
                    "- 用户问题："
                    + str(
                        memory.get(
                            "query",
                            "",
                        )
                    )
                )
                memory_lines.append(
                    "  历史回答："
                    + str(
                        memory.get(
                            "response",
                            "",
                        )
                    )
                )

            system_content += (
                "\n以下是该用户过去对话中的相关记忆：\n"
                + "\n".join(memory_lines)
            )

        support_messages = [
            SystemMessage(
                content=system_content,
            ),
            HumanMessage(
                content=payload.message,
            ),
        ]

        result = await main_attr("chat_runtime").ainvoke(
            payload.message,
            messages=support_messages,
            config={
                "configurable": {
                    "thread_id": user_id
                    or "support_default",
                    "user_id": user_id,
                    "agent_id": "default",
                },
            },
        )

        reply = main_attr("_support_reply_from_result")(result)

        if not reply:
            reply = "没有生成回复。"

        if memory_enabled:
            memory_store.add(
                user_id,
                payload.message,
                reply,
            )

        return SupportChatResponse(
            content=reply,
            timestamp=datetime.now(
                timezone.utc
            ).isoformat(),
        )

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc


@router.post(
    "/api/chat",
    response_model=None,
)
async def chat_api(
    payload: ChatRequest,
    request: Request,
) -> ChatResponse | StreamingResponse:
    principal = main_attr("_resolve_request_principal")(
        request,
        payload.user_id,
    )
    last_index, user_input = main_attr("_get_last_user_message")(
        payload.messages
    )
    conversation_history = main_attr("_to_conversation_history")(
        payload.messages
    )

    history = main_attr("_to_runtime_message")(
        payload.messages[:last_index]
    )

    thread_id = f"thread_{uuid.uuid4().hex}"

    agent_id = (
        payload.agent_id
        or "default"
    ).strip()
    agent_record, agent_profile = (
        main_attr("_resolve_agent_runtime")(agent_id)
    )
    requested_model = (
        payload.model.strip()
        if payload.model
        else ""
    )
    agent_model = agent_record.model.strip()
    model_override = (
        requested_model
        or agent_model
        or None
    )
    model = (
        model_override
        or main_attr("settings").primary_model
    ).strip()
    user_id = principal.user_id

    search_mode = _normalize_search_mode(
        payload.search_mode
    )

    config = main_attr("_build_chat_config")(
        thread_id=thread_id,
        model=model,
        search_mode=search_mode,
        agent_id=agent_id,
        user_id=principal.user_id,
        project_id=payload.project_id,
        images=payload.images,
        agent_profile=agent_profile,
        model_override=model_override,
        mcp_server_id=payload.mcp_server_id,
    )

    main_attr("_register_thread_owner")(
        thread_id,
        principal,
    )

    if payload.stream:
        return StreamingResponse(
            main_attr("_iter_legacy_chat_stream")(
                user_input=user_input,
                history=history,
                conversation_history=conversation_history,
                thread_id=thread_id,
                config=config,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Thread-ID": thread_id,
            },
        )

    result = None
    try:
        result = await main_attr("chat_runtime").ainvoke(
            user_input,
            messages=await main_attr("_with_chat_memory_async")(
                history,
                user_id,
                user_input,
            ),
            conversation_history=conversation_history,
            config=config,
        )

        final_report = str(
            result.get("final_report", "")
            if isinstance(result, Mapping)
            else ""
        ).strip()

        await main_attr("chat_runtime").aupdate_state(
            thread_id=thread_id,
            config=config,
            values={
                "conversation_history": main_attr("_append_assistant_message")(
                    conversation_history,
                    final_report,
                ),
            },
        )
        main_attr("_remember_chat_turn")(
            user_id,
            user_input,
            final_report,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc
    finally:
        await main_attr("_finalize_browser_sessions")(
            thread_id,
            preserve=main_attr("_result_has_pending_interrupt")(result),
        )
        main_attr("_forget_thread_owner")(thread_id)

    if not final_report:
        final_report = "没有生成回复。"

    return ChatResponse(
        id=f"msg_{uuid.uuid4().hex}",
        content=final_report,
        timestamp=datetime.now(
            timezone.utc
        ).isoformat(),
    )


@router.post("/api/chat/sse")
async def chat_sse(
    payload: ChatRequest,
    request: Request,
) -> StreamingResponse:
    principal = main_attr("_resolve_request_principal")(
        request,
        payload.user_id,
    )

    last_index, user_input = main_attr("_get_last_user_message")(
        payload.messages
    )
    conversation_history = main_attr("_to_conversation_history")(
        payload.messages
    )

    requested_thread_id = (
            payload.thread_id or ""
    ).strip()

    if requested_thread_id:
        try:
            main_attr("_session_manager_with_owner")(
                "get_session",
                requested_thread_id,
                owner_id=principal.user_id,
            )

        except SessionNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail=str(exc),
            ) from exc

        except SessionOwnerError as exc:
            raise HTTPException(
                status_code=403,
                detail=str(exc),
            ) from exc

        except SessionManagerError as exc:
            raise HTTPException(
                status_code=500,
                detail=str(exc),
            ) from exc

        thread_id = requested_thread_id

        # 已有线程由 LangGraph checkpointer 提供历史状态。
        history = []

    else:
        thread_id = f"thread_{uuid.uuid4().hex}"

        history = main_attr("_to_runtime_message")(
            payload.messages[:last_index]
        )

    agent_id = (
        payload.agent_id
        or "default"
    ).strip()
    agent_record, agent_profile = (
        main_attr("_resolve_agent_runtime")(agent_id)
    )
    requested_model = (
        payload.model.strip()
        if payload.model
        else ""
    )
    agent_model = agent_record.model.strip()
    model_override = (
        requested_model
        or agent_model
        or None
    )
    model = (
        model_override
        or main_attr("settings").primary_model
    ).strip()
    user_id = principal.user_id
    search_mode = _normalize_search_mode(
        payload.search_mode
    )
    config = main_attr("_build_chat_config")(
        thread_id=thread_id,
        model=model,
        search_mode=search_mode,
        agent_id=agent_id,
        user_id=user_id,
        project_id=payload.project_id,
        images=payload.images,
        agent_profile=agent_profile,
        model_override=model_override,
        mcp_server_id=payload.mcp_server_id,
    )

    main_attr("_register_thread_owner")(
        thread_id,
        principal,
    )

    return StreamingResponse(
        main_attr("_with_sse_request_lifecycle")(
            main_attr("_iter_sse_chat_stream")(
                user_input=user_input,
                history=history,
                conversation_history=conversation_history,
                thread_id=thread_id,
                config=config,
            ),
            request,
            "chat_sse",
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Thread-ID": thread_id,
        },
    )


@router.post("/api/research", response_model=None)
async def research_api(
    query: str,
    request: Request,
) -> StreamingResponse:
    principal = main_attr("_resolve_request_principal")(request)
    query = query.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="查询内容不能为空。",
        )

    thread_id = f"thread_{uuid.uuid4().hex}"

    agent_id = "default"

    agent_record, agent_profile = main_attr("_resolve_agent_runtime")(agent_id)

    agent_model = agent_record.model.strip()
    model_override = agent_model or None
    model = (
        model_override
        or main_attr("settings").primary_model
    ).strip()

    config = main_attr("_build_chat_config")(
        thread_id=thread_id,
        model=model,
        search_mode=_normalize_search_mode(None),
        agent_id=agent_id,
        user_id=principal.user_id,
        images=None,
        agent_profile=agent_profile,
        model_override=model_override,
    )

    main_attr("_register_thread_owner")(
        thread_id,
        principal,
    )

    return StreamingResponse(
        main_attr("_track_sse_connection")(
            main_attr("_iter_legacy_chat_stream")(
                user_input=query,
                history=[],
                thread_id=thread_id,
                config=config,
            ),
            "research_sse",
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Thread-ID": thread_id,
        },
    )


@router.post("/api/research/sse")
async def research_sse_api(
    payload: ResearchRequest,
    request: Request,
) -> StreamingResponse:
    principal = main_attr("_resolve_request_principal")(
        request,
        payload.user_id,
    )

    query = payload.query.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="查询内容不能为空。",
        )

    thread_id = f"thread_{uuid.uuid4().hex}"

    agent_id = (
        payload.agent_id
        or "default"
    ).strip()

    agent_record, agent_profile = main_attr("_resolve_agent_runtime")(agent_id)

    requested_model = (
        payload.model.strip()
        if payload.model
        else ""
    )
    agent_model = agent_record.model.strip()
    model_override = (
        requested_model
        or agent_model
        or None
    )
    model = (
        model_override
        or main_attr("settings").primary_model
    ).strip()
    user_id = principal.user_id

    search_mode = _normalize_search_mode(
        payload.search_mode
    )

    config = main_attr("_build_chat_config")(
        thread_id=thread_id,
        model=model,
        search_mode=search_mode,
        agent_id=agent_id,
        user_id=user_id,
        images=payload.images,
        agent_profile=agent_profile,
        model_override=model_override,
    )

    main_attr("_register_thread_owner")(
        thread_id,
        principal,
    )

    return StreamingResponse(
        main_attr("_with_sse_request_lifecycle")(
            main_attr("_iter_sse_chat_stream")(
                user_input=query,
                history=[],
                thread_id=thread_id,
                config=config,
            ),
            request,
            "research_sse",
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Thread-ID": thread_id,
        },
    )


def _interrupt_status_prompts(interrupts: Any) -> list[Any]:
    if interrupts is None:
        return []

    prompts: list[Any] = []
    wrapper_keys = {
        "value",
        "id",
        "ns",
        "when",
        "resumable",
        "interrupt_id",
    }

    def append_prompt(item: Any, depth: int = 0) -> None:
        if item is None or depth > 5:
            return
        if isinstance(item, Mapping):
            if (
                "value" in item
                and set(item).issubset(wrapper_keys)
                and isinstance(
                    item.get("value"),
                    (Mapping, list, tuple, set),
                )
            ):
                append_prompt(item["value"], depth + 1)
                return
            prompts.append(dict(item))
            return
        if isinstance(item, (list, tuple, set)):
            for value in item:
                append_prompt(value, depth + 1)
            return
        wrapped = getattr(item, "value", item)
        if wrapped is not item:
            append_prompt(wrapped, depth + 1)
        elif isinstance(item, (str, int, float, bool)):
            prompts.append(item)
        else:
            prompts.append(str(item))

    append_prompt(interrupts)
    return prompts


def _interrupt_status_capabilities(
    interrupts: Any,
) -> tuple[list[str], list[str]]:
    payloads = [
        item
        for item in _interrupt_status_prompts(interrupts)
        if isinstance(item, Mapping)
    ]

    actions: set[str] = set()
    tools: set[str] = set()

    def collect_strings(target: set[str], value: Any) -> None:
        values = [value] if isinstance(value, str) else value
        if not isinstance(values, (list, tuple, set)):
            return
        target.update(
            item.strip()
            for item in values
            if isinstance(item, str) and item.strip()
        )

    for payload in payloads:
        collect_strings(actions, payload.get("available_actions"))
        collect_strings(actions, payload.get("allowed_decisions"))
        collect_strings(tools, payload.get("allowed_tools"))
        collect_strings(tools, payload.get("tool_name"))

        action_requests = payload.get("action_requests")
        if isinstance(action_requests, (list, tuple, set)):
            for request_item in action_requests:
                if isinstance(request_item, Mapping):
                    collect_strings(tools, request_item.get("name"))

        review_configs = payload.get("review_configs")
        if isinstance(review_configs, (list, tuple, set)):
            for review_config in review_configs:
                if not isinstance(review_config, Mapping):
                    continue
                collect_strings(
                    actions,
                    review_config.get("allowed_decisions"),
                )
                collect_strings(tools, review_config.get("action_name"))

    if payloads and not actions:
        actions.update(("approve", "edit"))

    return sorted(actions), sorted(tools)


@router.get(
    "/api/interrupt/{thread_id}/status"
)
async def interrupt_status_api(
    thread_id: str,
    request: Request,
) -> dict[str, Any]:
    principal = main_attr("_resolve_request_principal")(request)

    try:
        state = main_attr("_session_manager_with_owner")(
            "get_state",
            thread_id,
            owner_id=principal.user_id,
        )

    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except SessionOwnerError as exc:
        raise HTTPException(
            status_code=403,
            detail=str(exc),
        ) from exc

    interrupts = state.get(
        "interrupts", [],
    )
    prompts = _interrupt_status_prompts(interrupts)
    available_actions, allowed_tools = (
        _interrupt_status_capabilities(interrupts)
    )
    first_prompt = prompts[0] if prompts else None
    checkpoint_name = None
    if isinstance(first_prompt, Mapping):
        checkpoint = first_prompt.get("checkpoint")
        if isinstance(checkpoint, str) and checkpoint.strip():
            checkpoint_name = checkpoint.strip()
        if (
            checkpoint_name is None
            and (
                first_prompt.get("type") == "tool_approval"
                or (
                    "action_requests" in first_prompt
                    and "review_configs" in first_prompt
                )
            )
        ):
            checkpoint_name = "tool_approval"

    return {
        "thread_id": thread_id,
        "is_interrupted": bool(prompts),
        "interrupt_node": "",
        "checkpoint_name": checkpoint_name,
        "checkpoint_info": {},
        "interrupts": interrupts,
        "available_actions": available_actions,
        "allowed_tools": allowed_tools,
        "prompts": prompts,
    }


@router.post("/api/interrupt/resume")
async def resume_interrupt_compat(
    request: Request,
    payload: GraphInterruptResumeRequest,
) -> dict[str, Any]:
    if main_attr("chat_checkpointer") is None:
        raise HTTPException(
            status_code=400,
            detail="Interrupts require a checkpointer",
        )

    thread_id = payload.thread_id.strip()

    if not thread_id:
        raise HTTPException(
            status_code=400,
            detail="thread_id is required",
        )

    principal = main_attr("_resolve_request_principal")(request)

    try:
        main_attr("_session_manager_with_owner")(
            "get_session",
            thread_id,
            owner_id=principal.user_id,
        )

        agent_id = (
            payload.agent_id
            or "default"
        ).strip() or "default"

        agent_record, agent_profile = (
            main_attr("_resolve_agent_runtime")(agent_id)
        )

        requested_model = (
            payload.model.strip()
            if payload.model
            else ""
        )

        agent_model = (
            agent_record.model.strip()
        )

        model_override = (
            requested_model
            or agent_model
            or None
        )

        model = (
            model_override
            or main_attr("settings").primary_model
        ).strip()

        config = main_attr("_build_chat_config")(
            thread_id=thread_id,
            model=model,
            search_mode=_normalize_search_mode(
                payload.search_mode
            ),
            agent_id=agent_id,
            user_id=principal.user_id,
            images=None,
            agent_profile=agent_profile,
            model_override=model_override,
        )

        resume_value = (
            main_attr("_normalize_interrupt_resume_payload")(
                payload.payload
            )
        )

        result, replayed = await main_attr("_aresume_once")(
            resume_value,
            thread_id=thread_id,
            owner_id=principal.user_id,
            config=config,
        )
        if not replayed:
            await main_attr("_persist_resumed_conversation")(
                thread_id,
                result,
            )
            await main_attr("_finalize_browser_sessions")(
                thread_id,
                preserve=main_attr("_result_has_pending_interrupt")(result),
            )

    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except SessionOwnerError as exc:
        raise HTTPException(
            status_code=403,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

    return main_attr("_resume_result_response")(
        thread_id,
        result,
    )


@router.post(
    "/api/interrupt/{thread_id}/resume"
)
async def interrupt_resume_api(
    thread_id: str,
    request: Request,
    payload: InterruptResumeRequest,
) -> dict[str, Any]:
    principal = main_attr("_resolve_request_principal")(request)

    if payload.approved is not None:
        resume_value = payload.approved

    elif payload.resume_value is not None:
        resume_value = payload.resume_value

    elif payload.action == "approve":
        resume_value = True

    elif payload.action == "reject":
        resume_value = False

    elif payload.action in {"edit", "modify"}:
        resume_value = {
            "action": payload.action,
            "feedback": payload.feedback,
            "modifications": payload.modifications,
        }

    else:
        raise HTTPException(
            status_code=400,
            detail=(
                "必须提供 approved、resume_value "
                "或有效的 action。"
            ),
        )

    try:
        resume_value = main_attr("_normalize_interrupt_resume_payload")(
            resume_value
        )
        main_attr("_session_manager_with_owner")(
            "get_session",
            thread_id,
            owner_id=principal.user_id,
        )

        result, replayed = await main_attr("_aresume_once")(
            resume_value,
            thread_id=thread_id,
            owner_id=principal.user_id,
        )
        if not replayed:
            await main_attr("_persist_resumed_conversation")(
                thread_id,
                result,
            )
            await main_attr("_finalize_browser_sessions")(
                thread_id,
                preserve=main_attr("_result_has_pending_interrupt")(result),
            )

    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except SessionOwnerError as exc:
        raise HTTPException(
            status_code=403,
            detail=str(exc),
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

    return {
        "status": "resumed",
        "thread_id": thread_id,
        "result": (
            dict(result)
            if isinstance(result, Mapping)
            else str(result)
        ),
    }
