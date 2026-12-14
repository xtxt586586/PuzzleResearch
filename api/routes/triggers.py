from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from api.deps import main_attr
from api.schemas import EventTriggerRequest, ScheduledTriggerRequest, WebhookTriggerRequest
from common.triggers import (
    EventTrigger,
    ScheduledTrigger,
    TriggerStatus,
    TriggerType,
    WebhookTrigger,
)

router = APIRouter()


@router.post("/api/triggers/scheduled")
async def create_scheduled_trigger(
    request: Request,
    payload: ScheduledTriggerRequest,
) -> dict[str, Any]:
    principal = main_attr("_resolve_request_principal")(
        request,
        payload.user_id,
    )

    trigger = ScheduledTrigger(
        name=payload.name.strip(),
        description=payload.description,
        schedule=payload.schedule.strip(),
        timezone=payload.timezone,
        run_immediately=payload.run_immediately,
        agent_id=payload.agent_id,
        task=payload.task,
        task_params=payload.task_params,
        tags=payload.tags,
        user_id=principal.user_id,
    )

    trigger_id = await main_attr("trigger_manager").add(
        trigger
    )

    return {
        "success": True,
        "trigger_id": trigger_id,
        "trigger": trigger.to_dict(),
    }


@router.post("/api/triggers/webhook")
async def create_webhook_trigger(
    request: Request,
    payload: WebhookTriggerRequest,
) -> dict[str, Any]:
    principal = main_attr("_resolve_request_principal")(
        request,
        payload.user_id,
    )

    trigger = WebhookTrigger(
        name=payload.name.strip(),
        description=payload.description,
        agent_id=payload.agent_id,
        task=payload.task,
        task_params=payload.task_params,
        http_methods=payload.http_methods,
        require_auth=payload.require_auth,
        rate_limit=payload.rate_limit,
        tags=payload.tags,
        user_id=principal.user_id,
    )

    trigger_id = await main_attr("trigger_manager").add(
        trigger
    )

    response = {
        "success": True,
        "trigger_id": trigger_id,
        "trigger": trigger.to_dict(),
    }

    if trigger.require_auth:
        response["auth_token"] = (
            trigger.auth_token
        )

    return response


@router.post("/api/triggers/event")
async def create_event_trigger(
    request: Request,
    payload: EventTriggerRequest,
) -> dict[str, Any]:
    principal = main_attr("_resolve_request_principal")(
        request,
        payload.user_id,
    )

    trigger = EventTrigger(
        name=payload.name.strip(),
        description=payload.description,
        event_type=payload.event_type.strip(),
        event_source=payload.event_source,
        event_filters=payload.event_filters,
        debounce_seconds=payload.debounce_seconds,
        agent_id=payload.agent_id,
        task=payload.task,
        task_params=payload.task_params,
        tags=payload.tags,
        user_id=principal.user_id,
    )

    trigger_id = await main_attr("trigger_manager").add(
        trigger
    )

    return {
        "success": True,
        "trigger_id": trigger_id,
        "trigger": trigger.to_dict(),
    }


@router.get("/api/triggers")
async def list_triggers(
    request: Request,
    trigger_type: str | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    principal = main_attr("_resolve_request_principal")(
        request
    )

    type_value = (
        TriggerType(trigger_type)
        if trigger_type
        else None
    )
    status_value = (
        TriggerStatus(status)
        if status
        else None
    )

    owner_id = (
        principal.user_id
        if main_attr("_active_api_key")()
        else None
    )

    triggers = main_attr("trigger_manager").list(
        trigger_type=type_value,
        status=status_value,
        user_id=owner_id,
    )

    return {
        "triggers": [
            item.to_dict()
            for item in triggers
        ],
        "total": len(triggers),
    }


@router.get("/api/triggers/{trigger_id}")
async def get_trigger(
    trigger_id: str,
    request: Request,
) -> dict[str, Any]:
    trigger, _ = main_attr("_trigger_for_principal")(
        trigger_id,
        request,
    )

    return {
        "trigger": trigger.to_dict(),
    }


@router.delete("/api/triggers/{trigger_id}")
async def delete_trigger(
    trigger_id: str,
    request: Request,
) -> dict[str, Any]:
    main_attr("_trigger_for_principal")(
        trigger_id,
        request,
    )

    deleted = await main_attr("trigger_manager").remove(
        trigger_id
    )

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="触发器不存在。",
        )

    return {
        "success": True,
        "message": "触发器已删除。",
    }


@router.post("/api/triggers/{trigger_id}/pause")
async def pause_trigger(
    trigger_id: str,
    request: Request,
) -> dict[str, Any]:
    main_attr("_trigger_for_principal")(
        trigger_id,
        request,
    )

    paused = await main_attr("trigger_manager").pause(
        trigger_id
    )

    if not paused:
        raise HTTPException(
            status_code=404,
            detail="触发器不存在。",
        )

    return {
        "success": True,
        "message": "触发器已暂停。",
    }


@router.post("/api/triggers/{trigger_id}/resume")
async def resume_trigger(
    trigger_id: str,
    request: Request,
) -> dict[str, Any]:
    main_attr("_trigger_for_principal")(
        trigger_id,
        request,
    )

    resumed = await main_attr("trigger_manager").resume(
        trigger_id
    )

    if not resumed:
        raise HTTPException(
            status_code=404,
            detail="触发器不存在或不是暂停状态。",
        )

    return {
        "success": True,
        "message": "触发器已恢复。",
    }


@router.get("/api/triggers/{trigger_id}/executions")
async def get_trigger_executions(
    trigger_id: str,
    request: Request,
    limit: int = 50,
) -> dict[str, Any]:
    main_attr("_trigger_for_principal")(
        trigger_id,
        request,
    )

    executions = (
        main_attr("trigger_manager").executions_for(
            trigger_id,
            limit,
        )
    )

    return {
        "executions": [
            item.to_dict()
            for item in executions
        ],
        "total": len(executions),
    }


@router.post("/api/webhook/{trigger_id}")
async def handle_webhook(
    trigger_id: str,
    request: Request,
) -> dict[str, Any]:
    body = None

    try:
        body = await request.json()
    except Exception:
        pass

    result = await main_attr("trigger_manager").handle_webhook(
        trigger_id,
        method=request.method,
        body=body,
        query=dict(request.query_params),
        headers=dict(request.headers),
        authorization=request.headers.get(
            "Authorization"
        ),
    )

    status_code = int(
        result.pop(
            "status_code",
            200,
        )
    )

    if not result.get("success"):
        raise HTTPException(
            status_code=status_code,
            detail=result.get(
                "error",
                "Webhook 执行失败。",
            ),
        )

    return result
