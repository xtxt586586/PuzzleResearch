from __future__ import annotations

import asyncio
import base64
from collections.abc import Mapping
from datetime import datetime, timezone
import logging
import os
from time import monotonic
from typing import Any, Literal
import uuid

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from langgraph.checkpoint.memory import InMemorySaver
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, generate_latest

from agent.core.principal import Principal
from api.deps import main_attr, set_main_attr
from api.schemas import (
    AgentHealthResponse,
    AgentListsResponse,
    AgentRecordResponse,
    AgentUpsertRequest,
    MCPConfigPayload,
    MCPDiagnoseResponse,
    PublicConfigDefaults,
    PublicConfigFeatures,
    PublicConfigModels,
    PublicConfigResponse,
    PublicConfigStreamEndpoint,
    PublicConfigStreaming,
    ResearchMemoryCreateRequest,
    SandboxBrowserConfigured,
    SandboxBrowserDeepResult,
    SandboxBrowserDiagnoseResponse,
    SearchCacheClearResponse,
    SearchCacheStateResponse,
    SearchProviderResetResponse,
    SearchProviderResponse,
    SearchProviderSnapshot,
    ToolRegistryRefreshResponse,
    ToolRegistryResponse,
)
from common import agent_store
from tools.document_embeddings import describe_embedding_provider
from tools.mcp_client import validate_mcp_server_configs
from tools.search import SearchManager, get_default_search_runtime_state

logger = logging.getLogger("puzzleresearch")


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


router = APIRouter()


def _probe_postgres_connection(database_url: str) -> bool:
    import psycopg

    with psycopg.connect(
        database_url,
        connect_timeout=2,
        options="-c statement_timeout=2000",
    ) as connection:
        connection.execute("SELECT 1")
    return True


def _probe_redis_connection(redis_url: str) -> bool:
    import redis

    client = redis.Redis.from_url(
        redis_url,
        socket_connect_timeout=1,
        socket_timeout=1,
    )
    try:
        return bool(client.ping())
    finally:
        client.close()


def _research_memory_namespace(
    user_id: str,
    kind: str,
    project_id: str | None,
) -> tuple[str, ...]:
    if kind == "project_context":
        if not project_id:
            raise HTTPException(
                status_code=422,
                detail="项目背景记忆必须提供 project_id。",
            )
        return (user_id, "agent_memory", "projects", project_id)
    if project_id:
        raise HTTPException(
            status_code=422,
            detail="个人研究偏好不能绑定 project_id。",
        )
    return (user_id, "agent_memory", "preferences")


def _require_authenticated_principal(request: Request) -> Principal:
    principal = main_attr("_resolve_request_principal")(request)
    if principal.is_anonymous:
        raise HTTPException(
            status_code=401,
            detail="研究长期记忆需要认证用户。",
        )
    return principal


def _validate_agent_mcp_selection(
    selection: dict[str, bool] | None,
) -> None:
    if selection is None:
        return
    unknown = sorted(set(selection) - set(main_attr("_mcp_servers_config")))
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=(
                "Agent 引用了未配置的 MCP 服务器："
                + ", ".join(unknown)
            ),
        )


@router.get("/")
async def root() -> dict[str, Any]:
    return {
        "status": "healthy",
        "service": "PuzzleResearch Research Agent",
        "version": main_attr("app").version,
    }


@router.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "healthy",
        "database": (
            "configured"
            if main_attr("settings").database_url
            else "not configured"
        ),
        "version": main_attr("app").version,
        "uptime_seconds": monotonic() - main_attr("APP_STARTED_AT"),
        "timestamp": _timestamp(),
    }


@router.get("/ready", response_model=None)
async def readiness() -> dict[str, Any] | JSONResponse:
    database_url = str(getattr(main_attr("settings"), "database_url", "") or "").strip()
    database_configured = bool(database_url)
    checkpointer_status = (
        "fallback_to_memory"
        if database_configured and isinstance(main_attr("chat_checkpointer"), InMemorySaver)
        else "pending_probe"
        if database_configured
        else "memory"
    )

    store_backend = str(
        getattr(main_attr("settings"), "memory_store_backend", "memory") or "memory"
    ).strip().lower()
    store_url = str(getattr(main_attr("settings"), "memory_store_url", "") or "").strip()
    store_is_remote = store_backend not in {"", "memory"}
    store_status = (
        "memory"
        if not store_is_remote
        else "pending_probe"
        if main_attr("langgraph_store_available")
        else "fallback_to_memory"
    )

    probes: list[tuple[str, Any, str]] = []
    if checkpointer_status == "pending_probe":
        probes.append(
            ("chat_checkpointer", main_attr("_probe_postgres_connection"), database_url)
        )
    if store_status == "pending_probe":
        probe = (
            main_attr("_probe_postgres_connection")
            if store_backend == "postgres"
            else main_attr("_probe_redis_connection")
        )
        probes.append(("long_term_store", probe, store_url))

    if probes:
        results = await asyncio.gather(
            *(
                asyncio.to_thread(probe, url)
                for _, probe, url in probes
            ),
            return_exceptions=True,
        )
        for (name, _, _), result in zip(probes, results):
            if result is True:
                if name == "chat_checkpointer":
                    checkpointer_status = "reachable"
                else:
                    store_status = "reachable"
            else:
                if isinstance(result, Exception):
                    logger.warning(
                        "Readiness probe failed for %s (%s)",
                        name,
                        type(result).__name__,
                    )
                if name == "chat_checkpointer":
                    checkpointer_status = "unavailable"
                else:
                    store_status = "unavailable"

    ready = (
        checkpointer_status not in {"fallback_to_memory", "unavailable"}
        and store_status not in {"fallback_to_memory", "unavailable"}
    )
    payload = {
        "status": "ready" if ready else "not_ready",
        "checks": {
            "chat_checkpointer": checkpointer_status,
            "long_term_store": store_status,
        },
        "timestamp": _timestamp(),
    }
    if not ready:
        return JSONResponse(status_code=503, content=payload)
    return payload


@router.get("/metrics")
async def prometheus_metrics() -> StreamingResponse:
    return StreamingResponse(
        iter((generate_latest(),)),
        media_type=CONTENT_TYPE_LATEST,
    )


@router.get("/api/memory/status")
async def memory_status() -> dict[str, Any]:
    backend = str(
        getattr(
            main_attr("settings"),
            "memory_store_backend",
            "memory",
        )
        or "memory"
    ).strip()

    store_url = str(
        getattr(
            main_attr("settings"),
            "memory_store_url",
            "",
        )
        or ""
    ).strip()

    memory_enabled = bool(
        getattr(
            main_attr("settings"),
            "enable_memory",
            True,
        )
    )

    payload = {
        "backend": backend,
        "url_configured": bool(store_url),
        "checkpointer": bool(main_attr("chat_checkpointer")),
        "mem0_enabled": memory_enabled,
        "local_fallback": backend == "memory",
    }

    if backend == "memory":
        payload["local_store"] = (
            main_attr("_support_memory_store")().status()
        )

    payload["chat_memory"] = {
        "enabled": main_attr("_chat_memory_enabled")(),
        "backend": "local_json",
        "local_store": main_attr("_chat_memory_store")().status(),
    }
    payload["langgraph_store"] = {
        "configured_backend": main_attr("langgraph_store_backend"),
        "active_backend": (
            main_attr("langgraph_store_backend")
            if main_attr("langgraph_store_available")
            else "memory"
        ),
        "available": main_attr("langgraph_store_available"),
        "persistent": (
            main_attr("langgraph_store_available")
            and main_attr("langgraph_store_backend") in {"postgres", "redis"}
        ),
        "fallback": not main_attr("langgraph_store_available"),
    }

    return payload


@router.get("/api/research/memories")
async def list_research_memories(
    request: Request,
    project_id: str | None = None,
) -> dict[str, Any]:
    principal = _require_authenticated_principal(request)
    normalized_project_id = str(project_id or "").strip()[:128] or None
    namespaces = [
        _research_memory_namespace(
            principal.user_id,
            "research_preference",
            None,
        )
    ]
    if normalized_project_id:
        namespaces.append(
            _research_memory_namespace(
                principal.user_id,
                "project_context",
                normalized_project_id,
            )
        )

    memories: list[dict[str, Any]] = []
    for namespace in namespaces:
        try:
            items = main_attr("langgraph_store").search(namespace, query="", limit=100)
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail="研究长期记忆存储当前不可用。",
            ) from exc
        for item in items or []:
            value = item.get("value", {}) if isinstance(item, Mapping) else getattr(item, "value", {})
            key = item.get("key", "") if isinstance(item, Mapping) else getattr(item, "key", "")
            if not isinstance(value, Mapping):
                continue
            memories.append({
                "id": str(key),
                "kind": str(value.get("kind", "")),
                "content": str(value.get("content", "")),
                "project_id": normalized_project_id if len(namespace) == 4 else None,
                "created_at": str(value.get("created_at", "")),
            })
    return {"memories": memories}


@router.post("/api/research/memories", status_code=201)
async def create_research_memory(
    request: Request,
    payload: ResearchMemoryCreateRequest,
) -> dict[str, Any]:
    principal = _require_authenticated_principal(request)
    namespace = _research_memory_namespace(
        principal.user_id,
        payload.kind,
        payload.project_id,
    )
    memory_id = f"mem_{uuid.uuid4().hex}"
    memory = {
        "kind": payload.kind,
        "content": payload.content,
        "created_at": _timestamp(),
    }
    if payload.project_id:
        memory["project_id"] = payload.project_id
    try:
        main_attr("langgraph_store").put(namespace, memory_id, memory)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="研究长期记忆存储当前不可用。",
        ) from exc
    return {"id": memory_id, **memory}


@router.delete("/api/research/memories/{memory_id}")
async def delete_research_memory(
    memory_id: str,
    request: Request,
    kind: Literal["research_preference", "project_context"],
    project_id: str | None = None,
) -> dict[str, str]:
    principal = _require_authenticated_principal(request)
    namespace = _research_memory_namespace(
        principal.user_id,
        kind,
        str(project_id or "").strip()[:128] or None,
    )
    normalized_id = str(memory_id or "").strip()
    if not normalized_id or len(normalized_id) > 128:
        raise HTTPException(status_code=404, detail="研究记忆不存在。")
    try:
        item = main_attr("langgraph_store").get(namespace, normalized_id)
        value = item.get("value", {}) if isinstance(item, Mapping) else getattr(item, "value", {})
        if not isinstance(value, Mapping) or value.get("kind") != kind:
            raise HTTPException(status_code=404, detail="研究记忆不存在。")
        main_attr("langgraph_store").delete(namespace, normalized_id)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="研究长期记忆存储当前不可用。",
        ) from exc
    return {"status": "deleted", "id": normalized_id}


@router.get(
    "/api/health/agent",
    response_model=AgentHealthResponse,
)
async def agent_health() -> AgentHealthResponse:
    registry = main_attr("create_default_registry")(
        include_browser=True,
        include_mcp=bool(main_attr("_mcp_enabled")),
        mcp_tools=list(main_attr("_mcp_manager").tools),
    )

    try:
        available_providers = main_attr("SearchManager")().available_providers()

    except Exception:
        available_providers = []

    try:
        records = main_attr("agent_store").list_agents()
    except main_attr("agent_store").AgentStoreError as exc:
        main_attr("_raise_agent_store_error")(exc)

    return AgentHealthResponse(
        agents_count=len(records),
        agent_ids=[
            record.id
            for record in records
        ],
        tool_registry_total_tools=len(
            registry.list_tools()
        ),
        enhanced_tool_discovery_enabled=False,
        enhanced_tool_discovery_recursive=False,
        rag_enabled=bool(
            getattr(main_attr("settings"), "rag_enabled", False)
        ),
        search_strategy="fallback",
        search_engines=list(
            main_attr("settings").search_engines_list
        ),
        search_providers_available=sorted(
            str(name)
            for name in available_providers
        ),
        rag_embedding=describe_embedding_provider(main_attr("settings")),
    )


@router.get(
    "/api/tools/registry",
    response_model=ToolRegistryResponse,
)
async def get_tool_registry_api() -> ToolRegistryResponse:
    return ToolRegistryResponse.model_validate(
        main_attr("_tool_registry_snapshot")()
    )


@router.post(
    "/api/tools/registry/refresh",
    response_model=ToolRegistryRefreshResponse,
)
async def refresh_tool_registry_api(
    reset: bool = False,
) -> ToolRegistryRefreshResponse:
    snapshot = main_attr("_tool_registry_snapshot")()

    return ToolRegistryRefreshResponse(
        discovered=0,
        total_tools=snapshot["stats"]["total_tools"],
    )


@router.get(
    "/api/search/providers",
    response_model=SearchProviderResponse,
)
async def get_search_provider_api() -> SearchProviderResponse:
    enhanced = main_attr("_multi_search_provider_snapshots")()
    legacy = main_attr("_search_provider_snapshots")()
    names = {item.get("name") for item in enhanced}
    combined = enhanced + [
        item for item in legacy
        if item.get("name") not in names
    ]
    return SearchProviderResponse(
        providers=[
            SearchProviderSnapshot.model_validate(
                item
            )
            for item in combined
        ]
    )


@router.post(
    "/api/search/providers/reset",
    response_model=SearchProviderResetResponse,
)
async def reset_search_provider_api() -> SearchProviderResetResponse:
    main_attr("reset_search_orchestrator")()
    return SearchProviderResetResponse(
        reset=True,
        message=(
            "已重置搜索 Provider 的统计、健康状态和熔断状态。"
        ),
    )


@router.get(
    "/api/sandbox/browser/diagnose",
    response_model=SandboxBrowserDiagnoseResponse,
)
async def sandbox_browser_diagnose(
    deep: bool = False,
) -> SandboxBrowserDiagnoseResponse:
    sandbox_mode = main_attr("_sandbox_mode")()
    playwright_ready = main_attr("_module_available")(
        "playwright"
    )
    e2b_ready = main_attr("_module_available")(
        "e2b_code_interpreter"
    )

    e2b_api_key = str(
        getattr(
            main_attr("settings"),
            "e2b_api_key",
            "",
        )
        or ""
    ).strip()

    sandbox_template = (
        os.getenv(
            "SANDBOX_TEMPLATE_BROWSER",
            "",
        )
        or str(
            getattr(
                main_attr("settings"),
                "sandbox_template_browser",
                "",
            )
            or ""
        )
    ).strip()

    missing: list[str] = []

    if sandbox_mode == "local":
        if not playwright_ready:
            missing.append("pip:playwright")
    else:
        if not e2b_api_key:
            missing.append("E2B_API_KEY")

        if not sandbox_template:
            missing.append(
                "SANDBOX_TEMPLATE_BROWSER"
            )

        if not e2b_ready:
            missing.append(
                "pip:e2b_code_interpreter"
            )

        if not playwright_ready:
            missing.append("pip:playwright")

    deep_result: (
        SandboxBrowserDeepResult | None
    ) = None

    if deep:
        started_at = monotonic()
        view = main_attr("BrowserLiveView")()

        try:
            await view.start("about:blank")

            captured = await view.capture(
                full_page=False,
                quality=50,
            )

            encoded = str(
                captured.get("data", "")
            )

            try:
                frame_bytes = len(
                    base64.b64decode(
                        encoded,
                        validate=True,
                    )
                )
            except Exception:
                frame_bytes = None

            deep_result = SandboxBrowserDeepResult(
                ok=True,
                latency_ms=int(
                    (monotonic() - started_at)
                    * 1000
                ),
                frame_bytes=frame_bytes,
            )

        except Exception as exc:
            deep_result = SandboxBrowserDeepResult(
                ok=False,
                latency_ms=int(
                    (monotonic() - started_at)
                    * 1000
                ),
                error=str(exc),
            )

        finally:
            try:
                await view.stop()
            except Exception:
                pass

    return SandboxBrowserDiagnoseResponse(
        ready=not missing,
        missing=missing,
        sandbox_mode=sandbox_mode,
        allow_internet=bool(
            getattr(
                main_attr("settings"),
                "sandbox_allow_internet",
                True,
            )
        ),
        configured=SandboxBrowserConfigured(
            e2b_api_key=bool(e2b_api_key),
            sandbox_template_browser=bool(
                sandbox_template
            ),
            e2b_code_interpreter=e2b_ready,
            playwright=playwright_ready,
        ),
        deep=deep_result,
    )


@router.get(
    "/api/config/public",
    response_model=PublicConfigResponse,
)
async def public_config() -> PublicConfigResponse:
    return PublicConfigResponse(
        version=main_attr("app").version,
        defaults=PublicConfigDefaults(
            port=main_attr("settings").port,
            primary_model=main_attr("settings").primary_model,
            reasoning_model=main_attr("settings").reasoning_model,
        ),
        features=PublicConfigFeatures(
            mcp_enabled=bool(main_attr("_mcp_enabled")),
            sandbox_mode=main_attr("_sandbox_mode")(),
            prometheus_enabled=bool(
                getattr(
                    main_attr("settings"),
                    "enable_prometheus",
                    False,
                )
            ),
            tracing_enabled=bool(
                getattr(
                    main_attr("settings"),
                    "enable_tracing",
                    False,
                )
            ),
        ),
        streaming=PublicConfigStreaming(
            chat=PublicConfigStreamEndpoint(
                protocol="sse",
                endpoint="/api/chat/sse",
            ),
            research=PublicConfigStreamEndpoint(
                protocol="sse",
                endpoint="/api/research/sse",
            ),
            events=PublicConfigStreamEndpoint(
                protocol="sse",
                endpoint="/api/events/{thread_id}",
            ),
            browser=PublicConfigStreamEndpoint(
                protocol="websocket",
                endpoint="/api/browser/{thread_id}/stream",
            ),
        ),
        models=PublicConfigModels(
            default=main_attr("settings").primary_model,
            options=main_attr("_model_options")(),
        ),
    )


@router.get("/api/mcp/config")
async def get_mcp_config() -> dict[str, Any]:
    return main_attr("_mcp_snapshot")()


@router.get(
    "/api/mcp/diagnose",
    response_model=MCPDiagnoseResponse,
)
async def diagnose_mcp() -> MCPDiagnoseResponse:
    return main_attr("_mcp_diagnose_snapshot")()


@router.post("/api/mcp/config")
async def update_mcp_config(
    payload: MCPConfigPayload,
) -> dict[str, Any]:
    current_enabled = bool(main_attr("_mcp_enabled"))
    current_servers = main_attr("_mcp_servers_config")

    next_enabled = (
        bool(payload.enable)
        if payload.enable is not None
        else current_enabled
    )
    next_servers = (
        dict(payload.servers)
        if payload.servers is not None
        else dict(current_servers)
    )

    if payload.servers is not None or next_enabled:
        try:
            next_servers = main_attr("validate_mcp_server_configs")(
                next_servers,
                allowed_commands=getattr(
                    main_attr("settings"),
                    "mcp_allowed_commands",
                    "",
                ),
                allowed_sse_hosts=getattr(
                    main_attr("settings"),
                    "mcp_allowed_sse_hosts",
                    "localhost,127.0.0.1,::1",
                ),
                allowed_cwd_roots=getattr(
                    main_attr("settings"),
                    "mcp_allowed_cwd_roots",
                    "",
                ),
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc

    set_main_attr("_mcp_enabled", next_enabled)
    set_main_attr("_mcp_servers_config", next_servers)

    try:
        main_attr("_reload_mcp_runtime")()
    except Exception as exc:
        main_attr("_mcp_manager").close()
        set_main_attr("_mcp_loaded_tools", 0)
        raise HTTPException(
            status_code=500,
            detail=f"MCP 工具加载失败：{exc}",
        ) from exc

    return main_attr("_mcp_snapshot")()


@router.get(
    "/api/agents",
    response_model=AgentListsResponse,
)
async def list_agents_api() -> AgentListsResponse:
    try:
        records = main_attr("agent_store").list_agents()

    except main_attr("agent_store").AgentStoreError as exc:
        main_attr("_raise_agent_store_error")(exc)

    return AgentListsResponse(
        agents=[
            main_attr("_agent_response")(record)
            for record in records
        ]
    )


@router.get(
    "/api/agents/{agent_id}",
    response_model=AgentRecordResponse,
)
async def get_agent_api(
    agent_id: str,
) -> AgentRecordResponse:
    try:
        record = main_attr("agent_store").get_agent(agent_id)

    except main_attr("agent_store").AgentStoreError as exc:
        main_attr("_raise_agent_store_error")(exc)

    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Agent 不存在。"
        )

    return main_attr("_agent_response")(record)


@router.post(
    "/api/agents",
    response_model=AgentRecordResponse,
    status_code=201,
)
async def create_agent_api(
    payload: AgentUpsertRequest,
) -> AgentRecordResponse:
    agent_id = payload.id or (
        f"agent_{uuid.uuid4().hex[:10]}"
    )

    record = main_attr("_record_from_request")(
        payload,
        agent_id=agent_id,
    )

    try:
        created = main_attr("agent_store").create_agent(
            record
        )

    except main_attr("agent_store").AgentAlreadyExistError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc

    except main_attr("agent_store").AgentStoreError as exc:
        main_attr("_raise_agent_store_error")(exc)

    return main_attr("_agent_response")(created)


@router.put(
    "/api/agents/{agent_id}",
    response_model=AgentRecordResponse,
)
async def update_agent_api(
    agent_id: str,
    payload: AgentUpsertRequest,
) -> AgentRecordResponse:
    normalized_id = agent_id.strip()
    _validate_agent_mcp_selection(payload.mcp_servers)

    if normalized_id == main_attr("agent_store").DEFAULT_AGENT_ID:
        raise HTTPException(
            status_code=403,
            detail="默认 Agent 不允许更新。"
        )

    if (
        payload.id is not None
        and payload.id != normalized_id
    ):
        raise HTTPException(
            status_code=400,
            detail="请求体中的 id 必须与路径参数一致。"
        )

    try:
        current = main_attr("agent_store").get_agent(
            normalized_id
        )

    except main_attr("agent_store").AgentStoreError as exc:
        main_attr("_raise_agent_store_error")(exc)

    if current is None:
        raise HTTPException(
            status_code=404,
            detail="Agent 不存在。"
        )

    updated_record = current.model_copy(
        update={
            "name": payload.name,
            "description": payload.description,
            "system_prompt": payload.system_prompt,
            "model": payload.model,
            "enabled_tools": dict(
                payload.enabled_tools
            ),
            "mcp_servers": (
                dict(payload.mcp_servers)
                if payload.mcp_servers is not None
                else None
            ),
            "metadata": dict(payload.metadata),
            "updated_at": _timestamp(),
        }
    )

    try:
        updated = main_attr("agent_store").update_agent(
            normalized_id,
            updated_record,
        )

    except main_attr("agent_store").AgentNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Agent 不存在。"
        ) from exc

    except main_attr("agent_store").DefaultAgentProtectedError as exc:
        raise HTTPException(
            status_code=403,
            detail=str(exc),
        ) from exc

    except main_attr("agent_store").AgentStoreError as exc:
        main_attr("_raise_agent_store_error")(exc)

    return main_attr("_agent_response")(updated)


@router.delete(
    "/api/agents/{agent_id}"
)
async def delete_agent_api(
    agent_id: str,
) -> dict[str, str]:
    normalized_id = agent_id.strip()

    try:
        main_attr("agent_store").delete_agent(
            normalized_id
        )

    except main_attr("agent_store").DefaultAgentProtectedError as exc:
        raise HTTPException(
            status_code=403,
            detail=str(exc),
        ) from exc

    except main_attr("agent_store").AgentNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Agent 不存在。"
        ) from exc

    except main_attr("agent_store").AgentStoreError as exc:
        main_attr("_raise_agent_store_error")(exc)

    return {
        "status": "deleted",
        "id": normalized_id,
    }


@router.get(
    "/api/search/cache/stats",
    response_model=SearchCacheStateResponse,
)
async def get_search_cache_stats_api():
    manager = main_attr("SearchManager")(
        runtime_state=main_attr("get_default_search_runtime_state")()
    )

    return SearchCacheStateResponse.model_validate(
        {"stats": manager.cache_api_stats()},
    )


@router.post(
    "/api/search/cache/clear",
    response_model=SearchCacheClearResponse,
)
async def clear_search_cache_api():
    manager = main_attr("SearchManager")(
        runtime_state=main_attr("get_default_search_runtime_state")()
    )

    manager.clear_cache()
    return SearchCacheClearResponse(cleared=True)
