from __future__ import annotations

import ast
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile

from api.deps import main_attr
from api.schemas import (
    EvidenceResponse,
    ResearchTreeResponse,
    RunEvidenceSummary,
    RunMetricsResponse,
    SessionListResponse,
    SessionResumeRequest,
    SessionStateResponse,
    SessionSummaryResponse,
)
from common.cancellation import TaskStatus
from common.session_manager import (
    SessionManagerError,
    SessionNotFoundError,
    SessionOwnerError,
)
from tools.workspace_files import (
    MAX_FILE_BYTES,
    WorkspaceFileConflictError,
    WorkspaceFileError,
    WorkspaceFileNotFoundError,
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


router = APIRouter()


@router.get("/api/tasks/active")
async def get_active_tasks(
    request: Request,
) -> dict[str, Any]:
    principal = main_attr("_resolve_request_principal")(request)

    active_tasks = (
        main_attr("cancellation_manager")
        .get_active_tasks()
    )

    if main_attr("_active_api_key")():
        active_tasks = {
            task_id: task_info
            for task_id, task_info in active_tasks.items()
            if main_attr("_task_is_visible_to_principal")(
                task_id,
                task_info,
                principal.user_id,
            )
        }

        stats = {
            status.value: 0
            for status in TaskStatus
        }

        for task_info in active_tasks.values():
            status = task_info.get("status")

            if status in stats:
                stats[status] += 1

        stats["total"] = len(active_tasks)
    else:
        stats = (
            main_attr("cancellation_manager")
            .get_stats()
        )

    stream_count = sum(
        1
        for thread_id in main_attr("_active_chat_tasks")
        if thread_id in active_tasks
    )

    return {
        "active_tasks": active_tasks,
        "stats": stats,
        "stream_count": stream_count,
        "timestamp": _timestamp(),
    }


@router.get(
    "/api/sessions",
    response_model=SessionListResponse,
)
async def list_sessions_api(
    request: Request,
    limit: int = 50,
    status: str | None = None,
) -> SessionListResponse:
    principal = main_attr("_resolve_request_principal")(request)

    try:
        sessions = main_attr("_session_manager_with_owner")(
            "list_sessions",
            limit=limit,
            status=status,
            owner_id=principal.user_id,
        )

    except SessionManagerError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

    return SessionListResponse(
        count=len(sessions),
        sessions=[
            SessionSummaryResponse.model_validate(
                session
            )
            for session in sessions
        ],
    )


@router.get(
    "/api/sessions/{thread_id}",
    response_model=SessionSummaryResponse
)
async def get_session_api(
    thread_id: str,
    request: Request,
) -> SessionSummaryResponse:
    principal = main_attr("_resolve_request_principal")(request)
    try:
        session = main_attr("_session_manager_with_owner")(
            "get_session",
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

    except SessionManagerError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

    return SessionSummaryResponse.model_validate(
        session
    )


@router.get(
    "/api/sessions/{thread_id}/state",
    response_model=SessionStateResponse,
)
async def get_session_state_api(
    thread_id: str,
    request: Request,
) -> SessionStateResponse:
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

    except (
        SessionManagerError,
        ValueError
    ) as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

    except SessionOwnerError as exc:
        raise HTTPException(
            status_code=403,
            detail=str(exc),
        ) from exc

    return SessionStateResponse.model_validate(
        state
    )


@router.get("/api/sessions/{thread_id}/workspace/files")
async def list_session_workspace_files_api(
    thread_id: str,
    request: Request,
) -> dict[str, Any]:
    main_attr("_require_owned_session")(thread_id, request)
    try:
        files = main_attr("get_session_workspace")(thread_id).list_files()["files"]
    except WorkspaceFileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except WorkspaceFileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "thread_id": thread_id,
        "count": len(files),
        "files": files,
    }


@router.post("/api/sessions/{thread_id}/workspace/files/upload", status_code=201)
async def upload_session_workspace_file_api(
    thread_id: str,
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    main_attr("_require_owned_session")(thread_id, request)
    try:
        content = await file.read(MAX_FILE_BYTES + 1)
        if len(content) > MAX_FILE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"单个文件不能超过 {MAX_FILE_BYTES} 字节。",
            )
        uploaded = main_attr("get_session_workspace")(thread_id).upload_file(
            file.filename or "",
            content,
        )
    except WorkspaceFileConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except WorkspaceFileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()

    return {
        "thread_id": thread_id,
        "path": uploaded["path"],
        "bytes": uploaded["bytes"],
    }


@router.get("/api/sessions/{thread_id}/workspace/files/{file_path:path}")
async def download_session_workspace_file_api(
    thread_id: str,
    file_path: str,
    request: Request,
) -> Response:
    main_attr("_require_owned_session")(thread_id, request)
    try:
        file = main_attr("get_session_workspace")(thread_id).download_file(file_path)
    except WorkspaceFileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except WorkspaceFileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    filename = quote(file["filename"], safe="")
    return Response(
        content=file["content"],
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{filename}",
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.delete("/api/sessions/{thread_id}/workspace/files/{file_path:path}")
async def delete_session_workspace_file_api(
    thread_id: str,
    file_path: str,
    request: Request,
) -> dict[str, str]:
    main_attr("_require_owned_session")(thread_id, request)
    try:
        deleted = main_attr("get_session_workspace")(thread_id).delete_file(file_path)
    except WorkspaceFileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except WorkspaceFileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "thread_id": thread_id,
        "path": deleted["path"],
    }


@router.delete(
    "/api/sessions/{thread_id}",
)
async def delete_session_api(
    thread_id: str,
    request: Request,
) -> dict[str, str]:
    principal = main_attr("_resolve_request_principal")(request)

    try:
        main_attr("_session_manager_with_owner")(
            "delete_session",
            thread_id,
            owner_id=principal.user_id,
        )

    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except SessionManagerError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

    except SessionOwnerError as exc:
        raise HTTPException(
            status_code=403,
            detail=str(exc),
        ) from exc

    return {
        "status": "deleted",
        "thread_id": thread_id,
    }


@router.post(
    "/api/sessions/{thread_id}/resume"
)
async def resume_session_api(
    thread_id: str,
    request: Request,
    payload: SessionResumeRequest,
) -> dict[str, Any]:
    principal = main_attr("_resolve_request_principal")(request)
    resume_value = (
        payload.resume_value
        if payload is not None
        else True
    )

    try:
        main_attr("_session_manager_with_owner")(
            "get_session",
            thread_id,
            owner_id=principal.user_id,
        )

        can_resume, reason = main_attr("_session_manager_with_owner")(
            "can_resume",
            thread_id,
            owner_id=principal.user_id,
        )
        if not can_resume:
            raise HTTPException(
                status_code=400,
                detail=reason,
            )

        if payload.resume_value is None:
            state_payload = main_attr("_session_manager_with_owner")(
                "get_state",
                thread_id,
                owner_id=principal.user_id,
            )
            if not isinstance(state_payload, Mapping):
                raise HTTPException(
                    status_code=404,
                    detail=f"未找到会话：{thread_id}",
                )

            current_state = state_payload.get("state", {})
            if not isinstance(current_state, Mapping):
                current_state = {}

            restored_state = main_attr("_session_manager_with_owner")(
                "build_resume_state",
                thread_id,
                additional_input=payload.additional_input,
                update_state=payload.update_state,
                owner_id=principal.user_id,
            )
            if not isinstance(restored_state, Mapping):
                raise HTTPException(
                    status_code=404,
                    detail=f"未找到会话：{thread_id}",
                )

            artifacts = restored_state.get(
                "deepsearch_artifacts",
                {},
            )
            if not isinstance(artifacts, Mapping):
                artifacts = {}
            quality_summary = artifacts.get(
                "quality_summary",
                {},
            )
            if not isinstance(quality_summary, Mapping):
                quality_summary = {}
            queries = artifacts.get("queries", [])
            query_coverage = artifacts.get(
                "query_coverage",
                {},
            )
            freshness_summary = artifacts.get(
                "freshness_summary",
                {},
            )
            if not isinstance(query_coverage, Mapping):
                query_coverage = {}
            if not isinstance(freshness_summary, Mapping):
                freshness_summary = {}

            query_coverage_score = query_coverage.get("score")
            if query_coverage_score is None:
                nested_coverage = quality_summary.get(
                    "query_coverage",
                    {},
                )
                if isinstance(nested_coverage, Mapping):
                    query_coverage_score = nested_coverage.get("score")
                if query_coverage_score is None:
                    query_coverage_score = quality_summary.get(
                        "query_coverage_score"
                    )
            try:
                query_coverage_score = (
                    None
                    if query_coverage_score is None
                    else float(query_coverage_score)
                )
            except (TypeError, ValueError):
                query_coverage_score = None

            return {
                "success": True,
                "thread_id": thread_id,
                "status": "ready_to_resume",
                "message": (
                    f"Session {thread_id} is ready to resume. "
                    "Use the streaming endpoint with this thread_id."
                ),
                "current_state": {
                    "route": current_state.get("route"),
                    "revision_count": current_state.get(
                        "revision_count",
                        0,
                    ),
                    "has_report": bool(
                        current_state.get("final_report")
                    ),
                    "has_deepsearch_artifacts": bool(artifacts),
                    "deepsearch_queries": (
                        len(queries)
                        if isinstance(queries, list)
                        else 0
                    ),
                },
                "deepsearch_resume": {
                    "artifacts_restored": bool(artifacts),
                    "mode": artifacts.get("mode"),
                    "quality_summary": dict(quality_summary),
                    "query_coverage_score": query_coverage_score,
                    "freshness_warning": str(
                        quality_summary.get("freshness_warning") or ""
                    ),
                    "freshness_summary": dict(freshness_summary),
                },
                "resume_state": {
                    "route": restored_state.get("route"),
                    "revision_count": restored_state.get(
                        "revision_count",
                        0,
                    ),
                    "research_plan_count": len(
                        restored_state.get("research_plan", []) or []
                    ),
                    "resumed_from_checkpoint": bool(
                        restored_state.get("resumed_from_checkpoint")
                    ),
                },
            }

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


def _mapping_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []

    return [
        dict(item)
        for item in value
        if isinstance(item, Mapping)
    ]


def _normalize_heading_path(value: Any) -> list[str] | None:
    """Normalize checkpointed heading paths for the public evidence schema.

    Older verifier/model outputs may serialize a passage heading path as the
    Python-looking string ``"['Section', 'Subsection']"``.  The API contract
    exposes this field as a list, so parse only that safe literal form and
    degrade other strings to a one-item path.
    """
    if value is None:
        return None

    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]

    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            return [text]
        if isinstance(parsed, (list, tuple)):
            return [str(item) for item in parsed]
        return [text]

    return [str(value)]


def _normalize_evidence_claim(item: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(item)
    evidence_passages = normalized.get("evidence_passages")
    if isinstance(evidence_passages, list):
        normalized["evidence_passages"] = [
            {
                **dict(passage),
                "heading_path": _normalize_heading_path(
                    passage.get("heading_path")
                ),
            }
            for passage in evidence_passages
            if isinstance(passage, Mapping)
        ]
    return normalized


def _research_observability_from_snapshot(
    snapshot: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_state = snapshot.get("state", {})

    if not isinstance(raw_state, Mapping):
        raw_state = {}

    artifacts = raw_state.get(
        "deepsearch_artifacts",
        {},
    )

    if not isinstance(artifacts, Mapping):
        artifacts = {}

    raw_tree = (
        raw_state.get("research_tree")
        or artifacts.get("research_tree")
        or {}
    )

    raw_quality = (
        raw_state.get("quality_summary")
        or artifacts.get("quality_summary")
        or {}
    )

    tree = (
        dict(raw_tree)
        if isinstance(raw_tree, Mapping)
        else {}
    )

    quality = (
        dict(raw_quality)
        if isinstance(raw_quality, Mapping)
        else {}
    )

    return tree, quality


def _normalize_evidence_source(
    item: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "title": str(item.get("title", "")),
        "url": str(item.get("url", "")),
        "rawUrl": (
            item.get("rawUrl")
            or item.get("rawurl")
        ),
        "domain": item.get("domain"),
        "provider": item.get("provider"),
        "publishedDate": (
            item.get("publishedDate")
            or item.get("publisheddate")
        ),
    }


def _evidence_from_snapshot(
    snapshot: Mapping[str, Any],
) -> EvidenceResponse:
    raw_state = snapshot.get("state", {})

    if not isinstance(raw_state, Mapping):
        raw_state = {}

    artifacts = raw_state.get(
        "deepsearch_artifacts",
        {},
    )

    if not isinstance(artifacts, Mapping):
        artifacts = {}

    raw_sources = (
        raw_state.get("sources")
        or artifacts.get("sources")
        or []
    )

    sources = [
        _normalize_evidence_source(item)
        for item in _mapping_list(raw_sources)
    ]
    claims = [
        _normalize_evidence_claim(item)
        for item in _mapping_list(artifacts.get("claims", []))
    ]

    quality_summary = (
        raw_state.get("quality_summary")
        or artifacts.get("quality_summary")
        or {}
    )

    if not isinstance(quality_summary, Mapping):
        quality_summary = {}

    fetched_pages = _mapping_list(
        artifacts.get("fetched_pages", [])
    )

    passages = _mapping_list(
        artifacts.get("passages", [])
    )

    return EvidenceResponse(
        sources=sources,
        claims=claims,
        quality_summary=dict(quality_summary),
        fetched_pages=fetched_pages,
        passages=passages,
    )


@router.get(
    "/api/sessions/{thread_id}/evidence",
    response_model=EvidenceResponse,
)
async def get_session_evidence_api(
    thread_id: str,
    request: Request,
) -> EvidenceResponse:
    principal = main_attr("_resolve_request_principal")(request)

    try:
        snapshot = main_attr("_session_manager_with_owner")(
            "get_state",
            thread_id,
            owner_id=principal.user_id,
        )
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except (
        SessionManagerError,
        ValueError
    ) as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

    except SessionOwnerError as exc:
        raise HTTPException(
            status_code=403,
            detail=str(exc),
        ) from exc

    return _evidence_from_snapshot(snapshot)


@router.get(
    "/api/sessions/{thread_id}/research-tree",
    response_model=ResearchTreeResponse,
)
async def get_session_research_tree_api(
    thread_id: str,
    request: Request,
) -> ResearchTreeResponse:
    principal = main_attr("_resolve_request_principal")(request)

    try:
        snapshot = main_attr("_session_manager_with_owner")(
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

    except (
        SessionManagerError,
        ValueError,
    ) as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

    tree, quality = (
        _research_observability_from_snapshot(
            snapshot
        )
    )

    return ResearchTreeResponse(
        thread_id=thread_id,
        tree=tree,
        quality=quality,
    )


def _run_evidence_summary(
    thread_id: str,
) -> RunEvidenceSummary:
    try:
        snapshot = main_attr("session_manager").get_state(
            thread_id,
        )
    except Exception:
        return RunEvidenceSummary()

    raw_state = snapshot.get(
        "state",
        {},
    )

    if not isinstance(raw_state, Mapping):
        return RunEvidenceSummary()

    artifacts = raw_state.get(
        "deepsearch_artifacts",
        {},
    )

    if not isinstance(artifacts, Mapping):
        artifacts = {}

    sources = (
        raw_state.get("sources")
        or artifacts.get("sources")
        or []
    )

    claims = artifacts.get(
        "claims",
        [],
    )

    unsupported_count = 0

    if isinstance(claims, list):
        for claim in claims:
            if not isinstance(claim, Mapping):
                continue

            status = str(
                claim.get("status", "")
            ).lower()

            if status in {
                "unsupported",
                "contradicted",
            }:
                unsupported_count += 1

    quality = (
        raw_state.get("quality_summary")
        or artifacts.get("quality_summary")
        or {}
    )

    if not isinstance(quality, Mapping):
        quality = {}

    freshness_summary = (
        artifacts.get("freshness_summary")
        or raw_state.get("freshness_summary")
        or {}
    )
    if not isinstance(freshness_summary, Mapping):
        freshness_summary = {}

    def as_float(value: Any) -> float | None:
        try:
            return None if value is None else float(value)
        except (TypeError, ValueError):
            return None

    def as_int(value: Any) -> int | None:
        if value is None or isinstance(value, bool):
            return None
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError):
            return None

    freshness_ratio = as_float(
        freshness_summary.get("fresh_30_ratio")
    )

    citation = quality.get(
        "citation_coverage",
        quality.get("citation_coverage_score"),
    )

    query_coverage = quality.get(
        "query_coverage_score",
    )

    if query_coverage is None:
        nested = quality.get(
            "query_coverage"
        )

        if isinstance(nested, Mapping):
            query_coverage = nested.get(
                "score"
            )

    verifier = artifacts.get("claim_verifier", {})
    if not isinstance(verifier, Mapping):
        verifier = {}

    verifier_verified = as_int(
        quality.get(
            "claim_verifier_verified",
            verifier.get("verified_count"),
        )
    )
    verifier_unsupported = as_int(
        quality.get(
            "claim_verifier_unsupported",
            verifier.get("unsupported_count"),
        )
    )
    verifier_contradicted = as_int(
        quality.get(
            "claim_verifier_contradicted",
            verifier.get("contradicted_count"),
        )
    )
    verifier_total = as_int(
        quality.get("claim_verifier_total")
    )
    if verifier_total is None and all(
        count is not None
        for count in (
            verifier_verified,
            verifier_unsupported,
            verifier_contradicted,
        )
    ):
        verifier_total = (
            verifier_verified
            + verifier_unsupported
            + verifier_contradicted
        )

    freshness_warning = quality.get("freshness_warning")
    if not isinstance(freshness_warning, str) or not freshness_warning.strip():
        freshness_warning = None
    else:
        freshness_warning = freshness_warning.strip()

    return RunEvidenceSummary(
        sources_count=(
            len(sources)
            if isinstance(sources, list)
            else 0
        ),
        unsupported_claims_count=unsupported_count,
        freshness_ratio_30d=freshness_ratio,
        citation_coverage=as_float(citation),
        query_coverage_score=as_float(
            query_coverage
        ),
        freshness_warning=freshness_warning,
        claim_verifier_total=verifier_total,
        claim_verifier_verified=verifier_verified,
        claim_verifier_unsupported=verifier_unsupported,
        claim_verifier_contradicted=verifier_contradicted,
    )


@router.get("/api/runs")
async def list_runs_api(
    request: Request,
) -> dict[str, Any]:
    principal = main_attr("_resolve_request_principal")(
        request,
    )

    runs = main_attr("metrics_registry").all()

    if main_attr("_active_api_key")():
        visible_runs = []

        for run in runs:
            thread_id = str(
                run.get("run_id", "")
            )

            owner_id = main_attr("_thread_owners").get(
                thread_id,
            )

            if owner_id == principal.user_id:
                visible_runs.append(run)

        runs = visible_runs

    return {
        "runs": runs,
        "count": len(runs),
    }


@router.get(
    "/api/runs/{thread_id}",
    response_model=RunMetricsResponse,
)
async def get_run_metrics_api(
    thread_id: str,
    request: Request,
) -> RunMetricsResponse:
    principal = main_attr("_resolve_request_principal")(
        request,
    )

    if main_attr("_active_api_key")():
        main_attr("_assert_thread_owner")(
            thread_id,
            principal,
        )

    metrics = main_attr("metrics_registry").get(
        thread_id,
    )

    if metrics is None:
        raise HTTPException(
            status_code=404,
            detail="运行记录不存在。",
        )

    payload = metrics.to_dict()

    return RunMetricsResponse(
        **payload,
        evidence_summary=_run_evidence_summary(
            thread_id,
        ),
    )


@router.get("/api/traces/{thread_id}")
async def get_traces_api(
    thread_id: str,
    request: Request,
) -> dict[str, Any]:
    if not getattr(
        main_attr("settings"),
        "enable_tracing",
        False,
    ):
        raise HTTPException(
            status_code=400,
            detail="Tracing 未启用。",
        )

    principal = main_attr("_resolve_request_principal")(
        request,
    )
    main_attr("_assert_thread_owner")(
        thread_id,
        principal,
    )

    from common.tracing import get_trace

    trace = get_trace(thread_id)

    if trace is None:
        raise HTTPException(
            status_code=404,
            detail="未找到线程追踪记录。",
        )

    return trace


@router.get("/api/traces/{thread_id}/summary")
async def get_trace_summary_api(
    thread_id: str,
    request: Request,
) -> dict[str, Any]:
    if not getattr(
        main_attr("settings"),
        "enable_tracing",
        False,
    ):
        raise HTTPException(
            status_code=400,
            detail="Tracing 未启用。",
        )

    principal = main_attr("_resolve_request_principal")(
        request,
    )
    main_attr("_assert_thread_owner")(
        thread_id,
        principal,
    )

    from common.tracing import get_trace_summary

    summary = get_trace_summary(
        thread_id,
    )

    if summary is None:
        raise HTTPException(
            status_code=404,
            detail="未找到线程追踪记录。",
        )

    return summary


@router.get("/api/traces/{thread_id}/all")
async def get_all_traces_api(
    thread_id: str,
    request: Request,
) -> dict[str, Any]:
    if not getattr(
        main_attr("settings"),
        "enable_tracing",
        False,
    ):
        raise HTTPException(
            status_code=400,
            detail="Tracing 未启用。",
        )

    principal = main_attr("_resolve_request_principal")(
        request,
    )
    main_attr("_assert_thread_owner")(
        thread_id,
        principal,
    )

    from common.tracing import get_all_traces

    traces = get_all_traces(
        thread_id,
    )

    return {
        "thread_id": thread_id,
        "count": len(traces),
        "traces": traces,
    }
