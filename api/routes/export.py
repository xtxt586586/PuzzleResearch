from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from api.deps import main_attr
from api.export_renderer import (
    _export_state_payload,
    _render_docx_report,
    _render_html_report,
    _render_markdown_report,
    _render_pdf_report,
)
from api.schemas import ReportExportRequest

router = APIRouter()


@router.get("/api/export/templates")
async def list_export_templates() -> dict[str, Any]:
    return {
        "templates": [
            {
                "id": "default",
                "name": "Default",
                "description": "标准研究报告模板。",
            },
            {
                "id": "academic",
                "name": "Academic",
                "description": "学术风格研究报告模板。",
            },
            {
                "id": "business",
                "name": "Business",
                "description": "商务风格研究报告模板。",
            },
            {
                "id": "minimal",
                "name": "Minimal",
                "description": "简洁研究报告模板。",
            },
        ]
    }


@router.post("/api/export/{thread_id}")
async def export_report_with_conversation_api(
    thread_id: str,
    payload: ReportExportRequest,
    request: Request,
    format: str = "html",
    title: str | None = None,
    template: str = "default",
):
    principal = main_attr("_require_owned_session")(
        thread_id,
        request,
    )
    snapshot = main_attr("_session_manager_with_owner")(
        "get_state",
        thread_id,
        owner_id=principal.user_id,
    )
    state = snapshot.get("state", {})
    if not isinstance(state, Mapping) or not (
        state.get("final_report")
        or state.get("draft_report")
    ):
        raise HTTPException(
            status_code=404,
            detail="该会话没有可导出的报告。",
        )

    existing = state.get("conversation_history", [])
    existing_conversation = (
        [
            {
                "role": str(message.get("role", "")),
                "content": str(message.get("content", "")),
            }
            for message in existing
            if isinstance(message, Mapping)
            and message.get("role") in {"user", "assistant"}
            and isinstance(message.get("content"), str)
        ]
        if isinstance(existing, list)
        else []
    )
    conversation = main_attr("_merge_conversation_history")(
        existing_conversation,
        main_attr("_to_conversation_history")(payload.messages),
    )

    await main_attr("chat_runtime").aupdate_state(
        thread_id=thread_id,
        values={"conversation_history": conversation},
    )

    return await export_report_api(
        thread_id,
        request,
        format=format,
        title=title,
        template=template,
    )


@router.get("/api/export/{thread_id}")
async def export_report_api(
    thread_id: str,
    request: Request,
    format: str = "html",
    title: str | None = None,
    template: str = "default",
):
    principal = main_attr("_require_owned_session")(
        thread_id,
        request,
    )

    snapshot = main_attr("_session_manager_with_owner")(
        "get_state",
        thread_id,
        owner_id=principal.user_id,
    )

    payload = _export_state_payload(
        thread_id,
        snapshot,
        title,
    )

    format_name = str(
        format or "html"
    ).strip().lower()

    if format_name == "json":
        return JSONResponse(
            content=payload,
            headers={
                "Content-Disposition": (
                    f'attachment; filename="'
                    f'report_{thread_id}.json"'
                ),
            },
        )

    if format_name in {
        "markdown",
        "md",
    }:
        content = _render_markdown_report(
            payload,
        ).encode("utf-8")

        return StreamingResponse(
            iter([content]),
            media_type="text/markdown",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="'
                    f'report_{thread_id}.md"'
                ),
            },
        )

    if format_name == "html":
        content = _render_html_report(
            payload,
            template,
        ).encode("utf-8")

        return StreamingResponse(
            iter([content]),
            media_type="text/html",
            headers={
                "Content-Disposition": (
                    f'inline; filename="'
                    f'report_{thread_id}.html"'
                ),
            },
        )

    if format_name == "pdf":
        try:
            content = _render_pdf_report(payload)
        except ImportError as exc:
            raise HTTPException(
                status_code=501,
                detail=str(exc),
            ) from exc
        return StreamingResponse(
            iter([content]),
            media_type="application/pdf",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="'
                    f'report_{thread_id}.pdf"'
                ),
            },
        )

    if format_name in {"doc", "docx"}:
        try:
            content = _render_docx_report(payload)
        except ImportError as exc:
            raise HTTPException(
                status_code=501,
                detail=str(exc),
            ) from exc
        return StreamingResponse(
            iter([content]),
            media_type=(
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.document"
            ),
            headers={
                "Content-Disposition": (
                    f'attachment; filename="'
                    f'report_{thread_id}.docx"'
                ),
            },
        )

    raise HTTPException(
        status_code=400,
        detail=(
            "不支持的导出格式。"
            "可用格式：json、markdown、html。"
        ),
    )
