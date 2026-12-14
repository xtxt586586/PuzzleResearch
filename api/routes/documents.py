from __future__ import annotations

from typing import Any

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from api.deps import main_attr
from tools.document_store import DocumentStoreError

router = APIRouter()


@router.post("/api/documents/upload")
async def upload_document_api(
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    main_attr("_require_rag_enabled")()

    content = await file.read()

    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="文件大小不能超过 50MB。",
        )

    filename = file.filename or ""

    try:
        result = main_attr("_rag_store_for_request")(
            request,
        ).add_document(
            filename,
            content,
        )
    except DocumentStoreError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    return {
        **result,
        "message": (
            f"文档已上传，共生成 "
            f"{result['chunks']} 个文本块。"
        ),
    }


@router.get("/api/documents/list")
async def list_documents_api(
    request: Request,
    limit: int = 100,
) -> dict[str, Any]:
    main_attr("_require_rag_enabled")()

    try:
        store = main_attr("_rag_store_for_request")(
            request,
        )

        return {
            "total_chunks": store.count(),
            "documents": store.list_documents(
                limit,
            ),
        }
    except DocumentStoreError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc


@router.delete("/api/documents/{source:path}")
async def delete_document_api(
    source: str,
    request: Request,
) -> dict[str, Any]:
    main_attr("_require_rag_enabled")()

    try:
        result = main_attr("_rag_store_for_request")(
            request,
        ).delete_document(source)
    except DocumentStoreError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

    if not result.get("success"):
        raise HTTPException(
            status_code=404,
            detail=result.get(
                "error",
                "文档不存在。",
            ),
        )

    return result


@router.post("/api/documents/search")
async def search_documents_api(
    request: Request,
    query: str,
    n_results: int = 5,
) -> dict[str, Any]:
    main_attr("_require_rag_enabled")()

    if not query.strip():
        raise HTTPException(
            status_code=400,
            detail="搜索内容不能为空。",
        )

    try:
        results = main_attr("_rag_store_for_request")(
            request,
        ).search(
            query,
            n_results,
        )
    except DocumentStoreError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    return {
        "query": query,
        "results": results,
    }
