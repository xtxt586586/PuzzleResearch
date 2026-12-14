from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from urllib.parse import urlsplit
from typing import Any

import httpx
from typing import Any

from common.config import settings
from tools.document_embeddings import build_embedding_provider
from tools.document_store import DocumentStoreError, LocalDocumentStore
from tools.registry import ToolDefinition


class DocumentSearchError(ValueError):
    """知识库搜索工具错误。"""


def _rag_provider() -> str:
    provider = str(getattr(settings, "rag_provider", "local") or "local").strip().lower()
    if provider not in {"local", "ragflow"}:
        raise DocumentSearchError("不支持的 RAG provider。")
    return provider


def _ragflow_dataset_ids() -> list[str]:
    raw = str(getattr(settings, "ragflow_dataset_ids", "") or "")
    return [item.strip() for item in raw.split(",") if item.strip()]


def _validated_ragflow_url() -> str:
    base_url = str(getattr(settings, "ragflow_base_url", "") or "").strip().rstrip("/")
    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise DocumentSearchError("RAGFlow base URL 必须是 http 或 https 地址。")
    if parsed.username or parsed.password or "@" in parsed.netloc:
        raise DocumentSearchError("RAGFlow URL 不允许内嵌认证信息。")
    return base_url


def _normalize_ragflow_chunks(payload: Any) -> list[dict[str, Any]]:
    data: Any = payload
    if isinstance(payload, Mapping):
        data = payload.get("data", payload)
    if isinstance(data, Mapping):
        data = data.get("chunks", data.get("rows", data.get("results", [])))
    if not isinstance(data, list):
        return []
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(data):
        if not isinstance(item, Mapping):
            continue
        text = str(
            item.get("text")
            or item.get("content")
            or item.get("highlight")
            or item.get("snippet")
            or ""
        ).strip()
        if not text:
            continue
        source = str(
            item.get("source")
            or item.get("document_name")
            or item.get("doc_name")
            or item.get("document_id")
            or item.get("doc_id")
            or "ragflow-document"
        ).strip()
        raw_index = item.get("chunk_index", item.get("position", index))
        try:
            chunk_index = max(0, int(raw_index or 0))
        except (TypeError, ValueError):
            chunk_index = index
        try:
            score = float(item.get("score", item.get("similarity", item.get("rerank_score", 0))) or 0)
        except (TypeError, ValueError):
            score = 0.0
        row = {
            "source": source,
            "chunk_index": chunk_index,
            "text": text,
            "score": score,
        }
        for key in ("document_id", "doc_id", "dataset_id", "metadata"):
            if item.get(key) is not None:
                row[key] = item[key]
        normalized.append(row)
    return normalized


def _search_ragflow_chunks(
    query: str,
    n_results: int,
    *,
    owner_id: str | None,
) -> list[dict[str, Any]]:
    if not str(owner_id or "").strip():
        raise DocumentSearchError("RAGFlow 检索需要已认证的 owner_id。")
    base_url = _validated_ragflow_url()
    dataset_ids = _ragflow_dataset_ids()
    if not dataset_ids:
        raise DocumentSearchError("RAGFlow 未配置 dataset_ids。")
    api_key = str(getattr(settings, "ragflow_api_key", "") or "").strip()
    if not api_key:
        raise DocumentSearchError("RAGFlow 未配置 API Key。")
    timeout = max(0.1, float(getattr(settings, "ragflow_timeout_s", 15.0) or 15.0))
    # owner_id is part of the provider request context. RAGFlow deployments
    # should enforce this field when mapping tenants to datasets.
    payload = {
        "question": query,
        "dataset_ids": dataset_ids,
        "top_k": n_results,
        "user_id": str(owner_id).strip()[:128],
        "metadata": {"owner_id": str(owner_id).strip()[:128]},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        with httpx.Client(timeout=timeout, follow_redirects=False) as client:
            response = client.post(
                f"{base_url}/api/v1/retrieval",
                headers=headers,
                json=payload,
            )
        response.raise_for_status()
        return _normalize_ragflow_chunks(response.json())
    except DocumentSearchError:
        raise
    except (httpx.HTTPError, ValueError, json.JSONDecodeError) as exc:
        raise DocumentSearchError(f"RAGFlow 检索请求失败：{type(exc).__name__}") from exc
    except Exception as exc:
        raise DocumentSearchError(f"RAGFlow 检索请求失败：{type(exc).__name__}") from exc


def _collection_name(owner_id: str | None = None) -> str:
    base = str(
        getattr(settings, "rag_collection_name", "puzzleresearch_documents")
        or "puzzleresearch_documents"
    ).strip()
    configured_api_key = (
        str(getattr(settings, "internal_api_key", "") or "").strip()
        or str(getattr(settings, "api_key", "") or "").strip()
    )
    owner = str(owner_id or "").strip()
    if configured_api_key and owner:
        suffix = hashlib.sha256(owner.encode("utf-8")).hexdigest()[:12]
        return f"{base}__u_{suffix}"
    return base


def _store(owner_id: str | None = None) -> LocalDocumentStore:
    return LocalDocumentStore(
        root=str(getattr(settings, "rag_store_path", "./data/chroma") or "./data/chroma"),
        collection_name=_collection_name(owner_id),
        embedding_provider=build_embedding_provider(settings),
    )


def rag_search(
    query: str,
    n_results: int = 5,
    *,
    owner_id: str | None = None,
) -> str:
    """搜索当前用户知识库中的文档片段并返回带来源的摘要。"""

    if not bool(getattr(settings, "rag_enabled", False)):
        return "RAG 未启用。请先在配置中启用文档知识库。"

    normalized_query = str(query or "").strip()
    if not normalized_query:
        raise DocumentSearchError("搜索内容不能为空。")
    if type(n_results) is not int or not 1 <= n_results <= 50:
        raise DocumentSearchError("n_results 必须是 1 到 50 之间的整数。")

    results = search_document_chunks(
        normalized_query,
        n_results=n_results,
        owner_id=owner_id,
    )

    if not results:
        return "未找到与查询相关的知识库文档。"

    parts: list[str] = []
    for index, result in enumerate(results, 1):
        source = str(result.get("source") or "unknown")
        score = float(result.get("score") or 0.0)
        content = str(result.get("text") or "").strip()
        parts.append(
            f"[{index}] 来源：{source}（相关度：{score:.2f}）\n{content[:1000]}"
        )
    return "\n\n---\n\n".join(parts)


def search_document_chunks(
    query: str,
    n_results: int = 5,
    *,
    owner_id: str | None = None,
) -> list[dict[str, Any]]:
    """统一的知识库检索门面；local 保持原有 owner-scoped store 兼容。"""
    normalized_query = str(query or "").strip()
    if not normalized_query:
        raise DocumentSearchError("搜索内容不能为空。")
    if type(n_results) is not int or not 1 <= n_results <= 50:
        raise DocumentSearchError("n_results 必须是 1 到 50 之间的整数。")
    if _rag_provider() == "ragflow":
        return _search_ragflow_chunks(normalized_query, n_results, owner_id=owner_id)
    try:
        return _store(owner_id).search(normalized_query, n_results)
    except DocumentStoreError as exc:
        raise DocumentSearchError(str(exc)) from exc


def has_indexed_documents(*, owner_id: str | None = None) -> bool:
    """Return whether the configured provider has documents for this tenant."""
    if _rag_provider() == "ragflow":
        # RAGFlow has no cheap, provider-independent count endpoint. A bounded
        # empty query is intentionally avoided; configured datasets are the
        # provider's index availability signal.
        if not str(owner_id or "").strip():
            return False
        _validated_ragflow_url()
        if not _ragflow_dataset_ids() or not str(getattr(settings, "ragflow_api_key", "") or "").strip():
            return False
        return True
    try:
        return _store(owner_id).count() > 0
    except DocumentStoreError as exc:
        raise DocumentSearchError(str(exc)) from exc


def build_document_search_tool_definition(
    *,
    owner_id: str | None = None,
) -> ToolDefinition:
    def search_documents(query: str, n_results: int = 5) -> str:
        return rag_search(query, n_results, owner_id=owner_id)

    return ToolDefinition(
        "rag_search",
        "搜索当前用户文档知识库中的相关片段，并返回来源和内容摘要。",
        search_documents,
    )


__all__ = [
    "DocumentSearchError",
    "build_document_search_tool_definition",
    "has_indexed_documents",
    "rag_search",
    "search_document_chunks",
]
