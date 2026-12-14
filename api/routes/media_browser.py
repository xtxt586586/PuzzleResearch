from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timezone
import logging
from time import monotonic
from types import SimpleNamespace
from typing import Any

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from api.deps import main_attr
from api.schemas import ASRRequest, TTSRequest
from common.audio_services import AVAILABLE_VOICES, DEFAULT_VOICE, VALID_AUDIO_FORMATS
from typing import TYPE_CHECKING
from tools.browser_stream import BrowserStreamError

if TYPE_CHECKING:
    from tools.browser_stream import BrowserLiveView

logger = logging.getLogger("puzzleresearch")


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


router = APIRouter()


@router.post(
    "/api/asr/recognize",
    response_model=None,
)
async def recognize_speech(
    payload: ASRRequest,
) -> JSONResponse | dict[str, Any]:
    service = main_attr("get_asr_service")(
        main_attr("_dashscope_api_key")()
    )

    if not service.enabled:
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "text": "",
                "error": (
                    "ASR service not available."
                ),
            },
        )

    normalized_format = payload.format.strip().lower()

    if normalized_format not in VALID_AUDIO_FORMATS:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "text": "",
                "error": "Unsupported audio format.",
            },
        )

    if not 8000 <= payload.sample_rate <= 48000:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "text": "",
                "error": (
                    "Sample rate must be between "
                    "8000 and 48000 Hz."
                ),
            },
        )

    try:
        audio_bytes = base64.b64decode(
            payload.audio_data,
            validate=True,
        )
    except Exception as exc:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "text": "",
                "error": (
                    f"Invalid base64 audio data: {exc}"
                ),
            },
        )

    if not audio_bytes:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "text": "",
                "error": "Audio data cannot be empty.",
            },
        )

    if len(audio_bytes) > main_attr("_audio_max_bytes")():
        return JSONResponse(
            status_code=413,
            content={
                "success": False,
                "text": "",
                "error": "Audio file is too large.",
            },
        )

    result = await asyncio.to_thread(
        service.recognize_bytes,
        audio_bytes,
        format=normalized_format,
        sample_rate=payload.sample_rate,
        language_hints=payload.language_hints
        or ["zh", "en"],
    )

    if result.get("success"):
        return {
            "success": True,
            "text": result.get("text", ""),
            "metrics": result.get("metrics", {}),
        }

    return {
        "success": False,
        "text": "",
        "error": result.get(
            "error",
            "ASR request failed.",
        ),
    }


@router.post("/api/asr/upload")
async def recognize_speech_upload(
    file: UploadFile = File(...),
    sample_rate: int = 16000,
) -> dict[str, Any]:
    if not 8000 <= sample_rate <= 48000:
        raise HTTPException(
            status_code=400,
            detail=(
                "Sample rate must be between "
                "8000 and 48000 Hz."
            ),
        )

    filename = file.filename or "audio.wav"
    extension = (
        filename.rsplit(".", 1)[-1].lower()
        if "." in filename
        else "wav"
    )

    if extension not in VALID_AUDIO_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported audio format "
                f"'.{extension}'."
            ),
        )

    audio_bytes = await file.read()

    if len(audio_bytes) > main_attr("_audio_max_bytes")():
        raise HTTPException(
            status_code=413,
            detail="Audio file is too large.",
        )

    service = main_attr("get_asr_service")(
        main_attr("_dashscope_api_key")()
    )

    if not service.enabled:
        raise HTTPException(
            status_code=503,
            detail="ASR service not available.",
        )

    result = await asyncio.to_thread(
        service.recognize_bytes,
        audio_bytes,
        format=extension,
        sample_rate=sample_rate,
        language_hints=["zh", "en"],
    )

    if result.get("success"):
        return {
            "success": True,
            "text": result.get("text", ""),
            "metrics": result.get("metrics", {}),
        }

    return {
        "success": False,
        "text": "",
        "error": result.get(
            "error",
            "ASR request failed.",
        ),
    }


@router.get("/api/asr/status")
async def get_asr_status() -> dict[str, Any]:
    api_key = main_attr("_dashscope_api_key")()
    service = main_attr("get_asr_service")(api_key)

    return {
        "enabled": service.enabled,
        "api_key_configured": bool(api_key),
        "last_error": service.last_error,
        "last_error_time": (
            datetime.fromtimestamp(
                service.last_error_time,
                timezone.utc,
            ).isoformat()
            if service.last_error_time
            else None
        ),
    }


@router.post("/api/tts/synthesize")
async def synthesize_speech(
    payload: TTSRequest,
) -> dict[str, Any]:
    service = main_attr("get_tts_service")(
        main_attr("_dashscope_api_key")()
    )

    if not service.enabled:
        raise HTTPException(
            status_code=503,
            detail="TTS service not available.",
        )

    result = await asyncio.to_thread(
        service.synthesize,
        payload.text,
        voice=payload.voice,
    )

    if result.get("success"):
        return {
            "success": True,
            "audio": result.get("audio", ""),
            "format": result.get("format", "mp3"),
            "voice": result.get(
                "voice",
                payload.voice,
            ),
        }

    return {
        "success": False,
        "error": result.get(
            "error",
            "TTS request failed.",
        ),
    }


@router.get("/api/tts/voices")
async def get_tts_voices() -> dict[str, Any]:
    return {
        "voices": AVAILABLE_VOICES,
        "default": DEFAULT_VOICE,
    }


@router.get("/api/tts/status")
async def get_tts_status() -> dict[str, Any]:
    api_key = main_attr("_dashscope_api_key")()
    service = main_attr("get_tts_service")(api_key)

    return {
        "enabled": service.enabled,
        "api_key_configured": bool(api_key),
        "last_error": service.last_error,
        "last_error_time": (
            datetime.fromtimestamp(
                service.last_error_time,
                timezone.utc,
            ).isoformat()
            if service.last_error_time
            else None
        ),
    }


@router.get(
    "/api/screenshots/{filename}",
    response_model=None,
)
async def get_screenshot(
    filename: str,
) -> FileResponse:
    path = main_attr("_screenshot_store")().get_path(
        filename
    )

    if path is None:
        raise HTTPException(
            status_code=404,
            detail="Screenshot not found",
        )

    media_type = (
        "image/png"
        if path.suffix.lower() == ".png"
        else "image/jpeg"
    )

    return FileResponse(
        path,
        media_type=media_type,
        headers={
            "Cache-Control": (
                "public, max-age=3600"
            ),
        },
    )


@router.get("/api/screenshots")
async def list_screenshots(
    request: Request,
    thread_id: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    principal = main_attr("_resolve_request_principal")(
        request
    )

    if main_attr("_active_api_key")():
        if not thread_id:
            raise HTTPException(
                status_code=400,
                detail="thread_id is required",
            )

        main_attr("_assert_thread_owner")(
            thread_id,
            principal,
        )

    if limit < 1 or limit > 200:
        raise HTTPException(
            status_code=400,
            detail="limit 必须在 1 到 200 之间。",
        )

    screenshots = (
        main_attr("_screenshot_store")().list_screenshots(
            thread_id=thread_id,
            limit=limit,
        )
    )

    return {
        "screenshots": screenshots,
        "count": len(screenshots),
        "thread_id": thread_id,
    }


@router.post("/api/screenshots/cleanup")
async def cleanup_screenshots() -> dict[str, Any]:
    deleted_count = await asyncio.to_thread(
        main_attr("_screenshot_store")().cleanup_old
    )

    return {
        "status": "completed",
        "deleted_count": deleted_count,
        "timestamp": _timestamp(),
    }


@router.get("/api/browser/{thread_id}/info")
async def get_browser_session_info(
    thread_id: str,
    request: Request,
) -> dict[str, Any]:
    principal = main_attr("_resolve_request_principal")(
        request
    )

    main_attr("_assert_thread_owner")(
        thread_id,
        principal,
    )

    session = main_attr("browser_sessions").peek(
        thread_id
    )
    page = (
        session.current
        if session is not None
        else None
    )
    browser_use_snapshot = None
    if page is None:
        browser_use_session = main_attr("browser_use_sessions").peek(
            thread_id
        )
        if browser_use_session is not None:
            try:
                browser_use_snapshot = await asyncio.to_thread(
                    browser_use_session.snapshot
                )
            except Exception as exc:
                logger.debug(
                    "Could not inspect browser_use session for thread %s: %s",
                    thread_id,
                    type(exc).__name__,
                )

    current_url = (
        page.url
        if page is not None
        else browser_use_snapshot.get("url")
        if browser_use_snapshot is not None
        else None
    )
    title = (
        page.title
        if page is not None
        else browser_use_snapshot.get("title")
        if browser_use_snapshot is not None
        else None
    )

    return {
        "active": page is not None or browser_use_snapshot is not None,
        "thread_id": thread_id,
        "mode": "local" if current_url else None,
        "source": (
            "browser_session"
            if page is not None
            else "browser_use"
            if browser_use_snapshot is not None
            else None
        ),
        "cdp_endpoint": None,
        "current_url": current_url,
        "title": title,
    }


@router.post("/api/browser/{thread_id}/screenshot")
async def trigger_browser_screenshot(
    thread_id: str,
    request: Request,
) -> dict[str, Any]:
    principal = main_attr("_resolve_request_principal")(
        request
    )

    main_attr("_assert_thread_owner")(
        thread_id,
        principal,
    )

    session = main_attr("browser_sessions").peek(
        thread_id
    )
    page = session.current if session is not None else None
    browser_use_session = (
        main_attr("browser_use_sessions").peek(thread_id)
        if page is None
        else None
    )

    if page is None and browser_use_session is None:
        return {
            "success": False,
            "error": "No active browser session",
        }

    try:
        if browser_use_session is not None:
            captured = await asyncio.to_thread(
                browser_use_session.capture_screenshot
            )
            if captured is None:
                return {
                    "success": False,
                    "error": "No active browser session",
                }
            metadata = captured.get("metadata", {})
            image_data = captured["image_data"]
            page_url = str(metadata.get("url") or "")
        else:
            page_url = page.url
            captured = await main_attr("capture_url_screenshot")(
                page_url,
                full_page=True,
                quality=85,
            )
            metadata = captured.get(
                "metadata",
                {},
            )
            image_data = base64.b64decode(
                captured["data"]
            )

        saved = main_attr("_screenshot_store")().save_screenshot(
            image_data,
            action="browser_manual",
            thread_id=thread_id,
            page_url=page_url,
            metadata=metadata,
        )

        emitter = await main_attr("get_emitter")(
            thread_id
        )

        await emitter.emit(
            "tool_screenshot",
            {
                "tool": "browser",
                "action": "manual",
                "url": saved["url"],
                "filename": saved["filename"],
                "page_url": page_url,
                "title": metadata.get("title"),
                "mime_type": saved["mime_type"],
            },
        )

        return {
            "success": True,
            "screenshot_url": saved["url"],
            "filename": saved["filename"],
            "page_url": page_url,
        }

    except BrowserStreamError as exc:
        return {
            "success": False,
            "error": str(exc),
        }

    except Exception as exc:
        return {
            "success": False,
            "error": f"浏览器截图失败：{exc}",
        }


@router.websocket("/api/browser/{thread_id}/stream")
async def browser_stream(
    websocket: WebSocket,
    thread_id: str,
) -> None:
    try:
        principal = main_attr("_resolve_request_principal")(websocket)
        configured_header = (
            str(
                getattr(
                    main_attr("settings"),
                    "auth_user_header",
                    "X-PuzzleResearch-User",
                )
                or "X-PuzzleResearch-User"
            ).strip()
        )
        principal_id = (
            websocket.headers.get(configured_header)
            or websocket.headers.get("X-PuzzleResearch-User")
            or websocket.headers.get("x-user-id")
            or websocket.headers.get("user-id")
            or ""
        ).strip()
        if main_attr("_active_api_key")() and not principal_id:
            await websocket.close(code=4403)
            return
        main_attr("_assert_thread_owner")(thread_id, principal)
    except HTTPException as exc:
        close_code = {
            401: 4401,
            403: 4403,
            404: 4404,
        }.get(exc.status_code, 4403)
        await websocket.close(code=close_code)
        return

    await websocket.accept()

    session = main_attr("browser_sessions").peek(
        thread_id
    )
    browser_session = None
    browser_use_session = None

    current_page = (
        session.current
        if session is not None
        else None
    )
    browser_use_snapshot = None
    if current_page is None:
        browser_use_session = main_attr("browser_use_sessions").peek(
            thread_id
        )
        if browser_use_session is not None:
            try:
                browser_use_snapshot = await asyncio.to_thread(
                    browser_use_session.snapshot
                )
            except Exception as exc:
                logger.debug(
                    "Could not inspect browser_use session for thread %s: %s",
                    thread_id,
                    type(exc).__name__,
                )
            if browser_use_snapshot is not None:
                current_page = SimpleNamespace(
                    url=browser_use_snapshot.get("url", ""),
                    title=browser_use_snapshot.get("title", ""),
                )
    elif current_page is not None:
        browser_session = session

    await websocket.send_json(
        {
            "type": "status",
            "thread_id": thread_id,
            "active": current_page is not None,
            "mode": "local",
            "source": (
                "browser_use"
                if browser_use_snapshot is not None
                else "browser_session"
                if current_page is not None
                else None
            ),
            "current_url": (
                current_page.url
                if current_page is not None
                else None
            ),
            "title": (
                current_page.title
                if current_page is not None
                else None
            ),
        }
    )

    connection_gauge = main_attr("ws_active_connections").labels(
        "browser_stream"
    )
    connection_gauge.inc()

    view: BrowserLiveView | None = None
    frame_task: asyncio.Task | None = None
    streaming = False
    preview_requested = False
    pending_quality = 70
    pending_max_fps = 5

    async def safe_send(
        payload: dict[str, Any],
    ) -> bool:
        try:
            await websocket.send_json(payload)
            return True
        except (
            WebSocketDisconnect,
            RuntimeError,
        ):
            main_attr("browser_ws_dropped_messages_total").labels(
                "browser_stream"
            ).inc()
            return False

    async def stop_stream() -> None:
        nonlocal frame_task
        nonlocal streaming
        nonlocal view

        streaming = False

        if frame_task is not None:
            frame_task.cancel()

            try:
                await frame_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

            frame_task = None

        if view is not None:
            await view.stop()
            view = None

    async def ensure_live_view() -> main_attr("BrowserLiveView"):
        nonlocal view

        if current_page is None:
            raise BrowserStreamError("No active browser session")

        if view is None:
            candidate = main_attr("BrowserLiveView")()
            try:
                await candidate.start(current_page.url)
            except Exception:
                await candidate.stop()
                raise
            view = candidate

        return view

    async def refresh_browser_session() -> bool:
        nonlocal browser_session
        nonlocal browser_use_session
        nonlocal current_page

        http_session = main_attr("browser_sessions").peek(thread_id)
        http_page = http_session.current if http_session is not None else None
        if http_page is not None:
            browser_session = http_session
            browser_use_session = None
            current_page = http_page
            return True

        candidate = main_attr("browser_use_sessions").peek(thread_id)
        if candidate is None:
            browser_session = None
            browser_use_session = None
            current_page = None
            return False

        try:
            snapshot = await asyncio.to_thread(candidate.snapshot)
        except Exception as exc:
            logger.debug(
                "Could not inspect browser_use session for thread %s: %s",
                thread_id,
                type(exc).__name__,
            )
            browser_session = None
            browser_use_session = None
            current_page = None
            return False

        if snapshot is None:
            browser_session = None
            browser_use_session = None
            current_page = None
            return False

        browser_session = None
        browser_use_session = candidate
        current_page = SimpleNamespace(
            url=snapshot.get("url", ""),
            title=snapshot.get("title", ""),
        )
        return True

    async def start_browser_stream(
        quality: int,
        max_fps: int,
    ) -> None:
        nonlocal view
        nonlocal frame_task
        nonlocal streaming

        if browser_use_session is None:
            view = main_attr("BrowserLiveView")()
            try:
                await view.start(current_page.url)
            except BrowserStreamError as exc:
                await view.stop()
                view = None
                await safe_send(
                    {
                        "type": "error",
                        "message": str(exc),
                    }
                )
                return

        streaming = True
        await safe_send(
            {
                "type": "status",
                "message": "started",
                "quality": quality,
                "max_fps": max_fps,
            }
        )
        frame_task = asyncio.create_task(
            stream_frames(
                quality=quality,
                max_fps=max_fps,
            )
        )

    async def handle_input_action(
        action_name: str,
        payload: dict[str, Any],
    ) -> None:
        request_id = payload.get("id")
        ack: dict[str, Any] = {
            "type": "ack",
            "ok": False,
            "action": action_name,
            "timestamp": datetime.now(timezone.utc).timestamp(),
        }
        if request_id is not None and str(request_id).strip():
            ack["id"] = str(request_id).strip()

        try:
            if browser_use_session is not None:
                metadata = await asyncio.to_thread(
                    browser_use_session.perform_preview_action,
                    action_name,
                    payload,
                )
            else:
                active_view = await ensure_live_view()
                metadata = await active_view.perform_action(
                    action_name,
                    payload,
                )

            if current_page is not None and isinstance(metadata, dict):
                url = metadata.get("url")
                title = metadata.get("title")
                if isinstance(url, str) and url:
                    current_page.url = url
                if isinstance(title, str):
                    current_page.title = title

            ack["ok"] = True
            if metadata:
                ack["metadata"] = metadata
        except Exception as exc:
            ack["error"] = str(exc) or exc.__class__.__name__

        await safe_send(ack)

    async def stream_frames(
        *,
        quality: int,
        max_fps: int,
    ) -> None:
        nonlocal streaming

        interval = 1.0 / max(
            int(max_fps or 5),
            1,
        )

        while streaming and (
            browser_use_session is not None or view is not None
        ):
            started_at = monotonic()

            try:
                if browser_use_session is not None:
                    captured = await asyncio.to_thread(
                        browser_use_session.capture_screenshot,
                        full_page=False,
                        quality=quality,
                    )
                    if captured is None:
                        raise BrowserStreamError(
                            "浏览器实时预览尚未启动。"
                        )
                    frame = {
                        "data": base64.b64encode(
                            captured["image_data"]
                        ).decode("ascii"),
                        "metadata": captured.get("metadata", {}),
                    }
                else:
                    frame = await view.capture(
                        full_page=False,
                        quality=quality,
                    )

                main_attr("browser_ws_frames_total").labels(
                    "screenshot"
                ).inc()
                sent = await safe_send(
                    {
                        "type": "frame",
                        "source": (
                            "browser_use"
                            if browser_use_session is not None
                            else "playwright"
                        ),
                        "data": frame["data"],
                        "metadata": frame.get(
                            "metadata",
                            {},
                        ),
                        "timestamp": (
                            datetime.now(
                                timezone.utc
                            ).isoformat()
                        ),
                    }
                )

                if not sent:
                    streaming = False
                    break

            except BrowserStreamError as exc:
                streaming = False

                await safe_send(
                    {
                        "type": "error",
                        "message": str(exc),
                    }
                )
                break

            except Exception as exc:
                streaming = False

                await safe_send(
                    {
                        "type": "error",
                        "message": (
                            f"浏览器帧捕获失败：{exc}"
                        ),
                    }
                )
                break

            elapsed = monotonic() - started_at
            remaining = interval - elapsed

            if remaining > 0:
                await asyncio.sleep(
                    remaining
                )

    receive_task = asyncio.create_task(
        websocket.receive_json()
    )

    try:
        while True:
            timeout = (
                0.5
                if preview_requested
                else None
            )
            completed, _ = await asyncio.wait(
                {receive_task},
                timeout=timeout,
            )

            if not completed:
                previous_session = (
                    browser_use_session
                    if browser_use_session is not None
                    else browser_session
                )
                previous_page = current_page
                was_active = current_page is not None
                if await refresh_browser_session():
                    current_session = (
                        browser_use_session
                        if browser_use_session is not None
                        else browser_session
                    )
                    session_changed = current_session is not previous_session
                    page_changed = (
                        browser_use_session is None
                        and current_page is not previous_page
                    )
                    if not was_active or session_changed or page_changed:
                        if streaming:
                            await stop_stream()
                        await safe_send(
                            {
                                "type": "status",
                                "thread_id": thread_id,
                                "active": True,
                                "mode": "local",
                                "source": (
                                    "browser_use"
                                    if browser_use_session is not None
                                    else "browser_session"
                                ),
                                "current_url": current_page.url,
                                "title": current_page.title,
                            }
                        )
                    if preview_requested and not streaming and (
                        not was_active or session_changed or page_changed
                    ):
                        await start_browser_stream(
                            pending_quality,
                            pending_max_fps,
                        )
                elif was_active:
                    await stop_stream()
                    await safe_send(
                        {
                            "type": "status",
                            "thread_id": thread_id,
                            "active": False,
                            "mode": "local",
                            "source": None,
                            "current_url": None,
                            "title": None,
                            "message": "waiting_for_browser",
                        }
                    )
                continue

            payload = receive_task.result()
            receive_task = asyncio.create_task(
                websocket.receive_json()
            )

            action = str(
                payload.get(
                    "action",
                    "",
                )
            ).strip().lower()

            if action == "stop":
                preview_requested = False
                await stop_stream()

                await safe_send(
                    {
                        "type": "status",
                        "message": "stopped",
                    }
                )
                continue

            if action == "start":
                preview_requested = True
                pending_quality = max(
                    1,
                    min(
                        int(payload.get("quality", 70) or 70),
                        100,
                    ),
                )
                pending_max_fps = max(
                    1,
                    min(
                        int(payload.get("max_fps", 5) or 5),
                        15,
                    ),
                )
                if streaming:
                    await safe_send(
                        {
                            "type": "status",
                            "message": (
                                "浏览器帧流已经运行。"
                            ),
                        }
                    )
                    continue

                if current_page is None:
                    await refresh_browser_session()

                if current_page is None:
                    await safe_send(
                        {
                            "type": "status",
                            "message": "waiting_for_browser",
                            "active": False,
                        }
                    )
                    continue

                await start_browser_stream(
                    pending_quality,
                    pending_max_fps,
                )
                continue

            if action == "capture":
                if current_page is None:
                    await safe_send(
                        {
                            "type": "error",
                            "message": (
                                "No active browser session"
                            ),
                        }
                    )
                    continue

                temporary_view = False

                if browser_use_session is None and view is None:
                    view = main_attr("BrowserLiveView")()
                    temporary_view = True

                    try:
                        await view.start(
                            current_page.url
                        )
                    except BrowserStreamError as exc:
                        await view.stop()
                        view = None

                        await safe_send(
                            {
                                "type": "error",
                                "message": str(exc),
                            }
                        )
                        continue

                try:
                    quality = int(
                        payload.get("quality", 85) or 85
                    )
                    if browser_use_session is not None:
                        captured = await asyncio.to_thread(
                            browser_use_session.capture_screenshot,
                            full_page=False,
                            quality=quality,
                        )
                        if captured is None:
                            raise BrowserStreamError(
                                "浏览器实时预览尚未启动。"
                            )
                        frame = {
                            "data": base64.b64encode(
                                captured["image_data"]
                            ).decode("ascii"),
                            "metadata": captured.get("metadata", {}),
                        }
                    else:
                        frame = await view.capture(
                            full_page=False,
                            quality=quality,
                        )

                    main_attr("browser_ws_frames_total").labels(
                        "screenshot"
                    ).inc()
                    await safe_send(
                        {
                            "type": "frame",
                            "source": (
                                "browser_use"
                                if browser_use_session is not None
                                else "playwright"
                            ),
                            "data": frame["data"],
                            "metadata": frame.get(
                                "metadata",
                                {},
                            ),
                            "timestamp": (
                                datetime.now(
                                    timezone.utc
                                ).isoformat()
                            ),
                        }
                    )

                except BrowserStreamError as exc:
                    await safe_send(
                        {
                            "type": "error",
                            "message": str(exc),
                        }
                    )
                except Exception as exc:
                    await safe_send(
                        {
                            "type": "error",
                            "message": f"浏览器截图失败：{exc}",
                        }
                    )

                finally:
                    if temporary_view:
                        await view.stop()
                        view = None

                continue

            if action in {"mouse", "scroll", "keyboard", "navigate"}:
                await handle_input_action(action, payload)
                continue

            await safe_send(
                {
                    "type": "ack",
                    "ok": False,
                    "action": action or "unknown",
                    "timestamp": datetime.now(timezone.utc).timestamp(),
                    **(
                        {"id": str(payload["id"]).strip()}
                        if payload.get("id") is not None
                        and str(payload.get("id")).strip()
                        else {}
                    ),
                    "error": f"Unsupported action: {action or 'unknown'}",
                }
            )

    except WebSocketDisconnect:
        pass

    finally:
        try:
            if not receive_task.done():
                receive_task.cancel()
                try:
                    await receive_task
                except asyncio.CancelledError:
                    pass
            await stop_stream()
        finally:
            connection_gauge.dec()
