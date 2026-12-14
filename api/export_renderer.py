from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from html import escape
from io import BytesIO
import json
import os
import textwrap
from typing import Any

from fastapi import HTTPException


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _export_state_payload(
    thread_id: str,
    snapshot: Mapping[str, Any],
    title: str | None,
) -> dict[str, Any]:
    state = snapshot.get(
        "state",
        {},
    )

    if not isinstance(state, Mapping):
        state = {}

    final_report = str(
        state.get("final_report")
        or state.get("draft_report")
        or ""
    ).strip()

    if not final_report:
        raise HTTPException(
            status_code=404,
            detail="该会话没有可导出的报告。",
        )

    def message_text(value: Any) -> str:
        if isinstance(value, str):
            return value.strip()

        if isinstance(value, list):
            parts: list[str] = []

            for item in value:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, Mapping):
                    text_value = item.get("text")
                    if isinstance(text_value, str):
                        parts.append(text_value)

            return "".join(parts).strip()

        if isinstance(value, Mapping):
            text_value = value.get("text")
            return (
                text_value.strip()
                if isinstance(text_value, str)
                else ""
            )

        return ""

    raw_messages = state.get("conversation_history")
    if not isinstance(raw_messages, list) or not raw_messages:
        raw_messages = state.get("messages", [])
    conversation: list[dict[str, str]] = []

    if isinstance(raw_messages, list):
        for message in raw_messages:
            if not isinstance(message, Mapping):
                continue

            raw_role = str(
                message.get("role")
                or message.get("type")
                or ""
            ).strip().lower()

            if raw_role in {"user", "human"}:
                role = "user"
            elif raw_role in {"assistant", "ai"}:
                role = "assistant"
            else:
                continue

            content = message_text(
                message.get("content")
            )

            if content:
                conversation.append(
                    {
                        "role": role,
                        "content": content,
                    }
                )

    artifacts = state.get(
        "deepsearch_artifacts",
        {},
    )

    if not isinstance(artifacts, Mapping):
        artifacts = {}

    sources = (
        state.get("sources")
        or artifacts.get("sources")
        or []
    )

    claims = artifacts.get(
        "claims",
        [],
    )

    fetched_pages = artifacts.get(
        "fetched_pages",
        [],
    )

    passages = artifacts.get(
        "passages",
        [],
    )

    quality = (
        state.get("quality_summary")
        or artifacts.get("quality_summary")
        or {}
    )

    if not isinstance(sources, list):
        sources = []

    if not isinstance(claims, list):
        claims = []

    if not isinstance(fetched_pages, list):
        fetched_pages = []

    if not isinstance(passages, list):
        passages = []

    if not isinstance(quality, Mapping):
        quality = {}

    return {
        "thread_id": thread_id,
        "title": (
            title.strip()
            if isinstance(title, str)
            and title.strip()
            else "Research Report"
        ),
        "report": final_report,
        "conversation": conversation,
        "sources": [
            dict(item)
            for item in sources
            if isinstance(item, Mapping)
        ],
        "claims": [
            dict(item)
            for item in claims
            if isinstance(item, Mapping)
        ],
        "fetched_pages": [
            dict(item)
            for item in fetched_pages
            if isinstance(item, Mapping)
        ],
        "passages": [
            dict(item)
            for item in passages
            if isinstance(item, Mapping)
        ],
        "quality": dict(quality),
        "exported_at": _timestamp(),
    }


def _render_markdown_report(
    payload: Mapping[str, Any],
) -> str:
    lines = [
        f"# {payload['title']}",
        "",
    ]

    conversation = payload.get("conversation", [])
    rendered_conversation = False

    if isinstance(conversation, list) and conversation:
        lines.extend(
            [
                "## Conversation",
                "",
            ]
        )

        for message in conversation:
            if not isinstance(message, Mapping):
                continue

            role = str(message.get("role", "")).lower()
            label = "User" if role == "user" else "Assistant"
            content = str(message.get("content", "")).strip()

            if not content:
                continue

            lines.extend(
                [
                    f"### {label}",
                    "",
                    content,
                    "",
                ]
            )
            rendered_conversation = True

    report = str(payload.get("report", "")).strip()
    latest_assistant = next(
        (
            str(message.get("content", "")).strip()
            for message in reversed(conversation)
            if isinstance(message, Mapping)
            and str(message.get("role", "")).lower()
            == "assistant"
        ),
        "",
    ) if isinstance(conversation, list) else ""

    if report and (
        not rendered_conversation
        or report != latest_assistant
    ):
        if rendered_conversation:
            lines.extend(
                [
                    "## Final Report",
                    "",
                ]
            )

        lines.extend([report, ""])

    quality = payload.get("quality", {})

    if isinstance(quality, Mapping) and quality:
        lines.extend(
            [
                "## Evidence Quality",
                "",
                "```json",
                json.dumps(
                    dict(quality),
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                ),
                "```",
                "",
            ]
        )

    claims = payload.get("claims", [])

    if isinstance(claims, list) and claims:
        lines.extend(["## Claim Verification", ""])

        for claim in claims:
            if not isinstance(claim, Mapping):
                continue

            claim_text = str(
                claim.get("claim") or "Claim"
            ).strip()
            status = str(
                claim.get("status") or "unknown"
            ).strip()
            score = claim.get("score")
            notes = str(
                claim.get("notes") or ""
            ).strip()

            lines.extend(
                [
                    f"### {claim_text}",
                    "",
                    f"- Status: {status}",
                ]
            )

            if score is not None:
                lines.append(f"- Score: {score}")

            if notes:
                lines.append(f"- Notes: {notes}")

            evidence_urls = claim.get(
                "evidence_urls",
                [],
            )

            if isinstance(evidence_urls, list) and evidence_urls:
                lines.append(
                    "- Evidence URLs: "
                    + ", ".join(
                        str(url)
                        for url in evidence_urls
                    )
                )

            lines.append("")

    passages = payload.get("passages", [])

    if isinstance(passages, list) and passages:
        lines.extend(["## Evidence Passages", ""])

        for index, passage in enumerate(passages, start=1):
            if not isinstance(passage, Mapping):
                continue

            heading = str(
                passage.get("heading")
                or passage.get("page_title")
                or f"Passage {index}"
            ).strip()
            text = str(
                passage.get("quote")
                or passage.get("text")
                or ""
            ).strip()
            url = str(
                passage.get("url") or ""
            ).strip()

            lines.extend(
                [
                    f"### {heading}",
                    "",
                    text,
                    "",
                ]
            )

            if url:
                lines.extend([f"Source: {url}", ""])

    sources = payload.get(
        "sources",
        [],
    )

    if isinstance(sources, list) and sources:
        lines.extend(
            [
                "## Sources",
                "",
            ]
        )

        for source in sources:
            if not isinstance(source, Mapping):
                continue

            url = str(
                source.get("url", "")
            ).strip()
            title = str(
                source.get("title")
                or url
                or "Source"
            ).strip()

            if url:
                lines.append(
                    f"- [{title}]({url})"
                )
            else:
                lines.append(
                    f"- {title}"
                )

        lines.append("")

    return "\n".join(lines)


def _render_html_report(
    payload: Mapping[str, Any],
    template: str,
) -> str:
    title = escape(
        str(payload["title"])
    )

    conversation = payload.get("conversation", [])
    conversation_items: list[str] = []

    if isinstance(conversation, list):
        for message in conversation:
            if not isinstance(message, Mapping):
                continue

            role = str(message.get("role", "")).lower()
            label = "User" if role == "user" else "Assistant"
            content = escape(
                str(message.get("content", "")).strip()
            ).replace("\n", "<br>\n")

            if content:
                conversation_items.append(
                    "<article class=\"conversation-message\">"
                    f"<h3>{label}</h3>"
                    f"<div>{content}</div>"
                    "</article>"
                )

    latest_assistant = next(
        (
            str(message.get("content", "")).strip()
            for message in reversed(conversation)
            if isinstance(message, Mapping)
            and str(message.get("role", "")).lower()
            == "assistant"
        ),
        "",
    ) if isinstance(conversation, list) else ""
    raw_report = str(payload.get("report", "")).strip()
    report_html = ""

    if raw_report and (
        not conversation_items
        or raw_report != latest_assistant
    ):
        report_html = (
            "<section class=\"final-report\">"
            "<h2>Final Report</h2>"
            "<main>"
            + escape(raw_report).replace("\n", "<br>\n")
            + "</main></section>"
        )

    conversation_html = ""

    if conversation_items:
        conversation_html = (
            "<section class=\"conversation\">"
            "<h2>Conversation</h2>"
            + "".join(conversation_items)
            + "</section>"
        )

    source_items: list[str] = []

    sources = payload.get(
        "sources",
        [],
    )

    if isinstance(sources, list):
        for source in sources:
            if not isinstance(source, Mapping):
                continue

            url = str(
                source.get("url", "")
            ).strip()

            label = escape(
                str(
                    source.get("title")
                    or url
                    or "Source"
                )
            )

            if url:
                source_items.append(
                    "<li>"
                    f'<a href="{escape(url)}">'
                    f"{label}</a>"
                    "</li>"
                )
            else:
                source_items.append(
                    f"<li>{label}</li>"
                )

    quality_html = ""
    quality = payload.get("quality", {})

    if isinstance(quality, Mapping) and quality:
        quality_html = (
            "<section class=\"evidence-quality\">"
            "<h2>Evidence Quality</h2>"
            "<pre>"
            + escape(
                json.dumps(
                    dict(quality),
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
            )
            + "</pre></section>"
        )

    claim_items: list[str] = []
    claims = payload.get("claims", [])

    if isinstance(claims, list):
        for claim in claims:
            if not isinstance(claim, Mapping):
                continue

            claim_text = escape(
                str(claim.get("claim") or "Claim")
            )
            status = escape(
                str(claim.get("status") or "unknown")
            )
            score = claim.get("score")
            notes = escape(
                str(claim.get("notes") or "")
            )
            details = (
                f"<strong>{claim_text}</strong>"
                f"<span>Status: {status}</span>"
            )

            if score is not None:
                details += f"<span>Score: {escape(str(score))}</span>"

            if notes:
                details += f"<p>{notes}</p>"

            claim_items.append(
                f"<li>{details}</li>"
            )

    claims_html = ""

    if claim_items:
        claims_html = (
            "<section class=\"claim-verification\">"
            "<h2>Claim Verification</h2>"
            "<ul>"
            + "".join(claim_items)
            + "</ul></section>"
        )

    passage_items: list[str] = []
    passages = payload.get("passages", [])

    if isinstance(passages, list):
        for index, passage in enumerate(passages, start=1):
            if not isinstance(passage, Mapping):
                continue

            heading = escape(
                str(
                    passage.get("heading")
                    or passage.get("page_title")
                    or f"Passage {index}"
                )
            )
            text = escape(
                str(
                    passage.get("quote")
                    or passage.get("text")
                    or ""
                )
            )
            url = str(passage.get("url") or "").strip()
            source = (
                f'<a href="{escape(url)}">Source</a>'
                if url
                else ""
            )

            passage_items.append(
                "<article class=\"evidence-passage\">"
                f"<h3>{heading}</h3>"
                f"<p>{text}</p>"
                f"{source}"
                "</article>"
            )

    passages_html = ""

    if passage_items:
        passages_html = (
            "<section class=\"evidence-passages\">"
            "<h2>Evidence Passages</h2>"
            + "".join(passage_items)
            + "</section>"
        )

    sources_html = ""

    if source_items:
        sources_html = (
            "<section>"
            "<h2>Sources</h2>"
            "<ul>"
            + "".join(source_items)
            + "</ul>"
            "</section>"
        )

    template_class = escape(
        template or "default"
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
body {{
    max-width: 900px;
    margin: 40px auto;
    padding: 0 24px;
    color: #202124;
    font-family: Arial, sans-serif;
    line-height: 1.7;
}}
body.academic {{
    font-family: Georgia, serif;
}}
body.minimal {{
    max-width: 720px;
}}
h1 {{
    border-bottom: 1px solid #ddd;
    padding-bottom: 12px;
}}
section {{
    margin-top: 32px;
}}
.conversation-message {{
    margin: 20px 0;
    padding-bottom: 16px;
    border-bottom: 1px solid #eee;
}}
.conversation-message h3 {{
    margin-bottom: 8px;
    font-size: 1rem;
}}
.evidence-quality pre {{
    overflow-x: auto;
    background: #f6f8fa;
    padding: 16px;
}}
.claim-verification li {{
    display: grid;
    gap: 4px;
    margin: 10px 0;
}}
.evidence-passage {{
    margin: 16px 0;
    padding: 12px 16px;
    border-left: 3px solid #9aa5b1;
    background: #f6f8fa;
}}
a {{
    color: #1769aa;
}}
</style>
</head>
<body class="{template_class}">
<h1>{title}</h1>
{conversation_html}
{report_html}
{quality_html}
{claims_html}
{passages_html}
{sources_html}
</body>
</html>
"""


def _render_docx_report(
    payload: Mapping[str, Any],
) -> bytes:
    try:
        from docx import Document
    except ImportError as exc:
        raise ImportError(
            "DOCX 导出需要 python-docx 依赖。"
        ) from exc

    document = Document()
    markdown = _render_markdown_report(payload)

    for line in markdown.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("### "):
            document.add_heading(stripped[4:], level=3)
        elif stripped.startswith("## "):
            document.add_heading(stripped[3:], level=2)
        elif stripped.startswith("# "):
            document.add_heading(stripped[2:], level=0)
        elif stripped.startswith("- "):
            document.add_paragraph(
                stripped[2:],
                style="List Bullet",
            )
        elif stripped.startswith("\x60\x60\x60"):
            continue
        else:
            document.add_paragraph(line)

    output = BytesIO()
    document.save(output)
    return output.getvalue()


def _pdf_font_file() -> str | None:
    candidates = (
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    )
    return next(
        (
            path
            for path in candidates
            if os.path.isfile(path)
        ),
        None,
    )


def _render_pdf_report(
    payload: Mapping[str, Any],
) -> bytes:
    try:
        import fitz
    except ImportError as exc:
        raise ImportError(
            "PDF 导出需要 PyMuPDF 依赖。"
        ) from exc

    document = fitz.open()
    page = document.new_page()
    margin = 54
    line_height = 16
    y = margin
    font_file = _pdf_font_file()
    font_options: dict[str, Any] = {
        "fontsize": 10,
        "fontname": "china-s",
    }
    if font_file:
        font_options.update(
            {
                "fontname": "puzzleresearch",
                "fontfile": font_file,
            }
        )

    for raw_line in _render_markdown_report(payload).splitlines():
        wrapped_lines = textwrap.wrap(
            raw_line,
            width=82,
            replace_whitespace=False,
            drop_whitespace=False,
        ) or [""]

        for line in wrapped_lines:
            if y > page.rect.height - margin:
                page = document.new_page()
                y = margin
            page.insert_text(
                (margin, y),
                line,
                **font_options,
            )
            y += line_height

    output = document.tobytes()
    document.close()
    return output
