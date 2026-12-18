"""Signature-verified Slack, Microsoft Teams, and WhatsApp webhook helpers and thread formatters."""

from __future__ import annotations

import base64
import hashlib
import hmac
import time

from app.schemas import AuditReport


def verify_slack_signature(
    signing_secret: str,
    timestamp: str | None,
    signature: str | None,
    raw_body: bytes,
    now_ts: int | None = None,
) -> bool:
    """Verifies Slack v0 HMAC-SHA256 request signature with 5-minute replay protection."""
    if not signing_secret or signing_secret == "UNCONFIGURED":
        return False
    if not timestamp or not signature:
        return False
    try:
        req_ts = int(timestamp)
    except ValueError:
        return False
    current = int(time.time()) if now_ts is None else now_ts
    if abs(current - req_ts) > 300:
        return False

    basestring = f"v0:{timestamp}:".encode("utf-8") + raw_body
    digest = hmac.new(signing_secret.encode("utf-8"), basestring, hashlib.sha256).hexdigest()
    expected = f"v0={digest}"
    return hmac.compare_digest(expected, signature)


def verify_teams_hmac(secret_b64_or_raw: str, auth_header: str | None, raw_body: bytes) -> bool:
    """Verifies Microsoft Teams Outgoing Webhook HMAC-SHA256 Authorization header."""
    if not secret_b64_or_raw or secret_b64_or_raw == "UNCONFIGURED":
        return False
    if not auth_header or not auth_header.startswith("HMAC "):
        return False
    provided = auth_header.split(" ", 1)[1].strip()
    try:
        key_bytes = base64.b64decode(secret_b64_or_raw, validate=True)
    except Exception:
        key_bytes = secret_b64_or_raw.encode("utf-8")
    digest = hmac.new(key_bytes, raw_body, hashlib.sha256).digest()
    expected = base64.b64encode(digest).decode("utf-8")
    return hmac.compare_digest(expected, provided)


def verify_whatsapp_signature(app_secret: str, signature_header: str | None, raw_body: bytes) -> bool:
    """Verifies Meta WhatsApp Cloud API X-Hub-Signature-256 header."""
    if not app_secret or app_secret == "UNCONFIGURED":
        return False
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    digest = hmac.new(app_secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    expected = f"sha256={digest}"
    return hmac.compare_digest(expected, signature_header)


def format_chat_reply(report: AuditReport, channel: str, base_url: str = "") -> dict:
    """Formats an AuditReport into a Slack/Teams/WhatsApp thread payload using short-lived proof URLs."""
    proof_path = ""
    if report.proof_frames:
        proof_path = report.proof_frames[0].download_url or report.proof_frames[0].proof_url
    full_proof_url = f"{base_url.rstrip('/')}{proof_path}" if base_url and proof_path else proof_path

    wrong_lines = []
    right_lines = []
    for f in report.findings:
        tc_prefix = f"[{f.timestamp_ms/1000:.1f}s] " if f.timestamp_ms is not None else ""
        if f.severity in ("FIX", "WARN"):
            wrong_lines.append(
                f"#{f.id} [{f.severity}] {tc_prefix}{f.title} — {f.detail} -> Fix: {f.suggested_fix}"
            )
        else:
            right_lines.append(f"#{f.id} [PASS] {tc_prefix}{f.title} — {f.detail}")

    header = (
        f"Quno QA ({report.brand_name}) | {report.summary.approval_status} | "
        f"Score: {report.summary.score_pct}% | "
        f"FIX: {report.summary.fix_count}, WARN: {report.summary.warn_count}, PASS: {report.summary.pass_count}"
    )

    text_parts = [header]
    if report.summary.aspect_ratio_label or report.summary.compatible_platforms:
        dims = (
            f"{report.summary.width_px}x{report.summary.height_px}px ({report.summary.aspect_ratio_label})"
            if report.summary.width_px and report.summary.height_px
            else report.summary.aspect_ratio_label or report.summary.resolved_preset
        )
        plats = ", ".join(report.summary.compatible_platforms)
        text_parts.append(f"DETECTED FORMAT: {dims}\nMATCHING PLATFORMS: {plats}")
    if wrong_lines:
        text_parts.append("WHAT NEEDS FIXING:\n" + "\n".join(wrong_lines))
    if right_lines:
        text_parts.append("WHAT IS RIGHT:\n" + "\n".join(right_lines))
    if full_proof_url:
        text_parts.append(f"Annotated Proof Image (15m link): {full_proof_url}")
    plain_text = "\n\n".join(text_parts)

    if channel == "slack":
        return {
            "channel_type": "slack",
            "text": plain_text,
            "blocks": [
                {"type": "header", "text": {"type": "plain_text", "text": header[:145]}},
                {"type": "section", "text": {"type": "mrkdwn", "text": plain_text[:2900]}},
            ],
            "proof_url": proof_path,
        }
    if channel == "teams":
        return {
            "channel_type": "teams",
            "type": "message",
            "text": plain_text,
            "attachments": [
                {
                    "contentType": "application/vnd.microsoft.card.adaptive",
                    "content": {
                        "type": "AdaptiveCard",
                        "version": "1.4",
                        "body": [
                            {"type": "TextBlock", "text": header, "weight": "Bolder", "wrap": True},
                            {"type": "TextBlock", "text": plain_text, "wrap": True},
                        ],
                    },
                }
            ],
            "proof_url": proof_path,
        }
    return {
        "channel_type": "whatsapp",
        "messaging_product": "whatsapp",
        "type": "text",
        "text": {"body": plain_text[:4096]},
        "proof_url": proof_path,
    }


def extract_whatsapp_inbound_media(payload: dict) -> tuple[str, str, str, str, str] | None:
    """Extracts (event_id, phone_number_id, from_wa, media_id, media_kind) if WhatsApp payload contains media."""
    for entry in payload.get("entry") or []:
        for ch in entry.get("changes") or []:
            val = ch.get("value") or {}
            phone_id = ((val.get("metadata") or {}).get("phone_number_id")) or ""
            for msg in val.get("messages") or []:
                msg_id = msg.get("id") or ""
                sender = msg.get("from") or ""
                if "image" in msg and (msg["image"] or {}).get("id"):
                    return msg_id, phone_id, sender, msg["image"]["id"], "image"
                if "video" in msg and (msg["video"] or {}).get("id"):
                    return msg_id, phone_id, sender, msg["video"]["id"], "video"
    return None


def extract_slack_inbound_file(payload: dict) -> tuple[str, str, str, str, str] | None:
    """Extracts (event_id, channel_id, thread_ts, download_url, mimetype) if Slack event contains a creative file."""
    ev = payload.get("event") or {}
    ev_id = payload.get("event_id") or ev.get("client_msg_id") or ""
    ch_id = ev.get("channel") or ""
    thread_ts = ev.get("thread_ts") or ev.get("ts") or ""
    for f in ev.get("files") or []:
        url = f.get("url_private_download") or f.get("url_private")
        mime = (f.get("mimetype") or "image/png").lower()
        if url and (mime.startswith("image/") or mime.startswith("video/")):
            return ev_id, ch_id, thread_ts, url, mime
    return None


async def fetch_whatsapp_media_and_reply(
    access_token: str,
    phone_number_id: str,
    recipient: str,
    media_id: str,
    media_kind: str,
    audit_fn,
    base_url: str,
) -> None:
    """Downloads inbound WhatsApp media via Graph API, runs Quno QA, and posts proof link reply."""
    import httpx

    if not access_token or access_token == "UNCONFIGURED" or not phone_number_id or not recipient:
        return
    headers = {"Authorization": f"Bearer {access_token}"}
    async with httpx.AsyncClient(timeout=30.0) as client:
        meta = await client.get(f"https://graph.facebook.com/v21.0/{media_id}", headers=headers)
        if meta.status_code != 200:
            return
        media_url = meta.json().get("url")
        if not media_url:
            return
        dl = await client.get(media_url, headers=headers)
        if dl.status_code != 200:
            return
        report = await audit_fn(dl.content, media_kind)
        reply = format_chat_reply(report, channel="whatsapp", base_url=base_url)
        await client.post(
            f"https://graph.facebook.com/v21.0/{phone_number_id}/messages",
            headers={**headers, "Content-Type": "application/json"},
            json={
                "messaging_product": "whatsapp",
                "to": recipient,
                "type": "text",
                "text": reply["text"],
            },
        )


async def fetch_slack_file_and_reply(
    bot_token: str,
    channel_id: str,
    thread_ts: str,
    file_url: str,
    mime: str,
    audit_fn,
    base_url: str,
) -> None:
    """Downloads Slack private creative file, runs Quno QA, and posts structured reply into the thread."""
    import httpx

    if not bot_token or bot_token == "UNCONFIGURED" or not channel_id:
        return
    headers = {"Authorization": f"Bearer {bot_token}"}
    kind = "video" if mime.startswith("video/") else "image"
    async with httpx.AsyncClient(timeout=30.0) as client:
        dl = await client.get(file_url, headers=headers)
        if dl.status_code != 200:
            return
        report = await audit_fn(dl.content, kind)
        reply = format_chat_reply(report, channel="slack", base_url=base_url)
        await client.post(
            "https://slack.com/api/chat.postMessage",
            headers={**headers, "Content-Type": "application/json"},
            json={
                "channel": channel_id,
                "thread_ts": thread_ts,
                "text": reply["text"],
                "blocks": reply["blocks"],
            },
        )
