"""
Slack Bot router — IntelliRAG

Endpoints (no JWT auth):
  POST /slack/events  — Slack Events API webhook
  POST /slack/actions — Slack Interactive Components webhook
"""
import asyncio
import hashlib
import hmac
import json
import os
import time
import logging
from pathlib import Path
from urllib.parse import parse_qs

from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from app.services.slack import SlackBot
from app.utils.logger_utils import logger

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

SLACK_SIGNING_SECRET = os.environ.get("SLACK_SIGNING_SECRET", "").strip()
SLACK_BOT_TOKEN      = os.environ.get("SLACK_BOT_TOKEN", "")


router = APIRouter()

_seen_event_ids: set[str] = set()
_MAX_SEEN = 10_000


def _verify_slack_signature(body: bytes, timestamp: str, signature: str) -> bool:
    if not SLACK_SIGNING_SECRET:
        logger.warning("[slack] SLACK_SIGNING_SECRET not set — skipping signature check")
        return True
    if not timestamp or not signature:
        logger.warning("[slack] Missing timestamp or signature headers")
        return False
    try:
        ts = float(timestamp)
    except ValueError:
        logger.warning("[slack] Invalid timestamp: %r", timestamp)
        return False
    if abs(time.time() - ts) > 300:
        logger.warning("[slack] Timestamp too old: %s", timestamp)
        return False

    if isinstance(body, str):
        body = body.encode("utf-8")

    base = f"v0:{timestamp}:".encode("utf-8") + body

    expected = "v0=" + hmac.new(
        SLACK_SIGNING_SECRET.encode("utf-8"),
        base,
        hashlib.sha256,
    ).hexdigest()

    result = hmac.compare_digest(expected, signature)
    if not result:
        logger.warning("[slack] Signature mismatch.")
        logger.warning("[slack] Expected : %s", expected)
        logger.warning("[slack] Got      : %s", signature)
        logger.warning("[slack] Timestamp: %s", timestamp)
        logger.warning("[slack] Body len : %d", len(body))
        logger.warning("[slack] Body(200): %r", body[:200])
    return result


def _get_slack_client():
    import ssl
    import certifi
    from slack_sdk.web.async_client import AsyncWebClient

    ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    return AsyncWebClient(token=SLACK_BOT_TOKEN, ssl=ssl_ctx)


async def _dispatch_message(event: dict):
    try:
        client = _get_slack_client()
        bot = SlackBot(client)
        await bot.handle_message(event)
    except Exception as exc:
        logger.error("[slack] Unhandled exception in handle_message: %s", exc, exc_info=True)


async def _dispatch_action(payload: dict):
    try:
        client = _get_slack_client()
        bot = SlackBot(client)
        await bot.handle_action(payload)
    except Exception as exc:
        logger.error("[slack] Unhandled exception in handle_action: %s", exc, exc_info=True)


# ─────────────────────────────────────────────────────────────────────────────
# Events endpoint
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/slack/events")
async def slack_events(req: Request):
    body_bytes = await req.body()
    logger.info("[slack] Incoming POST /slack/events — %d bytes", len(body_bytes))

    try:
        payload = json.loads(body_bytes)
    except Exception as exc:
        logger.error("[slack] Failed to parse JSON body: %s", exc)
        raise HTTPException(status_code=400, detail="Invalid JSON")

    payload_type = payload.get("type", "")
    logger.info("[slack] payload_type=%r", payload_type)

    # URL verification — before signature check
    if payload_type == "url_verification":
        challenge = payload.get("challenge", "")
        logger.info("[slack] Responding to url_verification challenge=%r", challenge)
        return JSONResponse(content={"challenge": challenge})

    # Signature verification
    timestamp = req.headers.get("X-Slack-Request-Timestamp", "")
    signature = req.headers.get("X-Slack-Signature", "")

    if not _verify_slack_signature(body_bytes, timestamp, signature):
        logger.warning("[slack] Signature verification FAILED — returning 403")
        raise HTTPException(status_code=403, detail="Invalid Slack signature")

    # Dedup
    event_id = payload.get("event_id", "")
    if event_id:
        if event_id in _seen_event_ids:
            logger.info("[slack] Duplicate event_id=%s — ignoring", event_id)
            return Response(status_code=200)
        _seen_event_ids.add(event_id)
        if len(_seen_event_ids) > _MAX_SEEN:
            pruned = list(_seen_event_ids)
            _seen_event_ids.clear()
            _seen_event_ids.update(pruned[_MAX_SEEN // 2:])

    event        = payload.get("event", {})
    event_type   = event.get("type", "")
    channel_type = event.get("channel_type", "")
    logger.info("[slack] event_type=%r  channel_type=%r", event_type, channel_type)

    if event_type in ("message", "app_mention"):
        subtype = event.get("subtype", "")
        _SKIP_SUBTYPES = {"bot_message", "message_changed", "message_deleted", "message_replied"}
        if subtype in _SKIP_SUBTYPES:
            logger.info("[slack] Skipping event with subtype=%r", subtype)
        elif event.get("bot_id") and not event.get("files"):
            logger.info("[slack] Skipping bot message bot_id=%r", event.get("bot_id"))
        else:
            logger.info("[slack] Dispatching handle_message")
            event.pop("thread_ts", None)
            event.pop("ts", None)
            event.pop("event_ts", None)
            task = asyncio.ensure_future(_dispatch_message(event))
            task.add_done_callback(
                lambda t: logger.error(
                    "[slack] handle_message task error: %s", t.exception(), exc_info=t.exception()
                ) if not t.cancelled() and t.exception() else None
            )

    return Response(status_code=200)


# ─────────────────────────────────────────────────────────────────────────────
# Actions endpoint  ← FIXED: parse payload from body_bytes directly
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/slack/actions")
async def slack_actions(req: Request):
    body_bytes = await req.body()
    logger.info("[slack] Incoming POST /slack/actions — %d bytes", len(body_bytes))

    # Signature check
    timestamp = req.headers.get("X-Slack-Request-Timestamp", "")
    signature = req.headers.get("X-Slack-Signature", "")

    if not _verify_slack_signature(body_bytes, timestamp, signature):
        raise HTTPException(status_code=403, detail="Invalid Slack signature")

    # ✅ FIX: Parse payload directly from body_bytes using parse_qs.
    # req.form() returns empty because req.body() already consumed the stream.
    try:
        parsed      = parse_qs(body_bytes.decode("utf-8"))

        payload_str = (parsed.get("payload") or [None])[0]
    except Exception as exc:
        logger.error("[slack] Failed to decode form body: %s", exc)
        raise HTTPException(status_code=400, detail="Invalid form body")

    if not payload_str:
        logger.error("[slack] Missing payload in form body. Body: %r", body_bytes[:200])
        raise HTTPException(status_code=400, detail="Missing payload")

    try:
        payload = json.loads(payload_str)
    except Exception as exc:
        logger.error("[slack] Failed to parse action payload: %s", exc)
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    logger.info("[slack] Action type=%r", payload.get("type"))

    if payload.get("type") == "block_actions":
        task = asyncio.ensure_future(_dispatch_action(payload))
        task.add_done_callback(
            lambda t: logger.error(
                "[slack] handle_action task error: %s", t.exception(), exc_info=t.exception()
            ) if not t.cancelled() and t.exception() else None
        )

    return Response(status_code=200)