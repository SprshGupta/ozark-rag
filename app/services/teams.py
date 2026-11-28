"""
Teams Bot — IntelliRAG  (services/teams.py)
"""
from botbuilder.core import ActivityHandler, TurnContext
from botbuilder.schema import Activity, ActivityTypes, Attachment
import re
import os
import asyncio
import httpx
import logging
from dotenv import load_dotenv
from pathlib import Path

logger = logging.getLogger(__name__)

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

TENANT_ID        = os.environ.get("BOT_TENANT_ID")
AGENT_ID         = os.environ.get("BOT_AGENT_ID")
DEPLOYMENT_SLUG  = os.environ.get("BOT_DEPLOYMENT_SLUG")
PUBLIC_URL       = os.environ.get("PUBLIC_URL", "").rstrip("/")
BOT_SYSTEM_PROMPT = os.environ.get("BOT_SYSTEM_PROMPT")
_API_BASE        = os.environ.get("API_BASE_URL", "https://xxx.ngrok-free.dev")
SEARCH_URL       = f"{_API_BASE}/api/search/internal"
INGEST_URL       = f"{_API_BASE}/api/data/ingest/internal"

_welcomed_conversations: set = set()
_URL_RE = re.compile(r'^(https?://\S+)$', re.IGNORECASE)
_TEAMS_FILE_CONTENT_TYPE = "application/vnd.microsoft.teams.file.download.info"
_CARD_CONTENT_TYPES = {
    "application/vnd.microsoft.card.adaptive",
    "application/vnd.microsoft.card.hero",
    "application/vnd.microsoft.card.thumbnail",
    "application/vnd.microsoft.card.signin",
    "application/vnd.microsoft.card.receipt",
    "application/vnd.microsoft.teams.card.file.info",
    "application/vnd.microsoft.teams.card.file.consent",
}


# ─────────────────────────────────────────────────────────────────────────────
# Citation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_citation_num(r: dict, idx: int) -> int:
    meta = r.get("metadata") or {}
    if meta.get("citation_number") is not None:
        try:
            return int(meta["citation_number"])
        except (ValueError, TypeError):
            pass
    if r.get("citation_number") is not None:
        try:
            return int(r["citation_number"])
        except (ValueError, TypeError):
            pass
    doc_id = r.get("document_id") or ""
    if doc_id:
        try:
            return int(doc_id)
        except (ValueError, TypeError):
            pass
    return idx


def _build_source_link(src: str, fname: str, clean_fname: str, page) -> str | None:
    from urllib.parse import quote, urlparse, urlunparse
    if src.startswith("http://") or src.startswith("https://"):
        parsed = urlparse(src)
        safe_path = quote(parsed.path, safe="/")
        return urlunparse(parsed._replace(path=safe_path))
    if PUBLIC_URL:
        encoded = quote(fname)
        base    = f"{PUBLIC_URL}/api/data/files/{encoded}"
        frag    = f"#page={page}" if page and clean_fname.lower().endswith(".pdf") else ""
        return f"{base}{frag}"
    return None


def _clean_chunk(text: str) -> str:
    """Strip pipeline-injected prefixes like '_Image Description:' from chunk text."""
    text = text.strip()
    text = re.sub(r'^_[^\n]{0,40}:\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'^Image Description\s*\n', '', text, flags=re.MULTILINE | re.IGNORECASE)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def _make_citation_action(num: int, info: dict) -> dict:
    source  = info.get("source") or "Source"
    chunk   = info.get("chunk") or "No text available."
    link    = info.get("link")
    preview = chunk[:400] + ("..." if len(chunk) > 400 else "")

    return {
        "type": "Action.ShowCard",
        "title": f"[{num}] {source} — {chunk}",
        "card": {
            "type": "AdaptiveCard",
            "body": [
                {
                    "type": "TextBlock",
                    "text": f"**[{num}] {source}**",
                    "wrap": True,
                    "size": "Small",
                    "weight": "Bolder",
                },
                {
                    "type": "TextBlock",
                    "text": preview,
                    "wrap": True,
                    "size": "Small",
                    "spacing": "Small",
                },
            ],
            "actions": (
                [{"type": "Action.OpenUrl", "title": "Open source ↗", "url": link}]
                if link else []
            ),
        },
    }


def _build_answer_body(answer: str, citation_map: dict) -> list:
    """Answer TextBlock only — citation buttons removed."""
    return [{"type": "TextBlock", "text": answer, "wrap": True, "spacing": "None"}]


# ─────────────────────────────────────────────────────────────────────────────
# Card builders
# ─────────────────────────────────────────────────────────────────────────────

def _adaptive_card_attachment(
    answer: str,
    reference_markdowns: list[str] | None = None,
    citation_map: dict | None = None,
    card_version: str = "1.5",
) -> Attachment:
    body = (
        _build_answer_body(answer, citation_map)
        if citation_map
        else [{"type": "TextBlock", "text": answer, "wrap": True, "spacing": "None"}]
    )

    if reference_markdowns:
        n = len(reference_markdowns)
        body += [
            {
                "type": "ActionSet",
                "id": "showRefsAction",
                "actions": [{
                    "type": "Action.ToggleVisibility",
                    "title": f"⌄ Show {n} references",
                    "targetElements": ["refContainer", "showRefsAction", "hideRefsAction"],
                }],
            },
            {
                "type": "ActionSet",
                "id": "hideRefsAction",
                "isVisible": False,
                "actions": [{
                    "type": "Action.ToggleVisibility",
                    "title": f"⌃ Hide {n} references",
                    "targetElements": ["refContainer", "showRefsAction", "hideRefsAction"],
                }],
            },
            {
                "type": "Container",
                "id": "refContainer",
                "isVisible": False,
                "style": "emphasis",
                "items": [
                    {"type": "TextBlock", "text": ref, "wrap": True, "size": "Small"}
                    for ref in reference_markdowns
                ],
            },
        ]

    return Attachment(
        content_type="application/vnd.microsoft.card.adaptive",
        content={
            "type": "AdaptiveCard",
            "$schema": "http://adaptivecards.io/schemas/adaptive-card.json",
            "version": card_version,
            "body": body,
            "actions": [],
        },
    )


def _hero_card_attachment(title: str, questions: list[str]) -> Attachment:
    return Attachment(
        content_type="application/vnd.microsoft.card.hero",
        content={
            "title": title,
            "buttons": [{"type": "imBack", "title": q, "value": q} for q in questions],
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# File-attachment helper
# ─────────────────────────────────────────────────────────────────────────────

def _get_file_info(attachment: Attachment):
    ct = (attachment.content_type or "").lower()
    if ct in _CARD_CONTENT_TYPES:
        return None, None
    if ct == _TEAMS_FILE_CONTENT_TYPE:
        content = attachment.content or {}
        url = (
            content.get("downloadUrl") or content.get("downloadurl")
            if isinstance(content, dict)
            else getattr(content, "download_url", None) or getattr(content, "downloadUrl", None)
        )
        name = attachment.name or "file"
        return (name, url) if url else (None, None)
    if attachment.content_url:
        return attachment.name or "file", attachment.content_url
    return None, None


# ─────────────────────────────────────────────────────────────────────────────
# Bot
# ─────────────────────────────────────────────────────────────────────────────

class TeamsBot(ActivityHandler):

    async def on_message_activity(self, turn_context: TurnContext):
        attachments = turn_context.activity.attachments or []
        file_infos  = [i for a in attachments if (i := _get_file_info(a)) != (None, None)]
        if file_infos:
            await self._handle_file_ingestion(turn_context, file_infos)
            return

        text = re.sub(r'<at>.*?</at>\s*', '', turn_context.activity.text or "").strip()
        url_match = _URL_RE.match(text)
        if url_match:
            await self._handle_url_ingestion(turn_context, url_match.group(1))
            return

        tl = text.lower()
        if tl == "help":
            await self._send_help_message(turn_context)
        elif tl in ("hi", "hello"):
            await turn_context.send_activity(
                "👋 Hello! I'm RagBot, your IntelliRAG assistant. Type **help** to see what I can do!"
            )
        else:
            await self._handle_search(turn_context, text)

    # ── Search ────────────────────────────────────────────────────────────

    async def _handle_search(self, turn_context: TurnContext, text: str):
        await turn_context.send_activity(Activity(type="typing"))
        try:
            async with httpx.AsyncClient() as client:
                payload = {
                    "query": text,
                    "tenant_id": TENANT_ID,
                    "agent_id": AGENT_ID,
                    "deployment_slug": DEPLOYMENT_SLUG,
                    "top_k": 5,
                }
                if BOT_SYSTEM_PROMPT:
                    payload["system_prompt"] = BOT_SYSTEM_PROMPT
                resp = await client.post(
                    SEARCH_URL,
                    json=payload,
                    timeout=60.0,
                )

            if resp.status_code != 200:
                logger.error(f"Search API error: {resp.status_code} {resp.text}")
                await turn_context.send_activity("⚠️ Sorry, I couldn't get an answer right now.")
                return

            data        = resp.json()
            answer      = data.get("answer") or "Sorry, I couldn't find an answer."
            follow_ups  = data.get("follow_up_questions") or []
            raw_results = data.get("results") or []

            cited_nums = {int(m) for m in re.findall(r'\[(\d+)\]', answer)}

            citation_map: dict[int, dict] = {}
            seen_urls:    dict[str, int]  = {}
            reference_markdowns: list[str] = []

            for idx, r in enumerate(raw_results, start=1):
                num         = _resolve_citation_num(r, idx)
                meta        = r.get("metadata") or {}
                src         = meta.get("source") or r.get("source") or ""
                doc_text    = _clean_chunk(r.get("document_text") or "No text available.")
                fname       = Path(src).name if src else "Unknown Source"
                clean_fname = re.sub(r'^[0-9a-f]{32}_', '', fname)
                page        = meta.get("page_num") or meta.get("page") or meta.get("slide_num")
                page_str    = f" (Page {page})" if page else ""
                link        = _build_source_link(src, fname, clean_fname, page)

                if num not in citation_map:
                    citation_map[num] = {
                        "source": f"{clean_fname}{page_str}",
                        "chunk":  doc_text,
                        "link":   link,
                    }

                if num in cited_nums and src and src not in seen_urls:
                    seen_urls[src] = num
                    display = f"{clean_fname}{page_str}"
                    if link:
                        safe_link = link.replace(" ", "%20")
                        md_link = f"[{display}]({safe_link})"
                    else:
                        md_link = display
                    reference_markdowns.append(f"**{num}.** {md_link}\n\n_{doc_text[:250]}..._")

            channel_id = (turn_context.activity.channel_id or "").lower()
            card_version = "1.3" if channel_id == "emulator" else "1.5"
            answer_card = _adaptive_card_attachment(answer, reference_markdowns, citation_map, card_version=card_version)
            if follow_ups:
                await turn_context.send_activity(Activity(
                    type=ActivityTypes.message,
                    attachments=[
                        answer_card,
                        _hero_card_attachment("💬 Follow-up Questions", follow_ups),
                    ],
                ))
            else:
                await turn_context.send_activity(answer_card)

        except httpx.TimeoutException:
            await turn_context.send_activity("⏱️ The request timed out. Please try again.")
        except Exception as e:
            logger.exception(f"Error during search: {e}")
            reply = Activity(
                type=ActivityTypes.message,
                attachments=[answer_card]
            )
            await turn_context.send_activity(reply)

            # ── URL ingestion ─────────────────────────────────────────────────────

    async def _handle_url_ingestion(self, turn_context: TurnContext, url: str):
        await turn_context.send_activity(Activity(type="typing"))
        await turn_context.send_activity(
            f"🔄 Starting ingestion for:\n\n**{url}**\n\n"
            "Processing in the background — you can ask questions about it shortly!"
        )
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    INGEST_URL,
                    json={"source_url": url, "tenant_id": TENANT_ID, "agent_id": AGENT_ID},
                    timeout=30.0,
                )
            if resp.status_code in (200, 201):
                await turn_context.send_activity("✅ Ingestion started! Ask me anything about this content once complete.")
            else:
                await turn_context.send_activity(f"⚠️ Ingestion failed (status {resp.status_code}). Please check the URL.")
        except Exception as e:
            logger.error(f"URL ingest error: {e}")
            await turn_context.send_activity("❌ Error starting ingestion. Please try again.")

    # ── File ingestion ────────────────────────────────────────────────────

    async def _handle_file_ingestion(self, turn_context: TurnContext, file_infos):
        await turn_context.send_activity(Activity(type="typing"))
        import uuid as _uuid
        BOT_TMP = Path("/tmp/intellirag_bot")
        BOT_TMP.mkdir(parents=True, exist_ok=True)

        for name, download_url in file_infos:
            try:
                # 1. Download the file
                local_path = BOT_TMP / f"{_uuid.uuid4().hex}_{name}"
                async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as dl:
                    r = await dl.get(download_url)
                    if r.status_code != 200:
                        await turn_context.send_activity(f"⚠️ **{name}** — download failed ({r.status_code})")
                        continue
                    local_path.write_bytes(r.content)

                # 2. Kick off ingestion
                async with httpx.AsyncClient() as client:
                    r2 = await client.post(
                        INGEST_URL,
                        json={
                            "source_url": str(local_path),
                            "source_name": name,
                            "tenant_id": TENANT_ID,
                            "agent_id": AGENT_ID,
                        },
                        timeout=30.0,
                    )

                if r2.status_code not in (200, 201):
                    await turn_context.send_activity(f"⚠️ **{name}** — ingest request failed ({r2.status_code})")
                    continue

                # 3. Single acknowledgement message — nothing else sent after this
                await turn_context.send_activity(
                    f"📎 **{name}** received! Knowledge is being ingested and processed in the background. "
                    f"You can ask questions about it after 30 seconds. ⏳"
                )

            except Exception as e:
                logger.error(f"[teams] File ingest error for {name}: {e}", exc_info=True)
                await turn_context.send_activity(f"❌ **{name}** — error: {e}")

    # ── Help ──────────────────────────────────────────────────────────────

    async def _send_help_message(self, turn_context: TurnContext):
        await turn_context.send_activity(
            "## 🤖 RagBot — What I can do\n\n"
            "**hi / hello** — Greeting\n\n"
            "**help** — This help message\n\n"
            "🔗 **Paste a URL** — Ingest any webpage or online document\n\n"
            "📎 **Attach a file** — Ingest documents, spreadsheets, images, audio & more\n\n"
            "💡 **Ask any question** — I'll search the knowledge base and suggest follow-ups!"
        )

    # ── Conversation update ───────────────────────────────────────────────

    async def on_conversation_update_activity(self, turn_context: TurnContext):
        cid = turn_context.activity.conversation.id
        if turn_context.activity.members_added:
            for m in turn_context.activity.members_added:
                if m.id != turn_context.activity.recipient.id and cid not in _welcomed_conversations:
                    _welcomed_conversations.add(cid)
                    await self._send_welcome_message(turn_context)
                    return
        if (turn_context.activity.channel_data or {}).get("eventType") == "teamMemberAdded":
            if cid not in _welcomed_conversations:
                _welcomed_conversations.add(cid)
                await self._send_welcome_message(turn_context)
                return
        return await super().on_conversation_update_activity(turn_context)

    async def _send_welcome_message(self, turn_context: TurnContext):
        await turn_context.send_activity(
            "# 👋 Welcome to RagBot!\n\nI'm your IntelliRAG assistant. "
            "Type **help** to see everything I can do. Let's get started! 🚀"
        )