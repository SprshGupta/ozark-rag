"""
Slack Bot — IntelliRAG

Handles:
 • app_mention + DM messages → RAG search Q&A with sources
 • URL-only message → URL ingestion
 • File attachments → pre-download + S3 upload + file ingestion
 • Help command
 • Show/Hide chunk toggle via button actions
"""
import re
import os
import ssl
import uuid
import json
import asyncio
import logging
import certifi
import httpx
from pathlib import Path
from dotenv import load_dotenv

_SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())

logger = logging.getLogger(__name__)

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

TENANT_ID       = os.environ.get("SLACK_BOT_TENANT_ID")
AGENT_ID        = os.environ.get("SLACK_BOT_AGENT_ID")
DEPLOYMENT_SLUG = os.environ.get("SLACK_BOT_DEPLOYMENT_SLUG", "")
PUBLIC_URL      = os.environ.get("PUBLIC_URL", "").rstrip("/")
SLACK_BOT_TOKEN = os.environ.get("SLACK_BOT_TOKEN", "")

_API_BASE  = os.environ.get("API_BASE_URL", "https://rag.whilter.ai")
SEARCH_URL = f"{_API_BASE}/api/search/internal"
INGEST_URL = f"{_API_BASE}/api/data/ingest/internal"

_URL_RE = re.compile(r'^(https?://\S+)$', re.IGNORECASE)
BOT_TMP = Path("/tmp/intellirag_bot")


# ──────────────────────────────────────────────────────────────────────────────
# Formatting helpers
# ──────────────────────────────────────────────────────────────────────────────

def _clean_answer(text: str) -> str:
    """Remove ## / ### markdown headers and clean up for Slack."""
    text = re.sub(r'^#{1,6}\s+(.+)$', r'*\1*', text, flags=re.MULTILINE)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def _resolve_source(r: dict, idx: int) -> dict:
    from urllib.parse import quote

    src   = (r.get("metadata") or {}).get("source") or ""
    meta  = r.get("metadata") or {}
    page  = meta.get("page_num") or meta.get("page") or meta.get("slide_num")

    # Try every possible key the API might use for the chunk text
    chunk = (
        r.get("document_text")
        or r.get("content")
        or r.get("text")
        or r.get("chunk")
        or r.get("document")   # ← ChromaDB returns this key
        or r.get("page_content")
        or ""
    ).strip()

    is_url = src.startswith("http://") or src.startswith("https://")
    if is_url:
        fname      = Path(src.split("?")[0]).name
        clean_name = re.sub(r'^[0-9a-f]{32}_', '', fname) if fname else src
        label      = clean_name or src
        link       = src
        if page:
            if label.lower().endswith(".pdf"):
                link  += f"#page={page}"
                label += f" (Page {page})"
            elif label.lower().endswith((".ppt", ".pptx")):
                label += f" (Slide {page})"
    else:
        fname = Path(src).name
        label = re.sub(r'^[0-9a-f]{32}_', '', fname)
        link  = None
        if page:
            if label.lower().endswith(".pdf"):
                label += f" (Page {page})"
            elif label.lower().endswith((".ppt", ".pptx")):
                label += f" (Slide {page})"
        if PUBLIC_URL and fname:
            from urllib.parse import quote as _quote
            safe_fname = _quote(fname)
            file_url   = f"{PUBLIC_URL}/api/data/files/{safe_fname}"
            if page:
                if label.lower().endswith(".pdf") or ".pdf" in label.lower():
                    file_url += f"#page={page}"
            link = file_url

    logger.info(f"[slack] _resolve_source idx={idx} chunk_len={len(chunk)} chunk_preview={chunk[:80]!r}")
    return {"label": label, "link": link, "chunk": chunk, "page": page}


def _extract_relevant_snippet(answer: str, chunk: str, citation_num: int) -> str:
    """
    Find the most relevant sentence(s) from the chunk that
    actually appear in / contributed to the answer for citation [N].
    Uses word overlap scoring to find the best matching sentence.
    """
    if not chunk or not answer:
        return chunk

    # Get the sentence(s) from the answer that reference this citation
    answer_sentences = re.split(r'(?<=[.!?])\s+|\n+', answer.strip())
    cited_text = " ".join(
        re.sub(r'\[\d+\]', '', s).strip()
        for s in answer_sentences
        if f"[{citation_num}]" in s
    ).strip()

    if not cited_text:
        return chunk[:500]  # fallback: first 500 chars

    # Tokenize cited text into meaningful words (ignore short words)
    cited_words = set(
        w.lower() for w in re.findall(r'\b\w+\b', cited_text)
        if len(w) > 3
    )

    if not cited_words:
        return chunk[:500]

    # Score each sentence in the chunk by word overlap with cited text
    chunk_sentences = re.split(r'(?<=[.!?])\s+|\n+', chunk.strip())
    best_sentences  = []
    best_score      = 0

    for sent in chunk_sentences:
        sent_words = set(w.lower() for w in re.findall(r'\b\w+\b', sent) if len(w) > 3)
        if not sent_words:
            continue
        overlap = len(cited_words & sent_words) / max(len(cited_words), 1)
        if overlap > 0.2:  # at least 20% word overlap
            best_sentences.append((overlap, sent))
            best_score = max(best_score, overlap)

    if best_sentences:
        # Return top matching sentences sorted by score
        best_sentences.sort(key=lambda x: x[0], reverse=True)
        result = " ".join(s for _, s in best_sentences[:3])
        return result.strip()

    # Fallback: return first 500 chars of chunk
    return chunk[:500]


def _build_sources_blocks(
    raw_results: list,
    answer: str,
    expanded_indices: set[int] | None = None,
    sources_hidden: bool = False,
) -> list[dict]:
    if expanded_indices is None:
        expanded_indices = set()

    # Handle [1][2] with no space between
    cited_nums = set(int(m) for m in re.findall(r'\[(\d+)\]', answer.replace('][', '] [')))
    logger.info(f"[slack] cited_nums={cited_nums}")

    seen_sources: set[str] = set()
    blocks: list[dict] = []

    toggle_label = "📄 Hide Sources ▲" if not sources_hidden else "📄 Show Sources ▼"
    blocks.append({
        "type": "actions",
        "elements": [{
            "type": "button",
            "text": {"type": "plain_text", "text": toggle_label, "emoji": True},
            "style": "primary",
            "action_id": "toggle_sources",
            "value": "hide" if not sources_hidden else "show",
        }],
    })

    if sources_hidden:
        return blocks

    for idx, r in enumerate(raw_results, start=1):
        meta = r.get("metadata") or {}

        # Resolve citation number — try every known key, fallback to position
        num = None
        for key in ("citation_number", "citation_num", "citation_index", "index", "chunk_index"):
            val = meta.get(key)
            if val is not None:
                try:
                    num = int(val)
                    break
                except (ValueError, TypeError):
                    pass
        if num is None:
            for key in ("document_id", "doc_id", "id"):
                val = r.get(key)
                if val is not None:
                    try:
                        num = int(val)
                        break
                    except (ValueError, TypeError):
                        pass
        if num is None:
            num = idx  # last resort: use position

        logger.info(f"[slack] source idx={idx} resolved num={num} meta_keys={list(meta.keys())}")

        # Only show cited sources
        if num not in cited_nums:
            logger.info(f"[slack] Skipping num={num} not in cited_nums={cited_nums}")
            continue

        # Dedup by source path
        src = meta.get("source") or ""
        dedup_key = f"{src}_{num}"
        if dedup_key in seen_sources:
            continue
        seen_sources.add(dedup_key)

        info  = _resolve_source(r, num)
        label = info["label"]
        page  = info["page"]

        # Show only the sentence from the answer that cited [N]
        # Falls back to the raw chunk from the result if not found
        chunk = info["chunk"]

        # Build clean download link using PUBLIC_URL — hides raw S3 URL on hover
        clean_link = None
        if PUBLIC_URL and label:
            from urllib.parse import quote as _quote
            fname      = label.split(" (")[0]  # strip " (Page X)" suffix
            clean_link = f"{PUBLIC_URL}/api/data/files/{_quote(fname)}"
            if page:
                clean_link += f"#page={page}"

        src_text = f"*[{num}]*  {'<' + clean_link + '|' + label + '>' if clean_link else label}"

        is_expanded     = num in expanded_indices
        chunk_btn_label = "▲ Hide" if is_expanded else "▼ Show chunk"

        row_block: dict = {
            "type": "section",
            "text": {"type": "mrkdwn", "text": src_text},
        }
        if chunk:
            row_block["accessory"] = {
                "type": "button",
                "text": {"type": "plain_text", "text": chunk_btn_label, "emoji": True},
                "action_id": f"toggle_chunk_{num}",
                "value": json.dumps({"idx": num, "expanded": is_expanded}),
            }
        blocks.append(row_block)

        if is_expanded and chunk:
            blocks.append({
                "type": "section",
                "text": {"type": "mrkdwn", "text": f">{chunk.strip()}…"},
            })

        blocks.append({"type": "divider"})

    return blocks


def _format_response_blocks(
    answer: str,
    follow_ups: list[str],
    raw_results: list | None = None,
    expanded_indices: set[int] | None = None,
    sources_hidden: bool = False,
) -> list[dict]:
    """Build full Slack Block Kit message: answer + sources + follow-up buttons."""
    clean  = _clean_answer(answer)
    parts  = [clean[i:i+2900] for i in range(0, len(clean), 2900)]
    blocks = [{"type": "section", "text": {"type": "mrkdwn", "text": p}} for p in parts]

    if raw_results:
        blocks.append({"type": "divider"})
        source_blocks = _build_sources_blocks(
            raw_results, answer,
            expanded_indices=expanded_indices or set(),
            sources_hidden=sources_hidden,
        )
        blocks.extend(source_blocks)

    # ── FIX 2: Follow-up questions shown inline (one per row) ─────────────
    if follow_ups:
        blocks.append({"type": "divider"})
        blocks.append({
            "type": "section",
            "text": {"type": "mrkdwn", "text": "*💬 Follow-up Questions:*"},
        })
        for i, q in enumerate(follow_ups[:3]):
            # Each question gets its own row: full text visible + button to ask
            blocks.append({
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": f"*{i + 1}.* {q}",   # full question always visible
                },
                "accessory": {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Ask ↗", "emoji": True},
                    "value": q[:2000],
                    "action_id": f"followup_{i}",
                },
            })

    return blocks


# ──────────────────────────────────────────────────────────────────────────────
# S3 upload helper
# ──────────────────────────────────────────────────────────────────────────────

async def _upload_to_s3(file_bytes: bytes, filename: str) -> str:
    from app.utils.storage.storage import Storage
    import tempfile

    suffix = Path(filename).suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        return await Storage.Aws.upload(
            source_path=tmp_path,
            destination_path=f"slack-uploads/{uuid.uuid4().hex}_{filename}",
        )
    finally:
        os.unlink(tmp_path)


# ──────────────────────────────────────────────────────────────────────────────
# In-memory message state store
# ──────────────────────────────────────────────────────────────────────────────
_MSG_STATE: dict[tuple[str, str], dict] = {}


# ──────────────────────────────────────────────────────────────────────────────
# SlackBot
# ──────────────────────────────────────────────────────────────────────────────

class SlackBot:

    def __init__(self, client):
        self._client = client

    # ── Public dispatchers ─────────────────────────────────────────────────

    async def handle_action(self, payload: dict):
        logger.info("[slack] Handling action payload")
        user_id    = payload.get("user", {}).get("id")
        channel_id = payload.get("channel", {}).get("id")
        container  = payload.get("container", {})
        message_ts = container.get("message_ts")
        actions    = payload.get("actions", [])

        if not actions or not user_id or not channel_id:
            return

        action    = actions[0]
        action_id = action.get("action_id", "")
        value     = action.get("value", "")

        if action_id.startswith("followup_") and value:
            await self._say(channel_id, None, f"🗣️ <@{user_id}> asked: *{value}*")
            await self._handle_search(channel_id, None, value)
            return

        if action_id == "toggle_sources" and message_ts:
            state = _MSG_STATE.get((channel_id, message_ts))
            if not state:
                return
            state["sources_hidden"] = not state.get("sources_hidden", False)
            await self._update_message(channel_id, message_ts, state)
            return

        if action_id.startswith("toggle_chunk_") and message_ts:
            state = _MSG_STATE.get((channel_id, message_ts))
            if not state:
                return
            try:
                data    = json.loads(value)
                idx     = int(data["idx"])
                was_exp = bool(data["expanded"])
            except Exception:
                return

            expanded: set = state.setdefault("expanded_indices", set())
            if was_exp:
                expanded.discard(idx)
            else:
                expanded.add(idx)

            await self._update_message(channel_id, message_ts, state)
            return

    async def handle_message(self, event: dict):
        if event.get("bot_id") or event.get("subtype") == "bot_message":
            return

        channel   = event.get("channel", "")
        thread_ts = event.get("thread_ts") or event.get("ts")
        text      = event.get("text") or ""
        text      = re.sub(r'<@[A-Z0-9]+>\s*', '', text).strip()

        files = event.get("files") or []
        if files:
            await self._handle_file_ingestion(channel, thread_ts, files)
            return

        url_match = _URL_RE.match(text)
        if url_match:
            await self._handle_url_ingestion(channel, thread_ts, url_match.group(1))
            return

        text_lower = text.lower()
        if text_lower in ("hi", "hello", "hii"):
            await self._say(channel, thread_ts,
                "👋 Hello! I'm RagBot, your IntelliRAG assistant. Type *help* to see what I can do!")
        elif text_lower == "help":
            await self._send_help(channel, thread_ts)
        elif text:
            await self._handle_search(channel, thread_ts, text)

    # ── Search ─────────────────────────────────────────────────────────────

    async def _handle_search(self, channel: str, thread_ts: str | None, text: str):
        await self._say(channel, thread_ts, "🔍 Searching…")
        try:
            async with httpx.AsyncClient(verify=certifi.where()) as client:
                resp = await client.post(
                    SEARCH_URL,
                    json={
                        "query":           text,
                        "tenant_id":       TENANT_ID,
                        "agent_id":        AGENT_ID,
                        "deployment_slug": DEPLOYMENT_SLUG,
                        "top_k":           5,
                    },
                    timeout=60.0,
                )

            if resp.status_code == 200:
                result      = resp.json()
                answer      = result.get("answer") or "Sorry, I couldn't find an answer."
                follow_ups  = result.get("follow_up_questions") or []
                raw_results = result.get("results") or []

                blocks = _format_response_blocks(
                    answer, follow_ups, raw_results,
                    expanded_indices=set(),
                    sources_hidden=False,
                )

                post_resp = await self._client.chat_postMessage(
                    channel=channel,
                    **({"thread_ts": thread_ts} if thread_ts else {}),
                    blocks=blocks,
                    text=answer,
                )

                msg_ts = (
                    post_resp.get("ts")
                    if isinstance(post_resp, dict)
                    else getattr(post_resp, "data", {}).get("ts")
                    or getattr(post_resp, "ts", None)
                )
                logger.info(f"[slack] Posted message ts={msg_ts}")
                if msg_ts:
                    _MSG_STATE[(channel, msg_ts)] = {
                        "answer":           answer,
                        "follow_ups":       follow_ups,
                        "raw_results":      raw_results,
                        "expanded_indices": set(),
                        "sources_hidden":   False,
                        "thread_ts":        thread_ts,
                    }
            else:
                logger.error(f"[slack] Search error {resp.status_code}: {resp.text[:300]}")
                await self._say(channel, thread_ts,
                    "⚠️ Sorry, I couldn't get an answer right now. Please try again.")

        except httpx.TimeoutException:
            await self._say(channel, thread_ts, "⏱️ The request timed out. Please try again.")
        except Exception as e:
            logger.error(f"[slack] Search exception: {e}", exc_info=True)
            await self._say(channel, thread_ts, "❌ Something went wrong. Please try again later.")

    # ── Message updater ────────────────────────────────────────────────────

    async def _update_message(self, channel: str, message_ts: str, state: dict):
        blocks = _format_response_blocks(
            state["answer"],
            state["follow_ups"],
            state["raw_results"],
            expanded_indices=state.get("expanded_indices", set()),
            sources_hidden=state.get("sources_hidden", False),
        )
        try:
            resp = await self._client.chat_update(
                channel=channel,
                ts=message_ts,
                blocks=blocks,
                text=state["answer"],
            )
            logger.info(f"[slack] chat_update ok: {resp.get('ok') if isinstance(resp, dict) else getattr(resp, 'data', {}).get('ok')}")
        except Exception as e:
            logger.error(f"[slack] chat_update failed: {e}", exc_info=True)

    # ── URL ingestion ───────────────────────────────────────────────────────

    async def _handle_url_ingestion(self, channel: str, thread_ts: str, url: str):
        # Immediately acknowledge
        await self._say(channel, thread_ts,
            f"⏳ Got it! Indexing *{url}* in the background…")
        try:
            async with httpx.AsyncClient(verify=certifi.where(), follow_redirects=True) as client:
                resp = await client.post(
                    INGEST_URL,
                    json={"source_url": url, "tenant_id": TENANT_ID, "agent_id": AGENT_ID},
                    timeout=30.0,
                )
            if resp.status_code in (200, 201):
                # ── FIX 1: Fire background polling task, notify when ready ──
                asyncio.ensure_future(
                    self._poll_and_notify(channel, thread_ts, label=url)
                )
            else:
                logger.error(f"[slack] Ingest error {resp.status_code}: {resp.text}")
                await self._say(channel, thread_ts,
                    f"❌ Ingestion failed (status {resp.status_code}).")
        except httpx.TimeoutException:
            await self._say(channel, thread_ts, "⏱️ Ingestion request timed out.")
        except Exception as e:
            logger.error(f"[slack] URL ingest exception: {e}", exc_info=True)
            await self._say(channel, thread_ts, f"❌ Error starting ingestion: {e}")

    # ── File ingestion ──────────────────────────────────────────────────────

    async def _handle_file_ingestion(self, channel: str, thread_ts: str, files: list[dict]):
        await self._say(channel, thread_ts, "📎 Downloading and uploading your file(s)…")

        queued_files: list[str] = []
        results: list[str]      = []

        for f in files:
            name     = f.get("name") or f.get("title") or "file"
            filetype = f.get("filetype", "").lower()

            filetype = {"powerpoint": "pptx", "word": "docx", "excel": "xlsx"}.get(filetype, filetype)
            if filetype and not name.lower().endswith(f".{filetype}"):
                name = f"{name}.{filetype}"

            download_url = (
                f.get("url_private_download")
                or f.get("url_private")
                or f.get("permalink_public")
            )
            if not download_url:
                results.append(f"⚠️ *{name}* — no download URL available")
                continue

            logger.info(f"[slack] FILE: name={name}, url={download_url}")
            try:
                async with httpx.AsyncClient(
                    verify=certifi.where(), timeout=60.0, follow_redirects=True
                ) as dl:
                    file_resp = await dl.get(
                        download_url,
                        headers={"Authorization": f"Bearer {SLACK_BOT_TOKEN}"},
                    )
                    if file_resp.status_code != 200:
                        results.append(f"⚠️ *{name}* — download failed ({file_resp.status_code})")
                        continue
                    file_bytes = file_resp.content
                logger.info(f"[slack] Downloaded {name} ({len(file_bytes)} bytes)")

                try:
                    s3_url     = await _upload_to_s3(file_bytes, name)
                    source_url = s3_url
                    logger.info(f"[slack] Uploaded {name} to S3: {s3_url}")
                except Exception as s3_err:
                    logger.warning(f"[slack] S3 upload failed for {name}: {s3_err} — falling back to local path")
                    BOT_TMP.mkdir(parents=True, exist_ok=True)
                    local_path = BOT_TMP / f"{uuid.uuid4().hex}_{name}"
                    local_path.write_bytes(file_bytes)
                    source_url = str(local_path)

                async with httpx.AsyncClient(verify=certifi.where(), follow_redirects=True) as client:
                    resp = await client.post(
                        INGEST_URL,
                        json={
                            "source_url":  source_url,
                            "source_name": name,
                            "tenant_id":   TENANT_ID,
                            "agent_id":    AGENT_ID,
                        },
                        timeout=30.0,
                    )
                if resp.status_code in (200, 201):
                    results.append(f"✅ *{name}* — indexing started in background")
                    queued_files.append(name)
                    logger.info(f"[slack] Ingest queued for {name}: {resp.text[:200]}")
                else:
                    try:
                        error_detail = resp.json().get("detail", resp.text[:300])
                    except Exception:
                        error_detail = resp.text[:300]
                    logger.error(f"[slack] Ingest error for {name}: {resp.status_code} - {error_detail}")
                    results.append(
                        f"❌ *{name}* — ingest failed ({resp.status_code})\n```{error_detail}```"
                    )

            except Exception as e:
                logger.error(f"[slack] File ingest exception for {name}: {e}", exc_info=True)
                results.append(f"❌ *{name}* — error: {e}")

        summary = "\n".join(results)
        await self._say(channel, thread_ts,
            f"📎 *File upload status:*\n{summary}")

        # ── FIX 1: Fire background polling task for each queued file ──────
        for name in queued_files:
            asyncio.ensure_future(
                self._poll_and_notify(channel, thread_ts, label=name)
            )

    # ── FIX 1: Background polling — update SAME message as indexing progresses

    async def _poll_and_notify(
        self,
        channel: str,
        thread_ts: str | None,
        label: str,
        wait_seconds: int = 5,
        max_attempts: int = 24,
    ):
        """
        1. Post a single status message immediately and capture its `ts`.
        2. Poll the search API in background.
        3. Edit (chat_update) that same message at each step.
        4. Final edit shows ✅ done — no new messages posted.
        """
        probe_query = f"summary of {label}"

        # Step 1 — Post initial status message and grab ts
        status_ts = await self._post_and_get_ts(
            channel, thread_ts,
            f"⏳ Indexing *{label}* in the background… (0%)"
        )
        if not status_ts:
            # Fallback: can't track ts, just notify at end
            await self._poll_and_notify_fallback(channel, thread_ts, label, wait_seconds, max_attempts)
            return

        # Step 2 — Poll and update same message
        for attempt in range(1, max_attempts + 1):
            await asyncio.sleep(wait_seconds)
            percent = min(int((attempt / max_attempts) * 90), 90)  # cap at 90% until confirmed
            logger.info(f"[slack] Polling attempt {attempt} for: {label}")

            # Update the same message with current progress
            await self._update_status_message(
                channel, status_ts,
                f"⏳ Indexing *{label}* in the background… ({percent}%)"
            )

            try:
                async with httpx.AsyncClient(verify=certifi.where()) as client:
                    resp = await client.post(
                        SEARCH_URL,
                        json={
                            "query":           probe_query,
                            "tenant_id":       TENANT_ID,
                            "agent_id":        AGENT_ID,
                            "deployment_slug": DEPLOYMENT_SLUG,
                            "top_k":           1,
                        },
                        timeout=15.0,
                    )
                if resp.status_code == 200:
                    data    = resp.json()
                    results = data.get("results") or []
                    answer  = data.get("answer", "")

                    if results or (answer and "don't have" not in answer.lower()):
                        # Step 3 — Final update: 100% done ✅
                        await self._update_status_message(
                            channel, status_ts,
                            f"✅ *{label}* indexed successfully! (100%)\n"
                            f"You can now ask questions about it. 🎉"
                        )
                        return
            except Exception as e:
                logger.warning(f"[slack] Poll attempt {attempt} failed: {e}")

        # Max attempts reached — update message with warning
        await self._update_status_message(
            channel, status_ts,
            f"⚠️ Indexing of *{label}* is taking longer than expected.\n"
            f"Please try asking a question in a minute or two."
        )

    async def _poll_and_notify_fallback(self, channel, thread_ts, label, wait_seconds, max_attempts):
        """Fallback if we couldn't capture the status message ts."""
        probe_query = f"summary of {label}"
        for attempt in range(1, max_attempts + 1):
            await asyncio.sleep(wait_seconds)
            try:
                async with httpx.AsyncClient(verify=certifi.where()) as client:
                    resp = await client.post(
                        SEARCH_URL,
                        json={"query": probe_query, "tenant_id": TENANT_ID,
                              "agent_id": AGENT_ID, "deployment_slug": DEPLOYMENT_SLUG, "top_k": 1},
                        timeout=15.0,
                    )
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("results") or data.get("answer"):
                        await self._say(channel, thread_ts,
                            f"✅ *{label}* indexed! You can now ask questions. 🎉")
                        return
            except Exception as e:
                logger.warning(f"[slack] Fallback poll attempt {attempt} failed: {e}")
        await self._say(channel, thread_ts,
            f"⚠️ Indexing of *{label}* is taking longer than expected.")

    async def _post_and_get_ts(
        self,
        channel: str,
        thread_ts: str | None,
        text: str,
    ) -> str | None:
        """Post a message and return its ts for later updates."""
        try:
            kwargs = {"channel": channel, "text": text}
            if thread_ts:
                kwargs["thread_ts"] = thread_ts
            resp = await self._client.chat_postMessage(**kwargs)
            ts = (
                resp.get("ts")
                if isinstance(resp, dict)
                else getattr(resp, "data", {}).get("ts")
                or getattr(resp, "ts", None)
            )
            logger.info(f"[slack] Status message posted ts={ts}")
            return ts
        except Exception as e:
            logger.error(f"[slack] _post_and_get_ts failed: {e}", exc_info=True)
            return None

    async def _update_status_message(
        self,
        channel: str,
        message_ts: str,
        text: str,
    ):
        """Edit an existing message in place."""
        try:
            await self._client.chat_update(
                channel=channel,
                ts=message_ts,
                text=text,
            )
            logger.info(f"[slack] Status message updated ts={message_ts}")
        except Exception as e:
            logger.error(f"[slack] _update_status_message failed: {e}", exc_info=True)

    # ── Help ────────────────────────────────────────────────────────────────

    async def _send_help(self, channel: str, thread_ts: str):
        text = (
            "*🤖 RagBot — What I can do*\n\n"
            "*hi / hello* — Greeting\n"
            "*help* — This help message\n\n"
            "🔗 *Paste a URL* — Ingest any webpage or online document\n\n"
            "📎 *Attach a file* — Ingest documents, spreadsheets, images, audio, video & more:\n"
            "> PDF, DOCX, TXT, CSV, XLS, XLSX, PPT, PPTX, MD, JSON, XML\n"
            "> JPG, PNG, GIF, BMP, TIFF, SVG\n"
            "> MP3, WAV, M4A, FLAC, AAC, OGG\n"
            "> MP4, AVI, MOV, MKV, WEBM\n\n"
            "💡 *Ask any question* — I'll search the knowledge base and suggest follow-ups!"
        )
        await self._say(channel, thread_ts, text)

    # ── Utility ─────────────────────────────────────────────────────────────

    async def _say(self, channel: str, thread_ts: str | None, text: str):
        kwargs = {"channel": channel, "text": text}
        if thread_ts:
            kwargs["thread_ts"] = thread_ts
        await self._client.chat_postMessage(**kwargs)