"""
WebScraper: implement website scraping here.
Keep network / rendering logic local; provide options for JS rendering.
"""
from typing import Any, Dict, List, Optional
import asyncio
import random
from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeoutError
import html2text
import os
import re
from urllib.parse import urlparse, urljoin
import logging
from datetime import datetime,timezone
from app.utils.logger_utils import logger as app_logger
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)



USER_AGENTS = [
    # realistic modern UAs (rotate these)
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/121.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) "
    "Version/16.6 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/121.0.0.0 Safari/537.36",
]

DEFAULT_HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.google.com/",
    # client hints (helpful)
    "sec-ch-ua": '"Chromium";v="121", "Not)A;Brand";v="8", "Google Chrome";v="121"',
    "sec-ch-ua-platform": '"Windows"',
    "sec-ch-ua-mobile": "?0",
    "sec-fetch-site": "none",
    "sec-fetch-mode": "navigate",
    "sec-fetch-user": "?1",
    "sec-fetch-dest": "document",
    "upgrade-insecure-requests": "1",
}


class WebScraper:
    def __init__(self, session: Optional[Any] = None, **kwargs):
        """
        session: optional requests/HTTPX session or a wrapper for testing.
        kwargs: scraper configuration (user-agent, timeout, JS rendering toggles)
        """
        self.session = session
        self.config = kwargs

    async def _trigger_search_forms(self, page) -> str:
        """
        Find and click search/availability form submit buttons (e.g. 'Check Availability')
        and capture the full page content that loads after the API response.
        This runs BEFORE general button clicking to avoid dropdown interference.
        """
        search_keywords = [
            "check availability", "search", "find rooms", "check rates",
            "show rooms", "view rooms", "check now",
        ]
        collected = []
        try:
            buttons = await page.query_selector_all("button, input[type='submit']")
            for btn in buttons:
                try:
                    visible = await btn.is_visible()
                    disabled = await btn.is_disabled()
                    if not visible or disabled:
                        continue
                    btn_text = (await btn.inner_text()).strip().lower()
                    if not any(kw in btn_text for kw in search_keywords):
                        continue

                    # Close any open dropdowns/modals before clicking
                    await page.keyboard.press("Escape")
                    await page.wait_for_timeout(300)

                    before = await page.inner_text("body")
                    await btn.click(timeout=5000)
                    await page.wait_for_timeout(8000)  # wait for API response
                    after = await page.inner_text("body")

                    if len(after) > len(before) + 100:
                        collected.append(after.strip())
                        app_logger.info(f"Search form: captured {len(after)} chars after clicking '{btn_text}'")
                        break  # one search form is enough
                except Exception:
                    continue
        except Exception:
            pass
        return "\n\n".join(collected)

    async def _click_and_collect(self, page) -> str:
        """
        Click all interactive buttons/tabs/accordions on the page and collect
        newly revealed text content after each click.
        """
        collected_texts = []

        # Selectors for interactive elements that reveal hidden content.
        clickable_selectors = [
            "button:not([type='submit']):not([type='reset'])",
            "[role='tab']",
            "[role='button']",
            "[data-toggle]",
            "[data-bs-toggle]",
            ".accordion-button",
            ".tab",
            ".nav-link",
            "details > summary",
        ]

        clicked_texts = set()

        for selector in clickable_selectors:
            try:
                elements = await page.query_selector_all(selector)
                for element in elements:
                    try:
                        # Skip hidden or disabled elements
                        is_visible = await element.is_visible()
                        is_disabled = await element.is_disabled()
                        if not is_visible or is_disabled:
                            continue

                        btn_text = (await element.inner_text()).strip()
                        if btn_text in clicked_texts or not btn_text:
                            continue
                        clicked_texts.add(btn_text)

                        # Close any open dropdowns before clicking
                        await page.keyboard.press("Escape")
                        await page.wait_for_timeout(200)

                        # Get text before click
                        before_text = await page.inner_text("body")

                        await element.click(timeout=3000)
                        await page.wait_for_timeout(800)

                        # Get text after click and capture new content
                        after_text = await page.inner_text("body")
                        if len(after_text) > len(before_text) + 50:
                            new_content = after_text[len(before_text):].strip()
                            if new_content:
                                collected_texts.append(f"[{btn_text}]\n{new_content}")
                                app_logger.info(f"Captured {len(new_content)} chars after clicking '{btn_text}'")
                    except Exception:
                        continue
            except Exception:
                continue

        return "\n\n".join(collected_texts)

    async def _extract_image_descriptions(self, html: str, base_url: str, tenant_id: str = None) -> list:
        """
        Extract all external image URLs from HTML, generate Vision AI descriptions,
        and return a list of (src_url, description) pairs so the caller can
        insert each description directly after the image reference in plain_text.
        """
        try:
            from app.services.ingestion.data_extraction.document.image_extract import ImageExtractor
            extractor = ImageExtractor()
            if not extractor.vision_available:
                return []

            soup = BeautifulSoup(html, "html.parser")
            img_tags = soup.find_all("img")
            mappings = []

            for img in img_tags[:10]:  # limit to 10 images per page
                src = img.get("src") or img.get("data-src") or ""
                alt = img.get("alt", "").strip()
                if not src or src.startswith("data:"):
                    continue

                # Resolve relative URLs
                if src.startswith("//"):
                    src = "https:" + src
                elif not src.startswith("http"):
                    src = urljoin(base_url, src)

                try:
                    result = await extractor.process_file(src, tenant_id=tenant_id)
                    desc = result.get("text", "").strip()
                    if desc:
                        label = alt or src.split("/")[-1]
                        mappings.append((src, alt, f"_Image Description ({label})_: {desc}"))
                        app_logger.info(f"Got description for image: {src[:80]}")
                except Exception as e:
                    app_logger.warning(f"Image description failed for {src}: {e}")
                    continue

            return mappings
        except Exception as e:
            app_logger.warning(f"Image extraction failed: {e}")
            return []

    @staticmethod
    def _inline_url_image_descriptions(text: str, mappings: list) -> str:
        """
        Insert each URL image description directly after its image reference in plain_text.
        html2text renders <img src="url" alt="alt"> as  ![alt](url)  in markdown.
        We replace  ![alt](url)  with  ![alt](url)\n<description>
        so the description sits right next to the image it belongs to.
        """
        for src, alt, description in mappings:
            # Match the markdown image token for this src URL
            escaped_src = re.escape(src)
            md_pattern = re.compile(r'(!\[[^\]]*\]\(' + escaped_src + r'\))', re.DOTALL)
            replacement = r'\1\n' + description
            new_text, count = md_pattern.subn(replacement, text)
            if count:
                text = new_text
            else:
                # Fallback: bare URL in text (e.g. from background-image or plain href)
                text = text.replace(src, f"{src}\n{description}")
        return text

    def _get_base64_vision_description(self, mime_type: str, b64_data: str, tenant_id: str = None) -> str:
        """
        Call OpenAI Vision API with a raw base64 data string (no temp file needed).
        Called via asyncio.to_thread from _describe_base64_images.
        """
        try:
            from openai import OpenAI
            api_key = None
            try:
                from app.utils.base_utils import resolve_api_key
                api_key = resolve_api_key("openai", tenant_id=tenant_id)
            except Exception:
                pass
            if not api_key:
                try:
                    from app.config.config import DataExtractionConfig as cfg
                    api_key = getattr(cfg, "OPENAI_API_KEY", None)
                except Exception:
                    pass
            if not api_key:
                return ""

            # Strip any whitespace that html2text or the parser may have injected
            b64_clean = b64_data.replace("\n", "").replace("\r", "").replace(" ", "")

            prompt = (
                "Describe this image in detail for search and retrieval purposes. "
                "Include: what is shown, any visible text (transcribe exactly), "
                "colors, layout, and purpose."
            )
            client = OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_clean}"}},
                    ],
                }],
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            app_logger.warning(f"[base64-image] Vision API call failed: {e}")
            return ""

    async def _describe_base64_images(self, html: str, tenant_id: str = None):
        """
        Find all base64-encoded image data URIs embedded in the HTML
        (e.g. <img src="data:image/png;base64,...">) and generate Vision AI
        descriptions for each unique image.

        Returns:
            (descriptions_str, mappings)
            - descriptions_str: combined description text for all inline images
            - mappings: list of (original_data_uri, description) pairs so the
              caller can replace the raw base64 blobs in plain_text
        """
        # Match  data:<image-mime>;base64,<data>  — require at least 100 chars of
        # base64 payload to skip tiny icons / tracking pixels.
        pattern = re.compile(
            r'data:(image/[a-zA-Z+\-]+);base64,([A-Za-z0-9+/=\r\n ]{100,})',
            re.DOTALL,
        )
        matches = pattern.findall(html)
        if not matches:
            return "", []

        # Deduplicate by the first 64 chars of the payload (same image may appear
        # multiple times in responsive <picture> / srcset markup).
        seen: set = set()
        unique: list = []
        for mime_type, b64_data in matches:
            key = b64_data.replace("\n", "").replace(" ", "")[:64]
            if key not in seen:
                seen.add(key)
                unique.append((mime_type, b64_data))
            if len(unique) >= 5:   # cap at 5 inline images per page
                break

        app_logger.info(f"[base64-image] found {len(unique)} unique inline image(s) to describe")
        descriptions = []
        mappings = []  # [(full_data_uri, description), ...]
        for i, (mime_type, b64_data) in enumerate(unique):
            try:
                desc = await asyncio.to_thread(
                    self._get_base64_vision_description, mime_type, b64_data, tenant_id
                )
                if desc:
                    label = f"_Inline Image {i + 1} ({mime_type})_"
                    descriptions.append(f"{label}\n{desc}")
                    full_uri = f"data:{mime_type};base64,{b64_data}"
                    mappings.append((full_uri, f"[{label}: {desc}]"))
                    app_logger.info(f"[base64-image] described inline image {i + 1} ({mime_type})")
            except Exception as e:
                app_logger.warning(f"[base64-image] failed for image {i + 1}: {e}")

        return "\n\n".join(descriptions), mappings

    @staticmethod
    def _replace_base64_in_text(text: str, mappings: list) -> str:
        """
        Replace raw base64 data URIs in plain_text with their Vision AI descriptions.
        html2text renders <img src="data:..."> as  ![](data:image/png;base64,XXXX)
        so we strip the whole markdown image token and substitute the description.
        """
        for full_uri, replacement in mappings:
            # Replace markdown image syntax: ![...](data:...) → description
            md_pattern = re.compile(
                r'!\[[^\]]*\]\(' + re.escape(full_uri) + r'\)',
                re.DOTALL,
            )
            text = md_pattern.sub(replacement, text)
            # Also replace bare data URIs that appear outside markdown syntax
            text = text.replace(full_uri, replacement)
        return text

    async def scrape(self, url: str, selectors: Optional[List[str]] = None,
               timeout: int = 10, render_js: bool = False, **kwargs) -> Dict[str, Any]:
        """
        Scrape the URL and return a structure with extracted content.

        Parameters:
        - url: target page
        - selectors: list of CSS selectors to extract
        - render_js: if True, user intends to use a headless browser (team implements)

        Returns:
        - dict like {'url': url, 'status_code': int, 'text': '...', 'elements': [...]}
        """
        app_logger.info("==========================")
        app_logger.info("In the scrape of web_scraper.py")
        app_logger.info(
    f"Scrape input | url={url} | selectors={selectors} | "
    f"timeout={timeout} | render_js={render_js} | extra={kwargs}"
)



        timeout_ms = timeout * 1000
        wait_after_load_ms = kwargs.get('wait_after_load_ms', 6000)
        max_attempts = kwargs.get('max_attempts', 4)
        proxy = kwargs.get('proxy', None)

        attempt = 0

        async with async_playwright() as p:
            while attempt < max_attempts:
                attempt += 1
                # Always headless — headful mode requires a display server that is
                # never available in a Celery SpawnProcess (macOS or Linux CI).
                # Attempting headless=False in a worker causes the browser window to
                # be immediately killed, producing "Target page...has been closed".

                # random UA each attempt
                ua = random.choice(USER_AGENTS)

                launch_args = [
                    "--disable-blink-features=AutomationControlled",
                    "--no-sandbox",
                    "--disable-gpu",
                    "--disable-dev-shm-usage",
                ]
                try:
                    browser = await p.chromium.launch(headless=True, args=launch_args, proxy=proxy)
                except Exception as e:
                    # fallback: try without proxy or different args
                    app_logger.warning(f"[attempt {attempt}] browser launch failed: {e}. Retrying without proxy...")
                    try:
                        browser = await p.chromium.launch(headless=True, args=launch_args)
                    except Exception as e2:
                        app_logger.error(f"[attempt {attempt}] second browser launch failed: {e2}")
                        await asyncio.sleep(1)
                        continue

                # create context
                context = await browser.new_context(
                    user_agent=ua,
                    viewport={"width": 1366, "height": 768},
                    locale="en-US",
                    # NOTE: extra_http_headers removed — overriding sec-fetch-* headers breaks
                    # XHR/fetch calls made by SPA JavaScript, causing API requests to fail.
                    ignore_https_errors=True,
                )

                # very important: run init scripts BEFORE any page scripts execute
                await context.add_init_script(
                    """
                    // hide webdriver
                    Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
                    // fake languages
                    Object.defineProperty(navigator, 'languages', { get: () => ['en-US', 'en'] });
                    // fake plugins length
                    Object.defineProperty(navigator, 'plugins', { get: () => [1,2,3,4,5] });
                    // provide a 'chrome' runtime object
                    window.chrome = { runtime: {} };
                    // mock permissions.query (some sites probe this)
                    const oldQuery = navigator.permissions && navigator.permissions.query;
                    try {
                      navigator.permissions.query = (param) => Promise.resolve({ state: 'granted' });
                    } catch(e){}
                    """
                )

                page = await context.new_page()
                try:
                    app_logger.info(f"[attempt {attempt}] headless=True UA={ua[:60]}... proxy={bool(proxy)}")
                    # Use networkidle to wait for loads/XHR to finish
                    await page.goto(url, wait_until="networkidle", timeout=timeout_ms)
                    # short extra wait to let dynamic content settle
                    await page.wait_for_timeout(wait_after_load_ms)

                    # First: trigger search/availability forms BEFORE scrolling
                    # (scroll can disrupt form state on SPAs)
                    search_content = await self._trigger_search_forms(page)
                    app_logger.info(f"Search form content collected: {len(search_content)} chars")

                    # Scroll to bottom to trigger lazy-loaded content (booking widgets, room lists etc.)
                    try:
                        await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                        await page.wait_for_timeout(2000)
                        await page.evaluate("window.scrollTo(0, 0)")
                        await page.wait_for_timeout(1000)
                    except Exception:
                        pass

                    html = await page.content()

                    # Detect bot-block / Akamai failover pages.
                    # Only treat "Something went wrong" as a block if the page is small —
                    # real pages may legitimately contain that phrase in their content.
                    is_block_page = (
                        ("akamfailoverpage" in html or "Please contact our customer support team" in html)
                        or ("Something went wrong" in html and len(html) < 5000)
                    )
                    if is_block_page:
                        app_logger.warning(f"[attempt {attempt}] server returned fallback/error page. Will retry with different settings.")
                        await page.close()
                        await context.close()
                        await browser.close()
                        # small backoff
                        await asyncio.sleep(1 + attempt * 1.5)
                        continue

                    # Then: click buttons/tabs/accordions and collect revealed content
                    # button_content = await self._click_and_collect(page)
                    # app_logger.info(f"Button/tab content collected: {len(button_content)} chars")
                    button_content = ""

                    # success — close browser before async image work
                    await page.close()
                    await context.close()
                    await browser.close()
                    app_logger.info(f"[attempt {attempt}] success — fetched {len(html)} bytes")

                    # Convert HTML to plain text using html2text
                    h = html2text.HTML2Text()
                    plain_text = h.handle(html)

                    tenant_id = kwargs.get("tenant_id")

                    # 1. Describe external image URLs and insert descriptions after each image in plain_text
                    url_img_mappings = await self._extract_image_descriptions(html, url, tenant_id=tenant_id)
                    if url_img_mappings:
                        plain_text = self._inline_url_image_descriptions(plain_text, url_img_mappings)
                        app_logger.info(f"[url-image] inlined {len(url_img_mappings)} description(s) into plain_text")

                    # 2. Describe inline base64 images and replace the raw blobs in plain_text
                    _b64_descriptions, b64_mappings = await self._describe_base64_images(html, tenant_id=tenant_id)
                    if b64_mappings:
                        plain_text = self._replace_base64_in_text(plain_text, b64_mappings)
                        app_logger.info(f"[base64-image] replaced {len(b64_mappings)} inline image(s) in plain_text")

                    # Combine: main text (with all image descriptions inlined) + search form content
                    combined_parts = [plain_text]
                    if search_content:
                        combined_parts.append("\n\n--- Search/Availability Results ---\n" + search_content)
                    if button_content:
                        combined_parts.append("\n\n--- Additional Content (from interactive elements) ---\n" + button_content)
                    final_text = "\n".join(combined_parts)

                    return {
                        'url': url,
                        'status_code': 200,
                        'text': final_text,
                        'html': html,
                        'created_at':datetime.now(timezone.utc).isoformat(),
                        'elements': []
                    }

                except PlaywrightTimeoutError as e:
                    app_logger.warning(f"[attempt {attempt}] Playwright timeout: {e}. Retrying...")
                    try:
                        html = await page.content()
                        is_block = (
                            ("akamfailoverpage" in html or "Please contact our customer support team" in html)
                            or ("Something went wrong" in html and len(html) < 5000)
                        )
                        if html and not is_block:
                            # possibly partial success
                            # button_content = await self._click_and_collect(page)
                            button_content = ""
                            await page.close()
                            await context.close()
                            await browser.close()

                            h = html2text.HTML2Text()
                            plain_text = h.handle(html)

                            tenant_id = kwargs.get("tenant_id")

                            url_img_mappings = await self._extract_image_descriptions(html, url, tenant_id=tenant_id)
                            if url_img_mappings:
                                plain_text = self._inline_url_image_descriptions(plain_text, url_img_mappings)
                            _b64_descriptions, b64_mappings = await self._describe_base64_images(html, tenant_id=tenant_id)
                            if b64_mappings:
                                plain_text = self._replace_base64_in_text(plain_text, b64_mappings)

                            combined_parts = [plain_text]
                            if button_content:
                                combined_parts.append("\n\n--- Additional Content (from interactive elements) ---\n" + button_content)

                            return {
                                'url': url,
                                'status_code': 200,
                                'text': "\n".join(combined_parts),
                                'html': html,
                                'created_at':datetime.now(timezone.utc).isoformat(),
                                'elements': []
                            }
                    except Exception:
                        pass
                    await page.close()
                    await context.close()
                    await browser.close()
                    await asyncio.sleep(1 + attempt * 1.5)
                    continue

                except Exception as e:
                    app_logger.error(f"[attempt {attempt}] error: {e}. Retrying...")
                    try:
                        await page.close()
                    except Exception:
                        pass
                    try:
                        await context.close()
                    except Exception:
                        pass
                    try:
                        await browser.close()
                    except Exception:
                        pass
                    await asyncio.sleep(1 + attempt * 1.5)
                    continue

            # all attempts failed
            app_logger.error("All attempts failed — site is likely blocking headless/scripted requests or requires special session/cookies.")
            raise RuntimeError(
                f"Web scraping failed for {url} after {max_attempts} attempts — "
                "site is likely blocking headless/scripted requests."
            )
