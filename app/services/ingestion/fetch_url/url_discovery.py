import logging
import asyncio
from typing import List, Set, Optional
from urllib.parse import urljoin, urlparse
import httpx
from bs4 import BeautifulSoup
import re
from playwright.async_api import async_playwright

logger = logging.getLogger(__name__)


class URLDiscoveryService:
    def __init__(self):
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
        }
        self.timeout = 30.0

    async def discover_urls(self, url: str, max_depth: Optional[int] = None, max_urls: Optional[int] = None) -> List[str]:
        """
        Discover URLs from a given starting URL.
        Priority:
        1. Sitemap discovery (sitemap.xml, robots.txt)
        2. Web crawling (BFS) if no sitemap found
        """
        print(f"DEBUG: URLDiscoveryService.discover_urls called with: max_depth={1}, max_urls={max_urls}")
        url = url.strip()
        if url.startswith('//'):
            url = 'https:' + url
        elif url.startswith('http://'):
            url = 'https://' + url[7:]
        elif not re.match(r'^https?://', url):
            url = 'https://' + url.lstrip('/')

        # Normalize www: many sites enforce www and 301 http://root -> https://www
        parsed = urlparse(url)
        if not parsed.netloc.startswith('www.') and len(parsed.netloc.split('.')) == 2:
            logger.info(f"Enforcing www for {url} to avoid potential 301 redirects")
            url = url.replace('://', '://www.')

        logger.info(f"Discovery started for normalized URL: {url}")
        base_domain = urlparse(url).netloc

        discovered_urls = set()

        # 1. Try Standard Sitemap Discovery
        if not discovered_urls:
            sitemap_urls = await self._discover_from_sitemaps(url)
            if sitemap_urls:
                logger.info(f"Found {len(sitemap_urls)} URLs from sitemaps for {url}")
                discovered_urls.update(sitemap_urls)

        # 2. Fallback: Web Crawling (BFS) if sitemaps yielded nothing
        remaining_slots = None
        if max_urls is not None:
            remaining_slots = max_urls - len(discovered_urls)

        should_crawl = False
        if not discovered_urls:
            if max_urls is None or remaining_slots > 0:
                if max_depth is None or max_depth > 0:
                    should_crawl = True

        if should_crawl:
            logger.info(f"Proceeding to crawl {url} for more URLs (found {len(discovered_urls)} so far)")
            crawled_urls = await self._crawl_bfs(url, base_domain, max_depth, remaining_slots)
            discovered_urls.update(crawled_urls)
        else:
            if max_urls is not None and len(discovered_urls) >= max_urls:
                logger.info(f"Skipping BFS: Limit reached ({len(discovered_urls)} >= {max_urls})")
            elif discovered_urls:
                logger.info(f"Skipping BFS: URLs found via sitemap ({len(discovered_urls)})")
            else:
                logger.info(f"Skipping BFS: max_depth is 0 or disabled")

        result = list(discovered_urls)
        if max_urls is not None:
            result = result[:max_urls]
        return result

    async def _fetch_content(self, url: str) -> Optional[str]:
        """Fetch content using httpx, fallback to playwright if needed."""
        try:
            async with httpx.AsyncClient(headers=self.headers, follow_redirects=True, timeout=self.timeout,
                                         verify=False) as client:
                response = await client.get(url)
                if response.status_code == 200:
                    return response.text
                logger.info(f"HTTPX failed for {url} with status {response.status_code}")
        except Exception as e:
            logger.info(f"HTTPX fetch failed for {url} (will try browser): {e}")

        logger.info(f"Falling back to Playwright for {url}")
        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(
                    headless=True,
                    args=[
                        "--disable-blink-features=AutomationControlled",
                        "--no-sandbox",
                        "--disable-setuid-sandbox"
                    ]
                )
                context = await browser.new_context(
                    user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
                    viewport={"width": 1280, "height": 720},
                    extra_http_headers={
                        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/apng,*/*;q=0.8",
                        "Accept-Language": "en-US,en;q=0.9",
                        "Sec-Ch-Ua": '"Chromium";v="122", "Not(A:Brand";v="24", "Google Chrome";v="122"',
                        "Sec-Ch-Ua-Mobile": "?0",
                        "Sec-Ch-Ua-Platform": '"macOS"',
                    }
                )
                await context.add_init_script("""
                    Object.defineProperty(navigator, 'webdriver', {
                        get: () => undefined
                    });
                """)
                page = await context.new_page()
                try:
                    try:
                        await page.goto(url, timeout=30000, wait_until="domcontentloaded")
                    except Exception as e:
                        logger.warning(f"Playwright navigation warning for {url} (proceeding to scrape): {str(e)}")

                    await asyncio.sleep(3)
                    try:
                        await page.evaluate("window.scrollTo(0, document.body.scrollHeight / 2)")
                        await asyncio.sleep(1)
                    except Exception:
                        pass

                    content = await page.content()
                    if content and len(content) > 500:
                        logger.info(f"Successfully fetched {len(content)} bytes via Playwright for {url}")
                        return content
                    else:
                        logger.warning(f"Playwright fetched content too short/empty for {url}")
                        return None
                except Exception as e:
                    logger.error(f"Playwright critical error for {url}: {e}")
                finally:
                    await browser.close()
        except Exception as e:
            logger.error(f"Playwright launch error: {e}")

        return None

    async def _discover_from_sitemaps(self, base_url: str) -> Optional[Set[str]]:
        """Try to find and parse sitemaps."""
        found_urls = set()
        sitemap_candidates = [
            urljoin(base_url, "/sitemap.xml"),
        ]
        candidates = list(set(sitemap_candidates))
        for sitemap_url in candidates:
            logger.info(f"Checking sitemap: {sitemap_url}")
            content = await self._fetch_content(sitemap_url)
            if content:
                urls = self._parse_sitemap_content(content.encode('utf-8'))
                if urls:
                    found_urls.update(urls)
        return found_urls if found_urls else None

    def _parse_sitemap_content(self, content: bytes) -> Set[str]:
        """Parse XML sitemap content for page URLs."""
        urls = set()
        try:
            try:
                soup = BeautifulSoup(content, 'xml')
            except Exception:
                logger.warning("lxml/xml parser error, falling back to html.parser")
                soup = BeautifulSoup(content, 'html.parser')

            for loc in soup.find_all('loc'):
                url = loc.text.strip()
                # Skip child sitemap references; keep only page URLs
                if not (url.endswith('.xml') or 'sitemap' in url.lower()):
                    urls.add(url)
        except Exception as e:
            logger.warning(f"Error parsing sitemap content: {e}")
        return urls

    async def _crawl_bfs(self, start_url: str, base_domain: str, max_depth: Optional[int],
                         max_urls: Optional[int]) -> List[str]:
        """BFS Crawler to discover URLs within the same domain."""
        visited = set()
        discovered_urls = []
        MAX_CONCURRENT_REQUESTS = 10
        semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

        async def fetch_and_process(url: str, depth: int):
            if url in visited:
                return []
            visited.add(url)
            if max_urls is not None and len(discovered_urls) >= max_urls:
                return []
            if not (url.endswith('.xml') or 'sitemap' in url.lower()):
                if max_urls is None or len(discovered_urls) < max_urls:
                    discovered_urls.append(url)
            if max_depth is not None and depth >= max_depth:
                return []
            logger.debug(f"Crawling: {url} (Depth: {depth})")
            async with semaphore:
                content = await self._fetch_content(url)
            if not content:
                return []
            new_links = []
            try:
                soup = BeautifulSoup(content, 'html.parser')
                for link in soup.find_all('a', href=True):
                    href = link['href']
                    full_url = urljoin(url, href)
                    parsed = urlparse(full_url)
                    full_url = full_url.split('#')[0]
                    norm_base = base_domain.replace("www.", "")
                    norm_parsed = parsed.netloc.replace("www.", "")
                    is_same_domain = (
                        parsed.netloc == base_domain or
                        norm_parsed == norm_base or
                        parsed.netloc.endswith("." + base_domain) or
                        base_domain.endswith("." + parsed.netloc)
                    )
                    if is_same_domain and full_url not in visited:
                        new_links.append((full_url, depth + 1))
            except Exception as e:
                logger.warning(f"Error parsing content from {url}: {e}")
            return new_links

        current_level_urls = {(start_url, 0)}
        while current_level_urls:
            if max_urls is not None and len(discovered_urls) >= max_urls:
                break
            tasks = [fetch_and_process(url, depth) for url, depth in current_level_urls if url not in visited]
            if not tasks:
                break
            logger.info(f"Processing batch of {len(tasks)} URLs at depth...")
            results = await asyncio.gather(*tasks)
            next_level_urls = set()
            for res_links in results:
                if res_links:
                    for link_tuple in res_links:
                        if link_tuple[0] not in visited:
                            next_level_urls.add(link_tuple)
            current_level_urls = next_level_urls

        return discovered_urls

    async def extract_xml_content(self, url: str) -> dict:
        """Extract text content from XML/sitemap URLs for ingestion."""
        from datetime import datetime, timezone
        try:
            logger.info(f"Extracting XML content from: {url}")
            async with httpx.AsyncClient(
                headers=self.headers,
                follow_redirects=True,
                timeout=self.timeout,
                verify=False
            ) as client:
                response = await client.get(url)
                response.raise_for_status()
                xml_content = response.text

            logger.info(f"Fetched {len(xml_content)} characters of XML")
            try:
                soup = BeautifulSoup(xml_content, 'xml')
            except Exception:
                logger.warning("lxml parser not available, falling back to html.parser")
                soup = BeautifulSoup(xml_content, 'html.parser')

            text_parts = []
            for tag in soup.find_all():
                tag_name = tag.name
                direct_text = tag.get_text(strip=True)
                if direct_text and len(direct_text) > 0:
                    text_parts.append(f"{tag_name}: {direct_text}")
            if not text_parts:
                text_parts.append(soup.get_text(strip=True))

            extracted_text = "\n".join(text_parts)
            logger.info(f"Extracted {len(extracted_text)} characters of text from XML")
            return {
                'url': url,
                'status_code': 200,
                'text': extracted_text,
                'html': xml_content,
                'created_at': datetime.now(timezone.utc).isoformat(),
                'elements': []
            }
        except httpx.HTTPError as e:
            logger.error(f"HTTP error extracting XML from {url}: {e}")
            return {
                'url': url,
                'status_code': getattr(e.response, 'status_code', 503) if hasattr(e, 'response') else 503,
                'text': f'ERROR: Failed to fetch XML - {str(e)}',
                'html': None,
                'error': str(e),
                'created_at': datetime.now(timezone.utc).isoformat(),
                'elements': []
            }
        except Exception as e:
            logger.error(f"Error extracting XML content from {url}: {e}")
            return {
                'url': url,
                'status_code': 503,
                'text': f'ERROR: XML processing failed - {str(e)}',
                'html': None,
                'error': str(e),
                'created_at': datetime.now(timezone.utc).isoformat(),
                'elements': []
            }
