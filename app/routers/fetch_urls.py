from datetime import datetime, timezone
from fastapi import APIRouter, HTTPException
from app.utils.logger_utils import logger
from app.schemas.fetch_urls import FetchWebUrlsRequest, FetchWebUrlsResponse, UrlEntry, SitemapType
from app.services.ingestion.fetch_url.url_discovery import URLDiscoveryService

router = APIRouter(prefix="/data", tags=["fetch-urls"])


@router.post("/fetch-urls", response_model=FetchWebUrlsResponse)
async def fetch_urls_from_sitemap(request: FetchWebUrlsRequest):
    """
    Fetch all URLs from a website's sitemap.

    Automatically detects the sitemap at /sitemap.xml.
    Falls back to BFS web crawling if no sitemap is found.

    Supports optional include/exclude filters and a max_urls cap.
    """
    try:
        service = URLDiscoveryService()

        raw_urls = await service.discover_urls(
            url=request.website_url,
            max_urls=request.max_urls,
        )

        # Apply include filters
        if request.include_filters:
            raw_urls = [
                u for u in raw_urls
                if any(f in u for f in request.include_filters)
            ]

        # Apply exclude filters
        if request.exclude_filters:
            raw_urls = [
                u for u in raw_urls
                if not any(f in u for f in request.exclude_filters)
            ]

        # Apply max_urls cap after filtering
        if request.max_urls is not None:
            raw_urls = raw_urls[:request.max_urls]

        urls = [UrlEntry(url=u) for u in raw_urls]

        # Determine which sitemap was tried
        from urllib.parse import urlparse
        parsed = urlparse(request.website_url.strip())
        base = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme else f"https://{parsed.netloc}"
        sitemap_url = f"{base}/sitemap.xml"

        return FetchWebUrlsResponse(
            website_url=request.website_url,
            sitemap_url=sitemap_url,
            sitemap_type=request.sitemap_type,
            total_urls=len(urls),
            urls=urls,
            fetched_at=datetime.now(timezone.utc).isoformat(),
        )

    except Exception as e:
        logger.error(f"Error fetching URLs for {request.website_url}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to fetch URLs: {str(e)}")
