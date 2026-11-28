from enum import Enum
from typing import Optional, List
from pydantic import BaseModel, Field


class SitemapType(str, Enum):
    auto = "auto"                       # Auto-detect: try /sitemap.xml, /sitemap_index.xml, robots.txt
    sitemap_xml = "sitemap_xml"         # Standard sitemap.xml
    sitemap_index = "sitemap_index"     # Sitemap index file (contains child sitemaps)
    robots_txt = "robots_txt"           # Extract sitemap URL from robots.txt


class FetchWebUrlsRequest(BaseModel):
    website_url: str = Field(
        ...,
        description="Base URL of the website or direct URL to its sitemap (e.g. https://example.com or https://example.com/sitemap.xml)"
    )
    sitemap_type: SitemapType = Field(
        SitemapType.auto,
        description="How to locate the sitemap. 'auto' will try common paths automatically."
    )
    include_filters: Optional[List[str]] = Field(
        None,
        description="Only return URLs that contain any of these substrings (e.g. ['/blog', '/docs'])"
    )
    exclude_filters: Optional[List[str]] = Field(
        None,
        description="Exclude URLs that contain any of these substrings (e.g. ['/tag', '/page'])"
    )
    max_urls: Optional[int] = Field(
        None,
        ge=1,
        description="Maximum number of URLs to return. Returns all if not set."
    )


class UrlEntry(BaseModel):
    url: str = Field(..., description="The page URL found in the sitemap")
    last_modified: Optional[str] = Field(None, description="Last modified date from sitemap (<lastmod>), ISO format")
    change_frequency: Optional[str] = Field(None, description="Change frequency from sitemap (<changefreq>)")
    priority: Optional[float] = Field(None, ge=0.0, le=1.0, description="Priority from sitemap (<priority>), 0.0–1.0")


class FetchWebUrlsResponse(BaseModel):
    website_url: str = Field(..., description="The base website URL from the request")
    sitemap_url: str = Field(..., description="The actual sitemap URL that was fetched")
    sitemap_type: SitemapType = Field(..., description="The sitemap type that was detected/used")
    total_urls: int = Field(..., description="Total number of URLs returned after filtering")
    urls: List[UrlEntry] = Field(..., description="List of URLs extracted from the sitemap")
    fetched_at: str = Field(..., description="Timestamp when the sitemap was fetched (ISO format)")
    message: Optional[str] = Field(None, description="Additional info or warnings (e.g. partial results)")
