"""Backward-compatible site crawler facade backed by discovery.crawler."""

from typing import Any, Dict

from discovery.crawler import discover_website


def crawl_site_and_generate_tests(start_url: str, max_pages: int = 5) -> Dict[str, Any]:
    return discover_website(start_url, max_pages=max_pages)
