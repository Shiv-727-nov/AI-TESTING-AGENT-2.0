"""Website Discovery & Navigation Intelligence Engine.

Combines SSRF-safe HTTP sitemap/robots inspection with Playwright Chromium
rendering to discover pages, canonical URLs, redirect chains, incoming/outgoing
navigation links, JS console/resource errors, and Navigation Timing metrics.
"""

from __future__ import annotations

import re
import time
import urllib.robotparser
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import httpx
from playwright.sync_api import sync_playwright

from core.logging_config import get_logger
from core.security import SSRFBlockedError, assert_url_safe_to_connect
from core.settings import get_settings

logger = get_logger("discovery")

_SKIP_EXTENSIONS = (
    ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico",
    ".css", ".js", ".mjs", ".map", ".woff", ".woff2", ".ttf", ".zip", ".gz",
)


def normalize_url(url: str) -> str:
    """Normalize URL: strip fragment, lowercase scheme/host, drop default ports, sort query."""
    raw = str(url or "").strip()
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}" if ("localhost" in raw or "127.0.0.1" in raw) else f"https://{raw}"
    p = urlparse(raw)
    scheme = p.scheme.lower()
    host = (p.hostname or "").lower()
    port = p.port
    netloc = host
    if port and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{host}:{port}"
    path = p.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    query = urlencode(sorted(parse_qsl(p.query, keep_blank_values=True)))
    return urlunparse((scheme, netloc, path, "", query, ""))


def _fetch_safe_text(
    url: str,
    *,
    verify_tls: bool,
    safety_kwargs: Dict[str, Any],
    timeout: float = 8.0,
) -> Optional[httpx.Response]:
    assert_url_safe_to_connect(url, **safety_kwargs)
    current = url
    with httpx.Client(verify=verify_tls, timeout=timeout, follow_redirects=False) as client:
        for _ in range(4):
            assert_url_safe_to_connect(current, **safety_kwargs)
            resp = client.get(current, headers={"User-Agent": "Perigee-Discovery/2.0"})
            if resp.is_redirect and resp.headers.get("location"):
                current = urljoin(current, resp.headers["location"])
                continue
            return resp
    return None


def _parse_sitemap_xml(xml_text: str, base_netloc: str, max_urls: int) -> List[str]:
    urls: List[str] = []
    try:
        from defusedxml import ElementTree as ET
    except ImportError:
        import xml.etree.ElementTree as ET  # type: ignore[no-redef]
    try:
        root = ET.fromstring(xml_text)
        for elem in root.iter():
            if elem.tag.lower().endswith("loc") and elem.text:
                loc = elem.text.strip()
                if urlparse(loc).netloc.lower() == base_netloc:
                    urls.append(normalize_url(loc))
                    if len(urls) >= max_urls:
                        break
    except Exception:
        for loc in re.findall(r"<loc>\s*(https?://[^<\s]+)\s*</loc>", xml_text, re.I):
            if urlparse(loc).netloc.lower() == base_netloc:
                urls.append(normalize_url(loc))
                if len(urls) >= max_urls:
                    break
    return list(dict.fromkeys(urls))


def discover_website(
    start_url: str,
    *,
    max_pages: int = 10,
    verify_tls: Optional[bool] = None,
    allowed_hosts: Optional[List[str]] = None,
    authorized: bool = False,
    allow_external: bool = False,
    respect_robots: bool = True,
    seed_urls: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Discover pages, redirects, navigation graph, metadata, and page health using Playwright + sitemap/robots."""
    settings = get_settings()
    tls_verify = settings.default_verify_tls if verify_tls is None else verify_tls
    effective_max = max(1, min(int(max_pages or 10), settings.max_crawl_pages))
    norm_start = normalize_url(start_url)
    parsed_start = urlparse(norm_start)
    base_netloc = parsed_start.netloc.lower()
    origin = f"{parsed_start.scheme}://{base_netloc}"

    safety_kwargs: Dict[str, Any] = {
        "allowed_hosts": list(dict.fromkeys([*(allowed_hosts or []), parsed_start.hostname or ""])),
        "authorized": authorized,
        "allow_external": allow_external,
        "require_explicit_scope": False,
    }

    try:
        assert_url_safe_to_connect(norm_start, **safety_kwargs)
    except SSRFBlockedError as exc:
        return {
            "status": "blocked",
            "start_url": norm_start,
            "origin": origin,
            "error": str(exc),
            "pages_crawled_count": 0,
            "discovered_pages": [],
            "navigation_edges": [],
            "screen_routes": {},
            "tests": [],
            "api_tests": [],
        }

    # 1. Inspect robots.txt & sitemap.xml
    robot_parser: Optional[urllib.robotparser.RobotFileParser] = None
    sitemap_candidates: List[str] = [f"{origin}/sitemap.xml"]
    try:
        r_resp = _fetch_safe_text(f"{origin}/robots.txt", verify_tls=tls_verify, safety_kwargs=safety_kwargs, timeout=5.0)
        if r_resp is not None and r_resp.status_code == 200:
            rp = urllib.robotparser.RobotFileParser()
            rp.parse(r_resp.text.splitlines())
            robot_parser = rp
            for line in r_resp.text.splitlines():
                if line.lower().startswith("sitemap:"):
                    sm_url = line.split(":", 1)[1].strip()
                    if sm_url:
                        sitemap_candidates.insert(0, sm_url)
    except Exception:
        pass

    queue: List[Tuple[str, str]] = [(norm_start, "entry")]
    queued_urls: Set[str] = {norm_start}

    for extra_seed in (seed_urls or []):
        try:
            norm_seed = normalize_url(extra_seed)
            if urlparse(norm_seed).netloc.lower() == base_netloc and norm_seed not in queued_urls:
                queue.append((norm_seed, "seed"))
                queued_urls.add(norm_seed)
        except Exception:
            continue

    for sm_url in dict.fromkeys(sitemap_candidates):
        try:
            sm_resp = _fetch_safe_text(sm_url, verify_tls=tls_verify, safety_kwargs=safety_kwargs, timeout=5.0)
            if sm_resp is not None and sm_resp.status_code == 200 and "<urlset" in sm_resp.text.lower():
                for found_u in _parse_sitemap_xml(sm_resp.text, base_netloc, effective_max * 2):
                    if found_u not in queued_urls:
                        queue.append((found_u, "sitemap"))
                        queued_urls.add(found_u)
        except Exception:
            continue

    visited: Set[str] = set()
    pages_by_url: Dict[str, Dict[str, Any]] = {}
    edges: List[Dict[str, str]] = []
    seen_edges: Set[Tuple[str, str]] = set()
    incoming_map: Dict[str, Set[str]] = {}
    discovery_errors: List[str] = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                ignore_https_errors=not tls_verify,
            )

            def route_guard(route: Any) -> None:
                req_url = route.request.url
                if req_url.startswith(("http://", "https://")):
                    try:
                        # Allow third-party subresources on visited pages but block private/metadata SSRF
                        assert_url_safe_to_connect(
                            req_url,
                            allowed_hosts=[*(allowed_hosts or []), parsed_start.hostname or "", urlparse(req_url).hostname or ""],
                            authorized=True,
                            allow_external=True,
                            require_explicit_scope=False,
                        )
                    except SSRFBlockedError:
                        route.abort("blockedbyclient")
                        return
                route.continue_()

            context.route("**/*", route_guard)
            page = context.new_page()

            while queue and len(visited) < effective_max:
                current_url, src = queue.pop(0)
                if current_url in visited:
                    continue
                if respect_robots and robot_parser is not None:
                    try:
                        if not robot_parser.can_fetch("*", current_url):
                            continue
                    except Exception:
                        pass

                try:
                    assert_url_safe_to_connect(current_url, **safety_kwargs)
                except SSRFBlockedError as sec_err:
                    discovery_errors.append(f"Blocked {current_url}: {sec_err}")
                    continue

                visited.add(current_url)
                console_errs: List[str] = []
                failed_reqs: List[Dict[str, Any]] = []
                redirects: List[str] = []

                def on_pageerr(err: Any) -> None:
                    console_errs.append(f"pageerror: {err}")

                def on_console(msg: Any) -> None:
                    if msg.type == "error":
                        console_errs.append(f"console.error: {msg.text}")

                def on_resp(resp: Any) -> None:
                    if resp.status >= 400:
                        failed_reqs.append({"url": resp.url[:300], "status": resp.status})

                page.on("pageerror", on_pageerr)
                page.on("console", on_console)
                page.on("response", on_resp)

                started = time.perf_counter()
                status_code: Optional[int] = None
                resp_headers: Dict[str, str] = {}
                content_type = "text/html"
                final_url = current_url
                page_error = ""
                try:
                    resp = page.goto(current_url, wait_until="domcontentloaded", timeout=25000)
                    if resp is not None:
                        status_code = resp.status
                        resp_headers = {str(k).lower(): str(v) for k, v in (resp.headers or {}).items()}
                        content_type = (resp_headers.get("content-type") or "text/html").split(";")[0].strip()
                        req_cursor = resp.request
                        chain: List[str] = []
                        while req_cursor is not None:
                            chain.append(req_cursor.url)
                            req_cursor = req_cursor.redirected_from
                        if len(chain) > 1:
                            redirects = list(reversed(chain))
                    try:
                        page.wait_for_load_state("networkidle", timeout=3000)
                    except Exception:
                        pass
                    final_url = normalize_url(page.url or current_url)
                except Exception as nav_exc:
                    page_error = str(nav_exc)
                load_ms = round((time.perf_counter() - started) * 1000.0, 2)

                page.remove_listener("pageerror", on_pageerr)
                page.remove_listener("console", on_console)
                page.remove_listener("response", on_resp)

                # Extract DOM metadata, canonical link, Navigation Timing API, and internal links
                dom_data: Dict[str, Any] = {}
                if not page_error:
                    try:
                        dom_data = page.evaluate("""() => {
                            const canonicalEl = document.querySelector('link[rel="canonical"]');
                            const canonical = canonicalEl ? canonicalEl.getAttribute('href') : null;
                            const headings = Array.from(document.querySelectorAll('h1, h2, h3, [role="heading"]'))
                                .map(h => (h.innerText || h.textContent || '').trim()).filter(Boolean);
                            const mainEl = document.querySelector('main, [role="main"], article, h1, form');
                            let landmark = null;
                            if (mainEl) {
                                const tid = mainEl.getAttribute('data-testid') || mainEl.getAttribute('data-test');
                                const escapedTid = tid ? tid.replace(/\\\\/g, '\\\\\\\\').replace(/"/g, '\\\\"') : '';
                                const sel = escapedTid ? `[data-testid="${escapedTid}"]` : (mainEl.id ? `#${CSS.escape(mainEl.id)}` : mainEl.tagName.toLowerCase());
                                landmark = { selector: sel, text: (headings[0] || mainEl.innerText || '').trim().slice(0, 80) };
                            }
                            const inputs = Array.from(document.querySelectorAll('input, textarea, select'))
                                .map(e => ({
                                    tag: e.tagName.toLowerCase(),
                                    name: e.name || '',
                                    type: e.type || 'text',
                                    placeholder: e.placeholder || '',
                                    id: e.id || '',
                                    aria_label: e.getAttribute('aria-label') || '',
                                    data_test: e.getAttribute('data-test') || e.getAttribute('data-testid') || e.getAttribute('data-cy') || '',
                                })).filter(e => e.type !== 'hidden' && e.type !== 'submit');
                            const buttons = Array.from(document.querySelectorAll('button, input[type="submit"], [role="button"]'))
                                .map(e => ({
                                    tag: e.tagName.toLowerCase(),
                                    text: (e.innerText || e.value || '').trim(),
                                    id: e.id || '',
                                    name: e.name || '',
                                    type: e.type || 'button',
                                    aria_label: e.getAttribute('aria-label') || '',
                                    data_test: e.getAttribute('data-test') || e.getAttribute('data-testid') || e.getAttribute('data-cy') || '',
                                })).filter(e => e.text || e.id || e.data_test).slice(0, 12);
                            const links = Array.from(document.querySelectorAll('a[href], [data-href]'))
                                .map(a => ({
                                    href: a.getAttribute('href') || a.getAttribute('data-href') || '',
                                    text: (a.innerText || a.getAttribute('aria-label') || '').trim().slice(0, 60),
                                }));
                            const navEntry = performance.getEntriesByType('navigation')[0];
                            const timing = navEntry ? {
                                ttfb_ms: Math.round((navEntry.responseStart - navEntry.requestStart) * 100) / 100,
                                dom_content_loaded_ms: Math.round(navEntry.domContentLoadedEventEnd * 100) / 100,
                                load_event_ms: Math.round(navEntry.loadEventEnd * 100) / 100,
                            } : {};
                            return {
                                title: (document.title || '').trim(),
                                canonical,
                                landmark,
                                inputs,
                                buttons,
                                links,
                                timing,
                                text_length: (document.body ? (document.body.innerText || '').trim().length : 0),
                            };
                        }""")
                    except Exception:
                        dom_data = {}

                outgoing_urls: List[str] = []
                for link_obj in dom_data.get("links") or []:
                    href = str(link_obj.get("href") or "").strip()
                    if not href or href.startswith(("mailto:", "tel:", "javascript:", "#")):
                        continue
                    joined = normalize_url(urljoin(final_url, href))
                    parsed_joined = urlparse(joined)
                    if parsed_joined.netloc.lower() != base_netloc:
                        continue
                    if any(parsed_joined.path.lower().endswith(ext) for ext in _SKIP_EXTENSIONS):
                        continue
                    if joined not in outgoing_urls:
                        outgoing_urls.append(joined)
                    incoming_map.setdefault(joined, set()).add(current_url)
                    edge_key = (current_url, joined)
                    if edge_key not in seen_edges:
                        seen_edges.add(edge_key)
                        edges.append({
                            "from_url": current_url,
                            "to_url": joined,
                            "source": "link",
                            "link_text": str(link_obj.get("text") or ""),
                        })
                    if joined not in visited and joined not in queued_urls and len(queued_urls) < effective_max * 3:
                        queue.append((joined, "crawl"))
                        queued_urls.add(joined)

                canonical_abs: Optional[str] = None
                if dom_data.get("canonical"):
                    canonical_abs = normalize_url(urljoin(final_url, str(dom_data["canonical"])))

                path_str = urlparse(current_url).path or "/"
                page_title = str(dom_data.get("title") or current_url)
                title_lower = page_title.lower()
                is_challenge_block = (
                    status_code in (403, 503)
                    and (
                        resp_headers.get("cf-mitigated", "").lower() == "challenge"
                        or any(
                            marker in title_lower
                            for marker in (
                                "just a moment",
                                "attention required",
                                "verify you are human",
                                "checking your browser",
                                "security check",
                                "access denied",
                            )
                        )
                    )
                )
                pages_by_url[current_url] = {
                    "url": current_url,
                    "final_url": final_url,
                    "canonical_url": canonical_abs,
                    "path": path_str,
                    "status_code": status_code,
                    "title": page_title,
                    "content_type": content_type,
                    "load_time_ms": load_ms,
                    "discovery_source": src,
                    "incoming_links": [],
                    "outgoing_links": outgoing_urls,
                    "redirect_chain": redirects,
                    "landmark": dom_data.get("landmark"),
                    "inputs": dom_data.get("inputs") or [],
                    "buttons": dom_data.get("buttons") or [],
                    "metadata": {
                        "browser_timing": dom_data.get("timing") or {},
                        "console_errors": console_errs,
                        "failed_requests": failed_reqs,
                        "text_length": dom_data.get("text_length", 0),
                        "error": page_error or ("Bot verification / anti-bot challenge returned" if is_challenge_block else None),
                        "challenge_blocked": is_challenge_block,
                    },
                }

                # Stop crawling additional sitemap/queued pages if the entry page itself is blocked by a bot challenge.
                if src == "entry" and is_challenge_block:
                    discovery_errors.append(
                        f"Discovery stopped after entry page returned HTTP {status_code} ({page_title})."
                    )
                    break

            context.close()
            browser.close()
    except Exception as exc:
        logger.error("Discovery Playwright launch failed", extra={"extra_data": {"error": str(exc)}})
        discovery_errors.append(str(exc))

    # Populate incoming_links & screen_routes
    screen_routes: Dict[str, str] = {}
    discovered_list: List[Dict[str, Any]] = []
    for idx, (u, pg) in enumerate(pages_by_url.items()):
        pg["incoming_links"] = sorted(incoming_map.get(u, set()))
        slug = re.sub(r"[^a-z0-9]+", "-", pg["path"].strip("/").lower()).strip("-") or "home"
        screen_id = f"{slug}_{idx}" if slug in screen_routes else slug
        pg["screen_id"] = screen_id
        screen_routes[screen_id] = pg["path"]
        discovered_list.append(pg)

    # Generate backward-compatible smoke UI & API tests from discovered pages
    generated_tests: List[Dict[str, Any]] = []
    generated_api_tests: List[Dict[str, Any]] = []
    for idx, pg in enumerate(discovered_list):
        u = pg["url"]
        title = pg["title"]
        landmark = pg.get("landmark") or {}
        wait_sel = str(landmark.get("selector") or "main, [role='main'], header, nav, form, #root, #__next")
        title_kw = re.split(r"[|\-:]", title)[0].strip()[:40]
        exp: List[Dict[str, Any]] = [{"type": "element_visible", "selector": wait_sel}]
        if title_kw and not title_kw.startswith("http"):
            exp.append({"type": "title_contains", "value": title_kw})
        exp.append({"type": "url_contains", "value": parsed_start.netloc})

        generated_tests.append({
            "test_id": f"T_PAGE_{idx + 1}_LOAD",
            "id": f"T_PAGE_{idx + 1}_LOAD",
            "name": f"Page Load & Content Verification: {title[:45]}",
            "url": u,
            "screen_id": pg["screen_id"],
            "route": pg["path"],
            "type": "positive",
            "steps": [
                {"action": "navigate", "value": u},
                {"action": "wait_for", "selector": wait_sel},
            ],
            "expected": exp,
        })
        generated_api_tests.append({
            "test_id": f"API_PAGE_{idx + 1}",
            "name": f"Endpoint Health (GET {pg['path'][:30]})",
            "method": "GET",
            "url": u,
            "expected_status": 200,
            "max_latency_ms": 6000.0,
            "assertions": [{"type": "status_code", "value": 200}],
        })

    entry_blocked = any(
        pg.get("discovery_source") == "entry" and (pg.get("metadata") or {}).get("challenge_blocked")
        for pg in discovered_list
    )
    overall_status = (
        "blocked"
        if entry_blocked
        else ("error" if (not discovered_list and discovery_errors) else "success")
    )
    return {
        "status": overall_status,
        "start_url": norm_start,
        "origin": origin,
        "pages_crawled_count": len(discovered_list),
        "discovered_pages": discovered_list,
        "navigation_edges": edges,
        "screen_routes": screen_routes,
        "errors": discovery_errors,
        "tests": generated_tests,
        "api_tests": generated_api_tests,
    }
