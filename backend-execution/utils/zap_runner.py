"""Security Baseline & OWASP ZAP Scanner Runner.

Supports two explicit modes:
1. `passive_http_audit`: Direct SSRF-checked HTTP header, TLS, CORS, cookie, and banner audit.
2. `zap_baseline`: Full OWASP ZAP daemon workflow (accessUrl seeding, spider scan
   status polling until 100%, passive scan queue polling until 0 records remain,
   and optional active scan ONLY when explicitly permitted via authorization).

Findings distinguish `site_wide` vs `page_specific` scope and include CWE, OWASP
category, confidence, remediation guidance, and scan limitations.
"""

import ssl
import time
import uuid
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin, urlparse

import httpx

from contracts.schemas import FailureClassification, SafetyConstraints, SecurityTestSpec
from contracts.validator import validate_security_test
from core.logging_config import get_logger
from core.security import SSRFBlockedError, assert_url_safe_to_connect
from core.settings import get_settings

logger = get_logger("zap_runner")

_RISK_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3}

_DEFAULT_REMEDIATION = {
    "CWE-319": "Enforce HTTPS across all endpoints and enable HSTS with includeSubDomains.",
    "CWE-693": "Configure strict Content-Security-Policy, X-Content-Type-Options: nosniff, and Permissions-Policy headers.",
    "CWE-1021": "Set X-Frame-Options: DENY/SAMEORIGIN and CSP frame-ancestors.",
    "CWE-200": "Suppress framework/server version headers and configure Referrer-Policy: strict-origin-when-cross-origin.",
    "CWE-942": "Restrict Access-Control-Allow-Origin to explicit trusted origins rather than '*' when credentials are allowed.",
    "CWE-614": "Mark session and sensitive cookies with the Secure attribute.",
    "CWE-1004": "Mark session cookies with HttpOnly to block JavaScript document.cookie access.",
    "CWE-1275": "Set SameSite=Lax or SameSite=Strict on cookies.",
    "CWE-295": "Install a valid TLS certificate chain issued by a trusted CA.",
}

_SCAN_LIMITATIONS = [
    "Automated baseline scans inspect HTTP responses, headers, cookies, and discovered passive/spider patterns; they cannot detect business-logic flaws, broken object-level authorization without authenticated roles, or out-of-band vulnerabilities.",
]


def _finding(
    risk_level: str,
    description: str,
    affected_url: str,
    cwe_id: str,
    owasp_category: str,
    *,
    evidence: str = "",
    confidence: str = "High",
    scope: str = "page_specific",
    remediation: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "risk_level": risk_level,
        "confidence": confidence,
        "scope": scope,
        "description": description,
        "affected_url": affected_url,
        "cwe_id": cwe_id,
        "owasp_category": owasp_category,
        "evidence": evidence,
        "remediation": remediation or _DEFAULT_REMEDIATION.get(cwe_id, "Review and apply secure hardening guidelines for this finding."),
    }


def _audit_headers_and_cookies(
    url: str,
    headers: Dict[str, str],
    cookies: Any,
    checks: List[str],
) -> List[Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    enabled = set(c.lower() for c in checks)

    if "transport" in enabled and url.startswith("http://"):
        findings.append(_finding(
            "High",
            "Cleartext HTTP Protocol in Use (Data in Transit Unencrypted)",
            url,
            "CWE-319",
            "A02:2021 Cryptographic Failures",
            scope="site_wide",
        ))

    if "headers" in enabled:
        if "content-security-policy" not in headers:
            findings.append(_finding(
                "Medium",
                "Missing Content-Security-Policy (CSP) Header",
                url,
                "CWE-693",
                "A05:2021 Security Misconfiguration",
                scope="site_wide",
            ))
        if "x-frame-options" not in headers and "frame-ancestors" not in headers.get("content-security-policy", ""):
            findings.append(_finding(
                "Medium",
                "Missing X-Frame-Options / CSP frame-ancestors Header (Clickjacking Risk)",
                url,
                "CWE-1021",
                "A05:2021 Security Misconfiguration",
                scope="site_wide",
            ))
        if url.startswith("https://") and "strict-transport-security" not in headers:
            findings.append(_finding(
                "Low",
                "Missing Strict-Transport-Security (HSTS) Header",
                url,
                "CWE-319",
                "A05:2021 Security Misconfiguration",
                scope="site_wide",
            ))
        if headers.get("x-content-type-options", "").lower() != "nosniff":
            findings.append(_finding(
                "Low",
                "Missing X-Content-Type-Options: nosniff Header",
                url,
                "CWE-693",
                "A05:2021 Security Misconfiguration",
                scope="site_wide",
            ))
        if "referrer-policy" not in headers:
            findings.append(_finding(
                "Low",
                "Missing Referrer-Policy Header",
                url,
                "CWE-200",
                "A05:2021 Security Misconfiguration",
                scope="site_wide",
            ))
        if "permissions-policy" not in headers and "feature-policy" not in headers:
            findings.append(_finding(
                "Low",
                "Missing Permissions-Policy Header",
                url,
                "CWE-693",
                "A05:2021 Security Misconfiguration",
                scope="site_wide",
            ))

    if "cors" in enabled:
        acao = headers.get("access-control-allow-origin", "").strip()
        acac = headers.get("access-control-allow-credentials", "").strip().lower()
        if acao == "*" and acac == "true":
            findings.append(_finding(
                "High",
                "Insecure CORS Configuration: Wildcard Origin with Credentials Allowed",
                url,
                "CWE-942",
                "A05:2021 Security Misconfiguration",
                evidence=f"ACAO={acao}, ACAC={acac}",
                scope="site_wide",
            ))

    if "banner_disclosure" in enabled:
        leaked = [
            f"{hdr}: {headers[hdr].strip()}"
            for hdr in ("server", "x-powered-by", "x-aspnet-version", "x-generator")
            if headers.get(hdr, "").strip()
        ]
        if leaked:
            findings.append(_finding(
                "Low",
                f"Server / Framework Banner Disclosure ({', '.join(leaked)})",
                url,
                "CWE-200",
                "A05:2021 Security Misconfiguration",
                evidence=", ".join(leaked),
                scope="site_wide",
            ))

    if "cookies" in enabled and cookies is not None:
        raw_jar = getattr(cookies, "jar", cookies)
        set_cookie_items = list(raw_jar) if not isinstance(raw_jar, dict) else []
        for cookie in set_cookie_items:
            cname = cookie.name if hasattr(cookie, "name") else str(cookie)
            is_secure = bool(getattr(cookie, "secure", False))
            has_attr = getattr(cookie, "has_nonstandard_attr", lambda a: False)
            rest_attrs = {str(k).lower(): str(v or "") for k, v in getattr(cookie, "_rest", {}).items()}
            is_httponly = bool(has_attr("HttpOnly") or "httponly" in rest_attrs or "httponly" in str(cookie).lower())
            has_samesite = bool(has_attr("SameSite") or "samesite" in rest_attrs or "samesite" in str(cookie).lower())

            if url.startswith("https://") and not is_secure:
                findings.append(_finding(
                    "Medium",
                    f"Cookie '{cname}' missing Secure flag",
                    url,
                    "CWE-614",
                    "A05:2021 Security Misconfiguration",
                    scope="page_specific",
                ))
            if not is_httponly:
                findings.append(_finding(
                    "Low",
                    f"Cookie '{cname}' missing HttpOnly flag",
                    url,
                    "CWE-1004",
                    "A05:2021 Security Misconfiguration",
                    scope="page_specific",
                ))
            if not has_samesite:
                findings.append(_finding(
                    "Low",
                    f"Cookie '{cname}' missing SameSite attribute",
                    url,
                    "CWE-1275",
                    "A01:2021 Broken Access Control",
                    scope="page_specific",
                ))

    return findings


def _poll_zap_percentage(
    client: httpx.Client,
    zap_url: str,
    endpoint: str,
    scan_id: str,
    *,
    timeout_s: float,
    headers: Dict[str, str],
) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        resp = client.get(f"{zap_url}{endpoint}", params={"scanId": scan_id}, headers=headers)
        resp.raise_for_status()
        status_val = int(str(resp.json().get("status", "0")).strip() or "0")
        if status_val >= 100:
            return True
        time.sleep(0.5)
    return False


def _poll_zap_pscan_queue(
    client: httpx.Client,
    zap_url: str,
    *,
    timeout_s: float,
    headers: Dict[str, str],
) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        resp = client.get(f"{zap_url}/JSON/pscan/view/recordsToScan/", headers=headers)
        resp.raise_for_status()
        remaining = int(str(resp.json().get("recordsToScan", "0")).strip() or "0")
        if remaining <= 0:
            return True
        time.sleep(0.5)
    return False


def _run_zap_daemon_baseline(
    spec: SecurityTestSpec,
    *,
    seed_urls: Optional[List[str]] = None,
    allow_active_scan: bool = False,
) -> Dict[str, Any]:
    """Run real OWASP ZAP workflow: accessUrl seeding, spider polling, pscan queue wait, optional active scan."""
    settings = get_settings()
    # The ZAP daemon address comes from server settings only (review item
    # R-04). A request-supplied `zap_api_url` received this server's ZAP API
    # key in a header - handing the key to whoever sent the request - and let
    # a request make the server call any URL it named.
    if spec.zap_api_url and spec.zap_api_url.rstrip("/") != (settings.zap_api_url or "").rstrip("/"):
        logger.warning("ignoring request-supplied zap_api_url; ZAP_API_URL is server-side only")
    zap_url = (settings.zap_api_url or "http://localhost:8080").rstrip("/")
    zap_key = settings.zap_api_key
    zap_headers = {"X-ZAP-API-Key": zap_key} if zap_key else {}

    target = spec.target_url.strip()
    if not target.startswith(("http://", "https://")):
        target = f"http://{target}" if ("localhost" in target or "127.0.0.1" in target) else f"https://{target}"

    scan_timeout = float(settings.zap_scan_timeout_seconds)
    active_permitted = bool(allow_active_scan and settings.zap_allow_active_scan and spec.safety.authorized)

    try:
        zap_timeout = httpx.Timeout(connect=10.0, read=60.0, write=15.0, pool=15.0)
        with httpx.Client(timeout=zap_timeout) as client:
            ver = client.get(f"{zap_url}/JSON/core/view/version/", headers=zap_headers)
            ver.raise_for_status()
            zap_version = ver.json().get("version", "unknown")

            # Seed target + discovered pages into ZAP site tree
            for seed_u in dict.fromkeys([target, *(seed_urls or [])]):
                try:
                    client.get(
                        f"{zap_url}/JSON/core/action/accessUrl/",
                        params={"url": seed_u, "followRedirects": "true"},
                        headers=zap_headers,
                    )
                except Exception:
                    pass

            spider_start = client.get(
                f"{zap_url}/JSON/spider/action/scan/",
                params={"url": target, "maxChildren": 25, "recurse": "true"},
                headers=zap_headers,
            )
            spider_start.raise_for_status()
            spider_id = str(spider_start.json().get("scan", "0"))
            spider_done = _poll_zap_percentage(
                client, zap_url, "/JSON/spider/view/status/", spider_id, timeout_s=scan_timeout, headers=zap_headers
            )
            if not spider_done:
                return {
                    "test_id": spec.test_id,
                    "status": "incomplete",
                    "engine_mode": "zap_baseline",
                    "failure_classification": FailureClassification.INFRASTRUCTURE_ERROR.value,
                    "error": f"OWASP ZAP spider scan exceeded timeout ({scan_timeout}s).",
                    "findings": [],
                    "scan_limitations": _SCAN_LIMITATIONS,
                }

            pscan_done = _poll_zap_pscan_queue(
                client, zap_url, timeout_s=min(scan_timeout, 90.0), headers=zap_headers
            )

            active_executed = False
            if active_permitted:
                ascan_start = client.get(
                    f"{zap_url}/JSON/ascan/action/scan/",
                    params={"url": target, "recurse": "true"},
                    headers=zap_headers,
                )
                ascan_start.raise_for_status()
                ascan_id = str(ascan_start.json().get("scan", "0"))
                active_executed = _poll_zap_percentage(
                    client, zap_url, "/JSON/ascan/view/status/", ascan_id, timeout_s=scan_timeout, headers=zap_headers
                )

            raw_alerts: List[Any] = []
            page_size = 200
            max_alerts = 500
            for start_idx in range(0, max_alerts, page_size):
                alerts_resp = client.get(
                    f"{zap_url}/JSON/core/view/alerts/",
                    params={"baseurl": target, "start": start_idx, "count": page_size},
                    headers=zap_headers,
                )
                alerts_resp.raise_for_status()
                batch = alerts_resp.json().get("alerts", [])
                if not batch:
                    break
                raw_alerts.extend(batch)
                if len(batch) < page_size:
                    break
    except Exception as exc:
        # ZAP's address is internal and the exception text can carry it: both
        # stay in the log, the result gets an error id (R-R6).
        error_id = f"err_{uuid.uuid4().hex[:12]}"
        logger.error(
            "OWASP ZAP daemon unreachable or failed",
            extra={"extra_data": {"error_id": error_id, "zap_url": zap_url, "error": str(exc)}},
        )
        return {
            "test_id": spec.test_id,
            "status": "error",
            "engine_mode": "zap_baseline",
            "failure_classification": FailureClassification.INFRASTRUCTURE_ERROR.value,
            "error": f"The OWASP ZAP daemon is unreachable or failed (error id {error_id}).",
            "findings": [],
            "scan_limitations": _SCAN_LIMITATIONS,
        }

    findings: List[Dict[str, Any]] = []
    for a in raw_alerts:
        if not isinstance(a, dict):
            continue
        cwe = f"CWE-{a.get('cweid')}" if a.get("cweid") else "CWE-0"
        desc = str(a.get("alert") or a.get("name") or "ZAP Alert")
        scope = "site_wide" if any(k in desc.lower() for k in ("header", "csp", "hsts", "cors", "server", "powered", "banner")) else "page_specific"
        findings.append(
            _finding(
                risk_level=str(a.get("risk", "Low")).capitalize(),
                description=desc,
                affected_url=str(a.get("url") or target),
                cwe_id=cwe,
                owasp_category="OWASP ZAP Active" if active_executed else "OWASP ZAP Baseline",
                evidence=str(a.get("evidence") or "")[:300],
                confidence=str(a.get("confidence") or "Medium"),
                scope=scope,
                remediation=str(a.get("solution") or "")[:500] or None,
            )
        )

    res = _finalize_security_result(spec, "zap_active" if active_executed else "zap_baseline", findings)
    res["zap_version"] = zap_version
    res["passive_queue_drained"] = pscan_done
    res["active_scan_executed"] = active_executed
    return res


def _finalize_security_result(
    spec: SecurityTestSpec,
    engine_mode: str,
    findings: List[Dict[str, Any]],
) -> Dict[str, Any]:
    threshold = _RISK_ORDER.get(spec.fail_on_risk.lower(), 0)
    breached = False
    if threshold > 0:
        for item in findings:
            lvl = _RISK_ORDER.get(str(item.get("risk_level", "low")).lower(), 1)
            if lvl >= threshold:
                breached = True
                break

    return {
        "test_id": spec.test_id,
        "status": "failed" if breached else "completed",
        "engine_mode": engine_mode,
        "failure_classification": (
            FailureClassification.SECURITY_POLICY_FAILURE.value
            if breached
            else FailureClassification.NONE.value
        ),
        "findings": findings,
        "scan_limitations": _SCAN_LIMITATIONS,
    }


def run_security_scan_spec(
    spec: SecurityTestSpec,
    *,
    seed_urls: Optional[List[str]] = None,
    allow_active_scan: bool = False,
) -> Dict[str, Any]:
    """Validate authorization/scope and execute a passive HTTP audit or OWASP ZAP scan."""
    validation = validate_security_test(spec)
    if not validation.executable:
        return {
            "test_id": spec.test_id,
            "status": "rejected",
            "engine_mode": "blocked",
            "failure_classification": validation.feedback.failure_classification.value,
            "error": validation.feedback.reason,
            "findings": [],
            "feedback": validation.feedback.model_dump(mode="json"),
            "scan_limitations": _SCAN_LIMITATIONS,
        }

    base_host = (urlparse(spec.target_url if "://" in spec.target_url else f"https://{spec.target_url}").hostname or "").lower()
    safety_kwargs: Dict[str, Any] = {
        "allowed_hosts": list(dict.fromkeys([*(spec.safety.allowed_hosts or []), base_host])),
        "authorized": spec.safety.authorized,
        "allow_external": spec.safety.allow_external,
        "require_explicit_scope": True,
    }
    try:
        assert_url_safe_to_connect(spec.target_url, **safety_kwargs)
    except SSRFBlockedError as ssrf_exc:
        return {
            "test_id": spec.test_id,
            "status": "rejected",
            "engine_mode": "blocked",
            "failure_classification": FailureClassification.SAFETY_BLOCKED.value,
            "error": str(ssrf_exc),
            "findings": [],
            "scan_limitations": _SCAN_LIMITATIONS,
        }

    if spec.scan_mode == "zap_baseline":
        return _run_zap_daemon_baseline(spec, seed_urls=seed_urls, allow_active_scan=allow_active_scan)

    url = spec.target_url.strip()
    if not url.startswith(("http://", "https://")):
        url = f"http://{url}" if ("localhost" in url or "127.0.0.1" in url) else f"https://{url}"

    urls_to_check = [url]
    for extra in (seed_urls or [])[:10]:
        if extra and extra not in urls_to_check:
            urls_to_check.append(extra)

    custom_headers = {
        "User-Agent": "Perigee-Security-Auditor/2.0",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }

    findings: List[Dict[str, Any]] = []
    seen_site_wide: set[str] = set()

    for idx_u, target_u in enumerate(urls_to_check):
        headers_to_check: Dict[str, str] = {}
        cookies_to_check: Any = None
        current = target_u
        try:
            with httpx.Client(
                verify=spec.verify_tls,
                timeout=15.0,
                follow_redirects=False,
                headers=custom_headers,
            ) as client:
                resp: Optional[httpx.Response] = None
                for _ in range(5):
                    assert_url_safe_to_connect(current, **safety_kwargs)
                    resp = client.get(current)
                    if resp.is_redirect and resp.headers.get("location"):
                        current = urljoin(current, resp.headers["location"])
                        continue
                    break
                if resp is not None:
                    headers_to_check = {k.lower(): v for k, v in resp.headers.items()}
                    cookies_to_check = getattr(resp.cookies, "jar", resp.cookies)
        except SSRFBlockedError as ssrf_exc:
            return {
                "test_id": spec.test_id,
                "status": "rejected",
                "engine_mode": "blocked",
                "failure_classification": FailureClassification.SAFETY_BLOCKED.value,
                "error": str(ssrf_exc),
                "findings": findings,
                "scan_limitations": _SCAN_LIMITATIONS,
            }
        except (httpx.ConnectError, ssl.SSLError) as conn_exc:
            if "ssl" in str(conn_exc).lower() or "certificate" in str(conn_exc).lower():
                findings.append(_finding(
                    "High",
                    f"TLS/SSL Certificate Validation Failed: {conn_exc}",
                    target_u,
                    "CWE-295",
                    "A02:2021 Cryptographic Failures",
                    scope="site_wide",
                ))
                return _finalize_security_result(spec, "passive_http_audit", findings)
            if idx_u == 0:
                return {
                    "test_id": spec.test_id,
                    "status": "error",
                    "engine_mode": "passive_http_audit",
                    "failure_classification": FailureClassification.INFRASTRUCTURE_ERROR.value,
                    "error": f"Target unreachable for security audit: {conn_exc}",
                    "findings": [],
                    "scan_limitations": _SCAN_LIMITATIONS,
                }
            continue
        except Exception as exc:
            if idx_u == 0:
                return {
                    "test_id": spec.test_id,
                    "status": "error",
                    "engine_mode": "passive_http_audit",
                    "failure_classification": FailureClassification.INFRASTRUCTURE_ERROR.value,
                    "error": f"Security audit request error: {exc}",
                    "findings": [],
                    "scan_limitations": _SCAN_LIMITATIONS,
                }
            continue

        page_findings = _audit_headers_and_cookies(current, headers_to_check, cookies_to_check, spec.checks)
        for pf in page_findings:
            if pf["scope"] == "site_wide":
                key = pf["description"]
                if key in seen_site_wide:
                    continue
                seen_site_wide.add(key)
            findings.append(pf)

    return _finalize_security_result(spec, "passive_http_audit", findings)


def run_baseline_scan(
    target_url: str,
    safety: Optional[SafetyConstraints] = None,
    verify_tls: bool = True,
    fail_on_risk: str = "none",
) -> Dict[str, Any]:
    """Backward-compatible entry point wrapping SecurityTestSpec."""
    spec = SecurityTestSpec(
        target_url=target_url,
        verify_tls=verify_tls,
        fail_on_risk=fail_on_risk,  # type: ignore[arg-type]
        safety=safety or SafetyConstraints(),
    )
    return run_security_scan_spec(spec)
