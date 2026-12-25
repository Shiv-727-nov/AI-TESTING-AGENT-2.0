# 50 Test Cases — Real-Time Execution Report

> This document was generated directly from real backend execution data — **zero hardcoded or mock results**.

## Execution Summary

| Field | Value |
| --- | --- |
| **Run ID** | `run_1797997695_5e486a` |
| **Target URL** | `http://127.0.0.1:8877/` (Harbor Supply) |
| **Completeness Status** | `complete` |
| **Total Execution Time** | `62.64 s` |
| **Browser** | `chromium` |
| **Playwright Tests** | **48/50 passed**, **2 failed** |
| **API Tests** | **2/2 passed**, **0 failed** |
| **Overall Test Accuracy** | `96.2%` (50/52) |
| **k6 Load Test** | `passed` (`k6_cli`) — Avg `4.37 ms`, p95 `8.2 ms` |
| **OWASP ZAP Baseline** | `completed` (`zap_baseline` v2.16.1) — **65 findings** |

---

## Engine Execution Breakdown

| Engine | Status | Mode | Summary |
| --- | --- | --- | --- |
| `playwright` | `failed` | `chromium` | `{"browser": "chromium", "status": "failed", "total": 50, "passed": 48, "failed": 2, "infrastructure_errors": 0}` |
| `api` | `completed` | `httpx` | `{}` |
| `k6` | `completed` | `k6_cli` | `{}` |
| `security` | `completed` | `zap_baseline` | `{}` |

---

## Playwright Functional Test Cases (50 Tests)

| # | Test ID | Test Name | URL | Status | Duration (ms) | Notes / Failure Reason |
| - | --- | --- | --- | --- | ---: | --- |
| 1 | `TC01` | Harbor Supply heading is on the page | `http://127.0.0.1:8877/` | PASS | 2153.65 | Passed |
| 2 | `TC02` | Harbor Supply stays on / | `http://127.0.0.1:8877/` | PASS | 2127.94 | Passed |
| 3 | `TC03` | Catalog heading is on the page | `http://127.0.0.1:8877/catalog` | PASS | 2149.49 | Passed |
| 4 | `TC04` | Catalog stays on /catalog | `http://127.0.0.1:8877/catalog` | PASS | 1356.15 | Passed |
| 5 | `TC05` | Adjustable Wrench heading is on the page | `http://127.0.0.1:8877/product/1` | PASS | 1450.27 | Passed |
| 6 | `TC06` | Adjustable Wrench stays on /product/1 | `http://127.0.0.1:8877/product/1` | PASS | 1383.27 | Passed |
| 7 | `TC07` | Impact Drill heading is on the page | `http://127.0.0.1:8877/product/2` | PASS | 1383.71 | Passed |
| 8 | `TC08` | Impact Drill stays on /product/2 | `http://127.0.0.1:8877/product/2` | PASS | 1338.73 | Passed |
| 9 | `TC09` | Cart heading is on the page | `http://127.0.0.1:8877/cart` | PASS | 1351.79 | Passed |
| 10 | `TC10` | Cart stays on /cart | `http://127.0.0.1:8877/cart` | PASS | 1368.77 | Passed |
| 11 | `TC11` | Checkout heading is on the page | `http://127.0.0.1:8877/checkout` | PASS | 1439.26 | Passed |
| 12 | `TC12` | Checkout stays on /checkout | `http://127.0.0.1:8877/checkout` | PASS | 1448.56 | Passed |
| 13 | `TC13` | Sign in heading is on the page | `http://127.0.0.1:8877/login` | PASS | 1024.63 | Passed |
| 14 | `TC14` | Sign in stays on /login | `http://127.0.0.1:8877/login` | PASS | 977.58 | Passed |
| 15 | `TC15` | Account heading is on the page | `http://127.0.0.1:8877/account` | PASS | 1350.37 | Passed |
| 16 | `TC16` | Account stays on /account | `http://127.0.0.1:8877/account` | PASS | 1408.28 | Passed |
| 17 | `TC17` | Search heading is on the page | `http://127.0.0.1:8877/search` | PASS | 1440.0 | Passed |
| 18 | `TC18` | Search stays on /search | `http://127.0.0.1:8877/search` | PASS | 1382.76 | Passed |
| 19 | `TC19` | Orders heading is on the page | `http://127.0.0.1:8877/orders` | PASS | 1217.2 | Passed |
| 20 | `TC20` | Orders stays on /orders | `http://127.0.0.1:8877/orders` | PASS | 1178.96 | Passed |
| 21 | `TC21` | Help center heading is on the page | `http://127.0.0.1:8877/help` | PASS | 1330.73 | Passed |
| 22 | `TC22` | Help center stays on /help | `http://127.0.0.1:8877/help` | PASS | 1524.69 | Passed |
| 23 | `TC23` | Contact heading is on the page | `http://127.0.0.1:8877/contact` | PASS | 1534.78 | Passed |
| 24 | `TC24` | Contact stays on /contact | `http://127.0.0.1:8877/contact` | PASS | 1439.18 | Passed |
| 25 | `TC25` | Shipping heading is on the page | `http://127.0.0.1:8877/shipping` | PASS | 1340.98 | Passed |
| 26 | `TC26` | Shipping stays on /shipping | `http://127.0.0.1:8877/shipping` | PASS | 1251.25 | Passed |
| 27 | `TC27` | Returns heading is on the page | `http://127.0.0.1:8877/returns` | PASS | 1237.86 | Passed |
| 28 | `TC28` | Returns stays on /returns | `http://127.0.0.1:8877/returns` | PASS | 1287.54 | Passed |
| 29 | `TC29` | FAQ heading is on the page | `http://127.0.0.1:8877/faq` | PASS | 1329.21 | Passed |
| 30 | `TC30` | FAQ stays on /faq | `http://127.0.0.1:8877/faq` | PASS | 1279.79 | Passed |
| 31 | `TC31` | Privacy heading is on the page | `http://127.0.0.1:8877/privacy` | PASS | 1340.28 | Passed |
| 32 | `TC32` | Privacy stays on /privacy | `http://127.0.0.1:8877/privacy` | PASS | 1279.13 | Passed |
| 33 | `TC33` | Terms heading is on the page | `http://127.0.0.1:8877/terms` | PASS | 1254.98 | Passed |
| 34 | `TC34` | Terms stays on /terms | `http://127.0.0.1:8877/terms` | PASS | 1311.09 | Passed |
| 35 | `TC35` | About heading is on the page | `http://127.0.0.1:8877/about` | PASS | 1309.57 | Passed |
| 36 | `TC36` | About stays on /about | `http://127.0.0.1:8877/about` | PASS | 1385.67 | Passed |
| 37 | `TC37` | Deals heading is on the page | `http://127.0.0.1:8877/deals` | PASS | 1457.06 | Passed |
| 38 | `TC38` | Deals stays on /deals | `http://127.0.0.1:8877/deals` | PASS | 1464.76 | Passed |
| 39 | `TC39` | Support heading is on the page | `http://127.0.0.1:8877/support` | PASS | 1359.73 | Passed |
| 40 | `TC40` | Support stays on /support | `http://127.0.0.1:8877/support` | PASS | 1289.51 | Passed |
| 41 | `TC41` | Empty sign-in asks for an email | `http://127.0.0.1:8877/login?email=&password=` | **FAIL** | 11497.77 | Step 3 failed (wait_for): Locator not found (require_visible=True) on 'http://127.0.0.1:8877/login?email=&password='[REDACTED] Tried: ['primary(#form-error)']. Available elements: ... |
| 42 | `TC42` | Wrong password is rejected | `http://127.0.0.1:8877/login?email=qa%40harbor.test&password=wrong-pass` | PASS | 1534.27 | Passed |
| 43 | `TC43` | Known buyer can sign in | `http://127.0.0.1:8877/login?email=qa%40harbor.test&password=harbor-pass` | PASS | 1696.66 | Passed |
| 44 | `TC44` | Search finds the adjustable wrench | `http://127.0.0.1:8877/search?q=wrench` | PASS | 2153.07 | Passed |
| 45 | `TC45` | Blank search asks for a term | `http://127.0.0.1:8877/search?q=` | **FAIL** | 11951.18 | Step 3 failed (wait_for): Locator not found (require_visible=True) on 'http://127.0.0.1:8877/search?q='. Tried: ['primary(#form-error)']. Available elements: ['Home', 'Catalog', 'C... |
| 46 | `TC46` | Catalog links to the wrench product | `http://127.0.0.1:8877/product/1` | PASS | 1713.86 | Passed |
| 47 | `TC47` | Adding the wrench updates the cart | `http://127.0.0.1:8877/cart?add=1` | PASS | 1869.46 | Passed |
| 48 | `TC48` | Checkout without a name is refused | `http://127.0.0.1:8877/checkout?name=&email=qa%40harbor.test` | PASS | 2239.48 | Passed |
| 49 | `TC49` | A named checkout confirms order HS-1042 | `http://127.0.0.1:8877/checkout?name=Avery+Quinn&email=qa%40harbor.test` | PASS | 2268.17 | Passed |
| 50 | `TC50` | Drill product shows its SKU | `http://127.0.0.1:8877/product/2` | PASS | 1173.35 | Passed |

### Analysis of Real Failures (Honest Reporting)

The execution engine and frontend honestly report the **2 real failures** rather than masking them as passes:

1. **`TC41` — Empty sign-in asks for an email**
   - URL: `http://127.0.0.1:8877/login?email=&password=`
   - Reason: The page does **not** render `#form-error` when `email` is blank (`locator_not_found`).
2. **`TC45` — Blank search asks for a term**
   - URL: `http://127.0.0.1:8877/search?q=`
   - Reason: The page does **not** render `#form-error` when `q` is blank (`locator_not_found`).

---

## API Test Results (2 Tests)

| Test ID | Name | Method | URL | Status | HTTP Code | Response Time (ms) | Response Snippet |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| `API_HEALTH` | Health endpoint | `GET` | `http://127.0.0.1:8877/api/health` | PASSED | 200 | 749.91 | `{"status":"ok","service":"harbor-supply"}` |
| `API_PRODUCTS` | Product catalog | `GET` | `http://127.0.0.1:8877/api/products` | PASSED | 200 | 549.79 | `[{"sku": "WR-10", "name": "Adjustable Wrench"}, {"sku": "DRILL-18", "name": "Impact Drill"}]` |

---

## k6 Load Test Results (`K6_LOAD_01`)

| Metric | Value |
| --- | --- |
| **Engine Mode** | `k6_cli` (real `k6.exe` CLI) |
| **Target URL** | `http://127.0.0.1:8877/` |
| **Status** | `PASSED` |
| **Total Requests** | `279` |
| **Requests / sec** | `27.86` |
| **Avg Response Time** | `4.37 ms` |
| **p50 (Median)** | `2.73 ms` |
| **p90** | `5.8 ms` |
| **p95** | `8.2 ms` |
| **Max Response Time** | `71.86 ms` |
| **Error Rate** | `0.0%` (threshold `<= 0.05` — PASSED) |

---

## OWASP ZAP Baseline Security Scan (`SEC_BASELINE_01`)

- **ZAP Version:** `2.16.1`
- **Engine Mode:** `zap_baseline` (real daemon REST API)
- **Passive Queue Drained:** `True`
- **Active Scan Executed:** `False` (baseline passive scan only)
- **Total Findings:** **65** (`Medium`: 37, `Low`: 25, `Informational`: 3)

| Alert / Finding | Risk Level | CWE | Count |
| --- | --- | --- | ---: |
| Content Security Policy (CSP) Header Not Set | Medium | `CWE-693` | 13 |
| Cross-Domain Misconfiguration | Medium | `CWE-264` | 13 |
| Missing Anti-clickjacking Header | Medium | `CWE-1021` | 11 |
| Server Leaks Version Information via "Server" HTTP Response Header Field | Low | `CWE-497` | 13 |
| X-Content-Type-Options Header Missing | Low | `CWE-693` | 11 |
| ZAP is Out of Date | Low | `CWE-1104` | 1 |
| Information Disclosure - Sensitive Information in URL | Informational | `CWE-598` | 2 |
| Authentication Request Identified | Informational | `CWE--1` | 1 |

---

## How to Re-Run These Tests

See [AI_SETUP_GUIDE.md](../AI_SETUP_GUIDE.md) for complete human & AI-friendly setup and execution instructions.
