"""Document & Test Suite Ingestion Parser.

Extracts text from uploaded PDF/DOCX/TXT/MD/JSON files, parses structured
Brain TestCaseVersion / TestSuite / Contract v2 / legacy JSON and tabular test
matrices using contracts.adapter without dropping assertions/test_data or
mixing developer unit tests into Playwright UI queues.
"""

import io
import json
import re
from typing import Any, Dict, List, Optional

from contracts.adapter import adapt_payload
from contracts.schemas import AdaptedSuite, FunctionalUITestSpec

try:
    import pypdf
except ImportError:
    pypdf = None

try:
    import docx
except ImportError:
    docx = None


def extract_text_from_file_bytes(file_bytes: bytes, filename: str = "") -> str:
    """Extract plain text from uploaded PDF, DOCX, JSON, TXT, MD, or CSV files."""
    lower_name = (filename or "").lower()

    if lower_name.endswith(".pdf"):
        if not pypdf:
            raise ImportError("pypdf is required to extract text from PDF files.")
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        pages_text = [t for page in reader.pages if (t := page.extract_text())]
        return "\n".join(pages_text)

    if lower_name.endswith(".docx") or lower_name.endswith(".doc"):
        if not docx:
            raise ImportError("python-docx is required to extract text from DOCX files.")
        doc = docx.Document(io.BytesIO(file_bytes))
        lines: List[str] = [p.text for p in doc.paragraphs if p.text]
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    lines.append(" | ".join(cells))
        return "\n".join(lines)

    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1", errors="ignore")


def extract_urls(text: str) -> List[str]:
    """Extract unique HTTP/HTTPS URLs explicitly provided in the input text."""
    found = re.findall(r"https?://[a-zA-Z0-9.-]+(?::[0-9]+)?(?:/[^\s'\"\)\]]*)?", text)
    cleaned: List[str] = []
    seen = set()
    for u in found:
        cleaned_u = u.rstrip(".,;)>]\"'")
        if cleaned_u and cleaned_u not in seen:
            seen.add(cleaned_u)
            cleaned.append(cleaned_u)
    return cleaned


def clean_pdf_artifacts(text: str) -> str:
    """Remove standalone PDF page-number artifacts without altering test content."""
    filtered: List[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(r"^(?:Page\s+\d+(?:\s+of\s+\d+)?|\d+\s+of\s+\d+|\d+)$", stripped, re.I):
            continue
        filtered.append(line)
    return "\n".join(filtered)


def _spec_to_api_dict(spec: FunctionalUITestSpec) -> Dict[str, Any]:
    """Serialize FunctionalUITestSpec while keeping backward-compatible UI display keys."""
    dumped = spec.model_dump(mode="json")
    dumped["id"] = spec.test_id
    dumped["name"] = spec.title
    dumped["url"] = spec.target_url or ""
    dumped["type"] = "negative" if spec.category in ("negative", "edge") else "positive"
    dumped["expected"] = [
        {
            "type": a.type,
            "value": a.value,
            "selector": a.target.primary if a.target else None,
            "target": a.target.model_dump(mode="json") if a.target else None,
            "attribute": a.attribute,
            "raw_assertion": a.raw_assertion,
            "verification_method": a.verification_method,
        }
        for a in spec.assertions
    ]
    return dumped


def normalize_test_case(raw_tc: Dict[str, Any], default_url: str = "") -> Dict[str, Any]:
    """Standardize a single test case dictionary via contracts.adapter without losing fields."""
    adapted = adapt_payload(raw_tc, base_url=default_url)
    if adapted.ui_tests:
        return _spec_to_api_dict(adapted.ui_tests[0])
    return raw_tc


def try_parse_json_suite(text: str, default_url: str = "") -> Optional[AdaptedSuite]:
    """Parse JSON test suite envelopes, arrays, or PDF-embedded JSON objects cleanly."""
    cleaned = clean_pdf_artifacts(text).strip()
    if not cleaned:
        return None

    # 1. Whole-document JSON parse first (handles TestCaseVersion, TestSuite, v2, and arrays cleanly)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, (dict, list)):
            adapted = adapt_payload(parsed, base_url=default_url)
            if adapted.ui_tests or adapted.api_tests or adapted.performance_tests or adapted.security_tests or adapted.excluded_tests:
                return adapted
    except Exception:
        pass

    # 2. Direct bracket-enclosed array [ ... ] only when not a wrapped object
    if not cleaned.startswith("{"):
        start_bracket = cleaned.find("[")
        end_bracket = cleaned.rfind("]")
        if start_bracket != -1 and end_bracket > start_bracket:
            candidate = cleaned[start_bracket:end_bracket + 1]
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, list) and parsed:
                    return adapt_payload(parsed, base_url=default_url)
            except Exception:
                pass

    # 3. Balanced-brace object extraction for multi-page PDF text
    found_objects: List[Dict[str, Any]] = []
    for m in re.finditer(r'\{\s*"(?:id|test_id)"\s*:', cleaned):
        start = m.start()
        depth = 0
        in_string = False
        escape = False
        end = -1
        for i in range(start, len(cleaned)):
            ch = cleaned[i]
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if not in_string:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = i + 1
                        break
        if end != -1:
            snippet = cleaned[start:end]
            try:
                obj = json.loads(snippet)
            except Exception:
                snippet_lines = [
                    line for line in snippet.split("\n")
                    if re.search(r'["{}\[\]:,0-9]', line.strip()) or line.strip() in ("true", "false", "null")
                ]
                try:
                    obj = json.loads("\n".join(snippet_lines))
                except Exception:
                    continue
            if isinstance(obj, dict):
                # Never treat the outer TestCaseVersion wrapper as a standalone test case
                if "test_suite" in obj and isinstance(obj["test_suite"], dict):
                    return adapt_payload(obj, base_url=default_url)
                found_objects.append(obj)

    if found_objects:
        return adapt_payload(found_objects, base_url=default_url)

    return None


def try_parse_json_tests(text: str, default_url: str = "") -> Optional[List[Dict[str, Any]]]:
    """Backward-compatible wrapper returning adapted UI test dicts from JSON."""
    adapted = try_parse_json_suite(text, default_url=default_url)
    if not adapted:
        return None
    if adapted.ui_tests:
        return [_spec_to_api_dict(spec) for spec in adapted.ui_tests]
    return None


def parse_structured_table_or_matrix(text: str, default_url: str = "") -> List[Dict[str, Any]]:
    """Parse QA test matrices or TC-prefixed tabular scenarios into structured test cases."""
    test_cases: List[Dict[str, Any]] = []
    tc_chunks = re.split(r"(?:^|\n)(?=TC\d+)", text)
    for chunk in tc_chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        m = re.match(r"^(TC\d+)\s*[:|\t\n\u2014\u2013-]?\s*(.*)", chunk, re.DOTALL)
        if not m:
            continue
        tc_id = m.group(1)
        rest = m.group(2).strip()

        precondition_match = re.search(r"Precondition:\s*([^\n]+(?:\n(?!(?:Steps|Expected|TC\d)):[^\n]+)*)", rest, re.I)
        steps_match = re.search(r"Steps:\s*([^\n]+(?:\n(?!(?:Expected|Precondition|TC\d)):[^\n]+)*)", rest, re.I)
        expected_match = re.search(r"Expected:\s*([^\n]+(?:\n(?!(?:Steps|Precondition|TC\d)):[^\n]+)*)", rest, re.I)

        precondition = precondition_match.group(1).strip() if precondition_match else ""
        steps_desc = steps_match.group(1).strip() if steps_match else ""
        expected_desc = expected_match.group(1).strip() if expected_match else ""

        header_line = rest.split("\n")[0].strip().lstrip("\u2014\u2013- :")
        scenario = header_line if header_line else f"Test {tc_id}"

        if not steps_desc and not expected_desc:
            lines = [line.strip() for line in rest.split("\n") if line.strip()]
            if lines:
                first_line = lines[0]
                if "|" in first_line:
                    parts = [p.strip() for p in first_line.split("|")]
                    scenario = parts[0] if parts else f"Test {tc_id}"
                    steps_desc = parts[1] if len(parts) > 1 else ""
                    expected_desc = parts[2] if len(parts) > 2 else ""
                elif "\t" in first_line:
                    parts = [p.strip() for p in first_line.split("\t")]
                    scenario = parts[0] if parts else f"Test {tc_id}"
                    steps_desc = parts[1] if len(parts) > 1 else ""
                    expected_desc = parts[2] if len(parts) > 2 else ""
                else:
                    scenario = lines[0].lstrip("\u2014\u2013- :")
                    steps_desc = lines[1] if len(lines) > 1 else lines[0]
                    expected_desc = lines[2] if len(lines) > 2 else ""

        test_cases.append(
            _synthesize_playwright_test(
                tc_id,
                scenario,
                steps_desc,
                expected_desc,
                default_url,
                precondition=precondition,
            )
        )

    return test_cases


def _synthesize_playwright_test(
    tc_id: str,
    scenario: str,
    steps_desc: str,
    expected_desc: str,
    default_url: str,
    precondition: str = "",
) -> Dict[str, Any]:
    """Convert a generic tabular/matrix QA row into a Contract v2 dictionary without app-specific hardcoding."""
    base_url = default_url.strip() if default_url else ""
    explicit_url_match = re.search(r"https?://[^\s,'\"\)\]]+", f"{precondition} {scenario} {steps_desc}")
    target_for_test = explicit_url_match.group(0) if explicit_url_match else base_url

    raw_steps: List[Dict[str, Any]] = []
    if steps_desc:
        sub_steps = [s.strip() for s in re.split(r"[\u2192]+|->|\n|;", steps_desc) if s.strip()]
        for idx, sub in enumerate(sub_steps, start=1):
            step_entry: Dict[str, Any] = {"step_number": idx, "action": sub}
            quoted = re.findall(r"['\"]([^'\"]+)['\"]", sub)
            if quoted and re.search(r"\b(?:type|enter|fill|input|select|search)\b", sub, re.I):
                step_entry["test_data"] = quoted[0]
            raw_steps.append(step_entry)

    raw_assertions: List[Dict[str, Any]] = []
    if expected_desc:
        raw_assertions.append({"assertion": expected_desc, "verification_method": "UI text"})

    lower_all = f"{scenario} {steps_desc} {expected_desc}".lower()
    category = "negative" if any(w in lower_all for w in ("negative", "invalid", "error", "denied", "fail")) else "functional"

    raw_tc = {
        "test_id": tc_id,
        "title": f"{tc_id}: {scenario[:80]}",
        "category": category,
        "url": target_for_test,
        "preconditions": [precondition] if precondition else [],
        "steps": raw_steps,
        "assertions": raw_assertions,
    }
    return normalize_test_case(raw_tc, default_url=target_for_test)


def parse_document_or_text(
    content: str,
    filename: str = "",
    target_url: str = "",
    auto_crawl: bool = False,
) -> Dict[str, Any]:
    """Parse uploaded documents or raw text into validated engine-ready test suites."""
    extracted_urls = extract_urls(content)

    derived_url = target_url.strip()
    if not derived_url:
        target_site_match = re.search(r"Target(?:\s+site)?:\s*(https?://[^\s]+)", content, re.I)
        if target_site_match:
            derived_url = target_site_match.group(1).rstrip(".,;)>]\"'")
        elif extracted_urls:
            derived_url = extracted_urls[0]

    # 1. Try structured JSON first (never pollute explicit Brain/employee JSON suites with auto-crawl)
    adapted = try_parse_json_suite(content, default_url=derived_url)
    if adapted and (adapted.ui_tests or adapted.api_tests or adapted.performance_tests or adapted.security_tests or adapted.excluded_tests):
        ui_dicts = [_spec_to_api_dict(spec) for spec in adapted.ui_tests]
        excluded_dicts = [ex.model_dump(mode="json") for ex in adapted.excluded_tests]
        return {
            "status": "success",
            "format": adapted.source_format,
            "filename": filename,
            "target_url": derived_url,
            "count": len(ui_dicts),
            "test_cases": ui_dicts,
            "api_tests": adapted.api_tests,
            "performance_tests": [p.model_dump(mode="json") for p in adapted.performance_tests],
            "security_tests": [s.model_dump(mode="json") for s in adapted.security_tests],
            "excluded_tests": excluded_dicts,
            "warnings": adapted.warnings,
            "discovered_urls": extracted_urls,
            "summary": (
                f"Adapted {len(ui_dicts)} UI tests from {adapted.source_format}; "
                f"excluded {len(excluded_dicts)} non-UI tests."
            ),
        }

    # 2. Try Table / QA Matrix parser
    table_cases = parse_structured_table_or_matrix(content, default_url=derived_url)
    if table_cases:
        return {
            "status": "success",
            "format": "matrix_table",
            "filename": filename,
            "target_url": derived_url,
            "count": len(table_cases),
            "test_cases": table_cases,
            "excluded_tests": [],
            "discovered_urls": extracted_urls,
            "summary": f"Extracted {len(table_cases)} scenarios from tabular/matrix input.",
        }

    # 3. URL-only input or explicit auto_crawl: run site crawler discovery
    crawled_cases: List[Dict[str, Any]] = []
    if (auto_crawl or not table_cases) and derived_url and derived_url.startswith(("http://", "https://")):
        try:
            from utils.site_crawler import crawl_site_and_generate_tests
            crawl_res = crawl_site_and_generate_tests(derived_url, max_pages=4)
            crawled_cases = crawl_res.get("tests", []) or crawl_res.get("test_cases", [])
            for c in crawled_cases:
                if not str(c.get("name", "")).startswith("[Auto-Discovered]"):
                    c["name"] = f"[Auto-Discovered] {c.get('name', c.get('test_id', 'Test'))}"
        except Exception as exc:
            print(f"Dynamic site analysis failed: {exc}")

    if crawled_cases:
        return {
            "status": "success",
            "format": "site_crawl",
            "filename": filename,
            "target_url": derived_url,
            "count": len(crawled_cases),
            "test_cases": crawled_cases,
            "excluded_tests": [],
            "discovered_urls": extracted_urls,
            "summary": f"Auto-discovered {len(crawled_cases)} tests from site analysis.",
        }

    active_urls = extracted_urls or ([derived_url] if derived_url else [])
    fallback_cases: List[Dict[str, Any]] = [
        normalize_test_case({
            "test_id": f"T_PAGE_{idx + 1}",
            "name": f"Page Load Verification: {u}",
            "url": u,
            "type": "positive",
            "steps": [
                {"action": "navigate", "value": u},
                {"action": "wait_for", "selector": "main, [role='main'], header, nav, form, #root, #__next"},
            ],
            "expected": [{"type": "element_visible", "selector": "main, [role='main'], header, nav, form, #root, #__next"}],
        }, default_url=u)
        for idx, u in enumerate(active_urls)
    ]

    return {
        "status": "success",
        "format": "user_spec",
        "filename": filename,
        "target_url": derived_url,
        "count": len(fallback_cases),
        "test_cases": fallback_cases,
        "excluded_tests": [],
        "discovered_urls": extracted_urls,
        "summary": f"Loaded {len(fallback_cases)} verification tests from user input.",
    }
