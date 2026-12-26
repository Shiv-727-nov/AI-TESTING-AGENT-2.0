import os
import sys

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

import pytest

from utils.site_crawler import crawl_site_and_generate_tests
from utils.document_parser import parse_document_or_text

pytestmark = pytest.mark.live_network


def test_live_site_crawl_and_test_generation():
    target_url = "https://example.com"
    crawl_result = crawl_site_and_generate_tests(target_url, max_pages=1)

    assert crawl_result["status"] == "success"
    assert crawl_result["pages_crawled_count"] >= 1
    assert len(crawl_result["discovered_pages"]) >= 1

    # Verify discovered real page structure
    discovered_page = crawl_result["discovered_pages"][0]
    assert "example.com" in discovered_page["url"]
    assert "Example Domain" in discovered_page["title"]

    # Verify generated test cases have real assertions and specific selectors
    generated_tests = crawl_result["tests"]
    assert len(generated_tests) >= 1

    for test in generated_tests:
        # 1. No bare body wait in any step
        for step in test["steps"]:
            sel = step.get("selector") or (step.get("input", {}).get("selector") if isinstance(step.get("input"), dict) else "")
            assert sel != "body", f"Test {test.get('test_id')} has bare body selector in step: {step}"

        # 2. Every test has top-level expected assertions
        expected = test.get("expected", [])
        assert len(expected) >= 1, f"Test {test.get('test_id')} has empty expected assertions"

        # 3. Assertions check real conditions (element visibility, title, URL, no dialog)
        exp_types = [exp["type"] for exp in expected]
        assert any(t in ["element_visible", "title_contains", "url_contains", "url_not_contains", "no_dialog"] for t in exp_types)

        # 4. Zero mock or hardcoded synthetic credentials in generated tests
        for step in test["steps"]:
            val = str(step.get("value") or (step.get("input", {}).get("value") if isinstance(step.get("input"), dict) else ""))
            assert "krishna" not in val.lower()
            assert "test@123" not in val.lower()
            assert "qa verification" not in val.lower()


def test_pure_dynamic_crawling_no_prewritten():
    """
    Verifies that the system correctly analyzes the website and generates test cases
    dynamically WITHOUT any predefined or pre-written scenarios provided by the user.
    """
    # Empty prompt, just a target site
    raw_prompt = "Target site: https://example.com"
    
    res = parse_document_or_text(raw_prompt, target_url="https://example.com")
    tests = res.get("test_cases", [])
    
    # Verify that test cases were generated dynamically from the site itself
    assert len(tests) >= 1, "System failed to dynamically discover any test cases from the website"
    
    # Verify they are marked as auto-discovered
    for tc in tests:
        assert tc["type"] in ["positive", "negative"]
        assert len(tc["steps"]) > 0
        assert "[Auto-Discovered]" in tc.get("name", "") or "Page Load Verification" in tc.get("name", "")

