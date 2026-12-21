"""Known-good contract payloads, shaped like parsed LLM JSON output."""

import copy
from typing import Any


def explicit(segment_id: str) -> dict[str, Any]:
    return {"segment_id": segment_id, "confidence": "explicit"}


def inferred(segment_id: str, reason: str) -> dict[str, Any]:
    return {"segment_id": segment_id, "confidence": "inferred", "inference_reason": reason}


def valid_flow_data() -> dict[str, Any]:
    return {
        "name": "User login",
        "description": "Sign in and land on the dashboard",
        "entry_screen_id": "login",
        "screens": [
            {
                "screen_id": "login",
                "name": "Login",
                "description": "Email and password sign-in form",
                "elements": [
                    {
                        "element_id": "email",
                        "label": "Email",
                        "element_type": "text_input",
                        "required": True,
                        "validations": [
                            {
                                "description": "Must be a valid email address",
                                "kind": "format",
                                "error_message": "Enter a valid email",
                                "source_refs": [explicit("seg-002")],
                            }
                        ],
                        "source_refs": [explicit("seg-002")],
                    },
                    {
                        "element_id": "password",
                        "label": "Password",
                        "element_type": "password_input",
                        "required": True,
                        "validations": [
                            {
                                "description": "At least 8 characters",
                                "kind": "length",
                                "source_refs": [
                                    inferred("seg-003", "Password policy section applies to login")
                                ],
                            }
                        ],
                        "source_refs": [explicit("seg-002")],
                    },
                    {
                        "element_id": "submit",
                        "label": "Sign in",
                        "element_type": "button",
                        "source_refs": [explicit("seg-002")],
                    },
                ],
                "actions": [
                    {
                        "action_id": "submit-login",
                        "description": "Click Sign in",
                        "element_id": "submit",
                        "outcome": "Credentials are verified",
                        "source_refs": [explicit("seg-004")],
                    }
                ],
                "rules": [
                    {
                        "rule_id": "lockout",
                        "description": "Account locks after 5 failed attempts",
                        "source_refs": [inferred("seg-005", "Implied by the security policy")],
                    }
                ],
                "source_refs": [explicit("seg-001")],
            },
            {
                "screen_id": "dashboard",
                "name": "Dashboard",
                "source_refs": [explicit("seg-006")],
            },
        ],
        "navigation": [
            {
                "from_screen_id": "login",
                "to_screen_id": "dashboard",
                "action_id": "submit-login",
                "condition": "Credentials are valid",
                "source_refs": [explicit("seg-004")],
            }
        ],
        "rules": [
            {
                "rule_id": "https-only",
                "description": "All pages are served over HTTPS",
                "source_refs": [explicit("seg-007")],
            }
        ],
        "source_refs": [],
    }


FLOW_SEGMENT_IDS = {"seg-001", "seg-002", "seg-003", "seg-004", "seg-005", "seg-006", "seg-007"}


def valid_suite_data() -> dict[str, Any]:
    return {
        "qa": [
            {
                "test_id": "QA-001",
                "title": "Valid credentials sign the user in",
                "category": "positive",
                "screen_id": "login",
                "preconditions": ["A registered, active user exists"],
                "steps": [
                    {"action": "Enter email", "test_data": "user@example.com"},
                    {"action": "Enter password", "test_data": "CorrectHorse1"},
                    {"action": "Click Sign in"},
                ],
                "expected_result": "The dashboard is displayed",
                "assertions": [
                    {
                        "assertion": "The dashboard is displayed",
                        "verification_method": "screen text",
                    }
                ],
                "objective": "verifies the behaviour the approved flow states for this screen",
                "application_area": "authentication",
                "test_level": "UI",
                "behavior_support": "derived",
                "priority": "critical",
                "source_refs": [explicit("seg-002"), explicit("seg-004")],
            },
            {
                "test_id": "QA-002",
                "title": "Malformed email shows a validation error",
                "category": "validation",
                "screen_id": "login",
                "steps": [{"action": "Enter email", "test_data": "not-an-email"}],
                "expected_result": "'Enter a valid email' is shown",
                "assertions": [
                    {
                        "assertion": "'Enter a valid email' is shown",
                        "verification_method": "screen text",
                    }
                ],
                "objective": "verifies the behaviour the approved flow states for this screen",
                "application_area": "authentication",
                "test_level": "UI",
                "behavior_support": "derived",
                "priority": "high",
                "source_refs": [inferred("seg-003", "Error text taken from the field spec")],
            },
        ],
        "developer": [
            {
                "test_id": "UT-001",
                "title": "Email validator rejects malformed addresses",
                "component": "LoginForm",
                "function_under_test": "validateEmail",
                "framework": "jest",
                "file_path_hint": "src/login/validateEmail.test.ts",
                "setup": ["Import validateEmail"],
                "assertions": [
                    "validateEmail('not-an-email') returns false",
                    "validateEmail('user@example.com') returns true",
                ],
                "mocks_needed": [],
                "screen_id": "login",
                "source_refs": [explicit("seg-002")],
            }
        ],
    }


def _parent(data: Any, path: tuple[str | int, ...]) -> tuple[Any, str | int]:
    node = data
    for key in path[:-1]:
        node = node[key]
    return node, path[-1]


def without(data: dict[str, Any], *path: str | int) -> dict[str, Any]:
    """Deep copy of `data` with the item at `path` removed."""
    data = copy.deepcopy(data)
    parent, key = _parent(data, path)
    del parent[key]
    return data


def replaced(data: dict[str, Any], *path: str | int, value: Any) -> dict[str, Any]:
    """Deep copy of `data` with the item at `path` set to `value` (added if absent)."""
    data = copy.deepcopy(data)
    parent, key = _parent(data, path)
    parent[key] = value
    return data
