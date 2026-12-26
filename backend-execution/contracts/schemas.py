"""Versioned Test Case Contract (v2.0) for the JA Assure Testing Backend.

Separates common metadata/traceability from engine-specific execution models
(Playwright UI, REST API, k6 Performance, Security) and defines structured
execution results, failure classifications, and Brain repair feedback.
"""

from enum import StrEnum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_VERSION = "2.0"


class ContractBase(BaseModel):
    """Base contract model allowing forward-compatible extra metadata where needed."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class EngineType(StrEnum):
    PLAYWRIGHT = "playwright"
    API = "api"
    K6 = "k6"
    SECURITY = "security"
    UNIT = "unit"
    MANUAL = "manual"


class FailureClassification(StrEnum):
    NONE = "none"
    APPLICATION_FAILURE = "application_failure"
    ASSERTION_FAILURE = "assertion_failure"
    LOCATOR_FAILURE = "locator_failure"
    AUTH_FAILURE = "auth_failure"
    TEST_DATA_FAILURE = "test_data_failure"
    TEST_CASE_ERROR = "test_case_error"
    UNSUPPORTED_TEST = "unsupported_test"
    INFRASTRUCTURE_ERROR = "infrastructure_error"
    PERFORMANCE_THRESHOLD_FAILURE = "performance_threshold_failure"
    SECURITY_POLICY_FAILURE = "security_policy_failure"
    SAFETY_BLOCKED = "safety_blocked"
    SITE_BLOCKED = "site_blocked"


class UIActionType(StrEnum):
    NAVIGATE = "navigate"
    CLICK = "click"
    FILL = "fill"
    SELECT = "select"
    CHECK = "check"
    UNCHECK = "uncheck"
    PRESS = "press"
    HOVER = "hover"
    FOCUS = "focus"
    WAIT_FOR = "wait_for"
    SCROLL = "scroll"
    GO_BACK = "go_back"
    GO_FORWARD = "go_forward"
    RELOAD = "reload"
    ASSERT = "assert"


class AssertionType(StrEnum):
    """Every assertion this engine evaluates.

    Kept in step with `app/contracts/assertions.py` in the Phase 1 backend,
    which is the registry every stage reads: generation to know what it may
    ask for, conversion to know what it may emit, readiness to classify what
    it cannot. A type declared there for the `service` engine and absent here
    would be a claim nothing honours, which is the defect class the registry
    exists to close.
    """

    URL_CONTAINS = "url_contains"
    URL_EQUALS = "url_equals"
    URL_NOT_CONTAINS = "url_not_contains"
    URL_MATCHES = "url_matches"
    TITLE_CONTAINS = "title_contains"
    TITLE_EQUALS = "title_equals"
    ELEMENT_VISIBLE = "element_visible"
    ELEMENT_NOT_VISIBLE = "element_not_visible"
    ELEMENT_ENABLED = "element_enabled"
    ELEMENT_DISABLED = "element_disabled"
    ELEMENT_ATTACHED = "element_attached"
    ELEMENT_DETACHED = "element_detached"
    ELEMENT_CHECKED = "element_checked"
    ELEMENT_UNCHECKED = "element_unchecked"
    ELEMENT_FOCUSED = "element_focused"
    ELEMENT_COUNT = "element_count"
    INPUT_VALUE = "input_value"
    SELECTED_OPTION = "selected_option"
    TEXT_CONTAINS = "text_contains"
    NOT_TEXT_CONTAINS = "not_text_contains"
    TEXT_EQUALS = "text_equals"
    ATTRIBUTE_EQUALS = "attribute_equals"
    NO_DIALOG = "no_dialog"


#: Alternative assertion spellings accepted across Phase 1 and Phase 2.
#: Mirrors `app/contracts/assertions.py` so aliases never diverge into
#: `UNSUPPORTED_ASSERTION` during validation.
ASSERTION_ALIASES: Dict[str, str] = {
    "url_match": AssertionType.URL_MATCHES.value,
    "page_title_contains": AssertionType.TITLE_CONTAINS.value,
    "visible": AssertionType.ELEMENT_VISIBLE.value,
    "assert_visible": AssertionType.ELEMENT_VISIBLE.value,
    "not_visible": AssertionType.ELEMENT_NOT_VISIBLE.value,
    "contains_text": AssertionType.TEXT_CONTAINS.value,
    "not_contains_text": AssertionType.NOT_TEXT_CONTAINS.value,
}


def canonical_assertion_type(name: Optional[str]) -> str:
    """Return the canonical AssertionType value for a spelling or alias."""
    cleaned = str(name or "").strip().lower()
    return ASSERTION_ALIASES.get(cleaned, cleaned)


class LocatorStrategy(ContractBase):
    """Multi-signal locator specification so tests are not tied to brittle selectors."""

    primary: Optional[str] = None
    fallbacks: List[str] = Field(default_factory=list)
    test_id: Optional[str] = None
    semantic_id: Optional[str] = None
    role: Optional[str] = None
    name: Optional[str] = None
    label: Optional[str] = None
    placeholder: Optional[str] = None
    text: Optional[str] = None

    def has_any_signal(self) -> bool:
        return any([
            self.primary,
            self.fallbacks,
            self.test_id,
            self.semantic_id,
            self.role,
            self.name,
            self.label,
            self.placeholder,
            self.text,
        ])


class ApplicationContext(ContractBase):
    base_url: Optional[str] = None
    screen_id: Optional[str] = None
    route: Optional[str] = None
    application_area: Optional[str] = None


class AuthConfig(ContractBase):
    required: bool = False
    mode: Literal["none", "storage_state", "login_flow", "headers", "cookies"] = "none"
    #: Optional named authentication profile from Phase 1 exports.
    profile: Optional[str] = None
    #: Playwright storage-state content ({"cookies": [...], "origins": [...]}).
    storage_state: Optional[Dict[str, Any]] = None
    #: A file *name* inside the server's STORAGE_STATE_DIR. Arbitrary server
    #: paths are refused without being looked up (R-R7): an existence check on
    #: any path let a caller probe the server's file system.
    storage_state_path: Optional[str] = None
    login_url: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None
    username_selector: Optional[str] = None
    password_selector: Optional[str] = None
    submit_selector: Optional[str] = None
    headers: Dict[str, str] = Field(default_factory=dict)
    cookies: List[Dict[str, Any]] = Field(default_factory=list)


class SafetyConstraints(ContractBase):
    authorized: bool = False
    allow_external: bool = False
    allowed_hosts: List[str] = Field(default_factory=list)
    max_vus: int = Field(default=100, ge=1)
    max_duration_seconds: int = Field(default=300, ge=1)


class UIStepSpec(ContractBase):
    step_number: int = 1
    action: str
    locator: Optional[LocatorStrategy] = None
    value: Optional[Any] = None
    timeout_ms: int = Field(default=10000, ge=500, le=120000)
    raw_action: Optional[str] = None
    raw_target: Optional[str] = None


class AssertionSpec(ContractBase):
    type: str
    target: Optional[LocatorStrategy] = None
    value: Optional[Any] = None
    attribute: Optional[str] = None
    case_sensitive: bool = False
    raw_assertion: Optional[str] = None
    verification_method: Optional[str] = None


class EvidenceRequirements(ContractBase):
    screenshots: bool = True
    network_logs: bool = True
    console_logs: bool = True
    trace_on_failure: bool = True


class FunctionalUITestSpec(ContractBase):
    """Canonical executable functional UI test contract for Playwright."""

    schema_version: str = SCHEMA_VERSION
    test_id: str
    title: str
    objective: Optional[str] = None
    engine: EngineType = EngineType.PLAYWRIGHT
    test_level: str = "UI"
    category: str = "functional"
    priority: str = "medium"
    tags: List[str] = Field(default_factory=list)
    application_context: ApplicationContext = Field(default_factory=ApplicationContext)
    target_url: Optional[str] = None
    preconditions: List[str] = Field(default_factory=list)
    dependencies: List[str] = Field(default_factory=list)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    test_data: Dict[str, Any] = Field(default_factory=dict)
    steps: List[UIStepSpec] = Field(default_factory=list)
    assertions: List[AssertionSpec] = Field(default_factory=list)
    cleanup: List[str] = Field(default_factory=list)
    timeout_ms: int = Field(default=30000, ge=1000, le=300000)
    evidence_requirements: EvidenceRequirements = Field(default_factory=EvidenceRequirements)
    source_refs: List[Dict[str, Any]] = Field(default_factory=list)
    manual_only: bool = False
    unsupported_reasons: List[str] = Field(default_factory=list)

    @field_validator("source_refs", mode="before")
    @classmethod
    def _normalize_source_refs(cls, value: Any) -> List[Dict[str, Any]]:
        if not isinstance(value, list):
            return []
        normalized: List[Dict[str, Any]] = []
        for item in value:
            if isinstance(item, dict):
                normalized.append(item)
            elif isinstance(item, str) and item.strip():
                normalized.append({"segment_id": item.strip()})
        return normalized


class PerformanceStage(ContractBase):
    duration: str
    target: int = Field(ge=0)


class PerformanceTestSpec(ContractBase):
    """Structured load/stress test specification for k6."""

    schema_version: str = SCHEMA_VERSION
    test_id: str = "K6_LOAD_01"
    title: str = "Performance Load Test"
    engine: EngineType = EngineType.K6
    target_url: str
    method: str = "GET"
    headers: Dict[str, str] = Field(default_factory=dict)
    body: Optional[Any] = None
    vus: int = Field(default=10, ge=1)
    duration: str = "10s"
    stages: List[PerformanceStage] = Field(default_factory=list)
    thresholds: Dict[str, float] = Field(
        default_factory=lambda: {"max_error_rate": 0.05}
    )
    verify_tls: bool = True
    safety: SafetyConstraints = Field(default_factory=SafetyConstraints)


class SecurityTestSpec(ContractBase):
    """Structured security test specification with authorization & scope guards."""

    schema_version: str = SCHEMA_VERSION
    test_id: str = "SEC_BASELINE_01"
    title: str = "Security Baseline Inspection"
    engine: EngineType = EngineType.SECURITY
    target_url: str
    scan_mode: Literal["passive_http_audit", "zap_baseline"] = "passive_http_audit"
    checks: List[str] = Field(
        default_factory=lambda: [
            "transport",
            "headers",
            "cookies",
            "cors",
            "banner_disclosure",
        ]
    )
    verify_tls: bool = True
    fail_on_risk: Literal["high", "medium", "low", "none"] = "none"
    zap_api_url: Optional[str] = None
    safety: SafetyConstraints = Field(default_factory=SafetyConstraints)


class ExcludedTestRecord(ContractBase):
    """Tests filtered out before Playwright execution (e.g. unit tests, manual-only)."""

    test_id: str
    title: str
    engine: EngineType
    reason: str
    raw_category: Optional[str] = None


class ValidationIssue(ContractBase):
    code: str
    field: str
    message: str
    severity: Literal["error", "warning"] = "error"


class BrainFeedback(ContractBase):
    """Structured actionable feedback returned to the Brain / UI on validation or execution failure."""

    test_id: str
    status: Literal["valid", "rejected", "passed", "failed", "error", "blocked", "skipped"]
    failure_classification: FailureClassification = FailureClassification.NONE
    repairable: bool = False
    reason: str = ""
    missing_fields: List[str] = Field(default_factory=list)
    unsupported_actions: List[str] = Field(default_factory=list)
    ambiguous_assertions: List[str] = Field(default_factory=list)
    suggested_fix: str = ""


class ValidationResult(ContractBase):
    valid: bool
    executable: bool
    errors: List[ValidationIssue] = Field(default_factory=list)
    warnings: List[ValidationIssue] = Field(default_factory=list)
    feedback: BrainFeedback


class AdaptedSuite(ContractBase):
    """Output of adapting any Brain/v1/legacy payload into typed engine queues."""

    source_format: str
    ui_tests: List[FunctionalUITestSpec] = Field(default_factory=list)
    api_tests: List[Dict[str, Any]] = Field(default_factory=list)
    performance_tests: List[PerformanceTestSpec] = Field(default_factory=list)
    security_tests: List[SecurityTestSpec] = Field(default_factory=list)
    excluded_tests: List[ExcludedTestRecord] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
