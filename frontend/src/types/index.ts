/* ================================================================
   TypeScript types mirroring app/schemas/ Pydantic contracts.

   Kept deliberately close to the backend's own field names and
   nullability, because `ContractModel` sets `extra="forbid"`: a request
   body carrying a field the contract does not declare is a 422, and a
   response field this file omits is silently dropped on a round trip.
   Anything a reviewer edits is therefore typed in full, not as the
   subset one screen happens to render.

   Generated against the live OpenAPI document of this working tree.
   ================================================================ */

// --- Enums (from app/schemas/enums.py) ---

export type SourceConfidence = 'explicit' | 'inferred';

export type SourceType =
  | 'pdf' | 'docx' | 'xlsx' | 'csv' | 'text'
  | 'markdown' | 'html' | 'transcript' | 'audio' | 'video';

/**
 * Every category the backend's `QATestCategory` declares.
 *
 * This grew from five members to nineteen. A UI that knows only the
 * original five shows an unknown value as a bare string in a filter
 * list, and — worse — a case editor offering only five would rewrite a
 * `security` case as `positive` on save.
 */
export type QATestCategory =
  | 'positive' | 'negative' | 'edge' | 'validation' | 'business_rule'
  | 'functional' | 'state_transition' | 'integration' | 'ui' | 'api'
  | 'security' | 'accessibility' | 'compatibility' | 'performance'
  | 'reliability' | 'regression' | 'data_integrity' | 'concurrency'
  | 'exploratory';

export const QA_TEST_CATEGORIES: QATestCategory[] = [
  'positive', 'negative', 'edge', 'validation', 'business_rule',
  'functional', 'state_transition', 'integration', 'ui', 'api',
  'security', 'accessibility', 'compatibility', 'performance',
  'reliability', 'regression', 'data_integrity', 'concurrency',
  'exploratory',
];

export type Priority = 'critical' | 'high' | 'medium' | 'low';

export const PRIORITIES: Priority[] = ['critical', 'high', 'medium', 'low'];

/** Whether `expected_result` is stated, derived, exploratory, or an open question. */
export type BehaviorSupport =
  | 'explicit' | 'derived' | 'exploratory' | 'clarification_required';

/** Whether a developer case's implementation names were read or guessed. */
export type Grounding = 'inspected' | 'discovery_required';

/**
 * Execution state. Generation may only produce `NOT_RUN`; the rest are
 * written by something that watched a case run, which nothing in this
 * application does.
 */
export type ExecutionStatus =
  | 'NOT_RUN' | 'PASSED' | 'FAILED' | 'BLOCKED'
  | 'INCONCLUSIVE' | 'AUTOMATION_ERROR' | 'ENVIRONMENT_ERROR';

export type FailureClassification =
  | 'PRODUCT_DEFECT' | 'REQUIREMENT_MISMATCH' | 'TEST_DATA_ISSUE'
  | 'LOCATOR_ISSUE' | 'AUTOMATION_SCRIPT_ISSUE' | 'ENVIRONMENT_ISSUE'
  | 'DEPENDENCY_FAILURE' | 'TIMING_ISSUE' | 'PERMISSION_ISSUE'
  | 'CONFIGURATION_ISSUE' | 'INCONCLUSIVE';

// --- Source (from app/schemas/source.py) ---

export interface SourceRef {
  segment_id: string;
  confidence: SourceConfidence;
  inference_reason?: string | null;
  /**
   * Verified character offsets within the segment's stored text.
   * Server-derived: hidden from every provider schema, but present on
   * responses and accepted back on an edit, so they must round-trip.
   */
  start_char?: number | null;
  end_char?: number | null;
  /**
   * Transient candidate quotation an extraction stage offered. Normally
   * null by the time an artifact is stored; declared so a round trip
   * cannot drop it.
   */
  supporting_quote?: string | null;
  /** Processing stages that asserted or carried this reference, oldest first. */
  asserted_by?: string[];
}

// --- Evidence resolution (from app/schemas/evidence.py) ---
//
// A segment id on its own says nothing. These are what the backend returns when
// asked what one refers to: the stored excerpt, where it sits in its source, and
// which coordinates that source actually has.

export interface EvidenceLocation {
  ordinal: number;
  page?: number | null;
  start_time?: number | null;
  end_time?: number | null;
  /** Route or page address, with the query string removed by the backend. */
  url?: string | null;
  screen_key?: string | null;
  observation_index?: number | null;
  observation_kind?: string | null;
  /** The verb a recorded action performed. */
  action?: string | null;
  /** Role and accessible name of the control an action acted on. */
  target_role?: string | null;
  target_name?: string | null;
  from_screen_key?: string | null;
  trigger_index?: number | null;
  control_count?: number | null;
  /** Names of the locator fields this segment really has. Render only these. */
  available: string[];
}

export interface ResolvedSegment {
  segment_id: string;
  document_id: string;
  filename: string;
  source_type: SourceType;
  /** The stored evidence text, verbatim. Never a summary. */
  text: string;
  /** Length of `text`; the unit start_char/end_char are measured in. */
  char_count: number;
  location: EvidenceLocation;
}

export type UnresolvedReason = 'not_found' | 'forbidden' | 'source_unavailable';

export interface UnresolvedSegment {
  segment_id: string;
  reason: UnresolvedReason;
  detail: string;
}

export interface EvidenceResolution {
  resolved: ResolvedSegment[];
  unresolved: UnresolvedSegment[];
}

export type SpanStatus = 'verified' | 'absent' | 'stale';

export interface ResolvedReference {
  segment_id: string;
  confidence: SourceConfidence;
  inference_reason?: string | null;
  asserted_by: string[];
  start_char?: number | null;
  end_char?: number | null;
  span_status: SpanStatus;
  /** The highlighted text, present only when span_status is 'verified'. */
  excerpt?: string | null;
  segment?: ResolvedSegment | null;
  unresolved?: UnresolvedSegment | null;
}

export interface EntityEvidence {
  path: string;
  kind: string;
  identity: string[];
  references: ResolvedReference[];
  requires_refs: boolean;
}

export interface SegmentUsage {
  segment_id: string;
  used_by: string[];
}

export interface FlowEvidenceMap {
  version_no: number;
  entities: EntityEvidence[];
  usage: SegmentUsage[];
  unresolved: UnresolvedSegment[];
  unsupported_paths: string[];
}

export interface SourceSegment {
  segment_id: string;
  text: string;
  source_type: SourceType;
  ordinal: number;
  page?: number | null;
  start_time?: number | null;
  end_time?: number | null;
  metadata: Record<string, unknown>;
}

// --- Flow (from app/schemas/flow.py) ---

export interface Validation {
  description: string;
  kind?: string | null;
  error_message?: string | null;
  source_refs: SourceRef[];
}

export interface FlowElement {
  element_id: string;
  label: string;
  element_type: string;
  required?: boolean | null;
  validations: Validation[];
  source_refs: SourceRef[];
}

export interface FlowAction {
  action_id: string;
  description: string;
  element_id?: string | null;
  outcome?: string | null;
  source_refs: SourceRef[];
}

export interface FlowRule {
  rule_id: string;
  description: string;
  source_refs: SourceRef[];
}

export interface NavigationEdge {
  from_screen_id: string;
  to_screen_id: string;
  action_id?: string | null;
  condition?: string | null;
  source_refs: SourceRef[];
}

export interface FlowScreen {
  screen_id: string;
  name: string;
  description?: string | null;
  elements: FlowElement[];
  actions: FlowAction[];
  rules: FlowRule[];
  source_refs: SourceRef[];
}

export interface Flow {
  schema_version: 1;
  name: string;
  description?: string | null;
  entry_screen_id?: string | null;
  screens: FlowScreen[];
  navigation: NavigationEdge[];
  rules: FlowRule[];
  source_refs: SourceRef[];
}

// --- Testing (from app/schemas/testing.py) ---

export interface QATestStep {
  /** Position from 1. The backend fills it from the order when omitted. */
  step_number?: number | null;
  action: string;
  /** The control this step acts on. Never a selector. */
  target?: string | null;
  test_data?: string | null;
}

/** One observable check a case makes, and how it is to be made. */
export interface CaseAssertion {
  assertion: string;
  verification_method: string;
}

export interface RiskAssessment {
  impact: string;
  likelihood: string;
  rationale: string;
}

/** Case-level data. A step's `test_data` is what that step types. */
export interface TestDataSpec {
  description: string;
  values?: Record<string, unknown>;
  secret_references?: string[];
}

export interface AutomationAssessment {
  automatable?: boolean | null;
  suggested_tool?: string | null;
  automation_notes?: string | null;
}

export interface QATestCase {
  test_id: string;
  title: string;
  objective?: string | null;
  requirement_reference?: string | null;
  application_area?: string | null;
  /** The primary category; every gate and the export read this one. */
  category: QATestCategory;
  /** Every category that applies, primary first. */
  test_type?: QATestCategory[];
  behavior_support?: BehaviorSupport | null;
  test_level?: string | null;
  screen_id: string;
  preconditions?: string[];
  test_data?: TestDataSpec | null;
  steps: QATestStep[];
  /** The prose outcome, and `expected_results[0]`. The two may not disagree. */
  expected_result: string;
  expected_results?: string[];
  assertions?: CaseAssertion[];
  priority: Priority;
  risk?: RiskAssessment | null;
  evidence_required?: string[];
  cleanup?: string[];
  automation?: AutomationAssessment | null;
  tags?: string[];
  status?: ExecutionStatus;
  actual_result?: string | null;
  failure_classification?: FailureClassification | null;
  notes?: string[];
  source_refs: SourceRef[];
}

export interface UnitTestCase {
  test_id: string;
  title: string;
  /**
   * Nullable since the contract stopped requiring a developer case to
   * name an implementation it has never seen. Reading these as plain
   * strings is what put `undefined` in a table column.
   */
  component?: string | null;
  function_under_test?: string | null;
  framework?: string | null;
  grounding?: Grounding;
  file_path_hint?: string | null;
  setup?: string[];
  assertions: string[];
  mocks_needed?: string[];
  screen_id?: string | null;
  status?: ExecutionStatus;
  source_refs: SourceRef[];
}

export interface TestSuite {
  schema_version: 1;
  qa: QATestCase[];
  developer: UnitTestCase[];
}

// ================================================================
// M3 API contracts (from app/flow/schemas.py, app/flow/traceability.py)
// ================================================================

export type Origin = 'ai_generated' | 'human_edited';

export type RunStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled';

/** `dropped_refs` was added when the edit path started refusing silent ref loss. */
export type ProblemKind =
  | 'missing_refs'
  | 'unknown_segment'
  | 'malformed_segment_id'
  | 'missing_inference_reason'
  | 'dropped_refs';

export type ClaimKind =
  | 'flow'
  | 'screen'
  | 'element'
  | 'validation'
  | 'action'
  | 'rule'
  | 'navigation_edge';

export type ReviewAction = 'approved' | 'rejected' | 'changes_requested';

// --- Traceability (from app/flow/schemas.py) ---

export interface SourceRefProblem {
  /** JSON path into the artifact, e.g. `screens[0].elements[1]`. */
  path: string;
  kind: ProblemKind;
  segment_id: string | null;
  detail: string;
  claim_kind: ClaimKind | null;
}

export interface TraceabilityCoverage {
  claim_count: number;
  claims_with_refs: number;
  /** Claims that cite something, over claims that exist. NOT requirement coverage. */
  claim_coverage: number;
  allowed_segment_count: number;
  cited_segment_count: number;
  /** Segments cited, over segments offered. NOT a quality measure. */
  segment_coverage: number;
}

export interface TraceabilityReport {
  ok: boolean;
  origin: Origin;
  problems: SourceRefProblem[];
  cited_segment_ids: string[];
  explicit_count: number;
  inferred_count: number;
  coverage: TraceabilityCoverage;
}

// --- LLM (from app/flow/schemas.py) ---

export interface TokenUsage {
  input_tokens: number;
  output_tokens: number;
  cache_read_input_tokens: number;
  cache_creation_input_tokens: number;
}

export interface LLMCallSummary {
  provider: string;
  model: string;
  tokens: TokenUsage;
  latency_ms: number | null;
}

// --- Flow versions (from app/flow/schemas.py) ---

export interface FlowVersionSummary {
  id: string;
  version_no: number;
  parent_version_id: string | null;
  origin: Origin;
  is_current: boolean;
  created_by: string;
  created_at: string;
  screen_count: number;
  rule_count: number;
  cited_segment_count: number;
}

export interface FlowVersionDetail extends FlowVersionSummary {
  flow: Flow;
}

export interface ApprovalRecordSummary {
  id: string;
  artifact_version_id: string;
  action: ReviewAction;
  actor: string;
  comment?: string | null;
  created_at: string;
  /** Filled in by the service from the version it resolved; null on older rows. */
  version_no?: number | null;
}

export interface ApprovedFlowDetail extends FlowVersionDetail {
  approval: ApprovalRecordSummary;
}

export interface FlowApprovalResponse {
  approval: ApprovalRecordSummary;
  flow_version: FlowVersionSummary;
}

/** `ok: false` arrives as 200 — a dry run that found problems has succeeded. */
export interface FlowValidationResponse {
  ok: boolean;
  base_version_no: number;
  report: TraceabilityReport;
}

// --- Reconstruct request/response (from app/flow/schemas.py) ---

export interface ReconstructRequest {
  document_ids?: string[];
  created_by?: string;
}

export interface ReconstructResponse {
  processing_run_id: string;
  status: RunStatus;
  flow_version: FlowVersionSummary;
  traceability: TraceabilityReport;
  llm: LLMCallSummary;
  /** Application-estimated spend and remaining allowance. Not an invoice. */
  budget?: BudgetReport | null;
  /** The four coverage measurements, kept apart. See `SourceCoverageReport`. */
  source_coverage?: SourceCoverageReport | null;
}

// ================================================================
// Source coverage (from app/flow/source_coverage.py)
// ================================================================

/**
 * What a segment's text *is*, which decides what the flow owes it.
 * Only the first three are in the backend's `FLOW_OWED` set.
 */
export type SegmentRole =
  | 'requirement' | 'rule' | 'workflow'
  | 'test_constraint' | 'negative_scope' | 'interpretation'
  | 'acceptance' | 'boilerplate' | 'unclassified';

export interface SegmentCoverage {
  segment_id: string;
  ordinal: number;
  role: string;
  summary: string;
  cited: boolean;
  claims: string[];
  reason: string;
  /** True when the role means the flow was expected to represent it. */
  flow_owes_it: boolean;
  test_relevant: boolean;
}

/**
 * Four separate measurements, never one percentage.
 *
 * The approved mini-PDF flow reports 100% claim coverage (every claim it
 * makes cites something) alongside 54.84% segment citation coverage (17
 * of 31 segments cited). Those answer different questions, and
 * `requirement_coverage` is a third one again: of the segments whose
 * role means the flow owed something, how many are cited.
 */
export interface SourceCoverageReport {
  project_id?: string;
  flow_version_id?: string;
  flow_version_no?: number;
  segment_count: number;
  cited_count: number;
  segment_citation_coverage: number;
  substantive_count: number;
  requirement_coverage: number;
  uncovered_requirement_ids: string[];
  test_relevant_ids: string[];
  test_relevant_uncited_ids: string[];
  needs_review_ids: string[];
  roles: Record<string, number>;
  ok: boolean;
  warnings: string[];
  metrics_note: string;
  segments?: SegmentCoverage[];
}

// ================================================================
// Test generation (from app/testgen/schemas.py)
// ================================================================

export interface TestSuiteVersionSummary {
  id: string;
  version_no: number;
  parent_version_id: string | null;
  origin: Origin;
  is_current: boolean;
  created_by: string;
  created_at: string;
  qa_count: number;
  developer_count: number;
  cited_segment_count: number;
}

export interface TestSuiteVersionDetail extends TestSuiteVersionSummary {
  test_suite: TestSuite;
}

export interface ApprovedTestSuiteDetail extends TestSuiteVersionDetail {
  approval: ApprovalRecordSummary;
  flow_version_id: string;
  flow_version_no: number;
}

export interface TestSuiteApprovalResponse {
  approval: ApprovalRecordSummary;
  test_suite_version: TestSuiteVersionSummary;
  flow_version_id?: string | null;
  flow_version_no?: number | null;
}

/** What a suite claims to cover, stated rather than implied. */
export interface CoverageScopeReport {
  /** `whole_flow` or `screen_subset`. */
  kind: string;
  partial: boolean;
  flow_screen_count: number;
  covered_screen_count: number;
  covered_screen_ids?: string[];
  uncovered_screen_ids?: string[];
}

/** A non-blocking quality finding, addressed to the case that carries it. */
export interface QualityWarning {
  path: string;
  test_id: string;
  kind: string;
  detail: string;
}

export interface GenerateTestsRequest {
  created_by?: string;
  /**
   * Cover only these screens of the approved flow. Must be stated —
   * nothing is trimmed on the caller's behalf — and a screen the
   * approved flow does not declare is a 422 before any provider call.
   */
  screen_ids?: string[];
}

/**
 * What a suite covers of the eligible source evidence.
 *
 * Distinct from `CoverageScopeReport`, which answers "which screens did this
 * request cover?", and from `SourceCoverageReport`, which asks the same
 * question of the reconstructed *flow*. This answers "of the behaviour the source documents, how
 * much does the suite actually test?" — counted by the backend from validated
 * citations, never estimated by a model.
 *
 * The denominator is behaviour-bearing segments only: requirements, rules and
 * workflows. Running headers and reading instructions are excluded by role and
 * listed with their reasons, because a test citing a page footer would be
 * fabricating evidence, not covering it.
 */
export interface SuiteSourceCoverage {
  total_segments: number;
  eligible_segments: number;
  covered_segments: number;
  segment_coverage: number;
  segment_coverage_denominator?: string;
  rule_coverage: number;
  screen_coverage: number;
  uncovered_segment_ids: string[];
  needs_review_segment_ids?: string[];
  not_testable_segment_ids?: string[];
  review_segments?: number;
  duplicate_case_ids?: string[];
  cited_excluded_segment_ids?: string[];
  basis?: string;
  meets_policy?: boolean;
  policy?: {
    min_segment_coverage: number;
    min_rule_coverage: number;
    min_screen_coverage: number;
    max_gap_fill_passes: number;
  };
}

export interface GenerateTestsResponse {
  processing_run_id: string;
  status: RunStatus;
  test_suite_version: TestSuiteVersionSummary;
  traceability: TraceabilityReport;
  quality_warnings?: QualityWarning[];
  llm: LLMCallSummary;
  coverage_scope?: CoverageScopeReport | null;
  /** How much of the eligible source evidence the suite tests. */
  source_coverage?: SuiteSourceCoverage | null;
  source_scope?: Record<string, unknown> | null;
  budget?: BudgetReport | null;
  flow_version_id: string;
  flow_version_no: number;
}

/**
 * Whether tests can be generated, and what it would cost — answered
 * without a provider call.
 */
export interface TestGenPreflight {
  project_id: string;
  flow_version_id: string;
  flow_version_no: number;
  screen_count: number;
  screen_ids?: string[];
  cited_segment_count: number;
  directive_segment_count?: number;
  source_scope?: Record<string, unknown> | null;
  /** False means a whole-flow request would be refused before any paid call. */
  satisfiable: boolean;
  max_screens_per_request: number;
  /** The flow's screens partitioned into requests that would each be accepted. */
  suggested_screen_subsets?: string[][];
  required_total_cases: number;
  max_total_cases: number;
  planned_calls: number;
  /** Worst case at the ceilings, not a forecast. Application-estimated. */
  estimated_cost: number;
  budget_remaining: number;
  fits_budget: boolean;
  output_token_ceilings?: Record<string, number>;
  cost_basis: string;
  currency?: string;
}

// ================================================================
// Budget and configuration (from app/api/v1/budget.py)
// ================================================================

/**
 * The `budget` block carried on a reconstruction or generation response.
 *
 * Typed loosely on purpose: the nested levels are
 * `RunCostEnvelope.to_metrics()` / `ProjectBudgetTotals.to_metrics()`
 * dicts, which the backend documents as telemetry rather than as a
 * frozen contract. This reads the keys it needs and keeps the rest.
 */
export interface BudgetReport {
  cost_basis?: string;
  run?: Record<string, unknown> | null;
  deployment?: Record<string, unknown> | null;
  project?: Record<string, unknown> | null;
  safe_remaining?: number;
  [key: string]: unknown;
}

export interface BudgetStatus {
  /** Whether spend is measured at all. */
  enabled: boolean;
  /**
   * Whether any ceiling may REFUSE a call. **This is the one to read.**
   * `false` is the deliberate setting in this deployment: every ceiling
   * below is reported and none blocks.
   */
  enforced: boolean;
  currency: string;
  /** That these figures are application-estimated, not provider-billed. */
  cost_basis: string;
  safe_remaining: number;
  deployment: Record<string, unknown>;
  project?: Record<string, unknown> | null;
  run_ceiling: number;
  safety_reserve: number;
  configured_safety_reserve: number;
  pricing_configured: boolean;
}

export interface LLMConfiguration {
  provider: string;
  model: string;
  endpoint?: string | null;
  auth?: string | null;
  cloud_project?: string | null;
  location?: string | null;
  output_token_ceilings?: Record<string, number>;
  thinking_levels?: Record<string, string | null>;
  repair_attempts?: Record<string, number>;
  pricing?: Record<string, number>;
  test_generation_limits?: Record<string, number>;
}

// ================================================================
// Demo API — websites, projects, ingestion (from app/demo/schemas.py)
// ================================================================

export interface WebsiteOut {
  id: string;
  name: string;
  base_url: string;
  created_at: string;
  project_count: number;
}

export interface ProjectOut {
  id: string;
  website_id: string;
  website_name: string;
  name: string;
  description: string | null;
  status: string;
  created_at: string;
  document_count: number;
  segment_count: number;
  screen_count: number;
  test_count: number;
}

export interface DocumentOut {
  id: string;
  project_id: string;
  filename: string;
  source_type: string;
  storage_path: string;
  adapter: string | null;
  segment_count: number;
  created_at: string;
  document_metadata: Record<string, unknown>;
}

/** What M2 produced, in the order the pipeline produced it. */
export interface IngestionOut {
  project_id: string;
  document_id: string;
  filename: string;
  source_type: string;
  adapter: string;
  segment_count: number;
  segments: SourceSegment[];
  pipeline: string[];
}

export interface DocumentSegmentsOut {
  document_id: string;
  filename: string;
  source_type: string;
  segment_count: number;
  segments: SourceSegment[];
}

export interface ProjectSegmentsOut {
  project_id: string;
  project_name: string;
  document_count: number;
  segment_count: number;
  documents: DocumentSegmentsOut[];
}

// ================================================================
// Website walkthrough capture — Phase 1 ingestion
// (from app/walkthrough/session.py and app/api/v1/walkthrough.py)
//
// Deliberately NOT Phase 2 execution: a walkthrough records what an
// operator was shown, as source evidence. Nothing here is a verdict and
// no test case is involved.
// ================================================================

/**
 * Where a walkthrough is. `finished` and `failed` are both terminal and
 * deliberately distinct: a finished session has evidence to review and
 * save, a failed one has none, and a screen that conflated them would
 * offer "save this walkthrough" for a recording that produced nothing.
 */
export type WalkthroughState =
  | 'starting' | 'recording' | 'paused' | 'finishing'
  | 'finished' | 'failed' | 'aborted';

export interface WalkthroughCounts {
  observations: number;
  screens: number;
  actions: number;
  navigations: number;
}

/** One live session, as every lifecycle endpoint reports it. */
export interface WalkthroughSessionOut {
  session_id: string;
  project_id: string;
  start_url: string;
  state: WalkthroughState;
  active: boolean;
  error: string | null;
  headless: boolean;
  current_url: string | null;
  elapsed_seconds: number;
  max_duration_seconds: number;
  idle_timeout_seconds: number;
  counts: WalkthroughCounts;
  screenshots: string[];
  has_capture: boolean;
  document_id: string | null;
  saved: boolean;
}

export interface WalkthroughSessionListOut {
  project_id: string;
  sessions: WalkthroughSessionOut[];
  active_session_id: string | null;
  /** The project's own application URL, offered so it need not be retyped. */
  suggested_url: string | null;
  limit: number;
}

/**
 * One observation, with the exact claim that will become a segment.
 *
 * `claim` is rendered by template in the backend, never by a model, so what
 * this screen shows is byte-identical to what is stored — which is why the
 * review is worth anything.
 */
export interface WalkthroughObservation {
  index: number;
  kind: 'screen' | 'action' | 'navigation';
  claim: string;
  metadata: Record<string, unknown>;
  screen_key: string | null;
  url: string | null;
  from_screen_key: string | null;
  to_screen_key: string | null;
  trigger_index: number | null;
}

export interface WalkthroughEvidenceOut {
  session_id: string;
  project_id: string;
  start_url: string;
  state: WalkthroughState;
  capture_version: number;
  counts: Record<string, number>;
  screens: string[];
  observations: WalkthroughObservation[];
  screenshots: string[];
  document_id: string | null;
}

/** What saving a walkthrough produced — an ordinary source document. */
export interface SaveWalkthroughOut {
  session_id: string;
  document_id: string;
  filename: string;
  source_type: string;
  adapter: string;
  segment_count: number;
  segment_ids: string[];
  already_saved: boolean;
}

// ================================================================
// Phase 2 Execution — config, readiness, runs & developer report
// (from app/execution/*.py and app/api/v1/execution.py)
// ================================================================

export interface ExecutionSettings {
  base_url_override?: string | null;
  include_exploratory?: boolean;
  timeout_seconds?: number | null;
  max_concurrency?: number | null;
  environment_label?: string | null;
  updated_by?: string | null;
}

export interface ResolvedExecutionSettings {
  base_url_override: string | null;
  include_exploratory: boolean;
  timeout_seconds: number;
  max_concurrency: number;
  environment_label: string | null;
  configured: boolean;
}

export interface RunnerNonConfigurableSetting {
  setting: string;
  reason: string;
}

export interface RunnerCapabilities {
  contract_version: number;
  browser: string;
  headless: boolean;
  viewport: string;
  actions: string[];
  assertions: string[];
  emitted_actions: string[];
  emitted_assertions: string[];
  always_captures: string[];
  not_configurable: RunnerNonConfigurableSetting[];
}

export interface ExecutionConfigResponse {
  project_id: string;
  settings: ExecutionSettings | null;
  resolved: ResolvedExecutionSettings;
  capabilities: RunnerCapabilities;
  runner_mode: string;
  dispatch_configured: boolean;
}

export interface SaveExecutionConfigResponse {
  project_id: string;
  settings: ExecutionSettings;
  resolved: ResolvedExecutionSettings;
  capabilities: RunnerCapabilities;
}

export type TargetSource = 'execution_config' | 'project_website';

export interface ResolvedTarget {
  url: string;
  source: TargetSource;
  detail: string;
}

export interface RejectedTarget {
  source: TargetSource;
  value: string;
  reason: string;
  detail: string;
}

export interface TargetResolution {
  target: ResolvedTarget | null;
  rejected: RejectedTarget[];
}

export interface ReadinessFinding {
  code: string;
  message: string;
  blocking: boolean;
  details: Record<string, unknown>;
}

export interface ReadinessProblem {
  code?: string;
  message?: string;
  step?: unknown;
  details?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface ReadinessCaseView {
  test_id: string;
  name: string;
  audience: 'qa';
  conversion_status: string;
  readiness: string;
  export_tier: string | null;
  eligible: boolean;
  supported: boolean;
  reason: string | null;
  blocking_problems: ReadinessProblem[];
  unresolved_problems: ReadinessProblem[];
  unmet_criteria: unknown[];
  runner_case: Record<string, unknown> | null;
  source_refs: string[];
}

export interface ReadinessDeveloperCaseView {
  test_id: string;
  name: string;
  audience: 'developer';
  supported: false;
  eligible: false;
  readiness: 'unsupported';
  reason: string;
  screen_id?: string | null;
  component?: string | null;
  function_under_test?: string | null;
  framework?: string | null;
  file_path_hint?: string | null;
  grounding?: Grounding | string | null;
  assertions: string[];
  setup: string[];
  mocks_needed: string[];
  canonical_status?: string | null;
  source_refs: string[];
  canonical?: Record<string, unknown>;
}

export interface ExecutionReadinessResponse {
  project_id: string;
  suite_version_no: number;
  suite_version_id: string;
  flow_version_no: number;
  tier: string;
  ready: boolean;
  runner_contract_version: number;
  settings: ExecutionSettings | null;
  resolved_settings: ResolvedExecutionSettings;
  target: TargetResolution;
  capabilities: RunnerCapabilities;
  counts: {
    qa_total: number;
    eligible: number;
    withheld: number;
    developer_unsupported: number;
  };
  cases: ReadinessCaseView[];
  developer_cases: ReadinessDeveloperCaseView[];
  findings: ReadinessFinding[];
}

export interface CaseStepOutcome {
  step: string;
  action: string;
  status: string;
  error?: string;
  kind?: string;
  code?: string;
  selector?: string;
  candidates?: number;
}

export interface CaseDiagnosis {
  cause: string;
  detail: string;
  evidence?: string[];
  objective_unverified?: boolean;
}

export interface CaseExecutionRecord {
  test_id: string;
  status: ExecutionStatus | string;
  detail: string;
  dispatched: boolean;
  source_refs: string[];
  answered?: boolean;
  failure_classification?: FailureClassification | string;
  qualification?: string;
  verified_assertions?: string[];
  diagnosis?: CaseDiagnosis;
  steps?: CaseStepOutcome[];
  evidence_dir?: string;
  screenshots?: string[];
  evidence_links?: Record<string, string>;
}

export interface ExecutionRunRecord {
  run_id: string;
  project_id: string;
  suite_version_no: number;
  flow_version_no: number;
  tier: string;
  lifecycle: string;
  started_at: string | null;
  completed_at: string | null;
  runner_contract_version: number;
  runner_mode: string;
  base_url_override: string | null;
  environment_label: string | null;
  requested_by: string | null;
  target: TargetResolution | null;
  developer_unsupported: string[];
  interrupted: string | null;
  statuses: Record<string, number>;
  results: CaseExecutionRecord[];
  /** Stored run summaries record withheld count as number; live execute response returns CaseExecutionRecord[]. */
  not_eligible: CaseExecutionRecord[] | number;
  dispatched?: number;
}

export interface ExecutionRunListResponse {
  project_id: string;
  suite_version_no: number | null;
  run_count: number;
  total_run_count: number;
  offset: number;
  runs: ExecutionRunRecord[];
}

export interface DeveloperReportCase extends ReadinessDeveloperCaseView {
  status: 'UNSUPPORTED' | string;
  phase1_test_id: string;
  suite_version_no: number;
  run_id: string | null;
  in_run: false;
  executed: false;
  steps: unknown[];
  screenshots: string[];
  logs: unknown[];
}

export interface DeveloperReportResponse {
  project_id: string;
  suite_version_no: number;
  suite_version_id: string;
  flow_version_no: number;
  run: ExecutionRunRecord | null;
  run_id: string | null;
  empty_reason: 'no_run' | 'dispatched_nothing' | null;
  developer_support: {
    supported: false;
    status: string;
    reason: string;
    runner: string;
  };
  developer_cases: DeveloperReportCase[];
  counts: {
    developer_total: number;
    developer_unsupported: number;
    developer_executed: number;
    qa_defects: number;
    qa_not_defects: number;
    qa_passed: number;
    qa_blocked: number;
  };
  qa_defects: CaseExecutionRecord[];
  qa_not_defects: CaseExecutionRecord[];
}

// ================================================================
// Structured error payloads (from app/core/errors.py)
// ================================================================

/** The stable `code` an `AppError` serialises with. */
export type AppErrorCode =
  | 'app_error' | 'adapter_error' | 'segmentation_error' | 'llm_error'
  | 'budget_exceeded' | 'not_found' | 'version_conflict'
  | 'traceability_error' | 'test_suite_validation_error'
  | 'test_suite_size_error' | 'test_suite_quality_error'
  | 'completeness_error';

/** `AppError.to_dict()` — what a 409, 422 or 502 carries under `detail`. */
export interface AppErrorPayload {
  code: string;
  type: string;
  message: string;
  details?: Record<string, unknown> | null;
}

/** One entry of FastAPI's own 422 `detail` array. */
export interface ValidationErrorItem {
  loc?: (string | number)[];
  msg?: string;
  type?: string;
  input?: unknown;
}

// ================================================================
// Frontend-only types (no backend contract)
// ================================================================

/**
 * The stage the dashboard shows, derived in `lib/projectStatus` — not the
 * backend's `ProjectStatus` enum, whose values are listed there.
 */
export type ProjectStatus = 'draft' | 'ingesting' | 'processing' | 'flow_review' | 'test_review' | 'export_ready' | 'completed';


export interface Project {
  id: string;
  name: string;
  application_name: string;
  description?: string;
  status: ProjectStatus;
  created_at: string;
  updated_at: string;
  document_count: number;
  segment_count: number;
  screen_count: number;
  test_count: number;
}


/* ================================================================
   The execution export — `GET /tests/execution-export`.

   One object per case carrying every field an executor needs, which
   the three older shapes each carried a different part of: the
   canonical suite is the authoring contract (prose actions, a
   control's name), the runner payload carries only keys the runner
   reads, and the conversion report splits both across four blocks.

   Mirrors `app/testgen/phase2/export_contract.py`. A field the
   evidence does not support is `null` or empty and
   `execution_readiness` says why — nothing here is defaulted.
   ================================================================ */

/** Where one part of a case got its locator, and how durable it is. */
export interface ExecutionExportStep {
  action: string;
  /** A Playwright selector, or null where the action needs no element. */
  selector: string | null;
  value: string | null;
  /** The screen this step is performed on, which a case that navigates changes. */
  screen_id: string | null;
  modality: string;
  locator_strategy: string | null;
  source_refs: string[];
}

export interface ExecutionExportExpectation {
  type: string;
  value: string | null;
  selector: string | null;
  screen_id: string | null;
  /** From the assertion registry, so an export cannot describe a type
   *  differently from the engine that evaluates it. */
  value_kind: string | null;
  requires_selector: boolean | null;
  modality: string;
  locator_strategy: string | null;
  source_refs: string[];
}

export interface ExecutionExportAuthentication {
  required: boolean;
  satisfied: boolean;
  /** The project's own profile. Null for a project that declares none —
   *  never a provider assumed on its behalf. */
  profile: string | null;
  /** Which of the seven authentication shapes this case is. */
  scenario: string | null;
  /** Project configuration, a protected route, the case's own precondition,
   *  or nothing. Never the case's prose. */
  decided_by: string | null;
  evidence: string[];
  detail: string;
}

export interface ExecutionExportCase {
  id: string;
  name: string;
  url: string | null;
  url_origin: string | null;
  screen_id: string | null;
  preconditions: string[];
  authentication: ExecutionExportAuthentication;
  test_data: {
    case: unknown;
    values: { step: number; action: string; value: string | null }[];
  };
  steps: ExecutionExportStep[];
  expected: ExecutionExportExpectation[];
  source_refs: string[];
  execution_readiness: {
    /** One of the six statuses the gate assigns. */
    status:
      | 'READY'
      | 'NEEDS_DATA'
      | 'NEEDS_AUTH'
      | 'NEEDS_LOCATOR'
      | 'NEEDS_REVIEW'
      | 'UNSUPPORTED';
    reasons: string[];
    kinds: string[];
  };
  /** The gate's verdict in one boolean, so a consumer need not know which
   *  of six statuses are runnable. */
  executable: boolean;
  runner: string;
  engine: string;
  metadata: Record<string, unknown>;
  /** Mandatory execution fields this case does not have. Empty when READY. */
  missing_execution_fields: string[];
}

export interface ExecutionExportDeveloperCase {
  id: string;
  name: string;
  audience: 'developer';
  component: string | null;
  function_under_test: string | null;
  file_path_hint: string | null;
  framework: string | null;
  setup: string[];
  assertions: string[];
  mocks_needed: string[];
  source_refs: string[];
  grounding: string | null;
  /** Never true: a unit case names a function, and the UI engine drives a
   *  browser. */
  executable: false;
  execution_readiness: { status: string; reasons: string[]; kinds: string[] };
  established_fields: string[];
  missing_execution_fields: string[];
}

export interface ExecutionExport {
  export_schema_version: number;
  project_id: string;
  suite_version_no: number | null;
  flow_version_no: number | null;
  runner: string;
  engine: string;
  counts: {
    qa_total: number;
    executable: number;
    developer_total: number;
    readiness: Record<string, number>;
  };
  qa: ExecutionExportCase[];
  developer: ExecutionExportDeveloperCase[];
}
