"use client";
/* ================================================================
   Test review — preflight, generate, edit, version, approve.

   What this screen was missing against the current backend:

   - **No preflight.** `GET /tests/preflight` answers "can this be
     generated, and what would it cost?" with no provider call, and
     reports `max_screens_per_request`, `required_total_cases`,
     `max_total_cases`, `planned_calls`, `estimated_cost`,
     `fits_budget` and — when a whole-flow request would be refused —
     `suggested_screen_subsets`. None of it was read, so the only way to
     find out a flow was too large was to pay for the refusal.
   - **No screen subset.** `POST /tests` accepts `screen_ids`; there was
     no way to name one, so a large flow was simply unaskable.
   - **The generation result was discarded.** `quality_warnings`,
     `coverage_scope`, `traceability` and `budget` all arrive on the
     response; the screen awaited the call and then reloaded, so a
     partial suite looked exactly like a whole-flow one and a run with
     findings looked clean.
   - **Editing was a mock.** The inline panel held hardcoded steps, a
     hardcoded `TC-015` branch and two `defaultValue` textareas of
     invented Jest code; "Save edit" only flipped a local review flag,
     and `saveTestSuiteEdit` was never called. "Add test case" inserted a
     row that existed nowhere.
   - **Developer rows read `function_under_test` as their title**, which
     became nullable — so every case that has not inspected code showed
     an empty column.
   - **Only five QA categories existed** in the filter typing, against
     nineteen in the contract.

   Preserved: the two-tab layout, the sidebar filters, the table, the
   inline editing panel's shape, the per-case review flag, the evidence
   drawer and the footer actions.
   ================================================================ */

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useParams, useRouter, useSearchParams } from 'next/navigation';
import { Check, PenTool, Search } from 'lucide-react';

import {
  approveTestSuite,
  generateTests,
  getApprovedTestSuite,
  getCurrentTestSuite,
  getTestGenPreflight,
  getTestSuiteVersions,
  saveTestSuiteEdit,
} from '../../../../api/services/testService';
import {
  generateFromFeedbackLoop,
  listFeedbackLoops,
  type FeedbackItemDetail,
} from '../../../../api/services/feedbackLoopService';
import { getApprovedFlow, getFlowVersions } from '../../../../api/services/flowService';
import type {
  ApprovedTestSuiteDetail,
  GenerateTestsResponse,
  QATestCase,
  ResolvedSegment,
  TestGenPreflight,
  TestSuiteVersionDetail,
  TestSuiteVersionSummary,
} from '../../../../types';
import { QA_TEST_CATEGORIES, PRIORITIES } from '../../../../types';
import { resolveSegmentMap } from '../../../../api/services/evidenceService';
import SourceTrace from '../../../../components/traceability/SourceTrace';
import TraceabilityPanel from '../../../../components/traceability/TraceabilityPanel';
import ApiErrorPanel from '../../../../components/feedback/ApiErrorPanel';
import TestSuiteDownloadPanel from '../../../../components/testing/TestSuiteDownloadPanel';
import {
  applyQaEdit,
  applyUnitEdit,
  behaviorSupportLabel,
  caseCategories,
  describeUnitTest,
  expectedOutcomes,
  linesToSteps,
  stepsToLines,
  withQaCase,
  withUnitCase,
} from '../../../../lib/testCase';
import { formatMoney, describeSpend } from '../../../../lib/budget';
import { formatRatio, testCoverageMetric } from '../../../../lib/coverage';
import {
  AlreadyRunningError,
  attemptedAt,
  run as runPaid,
} from '../../../../lib/paidAction';
import { currentActor } from '../../../../lib/actor';

/** A per-case review flag this screen owns; the backend has no such state. */
type ReviewFlag = 'pending' | 'reviewed';

/** The fields the inline panel edits, held separately from the artifact. */
interface QaDraft {
  title: string;
  lines: string[];
  expected_result: string;
  priority: QATestCase['priority'];
  category: QATestCase['category'];
}

interface DevDraft {
  title: string;
  setup: string[];
  assertions: string[];
  mocks_needed: string[];
}

export default function TestReviewPage() {
  const router = useRouter();
  const params = useParams<{ projectId: string }>();
  const searchParams = useSearchParams();
  const projectId = params?.projectId;
  const requestedFeedbackId = searchParams?.get('feedback') || '';

  const [activeTab, setActiveTab] = useState<'qa' | 'dev' | 'feedback'>(
    requestedFeedbackId ? 'feedback' : 'qa',
  );

  // The suite itself is kept whole, so an edit is a patch onto the
  // artifact the backend returned and an approval names the exact version.
  const [suiteVersion, setSuiteVersion] = useState<TestSuiteVersionDetail | null>(null);
  const [versions, setVersions] = useState<TestSuiteVersionSummary[]>([]);
  const [approved, setApproved] = useState<ApprovedTestSuiteDetail | null>(null);
  const [preflight, setPreflight] = useState<TestGenPreflight | null>(null);
  const [preflightError, setPreflightError] = useState<unknown>(null);
  const [lastRun, setLastRun] = useState<GenerateTestsResponse | null>(null);
  const [flowApproved, setFlowApproved] = useState(false);

  const [reviewFlags, setReviewFlags] = useState<Record<string, ReviewFlag>>({});

  // Source evidence for the whole suite, resolved once through the bounded
  // bulk endpoint. Read-only: opening a panel resolves segments and nothing
  // else — it never touches a case, the suite version or approval.
  const [segments, setSegments] = useState<Record<string, ResolvedSegment>>({});
  const [unresolvedEvidence, setUnresolvedEvidence] = useState<Record<string, string>>({});
  const [evidenceState, setEvidenceState] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
  const [evidenceFor, setEvidenceFor] = useState<string | null>(null);

  const [searchQuery, setSearchQuery] = useState('');
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState<'idle' | 'generating' | 'saving' | 'approving'>('idle');
  const [error, setError] = useState<unknown>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [editingId, setEditingId] = useState<string | null>(null);
  const [qaDraft, setQaDraft] = useState<QaDraft | null>(null);
  const [devDraft, setDevDraft] = useState<DevDraft | null>(null);

  /** Screens a generation request should cover; empty means the whole flow. */
  const [screenSubset, setScreenSubset] = useState<string[]>([]);
  const [showPlan, setShowPlan] = useState(false);
  const [feedbackItems, setFeedbackItems] = useState<FeedbackItemDetail[]>([]);
  const [selectedFeedbackId, setSelectedFeedbackId] = useState<string>('');
  const [feedbackExecExport, setFeedbackExecExport] = useState<Record<string, unknown> | null>(null);

  const submitting = useRef(false);

  const previousAttempt = projectId ? attemptedAt('test_generation', projectId) : null;

  /**
   * Everything this screen needs, in **free reads only**.
   *
   * Nothing here contacts a provider: the preflight endpoint is
   * explicitly documented as reserving nothing, writing nothing and
   * making no call, which is what makes it safe on mount.
   */
  const load = useCallback(async () => {
    if (!projectId) return;
    setLoading(true);
    setError(null);
    try {
      // Read 200-returning version lists first so an empty project never emits 404s.
      const [history, flowVersions] = await Promise.all([
        getTestSuiteVersions(projectId).catch(() => [] as TestSuiteVersionSummary[]),
        getFlowVersions(projectId).catch(() => []),
      ]);
      const [version, approvedSuite, flow] = await Promise.all([
        history.length > 0 ? getCurrentTestSuite(projectId) : Promise.resolve(null),
        history.length > 0 ? getApprovedTestSuite(projectId).catch(() => null) : Promise.resolve(null),
        flowVersions.length > 0 ? getApprovedFlow(projectId).catch(() => null) : Promise.resolve(null),
      ]);
      setSuiteVersion(version);
      setApproved(approvedSuite);
      setVersions(history);
      setFlowApproved(flow !== null);

      // Advisory and free; its failure must not take the screen down.
      listFeedbackLoops(projectId)
        .then((items) => {
          setFeedbackItems(items);
          setSelectedFeedbackId((prev) => {
            if (requestedFeedbackId && items.some((i) => i.feedback_id === requestedFeedbackId)) {
              return requestedFeedbackId;
            }
            if (prev && items.some((i) => i.feedback_id === prev)) return prev;
            return items[0]?.feedback_id || '';
          });
        })
        .catch(() => setFeedbackItems([]));

      if (flow !== null) {
        getTestGenPreflight(projectId)
          .then((plan) => {
            setPreflight(plan);
            setPreflightError(null);
          })
          .catch((err) => {
            setPreflight(null);
            setPreflightError(err);
          });
      } else {
        setPreflight(null);
        setPreflightError(null);
      }

      if (version) {
        const cited = [
          ...version.test_suite.qa.flatMap((tc) => tc.source_refs.map((r) => r.segment_id)),
          ...version.test_suite.developer.flatMap((tc) =>
            tc.source_refs.map((r) => r.segment_id),
          ),
        ];
        setEvidenceState('loading');
        resolveSegmentMap(projectId, cited)
          .then((evidence) => {
            setSegments(evidence.segments);
            setUnresolvedEvidence(evidence.unresolved);
            setEvidenceState('ready');
          })
          .catch(() => setEvidenceState('error'));
      }
    } catch (err) {
      setError(err);
    } finally {
      setLoading(false);
    }
  }, [projectId, requestedFeedbackId]);

  useEffect(() => {
    load();
  }, [load]);

  const suite = suiteVersion?.test_suite ?? null;
  // Memoised so the derived counts below have a stable dependency: a fresh
  // `[]` on every render made each `useMemo` recompute every time.
  const qaCases = useMemo(() => suite?.qa ?? [], [suite]);
  const devCases = useMemo(() => suite?.developer ?? [], [suite]);

  const approvedThisVersion =
    approved != null &&
    suiteVersion != null &&
    approved.version_no === suiteVersion.version_no &&
    approved.approval.action === 'approved';

  const flag = (id: string): ReviewFlag => reviewFlags[id] ?? 'pending';
  const toggleFlag = (id: string) =>
    setReviewFlags((prev) => ({
      ...prev,
      [id]: (prev[id] ?? 'pending') === 'reviewed' ? 'pending' : 'reviewed',
    }));

  // --- filters ----------------------------------------------------------------

  const [typeFilters, setTypeFilters] = useState<Record<string, boolean>>({});
  const [screenFilters, setScreenFilters] = useState<Record<string, boolean>>({});
  const [statusFilters, setStatusFilters] = useState<Record<string, boolean>>({});

  const toggleFilter = (
    setter: React.Dispatch<React.SetStateAction<Record<string, boolean>>>,
    key: string,
  ) => setter((prev) => ({ ...prev, [key]: prev[key] === false ? true : false }));

  const isChecked = (dict: Record<string, boolean>, key: string | undefined) =>
    key ? dict[key] !== false : true;

  const typeCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    if (activeTab === 'qa') {
      // Counted over every applicable category, not only the primary one:
      // a case that is both negative and a boundary case belongs in both.
      for (const testCase of qaCases) {
        for (const category of caseCategories(testCase)) {
          counts[category] = (counts[category] ?? 0) + 1;
        }
      }
    } else {
      for (const testCase of devCases) {
        const key = testCase.framework ?? 'framework not stated';
        counts[key] = (counts[key] ?? 0) + 1;
      }
    }
    return counts;
  }, [activeTab, qaCases, devCases]);

  const screenCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    const list = activeTab === 'qa' ? qaCases : devCases;
    for (const testCase of list) {
      const key = testCase.screen_id ?? 'no screen';
      counts[key] = (counts[key] ?? 0) + 1;
    }
    return counts;
  }, [activeTab, qaCases, devCases]);

  const statusCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    const list = activeTab === 'qa' ? qaCases : devCases;
    for (const testCase of list) {
      const key = flag(testCase.test_id);
      counts[key] = (counts[key] ?? 0) + 1;
    }
    return counts;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeTab, qaCases, devCases, reviewFlags]);

  const needle = searchQuery.trim().toLowerCase();

  const filteredQa = qaCases.filter(
    (tc) =>
      (tc.title.toLowerCase().includes(needle) ||
        tc.test_id.toLowerCase().includes(needle)) &&
      caseCategories(tc).some((category) => isChecked(typeFilters, category)) &&
      isChecked(screenFilters, tc.screen_id) &&
      isChecked(statusFilters, flag(tc.test_id)),
  );

  const filteredDev = devCases.filter(
    (tc) =>
      (tc.title.toLowerCase().includes(needle) ||
        tc.test_id.toLowerCase().includes(needle) ||
        (tc.function_under_test ?? '').toLowerCase().includes(needle)) &&
      isChecked(typeFilters, tc.framework ?? 'framework not stated') &&
      isChecked(statusFilters, flag(tc.test_id)),
  );

  // --- the paid step ----------------------------------------------------------

  /**
   * Generate a suite. **This spends money**: one provider call plus at
   * most one bounded repair, so it is only ever reached from this click.
   *
   * A refused suite is not persisted by the backend and is not shown as
   * generated here either: the error carries the refusal and the screen
   * keeps whatever version was already stored.
   */
  const handleGenerate = async () => {
    if (!projectId || submitting.current) return;
    submitting.current = true;
    setBusy('generating');
    setError(null);
    setNotice(null);
    try {
      const response = await runPaid('test_generation', projectId, () =>
        generateTests(projectId, {
          ...(screenSubset.length > 0 ? { screen_ids: screenSubset } : {}),
        }),
      );
      setLastRun(response);
      if (response.status !== 'succeeded') {
        // The run finished without succeeding. Say so rather than letting
        // the version counts imply a clean generation.
        setNotice(
          `The run finished with status "${response.status}". Read the traceability report below before treating this suite as generated.`,
        );
      }
      await load();
      setShowPlan(false);
    } catch (err) {
      setError(err);
      if (!(err instanceof AlreadyRunningError)) setLastRun(null);
    } finally {
      setBusy('idle');
      submitting.current = false;
    }
  };

  const activeFeedback = useMemo(
    () => feedbackItems.find((item) => item.feedback_id === selectedFeedbackId) || null,
    [feedbackItems, selectedFeedbackId],
  );

  const handleGenerateFromFeedback = async () => {
    if (!projectId || !activeFeedback || submitting.current) return;
    submitting.current = true;
    setBusy('generating');
    setError(null);
    setNotice(null);
    try {
      const response = await runPaid('test_generation', projectId, () =>
        generateFromFeedbackLoop(
          projectId,
          activeFeedback.feedback_id,
          screenSubset.length > 0 ? screenSubset : undefined,
        ),
      );
      setLastRun(response.generation ?? null);
      setFeedbackExecExport(response.execution_export_suite ?? null);
      if (typeof window !== 'undefined') {
        localStorage.setItem(
          `feedback_lineage_${projectId}`,
          JSON.stringify({
            parentRunId: activeFeedback.source_run_id,
            baselineRunId: activeFeedback.baseline_run_id || activeFeedback.source_run_id,
            iterationNo: activeFeedback.next_iteration_no,
            selectionMode: activeFeedback.selection_mode,
          }),
        );
      }
      const nextVerNo =
        response.test_suite_version?.version_no ??
        response.generation?.test_suite_version.version_no;
      const modeNote =
        response.mode === 'direct_feedback_no_flow' ? ' (direct Phase 2 feedback)' : '';
      const imgNote =
        typeof response.attached_images_count === 'number' && response.attached_images_count > 0
          ? `, ${response.attached_images_count} screenshot(s) attached`
          : '';
      setNotice(
        `Generated iteration ${activeFeedback.next_iteration_no} suite${nextVerNo ? ` (v${nextVerNo})` : ''} from run ${activeFeedback.source_run_id} (${activeFeedback.selection_mode}${imgNote})${modeNote}. Download or copy the test cases below.`,
      );
      await load();
      setShowPlan(false);
      // Stay on this tab: the download/copy panel renders right here.
    } catch (err) {
      setError(err);
      if (!(err instanceof AlreadyRunningError)) setLastRun(null);
    } finally {
      setBusy('idle');
      submitting.current = false;
    }
  };

  const handleRerunWithFeedbackLineage = () => {
    if (!projectId || !activeFeedback) return;
    if (typeof window !== 'undefined') {
      localStorage.setItem(
        `feedback_lineage_${projectId}`,
        JSON.stringify({
          parentRunId: activeFeedback.source_run_id,
          baselineRunId: activeFeedback.baseline_run_id || activeFeedback.source_run_id,
          iterationNo: activeFeedback.next_iteration_no,
          selectionMode: activeFeedback.selection_mode,
        }),
      );
    }
    router.push(`/projects/${projectId}/execution-setup`);
  };

  // --- editing ----------------------------------------------------------------

  const startEdit = (id: string) => {
    setEditingId(id);
    if (activeTab === 'qa') {
      const testCase = qaCases.find((c) => c.test_id === id);
      if (!testCase) return;
      setQaDraft({
        title: testCase.title,
        lines: stepsToLines(testCase.steps),
        expected_result: testCase.expected_result,
        priority: testCase.priority,
        category: testCase.category,
      });
      setDevDraft(null);
    } else {
      const testCase = devCases.find((c) => c.test_id === id);
      if (!testCase) return;
      setDevDraft({
        title: testCase.title,
        setup: testCase.setup ?? [],
        assertions: testCase.assertions,
        mocks_needed: testCase.mocks_needed ?? [],
      });
      setQaDraft(null);
    }
  };

  const closeEdit = () => {
    setEditingId(null);
    setQaDraft(null);
    setDevDraft(null);
  };

  /**
   * Persist the edit as a new immutable version. No LLM, no cost.
   *
   * The whole suite is sent, as the backend returned it with only the
   * edited fields changed — `TestSuite` forbids unknown keys *and* the
   * edit path refuses an edit that silently drops source refs the parent
   * version carried, so rebuilding a case from this table's row shape
   * would be refused or would destroy the fields the table does not
   * render.
   */
  const handleSaveEdit = async () => {
    if (!projectId || !suiteVersion || !suite || !editingId || submitting.current) return;
    submitting.current = true;
    setBusy('saving');
    setError(null);
    setNotice(null);
    try {
      let nextSuite = suite;
      if (activeTab === 'qa' && qaDraft) {
        const original = qaCases.find((c) => c.test_id === editingId);
        if (!original) throw new Error(`No QA case ${editingId} in this version.`);
        const steps = linesToSteps(qaDraft.lines, original.steps);
        if (steps.length === 0) {
          throw new Error('A QA case needs at least one step; the contract refuses an empty list.');
        }
        nextSuite = withQaCase(
          suite,
          applyQaEdit(original, {
            title: qaDraft.title,
            steps,
            expected_result: qaDraft.expected_result,
            priority: qaDraft.priority,
            category: qaDraft.category,
          }),
        );
      } else if (activeTab === 'dev' && devDraft) {
        const original = devCases.find((c) => c.test_id === editingId);
        if (!original) throw new Error(`No developer case ${editingId} in this version.`);
        nextSuite = withUnitCase(
          suite,
          applyUnitEdit(original, {
            title: devDraft.title,
            setup: devDraft.setup,
            assertions: devDraft.assertions,
            mocks_needed: devDraft.mocks_needed,
          }),
        );
      } else {
        closeEdit();
        return;
      }

      const saved = await saveTestSuiteEdit(projectId, {
        test_suite: nextSuite,
        base_version_no: suiteVersion.version_no,
        created_by: currentActor(),
      });
      setSuiteVersion(saved);
      setVersions(await getTestSuiteVersions(projectId).catch(() => versions));
      setReviewFlags((prev) => ({ ...prev, [editingId]: 'reviewed' }));
      setNotice(`Saved as test suite v${saved.version_no}.`);
      closeEdit();
    } catch (err) {
      setError(err);
    } finally {
      setBusy('idle');
      submitting.current = false;
    }
  };

  /**
   * Approve one exact version.
   *
   * Approving re-applies the per-screen minimum and the quality gate, so
   * a 422 here is the gate working and its findings are the useful part
   * — they are rendered with their `path` and `test_id`.
   */
  const handleApproveSuite = async () => {
    if (!projectId || !suiteVersion || submitting.current) return;
    submitting.current = true;
    setBusy('approving');
    setError(null);
    setNotice(null);
    try {
      const response = await approveTestSuite(projectId, {
        version_no: suiteVersion.version_no,
        action: 'approved',
        actor: currentActor(),
        comment: 'Reviewed and approved in the test review screen.',
      });
      setApproved(await getApprovedTestSuite(projectId).catch(() => null));
      setNotice(
        `Suite v${response.test_suite_version.version_no} approved against flow v${response.flow_version_no ?? '—'}.`,
      );
    } catch (err) {
      setError(err);
    } finally {
      setBusy('idle');
      submitting.current = false;
    }
  };

  // --- the plan ---------------------------------------------------------------

  const coverage = testCoverageMetric(lastRun?.coverage_scope);
  const spend = describeSpend(lastRun?.budget);
  const currency = preflight?.currency ?? 'INR';
  const subsetSize = screenSubset.length;
  const maxScreens = preflight?.max_screens_per_request ?? 0;
  const subsetTooLarge = subsetSize > 0 && maxScreens > 0 && subsetSize > maxScreens;
  const planBlocked =
    !preflight ||
    (subsetSize === 0 && !preflight.satisfiable) ||
    subsetTooLarge;

  const showFeedbackTab = Boolean(requestedFeedbackId) || activeTab === 'feedback';

  return (
    <div className="flex flex-col bg-white font-sans text-gray-900" style={{ minHeight: 'calc(100vh - 60px)' }}>

      {/* Top Tabs */}
      <div className="flex border-b border-gray-200" style={{ minHeight: '50px' }}>
        <button
          onClick={() => { setActiveTab('qa'); closeEdit(); setSearchQuery(''); }}
          className={`flex-1 flex items-center justify-center font-bold text-sm ${
            activeTab === 'qa'
              ? 'bg-white text-gray-900 border-r border-gray-200'
              : 'bg-[#1a1b26] text-white hover:bg-[#242636]'
          }`}
        >
          Testing — QA test cases ({qaCases.length})
        </button>
        <button
          onClick={() => { setActiveTab('dev'); closeEdit(); setSearchQuery(''); }}
          className={`flex-1 flex items-center justify-center font-bold text-sm ${
            activeTab === 'dev'
              ? 'bg-white text-gray-900 border-x border-gray-200'
              : 'bg-[#1a1b26] text-white hover:bg-[#242636] border-l border-white/10'
          }`}
        >
          Developer — Unit tests ({devCases.length})
        </button>
        {showFeedbackTab && (
          <button
            onClick={() => { setActiveTab('feedback'); closeEdit(); setSearchQuery(''); }}
            className={`flex-1 flex items-center justify-center font-bold text-sm ${
              activeTab === 'feedback'
                ? 'bg-white text-indigo-900 border-l border-gray-200'
                : 'bg-[#1a1b26] text-white hover:bg-[#242636] border-l border-white/10'
            }`}
          >
            Feedback Loop — Phase 2 ({feedbackItems.length})
          </button>
        )}
      </div>

      {/* Main Content Area */}
      <div className="flex flex-1 overflow-hidden">

        {/* Left Sidebar Filters */}
        {activeTab !== 'feedback' && (
        <div className="w-64 flex-shrink-0 bg-gray-50 border-r border-gray-200 overflow-y-auto p-6 space-y-8">

          {Object.keys(typeCounts).length > 0 && (
            <div>
              <h3 className="text-xs font-semibold text-gray-400 uppercase tracking-wider mb-4">
                {activeTab === 'qa' ? 'FILTER BY CATEGORY' : 'FILTER BY FRAMEWORK'}
              </h3>
              <div className="space-y-3">
                {Object.entries(typeCounts).map(([type, count]) => (
                  <label key={type} className="flex items-center cursor-pointer">
                    <input
                      type="checkbox"
                      checked={isChecked(typeFilters, type)}
                      onChange={() => toggleFilter(setTypeFilters, type)}
                      className="mr-3 h-4 w-4 text-blue-600 rounded border-gray-300 focus:ring-blue-500"
                    />
                    <span className="text-sm text-gray-700">
                      {type.replace(/_/g, ' ')} ({count})
                    </span>
                  </label>
                ))}
              </div>
              {activeTab === 'qa' && (
                <p className="text-[11px] text-gray-400 mt-3 leading-snug">
                  Counted over every applicable category. A case can be negative
                  and a boundary case at once, and the contract records both.
                </p>
              )}
            </div>
          )}

          {activeTab === 'qa' && Object.keys(screenCounts).length > 0 && (
            <div>
              <h3 className="text-xs font-semibold text-gray-400 uppercase tracking-wider mb-4">FILTER BY SCREEN</h3>
              <div className="space-y-3">
                {Object.entries(screenCounts).map(([screen, count]) => (
                  <label key={screen} className="flex items-center cursor-pointer">
                    <input
                      type="checkbox"
                      checked={isChecked(screenFilters, screen)}
                      onChange={() => toggleFilter(setScreenFilters, screen)}
                      className="mr-3 h-4 w-4 text-blue-600 rounded border-gray-300 focus:ring-blue-500"
                    />
                    <span className="text-sm text-gray-700">{screen} ({count})</span>
                  </label>
                ))}
              </div>
            </div>
          )}

          {Object.keys(statusCounts).length > 0 && (
            <div>
              <h3 className="text-xs font-semibold text-gray-400 uppercase tracking-wider mb-4">REVIEW STATUS</h3>
              <div className="space-y-3">
                {Object.entries(statusCounts).map(([status, count]) => (
                  <label key={status} className="flex items-center cursor-pointer">
                    <input
                      type="checkbox"
                      checked={isChecked(statusFilters, status)}
                      onChange={() => toggleFilter(setStatusFilters, status)}
                      className="mr-3 h-4 w-4 text-blue-600 rounded border-gray-300 focus:ring-blue-500"
                    />
                    <span className="text-sm text-gray-700 capitalize">{status} ({count})</span>
                  </label>
                ))}
              </div>
              <p className="text-[11px] text-gray-400 mt-3 leading-snug">
                This flag belongs to this screen only. The backend records no
                per-case review state, so it is not persisted.
              </p>
            </div>
          )}
        </div>
        )}

        {/* Right Content Area */}
        <div className="flex-1 flex flex-col bg-white overflow-hidden">
          <div className="flex-1 overflow-y-auto p-8 flex flex-col">

            {/* Header */}
            <div className="flex items-center justify-between mb-6">
              <h1 className="text-2xl font-bold text-gray-900 whitespace-nowrap overflow-hidden text-ellipsis mr-4">
                {activeTab === 'qa'
                  ? `QA test cases — ${qaCases.length}`
                  : activeTab === 'dev'
                    ? `Unit tests — ${devCases.length}`
                    : `Feedback Loop (Phase 2) — ${feedbackItems.length}`}
              </h1>
              <div className="flex space-x-3 shrink-0">
                <div className="relative w-64">
                  <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none">
                    <Search size={16} className="text-gray-400" />
                  </div>
                  <input
                    type="text"
                    placeholder="Search test cases..."
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    className="block w-full pl-10 pr-3 py-2 border border-gray-300 rounded-md text-sm focus:outline-none focus:ring-1 focus:ring-blue-500 focus:border-blue-500"
                  />
                </div>
              </div>
            </div>

            {error != null && (
              <div className="mb-6">
                <ApiErrorPanel
                  error={error}
                  title={busy === 'generating' ? 'Test generation' : 'Test review'}
                  onDismiss={() => setError(null)}
                />
              </div>
            )}

            {notice && (
              <div className="mb-6 rounded-md border border-blue-200 bg-blue-50 px-4 py-3 text-sm text-blue-900">
                {notice}
              </div>
            )}

            {/* --- Generated suite: download / copy, no approval needed --- */}
            {!loading && suite && (suite.qa.length > 0 || suite.developer.length > 0) && (
              <TestSuiteDownloadPanel
                suite={suite}
                versionNo={suiteVersion?.version_no}
                projectId={projectId}
                executionExport={
                  activeTab === 'feedback'
                    ? (feedbackExecExport ?? activeFeedback?.generated_execution_export ?? null)
                    : null
                }
                defaultFormat={
                  activeTab === 'feedback' &&
                  Boolean(feedbackExecExport ?? activeFeedback?.generated_execution_export)
                    ? 'json'
                    : 'markdown'
                }
              />
            )}

            {/* --- Dedicated Phase 2 Feedback Loop Tab Content --- */}
            {!loading && activeTab === 'feedback' && feedbackItems.length === 0 && (
              <div className="mb-6 rounded-lg border border-gray-200 bg-gray-50 p-6 text-sm text-gray-700 space-y-2">
                <div className="font-bold text-gray-900">No Phase 2 feedback bundles uploaded yet</div>
                <p className="text-xs text-gray-600">
                  Run tests in Execution, open <strong>Developer Report</strong>, choose{' '}
                  <strong>Failed</strong>, <strong>Passed</strong>, or <strong>Both</strong>, and click{' '}
                  <strong>Send to Phase 1 Test Generation</strong>.
                </p>
                <button
                  type="button"
                  onClick={() => router.push(`/projects/${projectId}/report`)}
                  className="mt-2 rounded-lg bg-indigo-700 hover:bg-indigo-800 px-4 py-2 text-xs font-semibold text-white"
                >
                  Open Developer Report
                </button>
              </div>
            )}

            {/* --- Uploaded Execution Feedback Loop Context --- */}
            {!loading && activeTab === 'feedback' && feedbackItems.length > 0 && activeFeedback && (
              <div className="mb-6 rounded-lg border border-indigo-200 bg-indigo-50/60 p-5 space-y-3">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h2 className="text-sm font-bold text-indigo-950">
                      Execution Feedback Loop Context
                    </h2>
                    <p className="text-xs text-indigo-900/80 mt-0.5">
                      Uploaded from run <code className="font-mono">{activeFeedback.source_run_id}</code> ·
                      selection <strong>{activeFeedback.selection_mode}</strong> · iteration{' '}
                      {activeFeedback.iteration_no} → {activeFeedback.next_iteration_no} · status{' '}
                      <strong>{activeFeedback.status}</strong>
                    </p>
                  </div>
                  {feedbackItems.length > 1 && (
                    <select
                      aria-label="Select uploaded feedback run"
                      value={selectedFeedbackId}
                      onChange={(e) => setSelectedFeedbackId(e.target.value)}
                      className="rounded-md border border-indigo-200 bg-white px-2.5 py-1.5 text-xs font-mono text-indigo-900"
                    >
                      {feedbackItems.map((item) => (
                        <option key={item.feedback_id} value={item.feedback_id}>
                          {item.source_run_id} ({item.selection_mode}, iter {item.iteration_no})
                        </option>
                      ))}
                    </select>
                  )}
                </div>

                <div className="flex flex-wrap gap-2 text-[11px] font-mono">
                  <span className="px-2 py-0.5 rounded bg-white border border-indigo-200 text-indigo-900">
                    PW selected: {String(activeFeedback.counts.playwright_selected ?? 0)}
                  </span>
                  <span className="px-2 py-0.5 rounded bg-white border border-indigo-200 text-indigo-900">
                    API selected: {String(activeFeedback.counts.api_selected ?? 0)}
                  </span>
                  <span className="px-2 py-0.5 rounded bg-white border border-indigo-200 text-indigo-900">
                    k6: {String(activeFeedback.counts.k6_status ?? 'not_run')}
                  </span>
                  <span className="px-2 py-0.5 rounded bg-white border border-indigo-200 text-indigo-900">
                    Security findings: {String(activeFeedback.counts.security_findings_count ?? 0)}
                  </span>
                  <span className="px-2 py-0.5 rounded bg-white border border-indigo-200 text-indigo-900">
                    Screenshots: {String(activeFeedback.counts.screenshot_count ?? 0)}
                  </span>
                </div>

                {Array.isArray(activeFeedback.bundle.screenshots) &&
                  activeFeedback.bundle.screenshots.length > 0 && (
                    <div className="flex flex-wrap gap-2 pt-1">
                      {activeFeedback.bundle.screenshots.map((shot, idx) => (
                        <a
                          key={idx}
                          href={shot.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="block w-20 h-12 rounded border border-indigo-200 overflow-hidden bg-white hover:border-indigo-500"
                          title={`${shot.test_id}${shot.label ? ` — ${shot.label}` : ''}`}
                        >
                          <img
                            src={shot.url}
                            alt={`Feedback evidence ${shot.test_id}`}
                            className="w-full h-full object-cover"
                          />
                        </a>
                      ))}
                    </div>
                  )}

                {Array.isArray(activeFeedback.bundle.playwright_cases) &&
                  activeFeedback.bundle.playwright_cases.length > 0 && (
                    <details className="rounded-md border border-indigo-200 bg-white/80 p-3">
                      <summary className="cursor-pointer text-xs font-semibold text-indigo-950">
                        Included existing test cases &amp; failure details ({activeFeedback.bundle.playwright_cases.length})
                      </summary>
                      <ul className="mt-2 space-y-2 max-h-60 overflow-y-auto pr-1 text-[11px]">
                        {activeFeedback.bundle.playwright_cases.map((tc, idx) => {
                          const rec = tc as Record<string, unknown>;
                          const tid = String(rec.test_id ?? `#${idx + 1}`);
                          const name = String(rec.name ?? tid);
                          const st = String(rec.status ?? 'unknown');
                          const err = rec.error ? String(rec.error) : '';
                          const orig = rec.original_case as Record<string, unknown> | undefined;
                          const origSteps = Array.isArray(orig?.steps) ? orig.steps.length : 0;
                          return (
                            <li
                              key={`${tid}-${idx}`}
                              className="rounded border border-indigo-100 bg-indigo-50/30 px-2.5 py-1.5"
                            >
                              <div className="flex flex-wrap items-center gap-2">
                                <span className="font-mono font-semibold text-indigo-950">{tid}</span>
                                <span
                                  className={`px-1.5 py-0.5 rounded font-mono text-[10px] ${
                                    st === 'passed'
                                      ? 'bg-emerald-100 text-emerald-800'
                                      : 'bg-red-100 text-red-800'
                                  }`}
                                >
                                  {st}
                                </span>
                                <span className="text-gray-800">{name}</span>
                                {origSteps > 0 && (
                                  <span className="text-gray-500 font-mono">({origSteps} original step(s))</span>
                                )}
                              </div>
                              {err && (
                                <p className="mt-1 text-red-700 font-mono break-words">{err}</p>
                              )}
                            </li>
                          );
                        })}
                      </ul>
                    </details>
                  )}

                {activeFeedback.notes && (
                  <p className="text-xs text-indigo-900 italic">Notes: {activeFeedback.notes}</p>
                )}

                <div className="flex flex-wrap items-center gap-3 pt-1">
                  <button
                    type="button"
                    disabled={busy !== 'idle'}
                    onClick={handleGenerateFromFeedback}
                    className={`rounded-lg px-4 py-2 text-xs font-semibold ${
                      busy === 'idle'
                        ? 'bg-indigo-700 hover:bg-indigo-800 text-white cursor-pointer'
                        : 'bg-gray-200 text-gray-500 cursor-not-allowed'
                    }`}
                  >
                    {busy === 'generating'
                      ? 'Generating next iteration...'
                      : `Generate iteration ${activeFeedback.next_iteration_no} tests`}
                  </button>
                  <button
                    type="button"
                    onClick={handleRerunWithFeedbackLineage}
                    className="rounded-lg border border-indigo-300 bg-white hover:bg-indigo-100/60 px-3.5 py-2 text-xs font-semibold text-indigo-900"
                  >
                    Carry lineage to Execution Setup
                  </button>
                  {activeFeedback.generated_version_no && (
                    <span className="text-xs text-emerald-800 font-semibold">
                      Linked suite: v{activeFeedback.generated_version_no}
                    </span>
                  )}
                </div>
                {!flowApproved && (
                  <p className="text-[11px] text-indigo-900/80">
                    No approved flow is needed for Phase 2 feedback loop — this generates directly from the selected execution test cases ({activeFeedback.selection_mode}), errors, attached screenshots, and any uploaded project documents.
                  </p>
                )}
              </div>
            )}

            {/* --- The plan: free preflight, shown for flow-based generation tabs --- */}
            {!loading && activeTab !== 'feedback' && flowApproved && (
              <div className="mb-8 rounded-lg border border-gray-200 bg-gray-50 p-5">
                <div className="flex items-start justify-between gap-4 mb-3">
                  <div>
                    <h2 className="text-sm font-bold text-gray-900">
                      Generation plan — preflight
                    </h2>
                    <p className="text-xs text-gray-500 mt-1 max-w-2xl">
                      Read from <code>GET /tests/preflight</code>: no provider call,
                      nothing reserved, nothing written. The limits below are the
                      backend&rsquo;s own configuration, not assumptions.
                    </p>
                  </div>
                  <button
                    onClick={() => setShowPlan(!showPlan)}
                    className="text-xs font-medium text-blue-600 hover:underline whitespace-nowrap"
                  >
                    {showPlan ? 'Hide details' : 'Show details'}
                  </button>
                </div>

                {preflightError != null && (
                  <ApiErrorPanel error={preflightError} title="Preflight" />
                )}

                {!preflight && preflightError == null && (
                  <p className="text-xs text-amber-700">
                    {flowApproved
                      ? 'Preflight is unavailable for this project.'
                      : 'No approved flow yet. Test generation reads the flow a human approved, so approve one in flow review first.'}
                  </p>
                )}

                {preflight && (
                  <>
                    <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-3">
                      <div>
                        <div className="text-lg font-bold text-gray-900">
                          {preflight.screen_count}
                        </div>
                        <div className="text-[11px] text-gray-500 uppercase tracking-wide">
                          screens in approved flow v{preflight.flow_version_no}
                        </div>
                      </div>
                      <div>
                        <div className="text-lg font-bold text-gray-900">
                          {preflight.max_screens_per_request}
                        </div>
                        <div className="text-[11px] text-gray-500 uppercase tracking-wide">
                          max screens per request
                        </div>
                      </div>
                      <div>
                        <div className="text-lg font-bold text-gray-900">
                          {preflight.required_total_cases} / {preflight.max_total_cases}
                        </div>
                        <div className="text-[11px] text-gray-500 uppercase tracking-wide">
                          cases required / allowed
                        </div>
                      </div>
                      <div>
                        <div
                          className={`text-lg font-bold ${preflight.fits_budget ? 'text-gray-900' : 'text-amber-700'}`}
                        >
                          {formatMoney(preflight.estimated_cost, currency)}
                        </div>
                        <div className="text-[11px] text-gray-500 uppercase tracking-wide">
                          worst case, {preflight.planned_calls} call(s)
                        </div>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center gap-2 mb-2">
                      <span
                        className={`badge ${preflight.satisfiable ? 'badge-success' : 'badge-error'}`}
                      >
                        whole-flow request {preflight.satisfiable ? 'accepted' : 'would be refused'}
                      </span>
                      <span
                        className={`badge ${preflight.fits_budget ? 'badge-success' : 'badge-warning'}`}
                      >
                        advisory balance {formatMoney(preflight.budget_remaining, currency)}
                        {preflight.fits_budget ? ' covers the plan' : ' does not cover the plan'}
                      </span>
                      <span className="badge badge-neutral">
                        {preflight.cited_segment_count} segments cited by the flow
                      </span>
                      {(preflight.directive_segment_count ?? 0) > 0 && (
                        <span className="badge badge-info">
                          + {preflight.directive_segment_count} test-generation directive(s)
                        </span>
                      )}
                    </div>

                    <p className="text-[11px] text-gray-500 leading-snug">
                      {preflight.cost_basis}
                    </p>

                    {!preflight.satisfiable && (
                      <div className="mt-3 rounded-md border border-red-200 bg-red-50 px-4 py-3">
                        <div className="text-sm font-semibold text-red-800">
                          A whole-flow request is not feasible for this flow.
                        </div>
                        <p className="text-xs text-red-700 mt-1">
                          It would be refused before running: the case limits
                          and the response ceiling together allow{' '}
                          {preflight.max_screens_per_request} screen(s) per request,
                          and this flow has {preflight.screen_count}. Pick a subset
                          below — nothing is chosen on your behalf.
                        </p>
                      </div>
                    )}

                    {subsetTooLarge && (
                      <div className="mt-3 rounded-md border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-700">
                        {subsetSize} screens selected, but one request can cover at
                        most {maxScreens}. This would be refused before
                        running.
                      </div>
                    )}

                    {showPlan && (
                      <div className="mt-4 space-y-4">
                        {/* Screen subset — only ever an explicit choice. */}
                        {(preflight.screen_ids?.length ?? 0) > 0 && (
                          <div>
                            <div className="text-xs font-semibold text-gray-600 uppercase tracking-wide mb-2">
                              Cover only these screens (optional)
                            </div>
                            <div className="flex flex-wrap gap-2">
                              {preflight.screen_ids?.map((screenId) => {
                                const selected = screenSubset.includes(screenId);
                                return (
                                  <button
                                    key={screenId}
                                    type="button"
                                    onClick={() =>
                                      setScreenSubset((prev) =>
                                        prev.includes(screenId)
                                          ? prev.filter((s) => s !== screenId)
                                          : [...prev, screenId],
                                      )
                                    }
                                    className={`px-2.5 py-1 rounded-md text-xs font-medium border transition-colors ${
                                      selected
                                        ? 'bg-blue-600 text-white border-blue-600'
                                        : 'bg-white text-gray-700 border-gray-300 hover:bg-gray-50'
                                    }`}
                                  >
                                    {screenId}
                                  </button>
                                );
                              })}
                            </div>
                            <p className="text-[11px] text-gray-500 mt-2">
                              {subsetSize === 0
                                ? 'Nothing selected: the request covers the whole approved flow.'
                                : `${subsetSize} screen(s) selected. The stored version records what it covers, so a partial suite cannot be read as covering everything.`}
                              {subsetSize > 0 && (
                                <>
                                  {' '}
                                  <button
                                    type="button"
                                    className="text-blue-600 hover:underline"
                                    onClick={() => setScreenSubset([])}
                                  >
                                    Clear
                                  </button>
                                </>
                              )}
                            </p>
                          </div>
                        )}

                        {(preflight.suggested_screen_subsets?.length ?? 0) > 0 && (
                          <div>
                            <div className="text-xs font-semibold text-gray-600 uppercase tracking-wide mb-2">
                              Suggested partition — each of these would be accepted
                            </div>
                            <div className="space-y-2">
                              {preflight.suggested_screen_subsets?.map((subset, i) => (
                                <div key={i} className="flex items-center gap-2 flex-wrap">
                                  <button
                                    type="button"
                                    onClick={() => setScreenSubset(subset)}
                                    className="px-2.5 py-1 rounded-md text-xs font-medium border border-gray-300 bg-white hover:bg-gray-50"
                                  >
                                    Use request {i + 1} ({subset.length} screens)
                                  </button>
                                  <span className="text-[11px] text-gray-500">
                                    {subset.join(', ')}
                                  </span>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}

                        {Object.keys(preflight.output_token_ceilings ?? {}).length > 0 && (
                          <div>
                            <div className="text-xs font-semibold text-gray-600 uppercase tracking-wide mb-2">
                              Output token ceiling per planned call
                            </div>
                            <div className="flex flex-wrap gap-2">
                              {Object.entries(preflight.output_token_ceilings ?? {}).map(
                                ([purpose, ceiling]) => (
                                  <span key={purpose} className="badge badge-neutral">
                                    {purpose.replace(/_/g, ' ')}: {ceiling}
                                  </span>
                                ),
                              )}
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </>
                )}
              </div>
            )}

            {/* --- What the last run reported --- */}
            {lastRun && (
              <div className="mb-8 space-y-4">
                <div className="rounded-lg border border-gray-200 p-5">
                  <div className="flex items-center gap-2 mb-3 flex-wrap">
                    <h2 className="text-sm font-bold text-gray-900">
                      Last generation run
                    </h2>
                    <span
                      className={`badge ${lastRun.status === 'succeeded' ? 'badge-success' : 'badge-error'}`}
                    >
                      {lastRun.status}
                    </span>
                    <span className="badge badge-neutral">
                      against approved flow v{lastRun.flow_version_no}
                    </span>
                    {lastRun.coverage_scope && (
                      <span
                        className={`badge ${lastRun.coverage_scope.partial ? 'badge-warning' : 'badge-success'}`}
                      >
                        {lastRun.coverage_scope.kind.replace(/_/g, ' ')}
                        {lastRun.coverage_scope.partial ? ' — partial' : ''}
                      </span>
                    )}
                  </div>

                  {lastRun.source_coverage && (
                    <div className="mb-3">
                      <div className="text-sm font-semibold text-gray-900">
                        {formatRatio(lastRun.source_coverage.segment_coverage)} of the
                        documented behaviour is tested
                        {lastRun.source_coverage.meets_policy === false && (
                          <span className="badge badge-warning ml-2">
                            below target
                          </span>
                        )}
                      </div>
                      <div className="text-xs text-gray-600">
                        {lastRun.source_coverage.covered_segments} of{' '}
                        {lastRun.source_coverage.eligible_segments} behaviour-bearing
                        source segments are cited by a validated test
                        {typeof lastRun.source_coverage.rule_coverage === 'number' && (
                          <> · business rules {formatRatio(lastRun.source_coverage.rule_coverage)}</>
                        )}
                      </div>
                      {lastRun.source_coverage.uncovered_segment_ids.length > 0 && (
                        <div className="mt-2 flex flex-wrap gap-1">
                          <span className="text-xs text-gray-600 mr-1">
                            Documented behaviour with no test yet:
                          </span>
                          {lastRun.source_coverage.uncovered_segment_ids
                            .slice(0, 12)
                            .map((id) => (
                              <code key={id} className="source-tag">{id}</code>
                            ))}
                        </div>
                      )}
                      {(lastRun.source_coverage.not_testable_segment_ids?.length ?? 0) > 0 && (
                        <div className="text-xs text-gray-500 mt-1">
                          {lastRun.source_coverage.not_testable_segment_ids?.length} more
                          cannot be tested without environment information the source
                          does not provide.
                        </div>
                      )}
                      {(lastRun.source_coverage.review_segments ?? 0) > 0 && (
                        <div className="text-xs text-gray-500 mt-1">
                          {lastRun.source_coverage.review_segments} segments could not be
                          classified and need a human read before they count either way.
                        </div>
                      )}
                    </div>
                  )}

                  {coverage && (
                    <div className="mb-3">
                      <div className="text-sm font-semibold text-gray-900">
                        {formatRatio(coverage.ratio)} — {coverage.label}
                      </div>
                      <div className="text-xs text-gray-600">{coverage.detail}</div>
                      <div className="text-xs text-gray-500 mt-1">{coverage.meaning}</div>
                      {(lastRun.coverage_scope?.uncovered_screen_ids?.length ?? 0) > 0 && (
                        <div className="mt-2 flex flex-wrap gap-1">
                          <span className="text-xs text-gray-600 mr-1">
                            Screens still without tests:
                          </span>
                          {lastRun.coverage_scope?.uncovered_screen_ids?.map((id) => (
                            <code key={id} className="source-tag">{id}</code>
                          ))}
                        </div>
                      )}
                    </div>
                  )}

                  <TraceabilityPanel report={lastRun.traceability} />

                  {(lastRun.quality_warnings?.length ?? 0) > 0 && (
                    <div className="mt-4">
                      <div className="text-xs font-semibold text-amber-800 uppercase tracking-wide mb-2">
                        {lastRun.quality_warnings?.length} non-blocking quality
                        finding(s) — real signals the gate could not prove
                      </div>
                      <table className="data-table data-table-compact">
                        <thead>
                          <tr>
                            <th>Case</th>
                            <th>Where</th>
                            <th>Kind</th>
                            <th>Detail</th>
                          </tr>
                        </thead>
                        <tbody>
                          {lastRun.quality_warnings?.map((warning, i) => (
                            <tr key={`${warning.test_id}-${warning.kind}-${i}`}>
                              <td><code className="text-xs">{warning.test_id}</code></td>
                              <td><code className="text-xs">{warning.path}</code></td>
                              <td><span className="badge badge-warning">{warning.kind}</span></td>
                              <td>{warning.detail}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}

                  <p className="text-xs text-gray-500 mt-3">
                    Run {lastRun.processing_run_id} — {lastRun.llm.provider}/
                    {lastRun.llm.model}, {lastRun.llm.tokens.input_tokens} in /{' '}
                    {lastRun.llm.tokens.output_tokens} out
                    {lastRun.llm.latency_ms !== null && `, ${lastRun.llm.latency_ms} ms`}
                  </p>
                </div>

                {spend && (
                  <div className="rounded-lg border border-gray-200 p-5">
                    <h2 className="text-sm font-bold text-gray-900 mb-3">
                      What this run cost
                    </h2>
                    <div className="spend-grid">
                      {spend.rows.map((row) => (
                        <div key={row.label} className="spend-row">
                          <span className="spend-row-label">{row.label}</span>
                          <span className="spend-row-value">{row.value}</span>
                        </div>
                      ))}
                    </div>
                    <p className="spend-basis">{spend.basis}</p>
                  </div>
                )}
              </div>
            )}

            {/* Table */}
            {activeTab !== 'feedback' && (
            <div className="w-full mb-6 border-t border-gray-200">
              <table className="w-full text-sm text-left">
                {activeTab === 'qa' ? (
                  <thead>
                    <tr className="border-b border-gray-200">
                      <th className="py-4 px-2 font-medium text-gray-500 uppercase text-xs w-24">ID</th>
                      <th className="py-4 px-2 font-medium text-gray-500 uppercase text-xs">Test case</th>
                      <th className="py-4 px-2 font-medium text-gray-500 uppercase text-xs w-40">Categories</th>
                      <th className="py-4 px-2 font-medium text-gray-500 uppercase text-xs w-32">Screen</th>
                      <th className="py-4 px-2 font-medium text-gray-500 uppercase text-xs w-20">Priority</th>
                      <th className="py-4 px-2 font-medium text-gray-500 uppercase text-xs w-28">Source</th>
                      <th className="py-4 px-2 font-medium text-gray-500 uppercase text-xs w-16 text-center">Review</th>
                      <th className="py-4 px-2 font-medium text-gray-500 uppercase text-xs w-20 text-right"></th>
                    </tr>
                  </thead>
                ) : (
                  <thead>
                    <tr className="border-b border-gray-200">
                      <th className="py-4 px-2 font-medium text-gray-500 uppercase text-xs w-24">ID</th>
                      <th className="py-4 px-2 font-medium text-gray-500 uppercase text-xs">Under test</th>
                      <th className="py-4 px-2 font-medium text-gray-500 uppercase text-xs w-28">Framework</th>
                      <th className="py-4 px-2 font-medium text-gray-500 uppercase text-xs w-32">Grounding</th>
                      <th className="py-4 px-2 font-medium text-gray-500 uppercase text-xs w-28">Source</th>
                      <th className="py-4 px-2 font-medium text-gray-500 uppercase text-xs w-16 text-center">Review</th>
                      <th className="py-4 px-2 font-medium text-gray-500 uppercase text-xs w-20 text-right"></th>
                    </tr>
                  </thead>
                )}

                <tbody>
                  {activeTab === 'qa'
                    ? filteredQa.map((tc) => {
                        const isEditing = editingId === tc.test_id;
                        const categories = caseCategories(tc);
                        const support = behaviorSupportLabel(tc);
                        const citedIds = [...new Set(tc.source_refs.map((r) => r.segment_id))];
                        return (
                          <React.Fragment key={tc.test_id}>
                            <tr className={`border-b border-gray-100 hover:bg-gray-50 transition-colors ${isEditing ? 'bg-blue-50/30' : ''}`}>
                              <td className="py-4 px-2 text-gray-400 font-medium">{tc.test_id}</td>
                              <td className={`py-4 px-2 text-gray-900 ${isEditing ? 'font-bold' : ''}`}>
                                {tc.title}
                                {tc.objective && (
                                  <div className="text-xs text-gray-500 mt-0.5">{tc.objective}</div>
                                )}
                                <div className="flex flex-wrap gap-1 mt-1">
                                  {support && (
                                    <span className={`badge badge-${support.tone === 'neutral' ? 'neutral' : support.tone}`}>
                                      {support.label}
                                    </span>
                                  )}
                                  {tc.test_level && (
                                    <span className="badge badge-neutral">{tc.test_level}</span>
                                  )}
                                  {tc.application_area && (
                                    <span className="badge badge-neutral">{tc.application_area}</span>
                                  )}
                                  {tc.requirement_reference && (
                                    <span className="badge badge-info" title="Requirement the source names">
                                      {tc.requirement_reference}
                                    </span>
                                  )}
                                  {tc.status && tc.status !== 'NOT_RUN' && (
                                    <span className="badge badge-warning" title="Written by something that watched this run">
                                      {tc.status}
                                    </span>
                                  )}
                                </div>
                              </td>
                              <td className="py-4 px-2">
                                <div className="flex flex-wrap gap-1">
                                  {categories.map((category, i) => (
                                    <span
                                      key={category}
                                      className={`border px-2 py-0.5 rounded-md text-xs font-medium inline-block ${
                                        i === 0
                                          ? 'border-gray-300 text-gray-700 bg-gray-50'
                                          : 'border-gray-200 text-gray-500 bg-white'
                                      }`}
                                      title={i === 0 ? 'Primary category' : 'Also applies'}
                                    >
                                      {category.replace(/_/g, ' ')}
                                    </span>
                                  ))}
                                </div>
                              </td>
                              <td className="py-4 px-2 text-gray-600">{tc.screen_id}</td>
                              <td className="py-4 px-2 text-gray-600 capitalize">{tc.priority}</td>
                              <td className="py-4 px-2">
                                {tc.source_refs.length === 0 ? (
                                  <span className="text-gray-400">none</span>
                                ) : (
                                  <button
                                    type="button"
                                    onClick={() =>
                                      setEvidenceFor(evidenceFor === tc.test_id ? null : tc.test_id)
                                    }
                                    className="text-blue-600 hover:underline cursor-pointer text-left text-xs"
                                    title="Show the source evidence for this test case"
                                    aria-expanded={evidenceFor === tc.test_id}
                                  >
                                    {citedIds.length} segment{citedIds.length === 1 ? '' : 's'}
                                  </button>
                                )}
                              </td>
                              <td className="py-4 px-2 text-center text-gray-400">
                                <button
                                  onClick={() => toggleFlag(tc.test_id)}
                                  className={`p-1.5 rounded-md hover:bg-gray-200 transition-colors mx-auto flex items-center justify-center ${flag(tc.test_id) === 'reviewed' ? 'text-green-600' : 'text-gray-400 hover:text-gray-700'}`}
                                  title={`Click to mark as ${flag(tc.test_id) === 'reviewed' ? 'pending' : 'reviewed'}`}
                                >
                                  {flag(tc.test_id) === 'reviewed' ? <Check size={18} /> : <PenTool size={16} />}
                                </button>
                              </td>
                              <td className="py-4 px-2 text-right">
                                {isEditing ? (
                                  <button
                                    type="button"
                                    className="font-semibold text-blue-600 cursor-pointer text-sm"
                                    onClick={closeEdit}
                                    aria-expanded={true}
                                    aria-label={`Close the editor for ${tc.test_id}`}
                                  >
                                    Editing
                                  </button>
                                ) : (
                                  <button
                                    type="button"
                                    className="cursor-pointer text-gray-400 hover:text-blue-600 text-sm font-medium transition-colors underline"
                                    onClick={() => startEdit(tc.test_id)}
                                    aria-expanded={false}
                                    aria-label={`Edit ${tc.test_id}`}
                                  >
                                    Edit
                                  </button>
                                )}
                              </td>
                            </tr>

                            {evidenceFor === tc.test_id && (
                              <tr className="bg-gray-50/60 border-b border-gray-100">
                                <td colSpan={8} className="px-2 py-3">
                                  {evidenceState === 'loading' && (
                                    <span className="text-xs text-gray-500">
                                      Loading source evidence&hellip;
                                    </span>
                                  )}
                                  {evidenceState === 'error' && (
                                    <span className="text-xs text-amber-700">
                                      Source evidence could not be loaded. The test cases
                                      above are unaffected.
                                    </span>
                                  )}
                                  {evidenceState !== 'loading' && evidenceState !== 'error' && (
                                    <>
                                      <p className="text-xs text-gray-500 mb-2">
                                        Evidence cited by this test case. The suite as a
                                        whole was generated from one approved flow version;
                                        the citations below are this case&rsquo;s own.
                                      </p>
                                      <SourceTrace
                                        sourceRefs={tc.source_refs}
                                        segments={segments}
                                        unresolved={unresolvedEvidence}
                                      />
                                    </>
                                  )}
                                </td>
                              </tr>
                            )}

                            {isEditing && qaDraft && (
                              <tr className="bg-gray-50 border-b border-gray-200">
                                <td colSpan={8} className="p-0">
                                  <div className="p-6">
                                    <h2 className="text-lg font-bold text-gray-900 mb-1">
                                      Inline edit — {tc.test_id}
                                    </h2>
                                    <p className="text-xs text-gray-500 mb-4 max-w-3xl">
                                      Saving submits the whole suite as a new immutable
                                      version. Every field this panel does not show —
                                      assertions, risk, test data, tags, source
                                      references — is carried through unchanged, because
                                      the edit path refuses a suite that silently drops
                                      them.
                                    </p>
                                    <div className="border border-gray-200 rounded-lg p-6 bg-white flex flex-col lg:flex-row gap-8 shadow-sm">
                                      <div className="flex-1 space-y-4">
                                        <div>
                                          <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-2">TITLE</h4>
                                          <input
                                            type="text"
                                            value={qaDraft.title}
                                            onChange={(e) => setQaDraft({ ...qaDraft, title: e.target.value })}
                                            className="w-full border border-gray-300 rounded-md p-2.5 text-sm focus:outline-none focus:ring-1 focus:ring-blue-500 focus:border-blue-500"
                                          />
                                        </div>
                                        <div>
                                          <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-2">STEPS</h4>
                                          <div className="space-y-3">
                                            {qaDraft.lines.map((line, i) => {
                                              const original = tc.steps[i];
                                              return (
                                                <div key={i}>
                                                  <div className="flex items-center gap-2">
                                                    <span className="text-xs text-gray-400 w-5 text-right">{i + 1}.</span>
                                                    <input
                                                      type="text"
                                                      value={line}
                                                      onChange={(e) => {
                                                        const lines = [...qaDraft.lines];
                                                        lines[i] = e.target.value;
                                                        setQaDraft({ ...qaDraft, lines });
                                                      }}
                                                      className="flex-1 border border-gray-300 rounded-md p-2.5 text-sm focus:outline-none focus:ring-1 focus:ring-blue-500 focus:border-blue-500"
                                                    />
                                                    <button
                                                      type="button"
                                                      className="text-gray-400 hover:text-red-600 text-xs"
                                                      onClick={() =>
                                                        setQaDraft({
                                                          ...qaDraft,
                                                          lines: qaDraft.lines.filter((_, j) => j !== i),
                                                        })
                                                      }
                                                      title="Remove this step"
                                                    >
                                                      Remove
                                                    </button>
                                                  </div>
                                                  {(original?.target || original?.test_data) && (
                                                    <div className="text-[11px] text-gray-500 ml-7 mt-1">
                                                      {original.target && <>target: <code>{original.target}</code> </>}
                                                      {original.test_data && <>input: <code>{original.test_data}</code></>}
                                                      {' '}— preserved; this panel edits the action text only
                                                    </div>
                                                  )}
                                                </div>
                                              );
                                            })}
                                          </div>
                                          <button
                                            type="button"
                                            className="text-sm text-blue-600 hover:text-blue-700 font-medium mt-3"
                                            onClick={() => setQaDraft({ ...qaDraft, lines: [...qaDraft.lines, ''] })}
                                          >
                                            + Add step
                                          </button>
                                        </div>
                                      </div>

                                      <div className="w-full lg:w-96 flex flex-col justify-between">
                                        <div>
                                          <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-2">EXPECTED RESULT</h4>
                                          <textarea
                                            value={qaDraft.expected_result}
                                            onChange={(e) => setQaDraft({ ...qaDraft, expected_result: e.target.value })}
                                            className="w-full border border-gray-300 rounded-md p-2.5 text-sm h-24 resize-none focus:outline-none focus:ring-1 focus:ring-blue-500 focus:border-blue-500"
                                          />
                                          {expectedOutcomes(tc).length > 1 && (
                                            <p className="text-[11px] text-gray-500 mt-1">
                                              This case records{' '}
                                              {expectedOutcomes(tc).length} outcomes. This
                                              field is the first, which the contract
                                              requires to match <code>expected_result</code>;
                                              the rest are preserved.
                                            </p>
                                          )}

                                          <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mt-5 mb-2">PRIMARY CATEGORY</h4>
                                          <select
                                            value={qaDraft.category}
                                            onChange={(e) =>
                                              setQaDraft({
                                                ...qaDraft,
                                                category: e.target.value as QATestCase['category'],
                                              })
                                            }
                                            className="w-full border border-gray-300 rounded-md p-2.5 text-sm bg-white"
                                          >
                                            {QA_TEST_CATEGORIES.map((category) => (
                                              <option key={category} value={category}>
                                                {category.replace(/_/g, ' ')}
                                              </option>
                                            ))}
                                          </select>

                                          <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mt-5 mb-2">PRIORITY</h4>
                                          <div className="flex items-center gap-4 text-sm text-gray-700 flex-wrap">
                                            {PRIORITIES.map((priority) => (
                                              <label key={priority} className="flex items-center cursor-pointer capitalize">
                                                <input
                                                  type="radio"
                                                  name={`priority-${tc.test_id}`}
                                                  checked={qaDraft.priority === priority}
                                                  onChange={() => setQaDraft({ ...qaDraft, priority })}
                                                  className="mr-2 text-blue-600 focus:ring-blue-500"
                                                />
                                                {priority}
                                              </label>
                                            ))}
                                          </div>

                                          {(tc.assertions?.length ?? 0) > 0 && (
                                            <div className="mt-5">
                                              <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-2">
                                                ASSERTIONS ({tc.assertions?.length}) — read-only here
                                              </h4>
                                              <ul className="text-xs text-gray-600 space-y-1 list-disc ml-4">
                                                {tc.assertions?.map((assertion, i) => (
                                                  <li key={i}>
                                                    {assertion.assertion}{' '}
                                                    <span className="text-gray-400">
                                                      ({assertion.verification_method})
                                                    </span>
                                                  </li>
                                                ))}
                                              </ul>
                                            </div>
                                          )}
                                        </div>

                                        <div className="flex justify-end space-x-3 mt-8">
                                          <button onClick={closeEdit} className="px-4 py-2 border border-gray-300 rounded-md font-medium text-sm text-gray-700 hover:bg-gray-50 bg-white transition-colors">
                                            Cancel
                                          </button>
                                          <button
                                            onClick={handleSaveEdit}
                                            disabled={busy !== 'idle'}
                                            className="px-4 py-2 bg-blue-600 rounded-md text-white font-medium text-sm hover:bg-blue-700 disabled:opacity-60 transition-colors"
                                          >
                                            {busy === 'saving' ? 'Saving…' : 'Save as new version'}
                                          </button>
                                        </div>
                                      </div>
                                    </div>
                                  </div>
                                </td>
                              </tr>
                            )}
                          </React.Fragment>
                        );
                      })
                    : filteredDev.map((tc) => {
                        const isEditing = editingId === tc.test_id;
                        const described = describeUnitTest(tc);
                        const citedIds = [...new Set(tc.source_refs.map((r) => r.segment_id))];
                        return (
                          <React.Fragment key={tc.test_id}>
                            <tr className={`border-b border-gray-100 hover:bg-gray-50 transition-colors ${isEditing ? 'bg-blue-50/30' : ''}`}>
                              <td className="py-4 px-2 text-gray-400 font-medium">{tc.test_id}</td>
                              <td className="py-4 px-2 text-gray-900">
                                <div className={isEditing ? 'font-bold' : 'font-semibold'}>
                                  {described.primary}
                                </div>
                                {described.secondary && (
                                  <div className="text-xs text-gray-500 mt-0.5">{described.secondary}</div>
                                )}
                                {tc.file_path_hint && (
                                  <div className="text-xs text-gray-400 mt-0.5">
                                    <code>{tc.file_path_hint}</code>
                                  </div>
                                )}
                                <div className="text-xs text-gray-500 mt-1">
                                  {tc.assertions.length} assertion(s)
                                  {(tc.mocks_needed?.length ?? 0) > 0 &&
                                    `, ${tc.mocks_needed?.length} mock(s)`}
                                </div>
                              </td>
                              <td className="py-4 px-2 text-gray-600">
                                {tc.framework ?? (
                                  <span className="text-gray-400" title="No framework was established; the source does not name one">
                                    not stated
                                  </span>
                                )}
                              </td>
                              <td className="py-4 px-2">
                                <span
                                  className={`badge ${described.grounded ? 'badge-success' : 'badge-warning'}`}
                                  title={
                                    described.grounded
                                      ? 'Implementation code was actually inspected'
                                      : 'No code was inspected; these names are still to be discovered'
                                  }
                                >
                                  {described.grounded ? 'inspected' : 'discovery required'}
                                </span>
                              </td>
                              <td className="py-4 px-2">
                                {tc.source_refs.length === 0 ? (
                                  <span className="text-gray-400">none</span>
                                ) : (
                                  <button
                                    type="button"
                                    onClick={() =>
                                      setEvidenceFor(evidenceFor === tc.test_id ? null : tc.test_id)
                                    }
                                    className="text-blue-600 hover:underline cursor-pointer text-left text-xs"
                                    aria-expanded={evidenceFor === tc.test_id}
                                  >
                                    {citedIds.length} segment{citedIds.length === 1 ? '' : 's'}
                                  </button>
                                )}
                              </td>
                              <td className="py-4 px-2 text-center text-gray-400">
                                <button
                                  onClick={() => toggleFlag(tc.test_id)}
                                  className={`p-1.5 rounded-md hover:bg-gray-200 transition-colors mx-auto flex items-center justify-center ${flag(tc.test_id) === 'reviewed' ? 'text-green-600' : 'text-gray-400 hover:text-gray-700'}`}
                                  title={`Click to mark as ${flag(tc.test_id) === 'reviewed' ? 'pending' : 'reviewed'}`}
                                >
                                  {flag(tc.test_id) === 'reviewed' ? <Check size={18} /> : <PenTool size={16} />}
                                </button>
                              </td>
                              <td className="py-4 px-2 text-right">
                                {isEditing ? (
                                  <button
                                    type="button"
                                    className="font-semibold text-blue-600 cursor-pointer text-sm"
                                    onClick={closeEdit}
                                    aria-expanded={true}
                                    aria-label={`Close the editor for ${tc.test_id}`}
                                  >
                                    Editing
                                  </button>
                                ) : (
                                  <button
                                    type="button"
                                    className="cursor-pointer text-gray-400 hover:text-blue-600 text-sm font-medium transition-colors underline"
                                    onClick={() => startEdit(tc.test_id)}
                                    aria-expanded={false}
                                    aria-label={`Edit ${tc.test_id}`}
                                  >
                                    Edit
                                  </button>
                                )}
                              </td>
                            </tr>

                            {evidenceFor === tc.test_id && (
                              <tr className="bg-gray-50/60 border-b border-gray-100">
                                <td colSpan={7} className="px-2 py-3">
                                  <SourceTrace
                                    sourceRefs={tc.source_refs}
                                    segments={segments}
                                    unresolved={unresolvedEvidence}
                                  />
                                </td>
                              </tr>
                            )}

                            {isEditing && devDraft && (
                              <tr className="bg-gray-50 border-b border-gray-200">
                                <td colSpan={7} className="p-0">
                                  <div className="p-6">
                                    <h2 className="text-lg font-bold text-gray-900 mb-1">
                                      Inline edit — {tc.test_id}
                                    </h2>
                                    <p className="text-xs text-gray-500 mb-4 max-w-3xl">
                                      One line per entry. The contract requires at least
                                      one assertion, so an empty list is refused here
                                      rather than sent and rejected.
                                    </p>
                                    <div className="border border-gray-200 rounded-lg p-6 bg-white flex flex-col lg:flex-row gap-8 shadow-sm">
                                      <div className="flex-1 space-y-4">
                                        <div>
                                          <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-2">TITLE</h4>
                                          <input
                                            type="text"
                                            value={devDraft.title}
                                            onChange={(e) => setDevDraft({ ...devDraft, title: e.target.value })}
                                            className="w-full border border-gray-300 rounded-md p-2.5 text-sm focus:outline-none focus:ring-1 focus:ring-blue-500 focus:border-blue-500"
                                          />
                                        </div>
                                        <div>
                                          <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-2">TEST SETUP — one per line</h4>
                                          <textarea
                                            value={devDraft.setup.join('\n')}
                                            onChange={(e) =>
                                              setDevDraft({ ...devDraft, setup: e.target.value.split('\n') })
                                            }
                                            className="w-full border border-gray-300 rounded-md p-3 text-sm h-28 resize-none font-mono focus:outline-none focus:ring-1 focus:ring-blue-500 focus:border-blue-500 bg-gray-50"
                                          />
                                        </div>
                                        <div>
                                          <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-2">MOCKS NEEDED — one per line</h4>
                                          <textarea
                                            value={devDraft.mocks_needed.join('\n')}
                                            onChange={(e) =>
                                              setDevDraft({
                                                ...devDraft,
                                                mocks_needed: e.target.value.split('\n'),
                                              })
                                            }
                                            className="w-full border border-gray-300 rounded-md p-3 text-sm h-24 resize-none font-mono focus:outline-none focus:ring-1 focus:ring-blue-500 focus:border-blue-500 bg-gray-50"
                                          />
                                        </div>
                                      </div>

                                      <div className="w-full lg:w-96 flex flex-col justify-between">
                                        <div>
                                          <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-2">
                                            EXPECTED ASSERTIONS — one per line, at least one
                                          </h4>
                                          <textarea
                                            value={devDraft.assertions.join('\n')}
                                            onChange={(e) =>
                                              setDevDraft({
                                                ...devDraft,
                                                assertions: e.target.value.split('\n'),
                                              })
                                            }
                                            className="w-full border border-gray-300 rounded-md p-3 text-sm h-32 resize-none font-mono focus:outline-none focus:ring-1 focus:ring-blue-500 focus:border-blue-500 bg-gray-50"
                                          />
                                          <p className="text-[11px] text-gray-500 mt-2">
                                            <code>component</code>, <code>function_under_test</code>,{' '}
                                            <code>framework</code> and <code>grounding</code> are
                                            preserved as stored. Nothing in this pipeline has read
                                            the implementation, so this screen does not invent
                                            those names.
                                          </p>
                                        </div>

                                        <div className="flex justify-end space-x-3 mt-8">
                                          <button onClick={closeEdit} className="px-4 py-2 border border-gray-300 rounded-md font-medium text-sm text-gray-700 hover:bg-gray-50 bg-white transition-colors">
                                            Cancel
                                          </button>
                                          <button
                                            onClick={handleSaveEdit}
                                            disabled={busy !== 'idle'}
                                            className="px-4 py-2 bg-blue-600 rounded-md text-white font-medium text-sm hover:bg-blue-700 disabled:opacity-60 transition-colors"
                                          >
                                            {busy === 'saving' ? 'Saving…' : 'Save as new version'}
                                          </button>
                                        </div>
                                      </div>
                                    </div>
                                  </div>
                                </td>
                              </tr>
                            )}
                          </React.Fragment>
                        );
                      })}
                </tbody>
              </table>

              {!loading && (activeTab === 'qa' ? filteredQa : filteredDev).length === 0 && (
                <p className="py-10 text-center text-sm text-gray-500">
                  {suiteVersion
                    ? 'No case matches the current filters.'
                    : 'No test suite has been generated for this project yet.'}
                </p>
              )}
            </div>
            )}

            {/* Version history */}
            {versions.length > 0 && (
              <div className="mb-8">
                <h2 className="text-sm font-bold text-gray-900 mb-3">Version history</h2>
                <table className="data-table data-table-compact">
                  <thead>
                    <tr>
                      <th>Version</th>
                      <th>Origin</th>
                      <th>QA</th>
                      <th>Developer</th>
                      <th>Segments cited</th>
                      <th>Created by</th>
                      <th>Created</th>
                    </tr>
                  </thead>
                  <tbody>
                    {versions.map((version) => (
                      <tr key={version.id}>
                        <td>
                          v{version.version_no}
                          {version.is_current && <> <span className="badge badge-success">current</span></>}
                          {approved?.version_no === version.version_no && (
                            <> <span className="badge badge-info">approved</span></>
                          )}
                        </td>
                        <td>{version.origin === 'ai_generated' ? 'AI generated' : 'Human edited'}</td>
                        <td>{version.qa_count}</td>
                        <td>{version.developer_count}</td>
                        <td>{version.cited_segment_count}</td>
                        <td className="text-xs">{version.created_by}</td>
                        <td className="text-xs">{new Date(version.created_at).toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="text-xs text-gray-500 mt-2">
                  Versions are immutable and append-only. Use the download / copy panel
                  above to take the current version directly.
                </p>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Footer */}
      <div className="border-t border-gray-200 bg-white flex items-center justify-between py-4 px-8 gap-4 flex-wrap">
        <div className="text-sm text-gray-500 font-medium">
          {loading ? (
            'Loading the test suite...'
          ) : suiteVersion ? (
            <>
              v{suiteVersion.version_no} (
              {suiteVersion.origin === 'human_edited' ? 'human edited' : 'AI generated'})
              {' — '}
              {suiteVersion.qa_count} QA and {suiteVersion.developer_count} developer cases,
              {' '}citing {suiteVersion.cited_segment_count} source segments
              {approvedThisVersion && ' — approved'}
              {approved && !approvedThisVersion && ` — approved version is v${approved.version_no}`}
            </>
          ) : (
            'No test suite generated for this project yet'
          )}
        </div>
        <div className="flex space-x-3 flex-wrap gap-y-2">
          {flowApproved && (
            <button
              onClick={() => router.push(`/projects/${projectId}/flow-review`)}
              className="px-4 py-2 text-sm font-medium text-gray-600 hover:text-gray-900 transition-colors"
            >
              ← Back to flow
            </button>
          )}
          <button
            onClick={() => router.push(`/projects/${projectId}/budget`)}
            className="px-4 py-2 text-sm font-medium text-gray-600 hover:text-gray-900 transition-colors"
          >
            Budget
          </button>
          {!loading && flowApproved && (
            <button
              onClick={handleGenerate}
              disabled={busy !== 'idle' || planBlocked}
              title={
                planBlocked
                  ? 'Pick a feasible screen subset first.'
                  : `Runs ${preflight?.planned_calls ?? 1} generation call(s). Estimated ${formatMoney(preflight?.estimated_cost ?? null, currency)}.`
              }
              className="px-6 py-2 bg-amber-600 text-white rounded-md text-sm font-medium hover:bg-amber-700 disabled:opacity-50 transition-colors shadow-sm"
            >
              {busy === 'generating'
                ? 'Generating tests…'
                : suiteVersion
                  ? `Regenerate ${subsetSize > 0 ? `${subsetSize} screen(s)` : 'whole flow'}`
                  : `Generate tests ${subsetSize > 0 ? `for ${subsetSize} screen(s)` : ''}`}
            </button>
          )}
          {suiteVersion && flowApproved && !approvedThisVersion && (
            <button
              onClick={handleApproveSuite}
              disabled={busy !== 'idle'}
              className="px-6 py-2 bg-blue-600 text-white rounded-md text-sm font-medium hover:bg-blue-700 disabled:opacity-60 transition-colors shadow-sm"
            >
              {busy === 'approving' ? 'Approving…' : `Approve v${suiteVersion.version_no} →`}
            </button>
          )}
          {approvedThisVersion && (
            <button
              onClick={() => router.push(`/projects/${projectId}/export`)}
              className="px-6 py-2 bg-emerald-600 text-white rounded-md text-sm font-medium hover:bg-emerald-700 transition-colors shadow-sm"
            >
              Go to export →
            </button>
          )}
        </div>
      </div>

      {previousAttempt && !suiteVersion && (
        <div className="px-8 pb-4 text-xs text-amber-700">
          A generation was already started from this tab at{' '}
          {new Date(previousAttempt).toLocaleTimeString()} and this project still has
          no stored suite. Read the error above and check the budget before paying
          again.
        </div>
      )}
    </div>
  );
}
