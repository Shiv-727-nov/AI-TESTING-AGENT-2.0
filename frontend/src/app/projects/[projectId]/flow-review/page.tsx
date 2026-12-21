"use client";
/* ================================================================
   Flow review — read, edit, version and approve a reconstructed flow.

   What this screen was missing against the current backend, all of it
   data the API was already returning:

   - **Actions were never rendered.** `expandedSections` had an
     `actions: true` entry and there was no actions section, so a
     screen's actions — and the `element_id` each one is triggered by,
     and its `outcome` — were invisible. The generation schema requires
     source references for them.
   - **Navigation was never rendered.** `flow.navigation` was counted in
     the header ("N transitions") and never shown, so the edges, their
     triggering action and their conditions could not be reviewed.
   - **Flow-level rules were never rendered.** `Flow.rules` and
     `Screen.rules` are both business rules and the backend counts both;
     only the per-screen ones were on screen. For the approved mini-PDF
     flow that is part of how 8 rules appear as fewer.
   - **No traceability verdict and no source coverage**, although the
     reconstruction response carries a full report and
     `GET /flow/source-coverage` serves one for any stored version.
   - **No version history and no approval state.** A flow already
     approved still offered "Approve Flow", and an edit could be saved
     against a superseded parent with no way to see it had moved.
   - **Saving was fused to approving.** There is now an explicit
     "Validate" (free, writes nothing) and "Save as new version",
     separate from approval.

   Preserved: the layout, the screen list with its drag-and-drop
   ordering, the inline editing affordances, the toast, and every class
   name the stylesheet already defines.
   ================================================================ */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useParams, useRouter } from 'next/navigation';

import {
  AlertCircle,
  ArrowRight,
  Check,
  CheckCircle,
  ChevronDown,
  ChevronRight,
  GripVertical,
  Loader,
  Pencil,
  Plus,
  RefreshCw,
  Save,
  ShieldCheck,
  Trash2,
} from 'lucide-react';
import type {
  ApprovedFlowDetail,
  Flow,
  FlowAction,
  FlowElement,
  FlowRule,
  FlowScreen,
  FlowValidationResponse,
  FlowVersionDetail,
  FlowVersionSummary,
  ResolvedSegment,
  SourceCoverageReport,
} from '../../../../types';
import {
  approveFlow,
  createFlowVersion,
  getApprovedFlow,
  getCurrentFlow,
  getFlowSourceCoverage,
  getFlowVersions,
  validateFlowEdit,
} from '../../../../api/services/flowService';
import SourceTrace from '../../../../components/traceability/SourceTrace';
import TraceabilityPanel from '../../../../components/traceability/TraceabilityPanel';
import SourceCoveragePanel from '../../../../components/traceability/SourceCoveragePanel';
import ApiErrorPanel from '../../../../components/feedback/ApiErrorPanel';
import { resolveSegmentMap } from '../../../../api/services/evidenceService';
import { collectSegmentIds } from '../../../../lib/flowEvidence';
import { DragDropContext, Droppable, Draggable, DropResult } from '@hello-pangea/dnd';
import { withoutElement } from '../../../../lib/flowEdit';
import { currentActor } from '../../../../lib/actor';

export default function FlowReviewPage() {
  const router = useRouter();
  const params = useParams<{ projectId: string }>();
  const projectId = params?.projectId;

  const [versionDetail, setVersionDetail] = useState<FlowVersionDetail | null>(null);
  const [flow, setFlow] = useState<Flow | null>(null);
  const [versions, setVersions] = useState<FlowVersionSummary[]>([]);
  const [approved, setApproved] = useState<ApprovedFlowDetail | null>(null);
  const [coverage, setCoverage] = useState<SourceCoverageReport | null>(null);
  const [validation, setValidation] = useState<FlowValidationResponse | null>(null);

  // Resolved source evidence, keyed by segment id, plus the reason any
  // reference could not be resolved. Loaded once per flow from the evidence
  // API: a segment id on its own tells a reviewer nothing, and resolving them
  // one at a time would be a request per citation.
  const [segments, setSegments] = useState<Record<string, ResolvedSegment>>({});
  const [unresolvedEvidence, setUnresolvedEvidence] = useState<Record<string, string>>({});

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);
  const [selectedScreenId, setSelectedScreenId] = useState<string | null>(null);
  const [expandedSections, setExpandedSections] = useState<Record<string, boolean>>({
    elements: true,
    actions: true,
    rules: true,
    source: false,
  });
  const [busy, setBusy] = useState<'idle' | 'validating' | 'saving' | 'approving'>('idle');
  const [toast, setToast] = useState<{ message: string; type: 'success' | 'error' } | null>(null);

  // Editing states
  const [editingScreenName, setEditingScreenName] = useState<string | null>(null);
  const [editingScreenDesc, setEditingScreenDesc] = useState<string | null>(null);
  const [editingElement, setEditingElement] = useState<string | null>(null);
  const [editingAction, setEditingAction] = useState<string | null>(null);
  const [editingRule, setEditingRule] = useState<string | null>(null);

  /** Guards the write handlers against a second click while one is open. */
  const submitting = useRef(false);

  const showToast = useCallback((message: string, type: 'success' | 'error') => {
    setToast({ message, type });
    setTimeout(() => setToast(null), 4000);
  }, []);

  /**
   * Everything this screen needs, in free reads.
   *
   * Four requests rather than one because they answer four questions the
   * backend keeps separate: which version is current, what the history
   * is, what was approved, and what the source coverage says. None of
   * them contacts a provider or writes anything.
   *
   * Its state updates all happen after the request settles — never
   * synchronously inside the mount effect, whose starting state is
   * already the loading state.
   */
  const load = useCallback(() => {
    if (!projectId) return Promise.resolve();
    const run = async () => {
      const [current, history, approval] = await Promise.all([
        getCurrentFlow(projectId),
        getFlowVersions(projectId).catch(() => [] as FlowVersionSummary[]),
        getApprovedFlow(projectId).catch(() => null),
      ]);
      setVersionDetail(current);
      setFlow(current?.flow ?? null);
      setVersions(history);
      setApproved(approval);
      setValidation(null);
      setSelectedScreenId(current?.flow.screens[0]?.screen_id ?? null);

      if (current) {
        // Advisory and free. A failure here must not blank the review page.
        getFlowSourceCoverage(projectId, current.version_no)
          .then(setCoverage)
          .catch(() => setCoverage(null));

        // Every segment the flow cites, in one batched call. A failure here
        // degrades to ids only — which is what this page did before the
        // evidence API existed.
        const cited = Array.from(new Set(collectSegmentIds(current.flow)));
        resolveSegmentMap(projectId, cited)
          .then((evidence) => {
            setSegments(evidence.segments);
            setUnresolvedEvidence(evidence.unresolved);
          })
          .catch(() => setUnresolvedEvidence({}));
      }
    };
    return run()
      .catch((err) => {
        setError(err);
      })
      .finally(() => {
        setLoading(false);
      });
  }, [projectId]);

  useEffect(() => {
    load();
  }, [load]);

  const selectedScreen = flow?.screens.find(s => s.screen_id === selectedScreenId) ?? null;
  const screenIndex = flow?.screens.findIndex(s => s.screen_id === selectedScreenId) ?? -1;

  /** Whether the in-memory flow differs from the stored version. */
  const edited = useMemo(
    () =>
      flow != null &&
      versionDetail != null &&
      JSON.stringify(flow) !== JSON.stringify(versionDetail.flow),
    [flow, versionDetail],
  );

  const approvedThisVersion =
    approved != null &&
    versionDetail != null &&
    approved.version_no === versionDetail.version_no &&
    approved.approval.action === 'approved';

  const toggleSection = (key: string) => {
    setExpandedSections(prev => ({ ...prev, [key]: !prev[key] }));
  };

  // --- Editing handlers ---

  const updateScreen = (screenId: string, updates: Partial<FlowScreen>) => {
    if (!flow) return;
    setFlow({
      ...flow,
      screens: flow.screens.map(s =>
        s.screen_id === screenId ? { ...s, ...updates } : s
      ),
    });
  };

  const updateElement = (screenId: string, elementId: string, updates: Partial<FlowElement>) => {
    if (!flow) return;
    setFlow({
      ...flow,
      screens: flow.screens.map(s =>
        s.screen_id === screenId
          ? {
              ...s,
              elements: s.elements.map(el =>
                el.element_id === elementId ? { ...el, ...updates } : el
              ),
            }
          : s
      ),
    });
  };

  const removeElement = (screenId: string, elementId: string) => {
    if (!flow) return;
    const { flow: next, detached } = withoutElement(flow, screenId, elementId);
    setFlow(next);
    showToast(
      detached > 0
        ? `Element removed, and unlinked from ${detached} action${detached === 1 ? '' : 's'}. Save as a new version to persist it.`
        : 'Element removed. Save as a new version to persist it.',
      'success',
    );
  };

  const addElement = (screenId: string) => {
    if (!flow) return;
    const screen = flow.screens.find(s => s.screen_id === screenId);
    if (!screen) return;
    const newId = `EL-NEW-${Date.now().toString(36)}`;
    const newElement: FlowElement = {
      element_id: newId,
      label: 'New Element',
      element_type: 'text_input',
      required: null,
      validations: [],
      source_refs: [],
    };
    updateScreen(screenId, { elements: [...screen.elements, newElement] });
    setEditingElement(newId);
    showToast('Element added. It cites nothing yet, which validation will flag.', 'success');
  };

  const updateAction = (screenId: string, actionId: string, updates: Partial<FlowAction>) => {
    if (!flow) return;
    setFlow({
      ...flow,
      screens: flow.screens.map(s =>
        s.screen_id === screenId
          ? {
              ...s,
              actions: s.actions.map(a =>
                a.action_id === actionId ? { ...a, ...updates } : a
              ),
            }
          : s
      ),
    });
  };

  /**
   * Removing an action also drops any navigation edge triggered by it.
   *
   * `Flow._check_references` refuses an edge whose `action_id` names no
   * action on its from-screen, so leaving the edge behind would make the
   * whole document unsaveable with a message about navigation when the
   * reviewer was editing an action.
   */
  const removeAction = (screenId: string, actionId: string) => {
    if (!flow) return;
    const orphaned = flow.navigation.filter(
      edge => edge.from_screen_id === screenId && edge.action_id === actionId,
    ).length;
    setFlow({
      ...flow,
      screens: flow.screens.map(s =>
        s.screen_id === screenId
          ? { ...s, actions: s.actions.filter(a => a.action_id !== actionId) }
          : s
      ),
      navigation: flow.navigation.filter(
        edge => !(edge.from_screen_id === screenId && edge.action_id === actionId),
      ),
    });
    showToast(
      orphaned > 0
        ? `Action removed, along with ${orphaned} navigation edge(s) it triggered.`
        : 'Action removed.',
      'success',
    );
  };

  const addAction = (screenId: string) => {
    if (!flow) return;
    const screen = flow.screens.find(s => s.screen_id === screenId);
    if (!screen) return;
    const newId = `ACT-NEW-${Date.now().toString(36)}`;
    const newAction: FlowAction = {
      action_id: newId,
      description: 'New action',
      element_id: null,
      outcome: null,
      source_refs: [],
    };
    updateScreen(screenId, { actions: [...screen.actions, newAction] });
    setEditingAction(newId);
    showToast('Action added. It cites nothing yet, which validation will flag.', 'success');
  };

  const updateRule = (screenId: string, ruleId: string, updates: Partial<FlowRule>) => {
    if (!flow) return;
    setFlow({
      ...flow,
      screens: flow.screens.map(s =>
        s.screen_id === screenId
          ? {
              ...s,
              rules: s.rules.map(r =>
                r.rule_id === ruleId ? { ...r, ...updates } : r
              ),
            }
          : s
      ),
    });
  };

  const removeRule = (screenId: string, ruleId: string) => {
    if (!flow) return;
    setFlow({
      ...flow,
      screens: flow.screens.map(s =>
        s.screen_id === screenId
          ? { ...s, rules: s.rules.filter(r => r.rule_id !== ruleId) }
          : s
      ),
    });
    showToast('Rule removed', 'success');
  };

  const addRule = (screenId: string) => {
    if (!flow) return;
    const screen = flow.screens.find(s => s.screen_id === screenId);
    if (!screen) return;
    const newId = `RULE-NEW-${Date.now().toString(36)}`;
    const newRule: FlowRule = {
      rule_id: newId,
      description: 'New rule',
      source_refs: [],
    };
    updateScreen(screenId, { rules: [...screen.rules, newRule] });
    setEditingRule(newId);
    showToast('Rule added. It cites nothing yet, which validation will flag.', 'success');
  };

  /** A flow-level rule — `Flow.rules`, which spans the whole flow. */
  const updateFlowRule = (ruleId: string, updates: Partial<FlowRule>) => {
    if (!flow) return;
    setFlow({
      ...flow,
      rules: flow.rules.map(r => (r.rule_id === ruleId ? { ...r, ...updates } : r)),
    });
  };

  const removeFlowRule = (ruleId: string) => {
    if (!flow) return;
    setFlow({ ...flow, rules: flow.rules.filter(r => r.rule_id !== ruleId) });
    showToast('Flow-level rule removed', 'success');
  };

  const addScreen = () => {
    if (!flow) return;
    const newId = `SCR-NEW-${Date.now().toString(36)}`;
    const newScreen: FlowScreen = {
      screen_id: newId,
      name: 'New Screen',
      description: 'Describe this screen',
      elements: [],
      actions: [],
      rules: [],
      source_refs: [],
    };
    setFlow({ ...flow, screens: [...flow.screens, newScreen] });
    setSelectedScreenId(newId);
    setEditingScreenName(newId);
    showToast('Screen added. It cites nothing yet, which validation will flag.', 'success');
  };

  /**
   * Removing a screen drops the navigation that referenced it and clears
   * `entry_screen_id` if it pointed there.
   *
   * Same reason as an action: `Flow._check_references` refuses an edge
   * whose endpoints name no screen, and an `entry_screen_id` that
   * matches no screen, so a reviewer removing a screen would otherwise
   * be handed a 422 about navigation.
   */
  const removeScreen = (screenId: string) => {
    if (!flow) return;
    if (flow.screens.length <= 1) {
      showToast('A flow must keep at least one screen; the contract requires it.', 'error');
      return;
    }
    const remaining = flow.screens.filter(s => s.screen_id !== screenId);
    const orphaned = flow.navigation.filter(
      edge => edge.from_screen_id === screenId || edge.to_screen_id === screenId,
    ).length;
    setFlow({
      ...flow,
      screens: remaining,
      navigation: flow.navigation.filter(
        edge => edge.from_screen_id !== screenId && edge.to_screen_id !== screenId,
      ),
      entry_screen_id: flow.entry_screen_id === screenId ? null : flow.entry_screen_id,
    });
    if (selectedScreenId === screenId) {
      setSelectedScreenId(remaining[0]?.screen_id ?? null);
    }
    showToast(
      orphaned > 0
        ? `Screen removed, along with ${orphaned} navigation edge(s) touching it.`
        : 'Screen removed.',
      'success',
    );
  };

  const onDragEnd = (result: DropResult) => {
    if (!flow) return;
    if (!result.destination) return;

    const sourceIndex = result.source.index;
    const destinationIndex = result.destination.index;
    if (sourceIndex === destinationIndex) return;

    const newScreens = Array.from(flow.screens);
    const [reorderedItem] = newScreens.splice(sourceIndex, 1);
    newScreens.splice(destinationIndex, 0, reorderedItem);
    setFlow({ ...flow, screens: newScreens });
  };

  // --- writes -----------------------------------------------------------------

  /**
   * A dry run. Free, writes nothing, contacts no provider.
   *
   * `ok: false` comes back as 200, so a candidate with problems is a
   * normal result here rather than an error — which is what makes it
   * safe to press at any point during editing.
   */
  const handleValidate = async () => {
    if (!flow || !versionDetail || !projectId || submitting.current) return;
    submitting.current = true;
    setBusy('validating');
    setError(null);
    try {
      const verdict = await validateFlowEdit(projectId, {
        flow,
        base_version_no: versionDetail.version_no,
      });
      setValidation(verdict);
      showToast(
        verdict.ok
          ? 'This candidate would be accepted by a save.'
          : `${verdict.report.problems.length} problem(s) would refuse a save.`,
        verdict.ok ? 'success' : 'error',
      );
    } catch (err) {
      setError(err);
    } finally {
      setBusy('idle');
      submitting.current = false;
    }
  };

  /** Persist the edit as its own immutable version. No LLM, no cost. */
  const handleSave = async () => {
    if (!flow || !versionDetail || !projectId || submitting.current) return;
    submitting.current = true;
    setBusy('saving');
    setError(null);
    try {
      const saved = await createFlowVersion(projectId, {
        flow,
        base_version_no: versionDetail.version_no,
        created_by: currentActor(),
      });
      setVersionDetail(saved);
      setFlow(saved.flow);
      setValidation(null);
      setVersions(await getFlowVersions(projectId).catch(() => versions));
      // The coverage report is per version, so the old one is now stale.
      getFlowSourceCoverage(projectId, saved.version_no)
        .then(setCoverage)
        .catch(() => setCoverage(null));
      showToast(`Saved as v${saved.version_no}`, 'success');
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
   * An unsaved edit is refused rather than silently saved first: the old
   * behaviour saved and approved in one click, and when the approval
   * then failed the toast said "Approval failed" while a new version had
   * in fact been created. Saving and approving are now two acts, and the
   * version number in the approval is the one on screen.
   */
  const handleApprove = async () => {
    if (!versionDetail || !projectId || submitting.current) return;
    if (edited) {
      showToast('Save the edit as a new version first, then approve that version.', 'error');
      return;
    }
    submitting.current = true;
    setBusy('approving');
    setError(null);
    try {
      const response = await approveFlow(projectId, {
        version_no: versionDetail.version_no,
        action: 'approved',
        actor: currentActor(),
        comment: 'Reviewed and approved in the flow review screen.',
      });
      setApproved(await getApprovedFlow(projectId).catch(() => null));
      showToast(
        `Flow v${response.flow_version.version_no} approved. Test generation will read this version.`,
        'success',
      );
    } catch (err) {
      setError(err);
    } finally {
      setBusy('idle');
      submitting.current = false;
    }
  };

  if (loading) {
    return (
      <div className="loading-state">
        <Loader size={20} className="animate-spin" />
        <span>Loading flow...</span>
      </div>
    );
  }

  if (!flow || !versionDetail) {
    return (
      <div className="empty-state">
        <AlertCircle size={32} className="text-text-muted" />
        <p>No flow has been reconstructed for this project yet.</p>
        {error != null && <ApiErrorPanel error={error} title="Flow review" />}
        <button
          className="btn btn-primary"
          onClick={() => router.push(`/projects/${projectId}/processing`)}
        >
          Go to flow reconstruction
        </button>
      </div>
    );
  }

  return (
    <div className="page-flow-review">
      {/* Toast */}
      {toast && (
        <div className={`toast toast-${toast.type}`}>
          {toast.type === 'success' ? <CheckCircle size={14} /> : <AlertCircle size={14} />}
          <span>{toast.message}</span>
        </div>
      )}

      {error != null && (
        <ApiErrorPanel error={error} title="Flow review" onDismiss={() => setError(null)} />
      )}

      {/* Flow header */}
      <div className="flow-header card">
        <div className="flow-header-top">
          <div>
            <div className="flow-header-title-row" style={{ display: 'flex', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
              <h2 className="flow-header-title" style={{ margin: 0 }}>{flow.name}</h2>
              <span className="badge badge-neutral">v{versionDetail.version_no}</span>
              <span className={`badge ${versionDetail.origin === 'ai_generated' ? 'badge-info' : 'badge-neutral'}`}>
                {versionDetail.origin === 'ai_generated' ? 'AI generated' : 'Human edited'}
              </span>
              {versionDetail.is_current && <span className="badge badge-success">current</span>}
              {approvedThisVersion && (
                <span className="badge badge-success">
                  approved by {approved?.approval.actor}
                </span>
              )}
              {approved && !approvedThisVersion && (
                <span
                  className="badge badge-warning"
                  title="Test generation reads the approved version, not the current one"
                >
                  approved version is v{approved.version_no}
                </span>
              )}
              {edited && <span className="badge badge-warning">unsaved edits</span>}
            </div>
            {flow.description && (
              <p className="flow-header-desc">{flow.description}</p>
            )}
          </div>
          <div className="flow-header-actions">
            <button
              className="btn btn-secondary btn-sm"
              onClick={() => router.push(`/projects/${projectId}/processing`)}
              title="Regeneration is a paid LLM call, started explicitly on the reconstruction screen"
            >
              <RefreshCw size={14} />
              Regenerate (paid)
            </button>
            <button
              className="btn btn-secondary btn-sm"
              onClick={handleValidate}
              disabled={busy !== 'idle'}
              title="Asks the backend for the verdict a save would reach. Writes nothing."
            >
              {busy === 'validating' ? <Loader size={14} className="animate-spin" /> : <ShieldCheck size={14} />}
              Validate
            </button>
            <button
              className="btn btn-secondary btn-sm"
              onClick={handleSave}
              disabled={busy !== 'idle' || !edited}
              title={edited ? 'Persist these edits as a new immutable version' : 'No edits to save'}
            >
              {busy === 'saving' ? <Loader size={14} className="animate-spin" /> : <Save size={14} />}
              Save as new version
            </button>
            <button
              className="btn btn-primary btn-sm"
              onClick={handleApprove}
              disabled={busy !== 'idle' || approvedThisVersion}
            >
              {busy === 'approving' ? <Loader size={14} className="animate-spin" /> : <Check size={14} />}
              {approvedThisVersion ? 'Approved' : `Approve v${versionDetail.version_no}`}
            </button>
          </div>
        </div>
        <div className="flow-header-meta">
          <span className="flow-header-meta-item">{flow.screens.length} screens</span>
          <span className="flow-header-meta-sep">·</span>
          <span className="flow-header-meta-item">{flow.navigation.length} transitions</span>
          <span className="flow-header-meta-sep">·</span>
          <span className="flow-header-meta-item">
            {flow.screens.reduce((sum, s) => sum + s.elements.length, 0)} elements
          </span>
          <span className="flow-header-meta-sep">·</span>
          <span className="flow-header-meta-item">
            {flow.screens.reduce((sum, s) => sum + s.actions.length, 0)} actions
          </span>
          <span className="flow-header-meta-sep">·</span>
          <span
            className="flow-header-meta-item"
            title="Screen-scoped rules plus flow-level rules, which is what the backend counts"
          >
            {flow.screens.reduce((sum, s) => sum + s.rules.length, 0) + flow.rules.length} rules
            {flow.rules.length > 0 && ` (${flow.rules.length} flow-level)`}
          </span>
          <span className="flow-header-meta-sep">·</span>
          <span className="flow-header-meta-item">
            {versionDetail.cited_segment_count} segments cited
          </span>
          {flow.entry_screen_id && (
            <>
              <span className="flow-header-meta-sep">·</span>
              <span className="flow-header-meta-item">entry {flow.entry_screen_id}</span>
            </>
          )}
        </div>
      </div>

      {/* The verdict on the candidate currently on screen, when asked for. */}
      {validation && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">
              Validation against v{validation.base_version_no} — {validation.ok ? 'would be accepted' : 'would be refused'}
            </h2>
          </div>
          <div className="card-body">
            <TraceabilityPanel report={validation.report} />
          </div>
        </div>
      )}

      <div className="flow-layout">
        {/* Screen list (left panel) */}
        <div className="flow-screen-list card">
          <div className="flow-screen-list-header">
            <h3 className="flow-screen-list-title">Screens</h3>
            <button className="btn btn-ghost btn-sm" onClick={addScreen}>
              <Plus size={14} />
            </button>
          </div>
          <DragDropContext onDragEnd={onDragEnd}>
            <Droppable droppableId="screens-list">
              {(provided) => (
                <div
                  className="flow-screen-items"
                  {...provided.droppableProps}
                  ref={provided.innerRef}
                >
                  {flow.screens.map((screen, i) => (
                    <Draggable key={screen.screen_id} draggableId={screen.screen_id} index={i}>
                      {(dragProvided, snapshot) => (
                        <div
                          ref={dragProvided.innerRef}
                          {...dragProvided.draggableProps}
                          className={`flow-screen-item ${selectedScreenId === screen.screen_id ? 'flow-screen-item-active' : ''} ${snapshot.isDragging ? 'is-dragging' : ''}`}
                          onClick={() => setSelectedScreenId(screen.screen_id)}
                        >
                          <div
                            className="flow-screen-item-grip"
                            {...dragProvided.dragHandleProps}
                          >
                            <button className="grip-btn" title="Drag to move">
                              <GripVertical size={12} />
                            </button>
                          </div>
                          <div className="flow-screen-item-content">
                            <div className="flow-screen-item-id">{screen.screen_id}</div>
                            <div className="flow-screen-item-name">{screen.name}</div>
                            <div className="flow-screen-item-counts">
                              {screen.elements.length} elements · {screen.actions.length} actions ·{' '}
                              {screen.rules.length} rules
                            </div>
                          </div>
                        </div>
                      )}
                    </Draggable>
                  ))}
                  {provided.placeholder}
                </div>
              )}
            </Droppable>
          </DragDropContext>
        </div>

        {/* Screen detail (right panel) */}
        {selectedScreen && (
          <div className="flow-screen-detail">
            {/* Screen name + description */}
            <div className="card">
              <div className="card-body">
                <div className="screen-detail-header">
                  <div className="screen-detail-id-row">
                    <code className="screen-detail-id">{selectedScreen.screen_id}</code>
                    <span className="badge badge-info">Screen {screenIndex + 1} of {flow.screens.length}</span>
                    {flow.entry_screen_id === selectedScreen.screen_id && (
                      <span className="badge badge-success">entry screen</span>
                    )}
                  </div>

                  {editingScreenName === selectedScreen.screen_id ? (
                    <div className="inline-edit-row">
                      <input
                        className="input"
                        value={selectedScreen.name}
                        onChange={e => updateScreen(selectedScreen.screen_id, { name: e.target.value })}
                        autoFocus
                        onKeyDown={e => { if (e.key === 'Enter') setEditingScreenName(null); }}
                      />
                      <button className="btn btn-primary btn-sm" onClick={() => setEditingScreenName(null)}>
                        <Check size={14} />
                      </button>
                    </div>
                  ) : (
                    <div className="screen-detail-name-row">
                      <h3 className="screen-detail-name">{selectedScreen.name}</h3>
                      <button className="btn btn-ghost btn-sm" onClick={() => setEditingScreenName(selectedScreen.screen_id)}>
                        <Pencil size={12} />
                      </button>
                      <button
                        className="btn btn-ghost btn-sm"
                        onClick={() => removeScreen(selectedScreen.screen_id)}
                        title="Remove screen"
                      >
                        <Trash2 size={12} />
                      </button>
                    </div>
                  )}

                  {editingScreenDesc === selectedScreen.screen_id ? (
                    <div className="inline-edit-row">
                      <textarea
                        className="input"
                        rows={2}
                        value={selectedScreen.description ?? ''}
                        onChange={e => updateScreen(selectedScreen.screen_id, { description: e.target.value })}
                        autoFocus
                      />
                      <button className="btn btn-primary btn-sm" onClick={() => setEditingScreenDesc(null)}>
                        <Check size={14} />
                      </button>
                    </div>
                  ) : (
                    <p
                      className="screen-detail-desc"
                      onClick={() => setEditingScreenDesc(selectedScreen.screen_id)}
                      title="Click to edit"
                    >
                      {selectedScreen.description || 'No description — click to add'}
                    </p>
                  )}
                </div>
              </div>
            </div>

            {/* Elements */}
            <div className="card">
              <button className="section-toggle" onClick={() => toggleSection('elements')}>
                {expandedSections.elements ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                <span className="section-toggle-label">Elements</span>
                <span className="section-toggle-count">{selectedScreen.elements.length}</span>
              </button>
              {expandedSections.elements && (
                <div className="section-content">
                  <table className="data-table data-table-compact">
                    <thead>
                      <tr>
                        <th>ID</th>
                        <th>Label</th>
                        <th>Type</th>
                        <th>Required</th>
                        <th>Validations</th>
                        <th>Source</th>
                        <th></th>
                      </tr>
                    </thead>
                    <tbody>
                      {selectedScreen.elements.map(el => (
                        <tr key={el.element_id}>
                          <td><code className="text-xs">{el.element_id}</code></td>
                          <td>
                            {editingElement === el.element_id ? (
                              <input
                                className="input"
                                value={el.label}
                                onChange={e => updateElement(selectedScreen.screen_id, el.element_id, { label: e.target.value })}
                                onKeyDown={e => { if (e.key === 'Enter') setEditingElement(null); }}
                                autoFocus
                              />
                            ) : (
                              <span
                                className="editable-text"
                                onClick={() => setEditingElement(el.element_id)}
                                title="Click to edit"
                              >
                                {el.label}
                              </span>
                            )}
                          </td>
                          <td>
                            <span className="badge badge-neutral">{el.element_type}</span>
                          </td>
                          <td className="text-center">
                            {/* Three-valued: null means the source was silent,
                                which is not the same as "not required". */}
                            {el.required === true ? (
                              <Check size={14} className="text-success" />
                            ) : el.required === false ? (
                              <span className="badge badge-neutral" title="The source says it is optional">optional</span>
                            ) : (
                              <span className="text-text-muted" title="The source is silent on this">—</span>
                            )}
                          </td>
                          <td>
                            {el.validations.length > 0 ? (
                              <div className="flow-validations">
                                {el.validations.map((validationRule, vi) => (
                                  <div key={vi} className="flow-validation">
                                    <span className="flow-validation-desc">
                                      {validationRule.description}
                                    </span>
                                    {validationRule.kind && (
                                      <span className="badge badge-neutral">{validationRule.kind}</span>
                                    )}
                                    {validationRule.error_message && (
                                      <span className="flow-validation-error">
                                        &ldquo;{validationRule.error_message}&rdquo;
                                      </span>
                                    )}
                                    <SourceTrace
                                      sourceRefs={validationRule.source_refs}
                                      segments={segments}
                                      compact
                                    />
                                  </div>
                                ))}
                              </div>
                            ) : '—'}
                          </td>
                          <td>
                            <SourceTrace sourceRefs={el.source_refs} segments={segments} compact />
                          </td>
                          <td>
                            <div className="table-actions">
                              <button className="btn btn-ghost btn-sm" onClick={() => setEditingElement(editingElement === el.element_id ? null : el.element_id)}>
                                <Pencil size={12} />
                              </button>
                              <button className="btn btn-ghost btn-sm" onClick={() => removeElement(selectedScreen.screen_id, el.element_id)}>
                                <Trash2 size={12} />
                              </button>
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <button className="btn btn-ghost btn-sm section-add-btn" onClick={() => addElement(selectedScreen.screen_id)}>
                    <Plus size={14} />
                    Add Element
                  </button>
                </div>
              )}
            </div>

            {/* Actions — previously not rendered at all. */}
            <div className="card">
              <button className="section-toggle" onClick={() => toggleSection('actions')}>
                {expandedSections.actions ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                <span className="section-toggle-label">Actions</span>
                <span className="section-toggle-count">{selectedScreen.actions.length}</span>
              </button>
              {expandedSections.actions && (
                <div className="section-content">
                  {selectedScreen.actions.length === 0 ? (
                    <p className="text-text-muted text-xs" style={{ padding: '8px 16px' }}>
                      No actions on this screen.
                    </p>
                  ) : (
                    <table className="data-table data-table-compact">
                      <thead>
                        <tr>
                          <th>ID</th>
                          <th>Description</th>
                          <th>Triggered by</th>
                          <th>Outcome</th>
                          <th>Source</th>
                          <th></th>
                        </tr>
                      </thead>
                      <tbody>
                        {selectedScreen.actions.map(action => {
                          const trigger = selectedScreen.elements.find(
                            el => el.element_id === action.element_id,
                          );
                          return (
                            <tr key={action.action_id}>
                              <td><code className="text-xs">{action.action_id}</code></td>
                              <td>
                                {editingAction === action.action_id ? (
                                  <textarea
                                    className="input"
                                    rows={2}
                                    value={action.description}
                                    onChange={e =>
                                      updateAction(selectedScreen.screen_id, action.action_id, {
                                        description: e.target.value,
                                      })
                                    }
                                    autoFocus
                                  />
                                ) : (
                                  <span
                                    className="editable-text"
                                    onClick={() => setEditingAction(action.action_id)}
                                    title="Click to edit"
                                  >
                                    {action.description}
                                  </span>
                                )}
                              </td>
                              <td>
                                {action.element_id ? (
                                  <code className="text-xs" title={trigger?.label ?? 'No element with this id on this screen'}>
                                    {action.element_id}
                                  </code>
                                ) : (
                                  <span className="text-text-muted" title="This action is not tied to one control">—</span>
                                )}
                              </td>
                              <td>{action.outcome ?? <span className="text-text-muted">—</span>}</td>
                              <td>
                                <SourceTrace sourceRefs={action.source_refs} segments={segments} compact />
                              </td>
                              <td>
                                <div className="table-actions">
                                  <button
                                    className="btn btn-ghost btn-sm"
                                    onClick={() => setEditingAction(editingAction === action.action_id ? null : action.action_id)}
                                  >
                                    <Pencil size={12} />
                                  </button>
                                  <button
                                    className="btn btn-ghost btn-sm"
                                    onClick={() => removeAction(selectedScreen.screen_id, action.action_id)}
                                  >
                                    <Trash2 size={12} />
                                  </button>
                                </div>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  )}
                  <button className="btn btn-ghost btn-sm section-add-btn" onClick={() => addAction(selectedScreen.screen_id)}>
                    <Plus size={14} />
                    Add Action
                  </button>
                </div>
              )}
            </div>

            {/* Screen-scoped rules */}
            <div className="card">
              <button className="section-toggle" onClick={() => toggleSection('rules')}>
                {expandedSections.rules ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                <span className="section-toggle-label">Business Rules — this screen</span>
                <span className="section-toggle-count">{selectedScreen.rules.length}</span>
              </button>
              {expandedSections.rules && (
                <div className="section-content">
                  {selectedScreen.rules.length === 0 ? (
                    <p className="text-text-muted text-xs" style={{ padding: '8px 16px' }}>No rules for this screen.</p>
                  ) : (
                    <div className="rules-list">
                      {selectedScreen.rules.map(rule => (
                        <div key={rule.rule_id} className="rule-item">
                          <div className="rule-item-header">
                            <code className="rule-item-id">{rule.rule_id}</code>
                            <div className="table-actions">
                              <button className="btn btn-ghost btn-sm" onClick={() => setEditingRule(editingRule === rule.rule_id ? null : rule.rule_id)}>
                                <Pencil size={12} />
                              </button>
                              <button className="btn btn-ghost btn-sm" onClick={() => removeRule(selectedScreen.screen_id, rule.rule_id)}>
                                <Trash2 size={12} />
                              </button>
                            </div>
                          </div>
                          {editingRule === rule.rule_id ? (
                            <div className="inline-edit-row">
                              <textarea
                                className="input"
                                rows={2}
                                value={rule.description}
                                onChange={e => updateRule(selectedScreen.screen_id, rule.rule_id, { description: e.target.value })}
                                autoFocus
                              />
                              <button className="btn btn-primary btn-sm" onClick={() => setEditingRule(null)}>
                                <Check size={14} />
                              </button>
                            </div>
                          ) : (
                            <p className="rule-item-desc">{rule.description}</p>
                          )}
                          <SourceTrace sourceRefs={rule.source_refs} segments={segments} compact />
                        </div>
                      ))}
                    </div>
                  )}
                  <button className="btn btn-ghost btn-sm section-add-btn" onClick={() => addRule(selectedScreen.screen_id)}>
                    <Plus size={14} />
                    Add Rule
                  </button>
                </div>
              )}
            </div>

            {/* Source Traceability for the screen itself */}
            <div className="card">
              <button className="section-toggle" onClick={() => toggleSection('source')}>
                {expandedSections.source ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                <span className="section-toggle-label">Source Traceability — this screen</span>
                <span className="section-toggle-count">{selectedScreen.source_refs.length}</span>
              </button>
              {expandedSections.source && (
                <div className="section-content" style={{ padding: '12px 16px' }}>
                  <SourceTrace
                    sourceRefs={selectedScreen.source_refs}
                    segments={segments}
                    unresolved={unresolvedEvidence}
                  />
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Navigation — previously counted in the header and never shown. */}
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">Navigation — {flow.navigation.length} transition(s)</h2>
        </div>
        {flow.navigation.length === 0 ? (
          <div className="card-body">
            <p className="text-text-muted text-xs">
              This flow records no transitions between screens.
            </p>
          </div>
        ) : (
          <div className="table-wrapper">
            <table className="data-table data-table-compact">
              <thead>
                <tr>
                  <th>From</th>
                  <th></th>
                  <th>To</th>
                  <th>Triggering action</th>
                  <th>Condition</th>
                  <th>Source</th>
                </tr>
              </thead>
              <tbody>
                {flow.navigation.map((edge, i) => {
                  const fromScreen = flow.screens.find(s => s.screen_id === edge.from_screen_id);
                  const toScreen = flow.screens.find(s => s.screen_id === edge.to_screen_id);
                  const action = fromScreen?.actions.find(a => a.action_id === edge.action_id);
                  return (
                    <tr
                      key={`${edge.from_screen_id}-${edge.to_screen_id}-${edge.action_id ?? 'none'}-${i}`}
                      className="cursor-pointer"
                      onClick={() => setSelectedScreenId(edge.from_screen_id)}
                    >
                      <td>
                        <code className="text-xs">{edge.from_screen_id}</code>
                        {fromScreen && <div className="table-cell-secondary">{fromScreen.name}</div>}
                      </td>
                      <td><ArrowRight size={12} className="text-text-muted" /></td>
                      <td>
                        <code className="text-xs">{edge.to_screen_id}</code>
                        {toScreen && <div className="table-cell-secondary">{toScreen.name}</div>}
                      </td>
                      <td>
                        {edge.action_id ? (
                          <>
                            <code className="text-xs">{edge.action_id}</code>
                            {action && <div className="table-cell-secondary">{action.description}</div>}
                          </>
                        ) : (
                          <span className="text-text-muted" title="No action on the from-screen triggers this">—</span>
                        )}
                      </td>
                      <td>{edge.condition ?? <span className="text-text-muted">—</span>}</td>
                      <td>
                        <SourceTrace sourceRefs={edge.source_refs} segments={segments} compact />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Flow-level rules — `Flow.rules`, which span the whole flow. */}
      {flow.rules.length > 0 && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">
              Business rules spanning the whole flow — {flow.rules.length}
            </h2>
          </div>
          <div className="section-content">
            <div className="rules-list">
              {flow.rules.map(rule => (
                <div key={rule.rule_id} className="rule-item">
                  <div className="rule-item-header">
                    <code className="rule-item-id">{rule.rule_id}</code>
                    <div className="table-actions">
                      <button
                        className="btn btn-ghost btn-sm"
                        onClick={() => setEditingRule(editingRule === rule.rule_id ? null : rule.rule_id)}
                      >
                        <Pencil size={12} />
                      </button>
                      <button className="btn btn-ghost btn-sm" onClick={() => removeFlowRule(rule.rule_id)}>
                        <Trash2 size={12} />
                      </button>
                    </div>
                  </div>
                  {editingRule === rule.rule_id ? (
                    <div className="inline-edit-row">
                      <textarea
                        className="input"
                        rows={2}
                        value={rule.description}
                        onChange={e => updateFlowRule(rule.rule_id, { description: e.target.value })}
                        autoFocus
                      />
                      <button className="btn btn-primary btn-sm" onClick={() => setEditingRule(null)}>
                        <Check size={14} />
                      </button>
                    </div>
                  ) : (
                    <p className="rule-item-desc">{rule.description}</p>
                  )}
                  <SourceTrace sourceRefs={rule.source_refs} segments={segments} compact />
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Source coverage — four measurements, each under its own name. */}
      {coverage && (
        <div className="card">
          <div className="card-body">
            <SourceCoveragePanel report={coverage} />
          </div>
        </div>
      )}

      {/* Version history, and which version is approved. */}
      {versions.length > 0 && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Version history</h2>
          </div>
          <div className="table-wrapper">
            <table className="data-table data-table-compact">
              <thead>
                <tr>
                  <th>Version</th>
                  <th>Origin</th>
                  <th>Screens</th>
                  <th>Rules</th>
                  <th>Segments cited</th>
                  <th>Created by</th>
                  <th>Created</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {versions.map(version => (
                  <tr key={version.id}>
                    <td>
                      v{version.version_no}
                      {version.is_current && <> <span className="badge badge-success">current</span></>}
                      {approved?.version_no === version.version_no && (
                        <> <span className="badge badge-info">approved</span></>
                      )}
                    </td>
                    <td>{version.origin === 'ai_generated' ? 'AI generated' : 'Human edited'}</td>
                    <td>{version.screen_count}</td>
                    <td>{version.rule_count}</td>
                    <td>{version.cited_segment_count}</td>
                    <td className="text-xs">{version.created_by}</td>
                    <td className="text-xs">{new Date(version.created_at).toLocaleString()}</td>
                    <td>
                      {!version.is_current && (
                        <button
                          className="btn btn-ghost btn-sm"
                          onClick={() => router.push(`/projects/${projectId}/flow-review`)}
                          title="Only the current version is editable; this list is the audit trail"
                          disabled
                        >
                          read-only
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="card-body">
            <p className="text-text-secondary text-xs">
              Versions are immutable and append-only. Test generation reads the
              version a human <strong>approved</strong>, which is not necessarily
              the current one.
            </p>
          </div>
        </div>
      )}

      <div className="budget-actions">
        <button
          className="btn btn-secondary btn-sm"
          onClick={() => router.push(`/projects/${projectId}/sources`)}
        >
          View source segments
        </button>
        <button
          className="btn btn-secondary btn-sm"
          onClick={() => router.push(`/projects/${projectId}/budget`)}
        >
          Budget and configuration
        </button>
        <button
          className="btn btn-primary btn-sm"
          onClick={() => router.push(`/projects/${projectId}/test-review`)}
          disabled={!approved}
          title={approved ? 'Test generation reads the approved flow' : 'Approve a flow version first'}
        >
          Continue to test generation &rarr;
        </button>
      </div>
    </div>
  );
}
