"use client";

import React, { useEffect, useRef, useState } from 'react';
import Link from 'next/link';
import {
  ArrowLeft,
  CheckCircle2,
  ExternalLink,
  Loader2,
  MonitorPlay,
  ShieldAlert,
  X,
  XCircle,
} from 'lucide-react';
import {
  getExecutionRun,
  isTerminalRunStatus,
  listExecutionRuns,
  type ExecutionRunStatus,
  type HitlSessionSummary,
} from '../../api/services/executionService';

function normalizeEvidencePath(rawUrl: string): string {
  if (!rawUrl) return '';
  if (rawUrl.startsWith('http://') || rawUrl.startsWith('https://')) {
    try {
      const parsed = new URL(rawUrl);
      if (parsed.pathname.startsWith('/evidence/')) {
        return `${parsed.pathname}${parsed.search}`;
      }
    } catch {
      return rawUrl;
    }
    return rawUrl;
  }
  const clean = rawUrl.startsWith('/') ? rawUrl : `/${rawUrl}`;
  return clean.startsWith('/evidence/') ? clean : `/evidence${clean}`;
}

type LivePlaywrightItem = NonNullable<ExecutionRunStatus['live_playwright_results']>[number];

interface LivePlaywrightViewerProps {
  projectId: string;
  initialRunId?: string | null;
  inline?: boolean;
  onClose?: () => void;
}

export default function LivePlaywrightViewer({
  projectId,
  initialRunId,
  inline = false,
  onClose,
}: LivePlaywrightViewerProps) {
  const [runId, setRunId] = useState<string | null>(initialRunId || null);
  const [status, setStatus] = useState<string>('loading');
  const [stage, setStage] = useState<string>('');
  const [liveResults, setLiveResults] = useState<LivePlaywrightItem[]>([]);
  const [liveStreamUrl, setLiveStreamUrl] = useState<string | null>(null);
  const [liveStreamInfo, setLiveStreamInfo] = useState<{
    testId: string;
    step: string;
    pageUrl: string;
    browser: string;
    seq: number;
  } | null>(null);

  const [activeHitl, setActiveHitl] = useState<HitlSessionSummary | null>(null);
  const [hitlFrameUrl, setHitlFrameUrl] = useState<string | null>(null);
  const [secretInput, setSecretInput] = useState('');
  const [hitlFeedback, setHitlFeedback] = useState<string | null>(null);
  const [clickMarker, setClickMarker] = useState<{ leftPct: number; topPct: number; id: number } | null>(null);

  const hitlTokenRef = useRef<string>('');
  const liveObjectUrlRef = useRef<string | null>(null);
  const hitlObjectUrlRef = useRef<string | null>(null);
  const lastLiveSeqRef = useRef<number>(0);
  const lastHitlSeqRef = useRef<number>(0);
  const hitlImgRef = useRef<HTMLImageElement | null>(null);

  useEffect(() => {
    return () => {
      if (liveObjectUrlRef.current) URL.revokeObjectURL(liveObjectUrlRef.current);
      if (hitlObjectUrlRef.current) URL.revokeObjectURL(hitlObjectUrlRef.current);
    };
  }, []);

  useEffect(() => {
    let active = true;
    let resolvedRunId =
      initialRunId ||
      (typeof window !== 'undefined'
        ? new URLSearchParams(window.location.search).get('runId')?.trim() || ''
        : '');

    const resolveRunAndToken = async (): Promise<{ id: string; token: string }> => {
      if (typeof window === 'undefined') return { id: '', token: '' };
      const storedId =
        resolvedRunId ||
        localStorage.getItem(`active_run_id_${projectId}`) ||
        localStorage.getItem('latest_active_run_id') ||
        '';
      const storedToken =
        localStorage.getItem(`active_hitl_token_${projectId}`) ||
        localStorage.getItem('latest_active_hitl_token') ||
        '';
      if (storedId) {
        resolvedRunId = storedId;
        hitlTokenRef.current = storedToken;
        return { id: storedId, token: storedToken };
      }
      try {
        const recent = await listExecutionRuns(1);
        if (recent.length > 0) {
          resolvedRunId = recent[0].run_id;
          return { id: resolvedRunId, token: storedToken };
        }
      } catch {
        // Backend may still be starting
      }
      return { id: '', token: storedToken };
    };

    const pollRunState = async () => {
      const { id, token } = await resolveRunAndToken();
      if (!active) return;
      if (!id) {
        setStatus('no_run');
        return;
      }
      setRunId(id);
      hitlTokenRef.current = token;

      try {
        const summary = await getExecutionRun(id);
        if (!active) return;
        setStatus(summary.status || 'unknown');
        setStage(summary.stage || '');

        if (summary.live_frame) {
          setLiveStreamInfo({
            testId: summary.live_frame.test_id || '',
            step: summary.live_frame.step || '',
            pageUrl: summary.live_frame.page_url || '',
            browser: summary.live_frame.browser || 'chromium',
            seq: summary.live_frame.seq || 0,
          });
        }

        if (Array.isArray(summary.live_playwright_results)) {
          setLiveResults(summary.live_playwright_results);
        }

        if (Array.isArray(summary.hitl_sessions)) {
          const hitl = summary.hitl_sessions.find(
            (s) => s.status === 'awaiting_human' || s.status === 'verified_resuming',
          );
          setActiveHitl(hitl ?? null);
        } else {
          setActiveHitl(null);
        }
      } catch {
        // Keep polling while run is starting/reconnecting
      }
    };

    void pollRunState();
    const timer = setInterval(() => void pollRunState(), 1200);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [projectId, initialRunId]);

  useEffect(() => {
    if (!runId || activeHitl) return;
    let active = true;

    const fetchLiveFrame = async () => {
      if (!active) return;
      try {
        const res = await fetch(`/runs/${encodeURIComponent(runId)}/live-frame`, {
          cache: 'no-store',
        });
        if (!active || res.status === 204 || !res.ok) return;
        const seq = Number(res.headers.get('X-Frame-Seq') || '0');
        if (seq > 0 && seq === lastLiveSeqRef.current) return;
        const blob = await res.blob();
        if (!active || blob.size === 0) return;

        lastLiveSeqRef.current = seq;
        const nextUrl = URL.createObjectURL(blob);
        if (liveObjectUrlRef.current) URL.revokeObjectURL(liveObjectUrlRef.current);
        liveObjectUrlRef.current = nextUrl;
        setLiveStreamUrl(nextUrl);
        setLiveStreamInfo({
          testId: res.headers.get('X-Test-Id') || '',
          step: res.headers.get('X-Step') || '',
          pageUrl: res.headers.get('X-Page-Url') || '',
          browser: res.headers.get('X-Browser') || 'chromium',
          seq,
        });
      } catch {
        // Ignore transient frame poll errors
      }
    };

    void fetchLiveFrame();
    const intervalMs = isTerminalRunStatus(status) ? 3000 : 500;
    const timer = setInterval(() => void fetchLiveFrame(), intervalMs);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [runId, status, activeHitl]);

  useEffect(() => {
    if (!activeHitl || !hitlTokenRef.current) {
      setHitlFrameUrl(null);
      lastHitlSeqRef.current = 0;
      return;
    }
    let active = true;
    let timer: ReturnType<typeof setInterval> | null = null;
    const stopPolling = () => {
      active = false;
      if (timer !== null) {
        clearInterval(timer);
        timer = null;
      }
    };

    const fetchHitlFrame = async () => {
      if (!active) return;
      try {
        const res = await fetch(
          `/hitl/${encodeURIComponent(activeHitl.session_id)}/frame`,
          {
            cache: 'no-store',
            headers: { 'X-HITL-Token': hitlTokenRef.current },
          },
        );
        if (!active) return;
        if (res.status === 410 || res.status === 404) {
          stopPolling();
          return;
        }
        if (res.status === 204 || !res.ok) return;
        const seq = Number(res.headers.get('X-Frame-Seq') || '0');
        if (seq > 0 && seq === lastHitlSeqRef.current) return;
        const blob = await res.blob();
        if (!active || blob.size === 0) return;

        lastHitlSeqRef.current = seq;
        const nextUrl = URL.createObjectURL(blob);
        if (hitlObjectUrlRef.current) URL.revokeObjectURL(hitlObjectUrlRef.current);
        hitlObjectUrlRef.current = nextUrl;
        setHitlFrameUrl(nextUrl);
      } catch {
        // Keep polling on transient network blips
      }
    };

    void fetchHitlFrame();
    timer = setInterval(() => void fetchHitlFrame(), 500);
    return stopPolling;
  }, [activeHitl]);

  const sendHitlCommand = async (payload: Record<string, unknown>) => {
    if (!activeHitl) return;
    if (!hitlTokenRef.current) {
      setHitlFeedback('Missing HITL session token — open the Live Viewer from the tab that started this run.');
      return;
    }
    try {
      const res = await fetch(
        `/hitl/${encodeURIComponent(activeHitl.session_id)}/input`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-HITL-Token': hitlTokenRef.current,
          },
          body: JSON.stringify(payload),
        },
      );
      if (!res.ok) {
        setHitlFeedback(`Input rejected (HTTP ${res.status})`);
      } else {
        setHitlFeedback(null);
      }
    } catch {
      setHitlFeedback('Failed to forward interaction to Playwright.');
    }
  };

  const mapViewportCoords = (e: React.MouseEvent<HTMLImageElement>): { x: number; y: number; leftPct: number; topPct: number } | null => {
    const img = hitlImgRef.current;
    if (!img) return null;
    const rect = img.getBoundingClientRect();
    const natW = img.naturalWidth || 1440;
    const natH = img.naturalHeight || 900;
    if (rect.width <= 0 || rect.height <= 0 || natW <= 0 || natH <= 0) return null;

    // Account for `object-contain` letterboxing so clicks land on the exact rendered pixel.
    const boxRatio = rect.width / rect.height;
    const imgRatio = natW / natH;
    let renderW = rect.width;
    let renderH = rect.height;
    let offsetX = 0;
    let offsetY = 0;
    if (imgRatio > boxRatio) {
      renderH = rect.width / imgRatio;
      offsetY = (rect.height - renderH) / 2;
    } else {
      renderW = rect.height * imgRatio;
      offsetX = (rect.width - renderW) / 2;
    }

    const relX = e.clientX - rect.left - offsetX;
    const relY = e.clientY - rect.top - offsetY;
    if (relX < 0 || relY < 0 || relX > renderW || relY > renderH) {
      return null;
    }
    return {
      x: Math.round((relX / renderW) * natW),
      y: Math.round((relY / renderH) * natH),
      leftPct: ((e.clientX - rect.left) / rect.width) * 100,
      topPct: ((e.clientY - rect.top) / rect.height) * 100,
    };
  };

  const handleViewportClick = (e: React.MouseEvent<HTMLImageElement>) => {
    const mapped = mapViewportCoords(e);
    if (!mapped) return;
    const markerId = Date.now();
    setClickMarker({ leftPct: mapped.leftPct, topPct: mapped.topPct, id: markerId });
    setTimeout(() => {
      setClickMarker((prev) => (prev && prev.id === markerId ? null : prev));
    }, 600);
    void sendHitlCommand({ kind: 'click', x: mapped.x, y: mapped.y });
    hitlImgRef.current?.focus();
  };

  const handleViewportWheel = (e: React.WheelEvent<HTMLImageElement>) => {
    if (!activeHitl) return;
    void sendHitlCommand({ kind: 'wheel', delta_y: Math.round(e.deltaY) });
  };

  const handleViewportKeyDown = (e: React.KeyboardEvent<HTMLImageElement>) => {
    e.preventDefault();
    if (e.key.length === 1) {
      void sendHitlCommand({ kind: 'type', text: e.key });
    } else {
      void sendHitlCommand({ kind: 'press', key: e.key });
    }
  };

  const latestCompletedWithShot = [...liveResults]
    .reverse()
    .find((r) => Array.isArray(r.screenshots) && r.screenshots.length > 0);
  const fallbackShotUrl =
    latestCompletedWithShot && latestCompletedWithShot.screenshots
      ? normalizeEvidencePath(
          latestCompletedWithShot.screenshots[latestCompletedWithShot.screenshots.length - 1],
        )
      : null;

  const displayImageUrl = hitlFrameUrl || liveStreamUrl || fallbackShotUrl;
  const passedCount = liveResults.filter((r) => r.status === 'passed').length;
  const failedCount = liveResults.filter((r) => r.status !== 'passed').length;
  const popoutHref = runId
    ? `/projects/${projectId}/execution/live?runId=${encodeURIComponent(runId)}`
    : `/projects/${projectId}/execution/live`;

  return (
    <div
      className={
        inline
          ? 'bg-gray-950 text-gray-100 rounded-2xl border border-gray-800 p-5 shadow-2xl w-full max-w-7xl max-h-[92vh] overflow-y-auto font-sans'
          : 'min-h-screen bg-gray-950 text-gray-100 p-6 font-sans'
      }
    >
      <div className="max-w-7xl mx-auto space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-gray-800 pb-4">
          <div>
            <div className="flex items-center gap-3">
              {!inline && (
                <Link
                  href={`/projects/${projectId}/execution`}
                  className="inline-flex items-center gap-1.5 text-xs text-gray-400 hover:text-white border border-gray-800 rounded-lg px-2.5 py-1.5 bg-gray-900"
                >
                  <ArrowLeft size={13} /> Back to Execution
                </Link>
              )}
              <h2 className="text-lg font-bold text-white flex items-center gap-2">
                {!isTerminalRunStatus(status) && status !== 'no_run' ? (
                  <Loader2 size={18} className="animate-spin text-cyan-400" />
                ) : (
                  <MonitorPlay size={18} className="text-emerald-400" />
                )}
                Live Playwright Execution Viewer
              </h2>
            </div>
            <p className="text-xs text-gray-400 mt-1.5 font-mono">
              {runId
                ? `Run: ${runId} | Status: ${status} | Stage: ${stage || '—'} | Tests finished: ${liveResults.length} (${passedCount} passed, ${failedCount} failed)`
                : 'No active execution run found yet. Start a run from Execution Setup.'}
            </p>
          </div>

          <div className="flex items-center gap-2">
            {inline && (
              <a
                href={popoutHref}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-gray-700 bg-gray-900 text-gray-200 hover:bg-gray-800 text-xs font-semibold"
              >
                <ExternalLink size={13} /> Pop out
              </a>
            )}
            {inline && onClose && (
              <button
                type="button"
                onClick={onClose}
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg border border-gray-700 bg-gray-900 text-gray-300 hover:text-white hover:bg-gray-800 text-xs font-semibold"
              >
                <X size={14} /> Close
              </button>
            )}
          </div>
        </div>

        {activeHitl && (
          <div className="rounded-xl border border-amber-500/40 bg-amber-950/40 p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs text-amber-200">
                <ShieldAlert size={16} className="text-amber-400" />
                <span>
                  {activeHitl.prompt_message ? (
                    <>
                      <strong>{activeHitl.prompt_message}</strong> ({activeHitl.challenge_kind || 'auth'} ·{' '}
                      <strong>{activeHitl.test_id}</strong>).{' '}
                    </>
                  ) : (
                    <>
                      Manual verification required:{' '}
                      <strong>{activeHitl.challenge_kind || 'auth'}</strong> on{' '}
                      <strong>{activeHitl.test_id}</strong> ({activeHitl.status}).{' '}
                    </>
                  )}
                  Click directly on the Chromium viewport below and complete verification; execution continues in Chromium automatically.
                </span>
              </div>
              {hitlFeedback && (
                <span className="text-xs text-red-300 font-mono">{hitlFeedback}</span>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <input
                type="password"
                value={secretInput}
                onChange={(e) => setSecretInput(e.target.value)}
                placeholder="Masked password / OTP input (click field first)"
                className="bg-gray-950 border border-gray-700 rounded-lg px-3 py-1.5 text-xs text-white w-72"
              />
              <button
                type="button"
                onClick={() => {
                  if (secretInput) {
                    void sendHitlCommand({ kind: 'type', text: secretInput });
                    setSecretInput('');
                  }
                }}
                className="px-3 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-xs font-semibold text-white"
              >
                Type Into Focused Field
              </button>
              <button
                type="button"
                onClick={() => void sendHitlCommand({ kind: 'press', key: 'Enter' })}
                className="px-3 py-1.5 rounded-lg bg-gray-800 hover:bg-gray-700 text-xs font-semibold text-gray-200"
              >
                Press Enter
              </button>
              <button
                type="button"
                onClick={() => void sendHitlCommand({ kind: 'press', key: 'Tab' })}
                className="px-3 py-1.5 rounded-lg bg-gray-800 hover:bg-gray-700 text-xs font-semibold text-gray-200"
              >
                Press Tab
              </button>
            </div>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
          <div className="lg:col-span-2 space-y-3">
            {displayImageUrl ? (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs bg-gray-900 border border-gray-800 rounded-lg px-4 py-2.5">
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="inline-block w-2 h-2 rounded-full bg-emerald-400 animate-pulse shrink-0" />
                    <span className="font-mono font-bold text-cyan-300 shrink-0">
                      {activeHitl
                        ? `${activeHitl.test_id} (HITL Interactive)`
                        : liveStreamInfo?.testId || latestCompletedWithShot?.test_id || 'LIVE'}
                    </span>
                    <span className="text-gray-300 truncate">
                      {activeHitl
                        ? activeHitl.page_url
                        : liveStreamInfo?.step
                          ? `${liveStreamInfo.step} — ${liveStreamInfo.pageUrl}`
                          : latestCompletedWithShot?.name}
                    </span>
                  </div>
                  <span className="font-mono text-[11px] text-gray-400 shrink-0">
                    {activeHitl?.browser || liveStreamInfo?.browser || 'chromium'}
                  </span>
                </div>
                <div className="relative w-full">
                  <img
                    ref={hitlImgRef}
                    src={displayImageUrl}
                    alt="Live Playwright browser viewport"
                    draggable={false}
                    tabIndex={activeHitl ? 0 : undefined}
                    onClick={activeHitl ? handleViewportClick : undefined}
                    onWheel={activeHitl ? handleViewportWheel : undefined}
                    onKeyDown={activeHitl ? handleViewportKeyDown : undefined}
                    className={`w-full max-h-[68vh] object-contain rounded-xl border bg-black select-none ${
                      activeHitl ? 'border-amber-400 cursor-pointer focus:outline-none focus:ring-2 focus:ring-amber-400/60' : 'border-gray-800'
                    }`}
                  />
                  {clickMarker && (
                    <span
                      style={{ left: `${clickMarker.leftPct}%`, top: `${clickMarker.topPct}%` }}
                      className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 w-5 h-5 rounded-full border-2 border-cyan-300 bg-cyan-400/30 animate-ping"
                    />
                  )}
                </div>
              </>
            ) : (
              <div className="rounded-xl border border-dashed border-gray-700 bg-gray-900/50 py-24 text-center text-sm text-gray-400">
                {status === 'no_run'
                  ? 'No execution run found yet. Start a test run in Execution Setup first.'
                  : 'Waiting for Playwright browser to launch and stream its first live frame...'}
              </div>
            )}
          </div>

          <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 space-y-3 max-h-[72vh] overflow-y-auto">
            <h3 className="text-xs font-bold uppercase tracking-wider text-gray-400">
              Live Test Feed ({liveResults.length})
            </h3>
            {liveResults.length === 0 ? (
              <p className="text-xs text-gray-500 italic py-4">
                Completed Playwright test cases will stream here as each case finishes.
              </p>
            ) : (
              <div className="space-y-2.5">
                {[...liveResults].reverse().map((item, idx) => {
                  const ok = item.status === 'passed';
                  return (
                    <div
                      key={`${item.test_id}-${idx}`}
                      className={`rounded-lg border p-3 text-xs space-y-1.5 ${
                        ok
                          ? 'border-emerald-900/60 bg-emerald-950/20'
                          : 'border-red-900/60 bg-red-950/20'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono font-bold text-white flex items-center gap-1.5">
                          {ok ? (
                            <CheckCircle2 size={13} className="text-emerald-400" />
                          ) : (
                            <XCircle size={13} className="text-red-400" />
                          )}
                          {item.test_id}
                        </span>
                        <span className="font-mono text-[11px] text-gray-400">
                          {typeof item.duration_ms === 'number'
                            ? `${Math.round(item.duration_ms)}ms`
                            : ''}
                        </span>
                      </div>
                      {item.name && <div className="text-gray-300">{item.name}</div>}
                      {item.error && (
                        <div className="text-[11px] font-mono text-red-300 break-words">
                          {item.error}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
