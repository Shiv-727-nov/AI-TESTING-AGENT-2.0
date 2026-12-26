/* ================================================================
   Client-side export of a generated test suite.

   Pure formatting: no network, no approval and no flow version needed.
   Used right after generation (including Phase 2 feedback-loop
   generation, which has no approved flow) so the cases can be
   downloaded or copy-pasted immediately.
   ================================================================ */

import type { QATestCase, TestSuite, UnitTestCase } from '../types';

export type SuiteExportFormat = 'markdown' | 'csv' | 'json';

const list = (items?: (string | null | undefined)[] | null): string[] =>
  (items ?? []).map((s) => (s ?? '').trim()).filter(Boolean);

function qaSteps(tc: QATestCase): string[] {
  return tc.steps.map((step, i) => {
    const bits = [step.action];
    if (step.target) bits.push(`[target: ${step.target}]`);
    if (step.test_data) bits.push(`[data: ${step.test_data}]`);
    return `${step.step_number ?? i + 1}. ${bits.join(' ')}`;
  });
}

function qaExpected(tc: QATestCase): string[] {
  const all = list(tc.expected_results);
  return all.length > 0 ? all : list([tc.expected_result]);
}

function qaCategories(tc: QATestCase): string[] {
  const types = list(tc.test_type as string[] | undefined);
  return types.length > 0 ? types : [tc.category];
}

// --- Markdown -----------------------------------------------------------------

function qaToMarkdown(tc: QATestCase): string {
  const lines: string[] = [];
  lines.push(`### ${tc.test_id} — ${tc.title}`);
  if (tc.objective) lines.push(`**Objective:** ${tc.objective}`);
  lines.push(
    `**Screen:** ${tc.screen_id} · **Priority:** ${tc.priority} · **Category:** ${qaCategories(tc).join(', ')}`,
  );
  const pre = list(tc.preconditions);
  if (pre.length) {
    lines.push('', '**Preconditions:**', ...pre.map((p) => `- ${p}`));
  }
  if (tc.test_data?.description) {
    lines.push('', `**Test data:** ${tc.test_data.description}`);
  }
  lines.push('', '**Steps:**', ...qaSteps(tc));
  lines.push('', '**Expected result:**', ...qaExpected(tc).map((e) => `- ${e}`));
  const asserts = (tc.assertions ?? []).filter((a) => a.assertion);
  if (asserts.length) {
    lines.push(
      '',
      '**Assertions:**',
      ...asserts.map((a) => `- ${a.assertion} (${a.verification_method})`),
    );
  }
  return lines.join('\n');
}

function devToMarkdown(tc: UnitTestCase): string {
  const lines: string[] = [];
  lines.push(`### ${tc.test_id} — ${tc.title}`);
  const meta = [
    tc.component && `**Component:** ${tc.component}`,
    tc.function_under_test && `**Function:** ${tc.function_under_test}`,
    tc.framework && `**Framework:** ${tc.framework}`,
    tc.screen_id && `**Screen:** ${tc.screen_id}`,
  ].filter(Boolean);
  if (meta.length) lines.push(meta.join(' · '));
  const setup = list(tc.setup);
  if (setup.length) lines.push('', '**Setup:**', ...setup.map((s) => `- ${s}`));
  const mocks = list(tc.mocks_needed);
  if (mocks.length) lines.push('', '**Mocks needed:**', ...mocks.map((m) => `- ${m}`));
  lines.push('', '**Assertions:**', ...list(tc.assertions).map((a) => `- ${a}`));
  return lines.join('\n');
}

export function suiteToMarkdown(suite: TestSuite, title = 'Generated test cases'): string {
  const parts: string[] = [`# ${title}`, ''];
  parts.push(`## QA test cases (${suite.qa.length})`, '');
  suite.qa.forEach((tc) => parts.push(qaToMarkdown(tc), ''));
  if (suite.developer.length > 0) {
    parts.push(`## Developer unit tests (${suite.developer.length})`, '');
    suite.developer.forEach((tc) => parts.push(devToMarkdown(tc), ''));
  }
  return parts.join('\n').trimEnd() + '\n';
}

// --- CSV ----------------------------------------------------------------------

function csvCell(value: string): string {
  const v = value ?? '';
  return /[",\r\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v;
}

export function suiteToCsv(suite: TestSuite): string {
  const header = [
    'Type',
    'Test ID',
    'Title',
    'Objective',
    'Screen',
    'Priority',
    'Category',
    'Preconditions',
    'Steps',
    'Expected Result',
    'Assertions',
  ];
  const rows: string[][] = [header];
  for (const tc of suite.qa) {
    rows.push([
      'QA',
      tc.test_id,
      tc.title,
      tc.objective ?? '',
      tc.screen_id,
      tc.priority,
      qaCategories(tc).join('; '),
      list(tc.preconditions).join('\n'),
      qaSteps(tc).join('\n'),
      qaExpected(tc).join('\n'),
      (tc.assertions ?? []).map((a) => `${a.assertion} (${a.verification_method})`).join('\n'),
    ]);
  }
  for (const tc of suite.developer) {
    rows.push([
      'Unit',
      tc.test_id,
      tc.title,
      [tc.component, tc.function_under_test].filter(Boolean).join(' / '),
      tc.screen_id ?? '',
      '',
      tc.framework ?? '',
      [...list(tc.setup), ...list(tc.mocks_needed).map((m) => `mock: ${m}`)].join('\n'),
      '',
      '',
      list(tc.assertions).join('\n'),
    ]);
  }
  // BOM so Excel opens UTF-8 correctly.
  return '\uFEFF' + rows.map((r) => r.map(csvCell).join(',')).join('\r\n') + '\r\n';
}

// --- JSON ---------------------------------------------------------------------

export function suiteToJson(suite: TestSuite): string {
  return JSON.stringify(suite, null, 2) + '\n';
}

// --- helpers ------------------------------------------------------------------

export function formatSuite(suite: TestSuite, format: SuiteExportFormat, title?: string): string {
  if (format === 'csv') return suiteToCsv(suite);
  if (format === 'json') return suiteToJson(suite);
  return suiteToMarkdown(suite, title);
}

const MIME: Record<SuiteExportFormat, string> = {
  markdown: 'text/markdown;charset=utf-8',
  csv: 'text/csv;charset=utf-8',
  json: 'application/json;charset=utf-8',
};

const EXT: Record<SuiteExportFormat, string> = { markdown: 'md', csv: 'csv', json: 'json' };

export function downloadSuite(
  suite: TestSuite,
  format: SuiteExportFormat,
  baseName: string,
  title?: string,
): void {
  const blob = new Blob([formatSuite(suite, format, title)], { type: MIME[format] });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${baseName}.${EXT[format]}`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    /* fall through to the textarea fallback */
  }
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand('copy');
    ta.remove();
    return ok;
  } catch {
    return false;
  }
}
