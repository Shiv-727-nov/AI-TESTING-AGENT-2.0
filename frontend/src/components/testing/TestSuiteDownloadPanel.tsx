"use client";
/* ================================================================
   Download / copy panel for a generated test suite.

   No approval, no flow version, no network: the suite already returned
   by the backend is formatted in the browser and handed over as a file
   or as clipboard text.
   ================================================================ */

import React, { useMemo, useState } from 'react';
import { Copy, Download, Check } from 'lucide-react';

import type { TestSuite } from '../../types';
import {
  copyText,
  downloadSuite,
  formatSuite,
  type SuiteExportFormat,
} from '../../lib/testSuiteExport';

interface Props {
  suite: TestSuite;
  versionNo?: number | null;
  projectId?: string;
  heading?: string;
  executionExport?: Record<string, unknown> | null;
  defaultFormat?: SuiteExportFormat;
}

const FORMATS: { key: SuiteExportFormat; label: string }[] = [
  { key: 'markdown', label: 'Markdown' },
  { key: 'csv', label: 'CSV (Excel)' },
  { key: 'json', label: 'JSON' },
];

export default function TestSuiteDownloadPanel({
  suite,
  versionNo,
  projectId,
  heading = 'Generated test cases — ready to download',
  executionExport = null,
  defaultFormat = 'markdown',
}: Props) {
  const [format, setFormat] = useState<SuiteExportFormat>(defaultFormat);
  const [trackedDefault, setTrackedDefault] = useState<SuiteExportFormat>(defaultFormat);
  const [copied, setCopied] = useState(false);
  const [showPreview, setShowPreview] = useState(true);

  if (trackedDefault !== defaultFormat) {
    setTrackedDefault(defaultFormat);
    setFormat(defaultFormat);
  }

  const title = `Test cases${versionNo ? ` v${versionNo}` : ''}`;
  const text = useMemo(() => {
    if (format === 'json' && executionExport) {
      return `${JSON.stringify(executionExport, null, 2)}\n`;
    }
    return formatSuite(suite, format, title);
  }, [suite, format, title, executionExport]);
  const baseName = `test-cases${projectId ? `-${projectId.slice(0, 8)}` : ''}${
    versionNo ? `-v${versionNo}` : ''
  }`;

  const handleDownload = (targetFormat: SuiteExportFormat) => {
    if (targetFormat === 'json' && executionExport) {
      const blob = new Blob([`${JSON.stringify(executionExport, null, 2)}\n`], {
        type: 'application/json;charset=utf-8',
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${baseName}.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      return;
    }
    downloadSuite(suite, targetFormat, baseName, title);
  };

  const handleCopy = async () => {
    const ok = await copyText(text);
    setCopied(ok);
    if (ok) setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="mb-6 rounded-lg border border-emerald-200 bg-emerald-50/60 p-5 space-y-3">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-sm font-bold text-emerald-950">{heading}</h2>
          <p className="text-xs text-emerald-900/80 mt-0.5">
            {suite.qa.length} QA case(s) and {suite.developer.length} unit test(s)
            {versionNo ? ` · version ${versionNo}` : ''}. No approval needed — download or copy
            them directly.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {FORMATS.map((f) => (
            <button
              key={f.key}
              type="button"
              onClick={() => handleDownload(f.key)}
              className="inline-flex items-center gap-1.5 rounded-md bg-emerald-700 hover:bg-emerald-800 px-3 py-1.5 text-xs font-semibold text-white"
              title={`Download as ${f.label}`}
            >
              <Download size={14} /> {f.label}
            </button>
          ))}
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs text-emerald-900 font-semibold">Copy as:</span>
        {FORMATS.map((f) => (
          <button
            key={f.key}
            type="button"
            onClick={() => setFormat(f.key)}
            className={`rounded-md border px-2.5 py-1 text-xs font-medium ${
              format === f.key
                ? 'bg-white border-emerald-600 text-emerald-900'
                : 'bg-transparent border-emerald-200 text-emerald-800 hover:bg-white/60'
            }`}
          >
            {f.label}
          </button>
        ))}
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1.5 rounded-md border border-emerald-600 bg-white hover:bg-emerald-100 px-3 py-1 text-xs font-semibold text-emerald-900"
        >
          {copied ? <Check size={14} /> : <Copy size={14} />}
          {copied ? 'Copied!' : 'Copy to clipboard'}
        </button>
        <button
          type="button"
          onClick={() => setShowPreview((v) => !v)}
          className="text-xs font-medium text-emerald-800 hover:underline ml-auto"
        >
          {showPreview ? 'Hide preview' : 'Show preview'}
        </button>
      </div>

      {showPreview && (
        <textarea
          readOnly
          value={text}
          onFocus={(e) => e.currentTarget.select()}
          aria-label="Generated test cases"
          className="w-full h-72 rounded-md border border-emerald-200 bg-white p-3 font-mono text-[11px] leading-relaxed text-gray-800"
        />
      )}
    </div>
  );
}
