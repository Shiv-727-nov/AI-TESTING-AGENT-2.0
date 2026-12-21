"use client";

import { useRouter } from 'next/navigation';
import { ArrowRight, Beaker, Layers, Palette } from 'lucide-react';

export default function ModeSelectionPage() {
  const router = useRouter();

  return (
    <div className="mode-selection-page">
      <div className="mode-selection-container">
        <header className="mode-selection-header">
          <div className="mode-selection-brand">
            <div className="mode-selection-brand-icon" aria-hidden="true">
              <Beaker size={16} />
            </div>
            <div className="mode-selection-brand-text">
              <span className="mode-selection-brand-name">Testing Agent</span>
              <span className="mode-selection-brand-version">v0.1.0</span>
            </div>
          </div>
          <h1 className="mode-selection-title">Start a test</h1>
          <p className="mode-selection-subtitle">
            Two separate testing modes. They use different inputs, different pipelines and separate
            reports.
          </p>
        </header>

        <div className="mode-selection-grid">
          <section className="mode-card mode-card-active">
            <div className="mode-card-top">
              <div className="mode-card-icon mode-card-icon-primary" aria-hidden="true">
                <Layers size={18} />
              </div>
              <span className="mode-card-badge mode-card-badge-primary">
                MODE 1 · EXISTING PIPELINE
              </span>
            </div>

            <h2 className="mode-card-title">Functionality Testing</h2>
            <p className="mode-card-desc">
              Reconstruct application flows from captured walkthroughs or requirements, generate and
              review test cases, execute eligible tests, and inspect reports.
            </p>

            <p className="mode-card-screens">
              Screens 3 → 10 · Playwright walkthrough, PDF / audio / video intake
            </p>

            <button
              type="button"
              className="mode-card-btn mode-card-btn-active"
              onClick={() => router.push('/dashboard')}
            >
              <span>Open Functionality Testing</span>
              <ArrowRight size={15} />
            </button>
          </section>

          <section className="mode-card mode-card-disabled" aria-disabled="true">
            <div className="mode-card-top">
              <div className="mode-card-icon mode-card-icon-muted" aria-hidden="true">
                <Palette size={18} />
              </div>
              <span className="badge badge-neutral mode-card-badge-muted">Coming Soon</span>
            </div>

            <span className="mode-card-overline">MODE 2 · COMING SOON</span>
            <h2 className="mode-card-title">UI Design Testing</h2>
            <p className="mode-card-desc">
              Compare actual website screens with approved Figma designs using Playwright browser
              captures and visual/layout analysis.
            </p>

            <p className="mode-card-screens">
              Screens 12 → 14 · Tested independently at mobile, tablet and laptop viewports
            </p>

            <button
              type="button"
              className="mode-card-btn mode-card-btn-disabled"
              disabled
              tabIndex={-1}
            >
              Coming Soon
            </button>
          </section>
        </div>
      </div>
    </div>
  );
}
