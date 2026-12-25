"use client";
import { useEffect, useState } from 'react';
import { usePathname } from 'next/navigation';
import Link from 'next/link';

import AuthStatus from '../auth/AuthStatus';
import { demoGet } from '../../api/client';
import { isUuid } from '../../api/services/executionService';

import {
  LayoutDashboard,
  FolderPlus,
  Loader,
  GitBranch,
  ClipboardCheck,
  Download,
  Settings,
  Play,
  FileText,
  Files,
  Beaker,
  Wallet,
  Globe,
} from 'lucide-react';

type NavItem =
  | { to: string; label: string; icon: React.ElementType; divider?: never }
  | { divider: true; label: string; to?: never; icon?: never };

const navItems: NavItem[] = [
  { to: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/projects/new', label: 'New Project', icon: FolderPlus },
  { divider: true, label: 'Pipeline' },
  // Walkthrough capture is an *input*, so it sits at the top of the pipeline
  // beside the documents it can be used alongside — not under Execution, which
  // is Phase 2 and a different capability entirely.
  { to: '/walkthrough', label: 'Website Walkthrough', icon: Globe },
  // Source segments and the budget are free reads that the pipeline's two
  // paid steps are decided on; both had endpoints and no screen.
  { to: '/sources', label: 'Source Segments', icon: Files },
  { to: '/processing', label: 'Flow Reconstruction', icon: Loader },
  { to: '/flow-review', label: 'Flow Review', icon: GitBranch },
  { to: '/test-review', label: 'Test Review', icon: ClipboardCheck },
  { to: '/export', label: 'Export', icon: Download },
  { divider: true, label: 'Cost' },
  { to: '/budget', label: 'Budget & Config', icon: Wallet },
  { divider: true, label: 'Execution' },
  { to: '/execution-setup', label: 'Execution Setup', icon: Settings },
  { to: '/execution', label: 'Execution', icon: Play },
  { to: '/report', label: 'Developer Report', icon: FileText },
];

export default function Sidebar() {
  const pathname = usePathname();
  const match = pathname.match(/^\/projects\/([^/]+)/);
  const projectId = match ? match[1] : null;
  const activeProjectId = projectId !== 'new' && projectId !== 'phase2-local' ? projectId : null;
  const [dbProjectId, setDbProjectId] = useState<string | null>(null);

  useEffect(() => {
    if (activeProjectId) return;
    let alive = true;
    demoGet<Array<{ id?: string }>>('/projects')
      .then((rows) => {
        if (!alive || !Array.isArray(rows)) return;
        const first = rows.find((r) => typeof r?.id === 'string' && isUuid(r.id));
        if (first?.id) setDbProjectId(first.id);
      })
      .catch(() => {
        if (alive) setDbProjectId(null);
      });
    return () => {
      alive = false;
    };
  }, [activeProjectId]);

  const resolvedProjectId = activeProjectId ?? dbProjectId;

  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <div className="sidebar-brand-icon">
          <Beaker size={18} />
        </div>
        <div className="sidebar-brand-text">
          <span className="sidebar-brand-name">Testing Agent</span>
          <span className="sidebar-brand-version">v0.1.0</span>
        </div>
      </div>

      <nav className="sidebar-nav">
        {navItems.map((item, i) => {
          if ('divider' in item && item.divider) {
            return (
              <div key={i} className="sidebar-section-label">
                {item.label}
              </div>
            );
          }
          if (!('to' in item)) return null;
          const Icon = item.icon;
          
          // All project and execution routes bind to a real database project UUID.
          const isProjectRoute = item.to !== '/dashboard' && item.to !== '/projects/new';
          if (isProjectRoute && !resolvedProjectId) {
            return (
              <span
                key={i}
                className="sidebar-link opacity-50 cursor-not-allowed"
                aria-disabled="true"
                title="Create or open a database project first"
              >
                <Icon size={16} strokeWidth={1.8} />
                <span>{item.label}</span>
              </span>
            );
          }

          const toPath = isProjectRoute ? `/projects/${resolvedProjectId}${item.to}` : item.to;
          const isActive = isProjectRoute
            ? pathname.startsWith(toPath)
            : item.to === '/dashboard'
              ? pathname === '/dashboard'
              : pathname.startsWith(item.to);

          return (
            <Link
              key={i}
              href={toPath}
              className={`sidebar-link ${isActive ? 'sidebar-link-active' : ''}`}
              aria-current={isActive ? 'page' : undefined}
            >
              <Icon size={16} strokeWidth={1.8} />
              <span>{item.label}</span>
            </Link>
          );
        })}
      </nav>

      <div className="sidebar-footer">
        <AuthStatus />
      </div>
    </aside>
  );
}
