"use client";
import { usePathname } from 'next/navigation';

import { ChevronRight } from 'lucide-react';

const routeTitles: Record<string, string> = {
  '/dashboard': 'Dashboard',
  '/projects/new': 'New Project',
  '/sign-in': 'Sign In',
  '/sources': 'Source Segments',
  '/processing': 'Flow Reconstruction',
  '/flow-review': 'Flow Review',
  '/test-review': 'Test Review',
  '/export': 'Export',
  '/budget': 'Budget & Configuration',
  '/execution-setup': 'Execution Setup',
  '/execution': 'Execution',
  '/report': 'Developer Report',
};

/**
 * The step name for a project route.
 *
 * `/projects/{uuid}/flow-review` matched nothing in `routeTitles`, so
 * every project page was titled "AI Testing Agent" and the breadcrumb
 * showed the raw UUID. The last segment is the step.
 */
function titleFor(pathname: string): string {
  const direct = routeTitles[pathname];
  if (direct) return direct;
  const project = pathname.match(/^\/projects\/[^/]+\/([^/]+)$/);
  if (project) return routeTitles[`/${project[1]}`] ?? 'AI Testing Agent';
  return 'AI Testing Agent';
}

export default function Header() {
  const pathname = usePathname();
  const title = titleFor(pathname);

  // Build breadcrumb from pathname
  const segments = pathname.split('/').filter(Boolean);
  const breadcrumbs = segments.map((seg, i) => {
    const path = '/' + segments.slice(0, i + 1).join('/');
    const label = routeTitles[path] ?? seg.replace(/-/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
    return { path, label };
  });

  return (
    <header className="app-header">
      <div className="app-header-left">
        <h1 className="app-header-title">{title}</h1>
        {breadcrumbs.length > 0 && (
          <div className="app-header-breadcrumb">
            <span className="app-header-breadcrumb-item">Home</span>
            {breadcrumbs.map((bc) => (
              <span key={bc.path} className="app-header-breadcrumb-item">
                <ChevronRight size={12} />
                {bc.label}
              </span>
            ))}
          </div>
        )}
      </div>
    </header>
  );
}
