"use client";
import { useRouter } from 'next/navigation';

import { useCallback, useEffect, useState } from 'react';

import {
  FolderPlus,
  GitBranch,
  ClipboardCheck,
  FileText,
  Loader,
  ArrowRight,
  RefreshCw,
} from 'lucide-react';
import type { Project } from '../../types';
import { getProjects } from '../../api/services/projectService';
import ApiErrorPanel from '../../components/feedback/ApiErrorPanel';
import { dashboardStats, nextStepFor } from '../../lib/projectStatus';

const statusConfig: Record<string, { label: string; color: string }> = {
  draft: { label: 'Draft', color: 'badge-neutral' },
  ingesting: { label: 'Ingesting', color: 'badge-info' },
  processing: { label: 'Processing', color: 'badge-info' },
  flow_review: { label: 'Flow Review', color: 'badge-warning' },
  test_review: { label: 'Test Review', color: 'badge-warning' },
  export_ready: { label: 'Export Ready', color: 'badge-success' },
  completed: { label: 'Completed', color: 'badge-success' },
};

export default function DashboardPage() {
  const router = useRouter();
  const [projects, setProjects] = useState<Project[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);

  /**
   * The list had no `.catch`, so a backend that is not running left the
   * page on "Loading projects..." for ever and the rejection went to the
   * console as an unhandled promise.
   *
   * Every state update happens once the read settles, never synchronously
   * inside the effect: the initial state is already "loading, no error".
   * `live` drops a response that lands after the page has gone.
   */
  const read = useCallback(
    (live: () => boolean = () => true) =>
      getProjects()
        .then((rows) => {
          if (live()) setProjects(rows);
        })
        .catch((err) => {
          if (!live()) return;
          setError(err);
          setProjects([]);
        })
        .finally(() => {
          if (live()) setLoading(false);
        }),
    [],
  );

  /** The Refresh button: show the loading state again, then read. */
  const load = () => {
    setLoading(true);
    setError(null);
    return read();
  };

  useEffect(() => {
    let live = true;
    read(() => live);
    return () => {
      live = false;
    };
  }, [read]);

  const stats = dashboardStats(projects);

  if (loading) {
    return (
      <div className="loading-state">
        <Loader size={20} className="animate-spin" />
        <span>Loading projects...</span>
      </div>
    );
  }

  return (
    <div className="page-dashboard">
      {error != null && (
        <ApiErrorPanel error={error} title="Projects" onDismiss={() => setError(null)} />
      )}

      {/* Stats row */}
      <div className="stats-row">
        <div className="stat-card">
          <div className="stat-card-icon" style={{ background: 'var(--color-primary-subtle)', color: 'var(--color-primary)' }}>
            <FileText size={18} />
          </div>
          <div className="stat-card-content">
            <span className="stat-card-value">{stats.total}</span>
            <span className="stat-card-label">Total Projects</span>
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-card-icon" style={{ background: 'var(--color-warning-subtle)', color: 'var(--color-warning)' }}>
            <GitBranch size={18} />
          </div>
          <div className="stat-card-content">
            <span className="stat-card-value">{stats.inReview}</span>
            <span className="stat-card-label">In Review</span>
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-card-icon" style={{ background: 'var(--color-info-subtle)', color: 'var(--color-info)' }}>
            <Loader size={18} />
          </div>
          <div className="stat-card-content">
            <span className="stat-card-value">{stats.processing}</span>
            <span className="stat-card-label">Processing</span>
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-card-icon" style={{ background: 'var(--color-success-subtle)', color: 'var(--color-success)' }}>
            <ClipboardCheck size={18} />
          </div>
          <div className="stat-card-content">
            <span className="stat-card-value">{stats.completed}</span>
            <span className="stat-card-label">Completed</span>
          </div>
        </div>
      </div>

      {/* Projects table */}
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">Projects</h2>
          <div className="flex items-center gap-2">
            <button className="btn btn-secondary btn-sm" onClick={load}>
              <RefreshCw size={14} />
              Refresh
            </button>
            <button className="btn btn-primary btn-sm" onClick={() => router.push('/projects/new')}>
              <FolderPlus size={14} />
              New Project
            </button>
          </div>
        </div>
        <div className="table-wrapper">
          <table className="data-table">
            <thead>
              <tr>
                <th>Project</th>
                <th>Application</th>
                <th>Status</th>
                <th>Docs</th>
                <th>Segments</th>
                <th>Screens</th>
                <th>Tests</th>
                <th>Updated</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {projects.map((project) => {
                const sc = statusConfig[project.status] ?? statusConfig.draft;
                return (
                  <tr
                    key={project.id}
                    className="cursor-pointer hover:bg-gray-50"
                    onClick={() => router.push(nextStepFor(project))}
                  >
                    <td>
                      <div className="table-cell-primary">{project.name}</div>
                      {project.description && (
                        <div className="table-cell-secondary">{project.description}</div>
                      )}
                    </td>
                    <td>{project.application_name}</td>
                    <td>
                      <span className={`badge ${sc.color}`}>{sc.label}</span>
                    </td>
                    <td className="text-center">{project.document_count}</td>
                    <td className="text-center">{project.segment_count}</td>
                    <td className="text-center">{project.screen_count}</td>
                    <td className="text-center">{project.test_count}</td>
                    <td className="text-text-secondary text-xs">
                      {new Date(project.updated_at).toLocaleDateString()}
                    </td>
                    <td>
                      <button
                        className="btn btn-ghost btn-sm"
                        onClick={(e) => {
                          e.stopPropagation();
                          router.push(nextStepFor(project));
                        }}
                        title="Open this project at its next step"
                      >
                        <ArrowRight size={14} />
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {projects.length === 0 && (
          <div className="empty-state">
            <FolderPlus size={32} className="text-text-muted" />
            <p>
              {error != null
                ? 'Projects could not be loaded, so none are listed. This is not the same as there being none.'
                : 'No projects yet.'}
            </p>
            <button className="btn btn-primary" onClick={() => router.push('/projects/new')}>
              Create your first project
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
