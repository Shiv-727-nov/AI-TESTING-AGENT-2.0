"use client";
/* The signed-in actor and the sign-out control, for the sidebar footer. */

import { useSyncExternalStore } from 'react';
import { LogIn, LogOut } from 'lucide-react';
import Link from 'next/link';

import { SIGN_IN_PATH, cachedSession, clearToken, forgetSession, subscribeSession } from '../../lib/auth';
import { REVIEWER_PLACEHOLDER } from '../../lib/actor';

function initials(actor: string): string {
  const name = actor.includes(':') ? actor.slice(actor.indexOf(':') + 1) : actor;
  return name.slice(0, 2).toUpperCase() || '?';
}

export default function AuthStatus() {
  const session = useSyncExternalStore(subscribeSession, cachedSession, () => null);

  const signOut = () => {
    clearToken();
    forgetSession();
    // A full navigation drops every page's in-memory data with the token.
    window.location.assign(SIGN_IN_PATH);
  };

  const actor = session?.actor ?? null;
  const shown = actor ?? (session?.authRequired ? 'Not signed in' : REVIEWER_PLACEHOLDER);
  const role = actor
    ? 'Signed in'
    : session?.authRequired
      ? 'Sign-in required'
      : 'Sign-in not required';

  return (
    <div className="sidebar-footer-user">
      <div className="sidebar-avatar" aria-hidden="true">{initials(shown)}</div>
      <div className="sidebar-footer-info">
        <span className="sidebar-footer-name">{shown}</span>
        <span className="sidebar-footer-role">{role}</span>
      </div>
      {actor ? (
        <button
          type="button"
          className="btn btn-ghost btn-sm"
          onClick={signOut}
          title="Sign out"
          aria-label="Sign out"
        >
          <LogOut size={14} />
        </button>
      ) : session?.authRequired ? (
        <Link href={SIGN_IN_PATH} className="btn btn-ghost btn-sm" title="Sign in" aria-label="Sign in">
          <LogIn size={14} />
        </Link>
      ) : null}
    </div>
  );
}
