"use client";
/* ================================================================
   Learns on app load whether the backend requires sign-in, and who the
   stored token belongs to (review item R-01).

   `GET /api/v1/me` works without a token. When it says auth is required
   and names nobody, every page but /sign-in is sent to sign in. When it
   says auth is not required, the app runs exactly as it did before
   sign-in existed. If the backend cannot be reached the pages are shown
   anyway, so their own error panels say so.
   ================================================================ */

import { useEffect, useState, type ReactNode } from "react";
import { usePathname, useRouter } from "next/navigation";
import { Loader } from "lucide-react";

import { loadSession } from "../../api/client";
import {
  SIGN_IN_PATH,
  arrivalPath,
  redirectForSession,
  rememberSession,
} from "../../lib/auth";

type Phase = "checking" | "ready";

export default function AuthProvider({ children }: { children: ReactNode }) {
  const router = useRouter();
  const pathname = usePathname();
  const [phase, setPhase] = useState<Phase>("checking");
  // Where a redirect is taking us: the page is not shown until we get there,
  // so a protected page never renders (and fires 401s) on its way out.
  const [arriving, setArriving] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    loadSession()
      .then((me) => {
        if (cancelled) return;
        rememberSession(me);
        const target = redirectForSession(
          me,
          `${window.location.pathname}${window.location.search}`,
        );
        if (target) {
          setArriving(arrivalPath(target));
          router.replace(target);
          return;
        }
        setPhase("ready");
      })
      .catch(() => {
        // Unreachable backend: show the pages, whose error panels explain.
        if (!cancelled) setPhase("ready");
      });
    return () => {
      cancelled = true;
    };
    // Once per app load; sign-in and sign-out update the cache themselves.
  }, [router]);

  // Arrived where the redirect was taking us: show pages from now on.
  // Adjusted during render (React's pattern for state derived from a prop),
  // not in an effect, so the page does not render once in the old phase.
  if (arriving !== null && pathname === arriving) {
    setArriving(null);
    setPhase("ready");
  }

  if (phase === "checking" && pathname !== SIGN_IN_PATH) {
    return (
      <div className="loading-state">
        <Loader size={20} className="animate-spin" />
        <span>Checking sign-in&hellip;</span>
      </div>
    );
  }
  return <>{children}</>;
}
