"use client";
/* ================================================================
   Sign in with an API token (review item R-01).

   The token is pasted, checked against `GET /api/v1/me`, and kept in
   sessionStorage only — it is never put in a URL, and closing the tab
   forgets it. `next` brings the user back to the page that sent them
   here, and is only followed when it is a path on this site.
   ================================================================ */

import { Suspense, useState, type FormEvent } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { KeyRound, Loader } from "lucide-react";

import { ApiError, getMe } from "../../api/client";
import {
  cachedSession,
  clearToken,
  rememberSession,
  safeNextPath,
  signInAccepted,
  writeToken,
} from "../../lib/auth";
import ApiErrorPanel from "../../components/feedback/ApiErrorPanel";

function SignInForm() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const next = safeNextPath(searchParams?.get("next"));

  const [token, setToken] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [message, setMessage] = useState<string | null>(null);

  const session = cachedSession();

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (submitting) return;
    setError(null);
    setMessage(null);
    if (!token.trim()) {
      setMessage("Paste your API token first.");
      return;
    }
    setSubmitting(true);
    try {
      writeToken(token);
      const me = await getMe();
      if (!signInAccepted(me)) {
        clearToken();
        setMessage("The backend did not accept this token.");
        return;
      }
      rememberSession(me);
      setToken("");
      router.replace(next);
    } catch (err) {
      clearToken();
      if (err instanceof ApiError && err.status === 401) {
        setMessage(
          "The backend did not accept this token. Check it and try again.",
        );
      } else {
        setError(err);
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="card" style={{ maxWidth: 480, margin: "2rem auto" }}>
      <div className="card-header">
        <h2 className="card-title">Sign in</h2>
      </div>
      <form
        onSubmit={handleSubmit}
        className="flex flex-col gap-3"
        style={{ padding: "1rem" }}
      >
        {session && !session.authRequired && (
          <p className="text-sm text-text-secondary">
            This backend does not require sign-in. You can still sign in so your
            edits and approvals carry your name.
          </p>
        )}
        <label htmlFor="api-token" className="text-sm font-medium">
          API token
        </label>
        <input
          id="api-token"
          name="api-token"
          type="password"
          className="input"
          autoComplete="off"
          spellCheck={false}
          value={token}
          onChange={(e) => setToken(e.target.value)}
          aria-describedby="api-token-help"
          aria-invalid={message != null}
          disabled={submitting}
        />
        <p id="api-token-help" className="text-xs text-text-secondary">
          Kept for this browser tab only, and sent to the backend as a bearer
          token. Closing the tab signs you out.
        </p>
        {message && (
          <p role="alert" className="text-sm text-red-600">
            {message}
          </p>
        )}
        {error != null && (
          <ApiErrorPanel
            error={error}
            title="Sign in"
            onDismiss={() => setError(null)}
          />
        )}
        <button type="submit" className="btn btn-primary" disabled={submitting}>
          {submitting ? (
            <Loader size={14} className="animate-spin" />
          ) : (
            <KeyRound size={14} />
          )}
          Sign in
        </button>
      </form>
    </div>
  );
}

export default function SignInPage() {
  // `useSearchParams` needs a Suspense boundary for the page to prerender.
  return (
    <Suspense fallback={null}>
      <SignInForm />
    </Suspense>
  );
}
