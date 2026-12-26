// Where the Phase 1 FastAPI backend and Phase 2 execution service listen.
// Read at build/start time, so each environment points the proxies at its own
// services instead of hardcoded ports (review item R-30).
const BACKEND_URL = (process.env.BACKEND_URL || 'http://127.0.0.1:8001').replace(/\/+$/, '');
const EXECUTION_URL = (
  process.env.EXECUTION_URL ||
  process.env.EXECUTION_BASE_URL ||
  'http://127.0.0.1:8000'
).replace(/\/+$/, '');

/** @type {import('next').NextConfig} */
const nextConfig = {
  // Flow reconstruction and test generation are single long HTTP requests — one
  // Gemini call each, tens of seconds. The dev proxy's default cut-off is 30s,
  // and a cut-off mid-generation is not a slow response: the client disconnect
  // rolls the run back, so the money is spent and nothing is persisted.
  experimental: {
    proxyTimeout: 600_000,
  },
  async rewrites() {
    return [
      {
        source: '/api/:path*',
        destination: `${BACKEND_URL}/api/:path*`,
      },
      {
        source: '/demo/:path*',
        destination: `${BACKEND_URL}/demo/:path*`,
      },
      {
        source: '/execute-tests',
        destination: `${EXECUTION_URL}/execute-tests`,
      },
      {
        source: '/crawl-site',
        destination: `${EXECUTION_URL}/crawl-site`,
      },
      {
        source: '/parse-document',
        destination: `${EXECUTION_URL}/parse-document`,
      },
      {
        source: '/parse-text',
        destination: `${EXECUTION_URL}/parse-text`,
      },
      {
        source: '/runs',
        destination: `${EXECUTION_URL}/runs`,
      },
      {
        source: '/runs/:path*',
        destination: `${EXECUTION_URL}/runs/:path*`,
      },
      {
        source: '/report/:path*',
        destination: `${EXECUTION_URL}/report/:path*`,
      },
      {
        source: '/evidence/:path*',
        destination: `${EXECUTION_URL}/evidence/:path*`,
      },
      {
        source: '/hitl/:path*',
        destination: `${EXECUTION_URL}/hitl/:path*`,
      },
    ];
  },
};
export default nextConfig;
