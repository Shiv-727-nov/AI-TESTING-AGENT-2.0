// Where the FastAPI backend listens. Read at build/start time, so each
// environment points the proxy at its own backend instead of the hardcoded
// development port (review item R-30).
const BACKEND_URL = (process.env.BACKEND_URL || 'http://127.0.0.1:8001').replace(/\/+$/, '');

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
        // Screenshots a local-mode run recorded (served by the API).
        source: '/evidence/:path*',
        destination: `${BACKEND_URL}/evidence/:path*`,
      },
      {
        source: '/demo/:path*',
        destination: `${BACKEND_URL}/demo/:path*`,
      },
    ]
  },
};
export default nextConfig;
