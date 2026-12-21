import http from 'k6/http';
import { check, sleep } from 'k6';

const stages = __ENV.STAGES_JSON ? JSON.parse(__ENV.STAGES_JSON) : null;
const thresholds = __ENV.THRESHOLDS_JSON ? JSON.parse(__ENV.THRESHOLDS_JSON) : {};
const skipTls = __ENV.INSECURE_SKIP_TLS_VERIFY === 'true';

export const options = Object.assign(
  stages
    ? { stages }
    : {
        vus: __ENV.VUS ? parseInt(__ENV.VUS, 10) : 10,
        duration: __ENV.DURATION ? __ENV.DURATION : '10s',
      },
  Object.keys(thresholds).length > 0 ? { thresholds } : {},
  skipTls ? { insecureSkipTLSVerify: true } : {}
);

export default function () {
  const urls = __ENV.TARGET_URLS_JSON ? JSON.parse(__ENV.TARGET_URLS_JSON) : null;
  const targetUrl = urls && urls.length > 0 ? urls[__ITER % urls.length] : __ENV.TARGET_URL;
  if (!targetUrl) {
    return;
  }
  const method = (__ENV.METHOD || 'GET').toUpperCase();
  const headers = __ENV.HEADERS_JSON ? JSON.parse(__ENV.HEADERS_JSON) : {};
  const body = __ENV.BODY || null;

  const res = http.request(method, targetUrl, body, { headers });
  check(res, {
    'status is < 400': (r) => r.status >= 200 && r.status < 400,
  });
  sleep(0.1);
}
