/**
 * Single definition for the Arcutis / SDA FastAPI base URL used in local development.
 *
 * - **Server-side proxy**: set ``SDA_BACKEND_URL`` in ``.env.local`` (recommended).
 * - **Browser-direct mode** (opt-in): set ``NEXT_PUBLIC_SERVER_URL`` — if omitted, falls
 *   back to this same default when ``NEXT_PUBLIC_QUERY_DIRECT_BACKEND=1``.
 */
export const DEFAULT_SDA_BACKEND_URL = 'http://127.0.0.1:8001';

/** Strip trailing slash; return canonical ``origin``. */
export function normalizeBackendOrigin(input: string | undefined | null): string {
  const trimmed = (input ?? '').trim().replace(/\/$/, '');
  const base = trimmed.length > 0 ? trimmed : DEFAULT_SDA_BACKEND_URL;
  try {
    return new URL(base).origin;
  } catch {
    try {
      const hostPort = base.replace(/^\/\//, '');
      return new URL(`http://${hostPort}`).origin;
    } catch {
      return DEFAULT_SDA_BACKEND_URL;
    }
  }
}

/** Resolved origin for Next.js Route Handlers (reads ``process.env.SDA_BACKEND_URL``). */
export function getServerSdaBackendUrl(): string {
  return normalizeBackendOrigin(process.env.SDA_BACKEND_URL);
}

/**
 * Try both hostname spellings — on Windows Node sometimes behaves differently for
 * ``127.0.0.1`` vs ``localhost``.
 */
export function backendBaseCandidates(primary: string): string[] {
  const out: string[] = [primary];
  try {
    const u = new URL(primary);
    if (u.hostname === '127.0.0.1') {
      u.hostname = 'localhost';
      out.push(u.origin);
    } else if (u.hostname === 'localhost') {
      u.hostname = '127.0.0.1';
      out.push(u.origin);
    }
  } catch {
    /* ignore */
  }
  return [...new Set(out)];
}
