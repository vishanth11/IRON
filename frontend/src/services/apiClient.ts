export class ApiError extends Error {
  status: number;
  isNetworkError: boolean;

  constructor(message: string, status = 0, isNetworkError = false) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.isNetworkError = isNetworkError;
  }
}

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL as string | undefined;
  return (configured && configured.trim().length > 0 ? configured : 'http://127.0.0.1:8000').replace(/\/+$/, '');
}

const inflightGets = new Map<string, Promise<unknown>>();

export async function apiRequest<T>(
  path: string,
  options: {
    method?: 'GET' | 'POST';
    body?: unknown;
    timeoutMs?: number;
  } = {},
): Promise<T> {
  const method = options.method ?? 'GET';
  const url = `${getApiBaseUrl()}${path.startsWith('/') ? path : `/${path}`}`;
  const dedupeKey = method === 'GET' ? url : null;

  if (dedupeKey && inflightGets.has(dedupeKey)) {
    return inflightGets.get(dedupeKey) as Promise<T>;
  }

  const execute = async (): Promise<T> => {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), options.timeoutMs ?? 12000);
    try {
      const response = await fetch(url, {
        method,
        signal: controller.signal,
        headers: options.body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
        body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
      });
      const text = await response.text();
      let parsed: unknown = {};
      if (text) {
        try {
          parsed = JSON.parse(text);
        } catch {
          throw new ApiError(`Invalid JSON response from ${path}`, response.status, false);
        }
      }
      if (!response.ok) {
        const msg =
          typeof parsed === 'object' && parsed !== null && 'error' in parsed
            ? String((parsed as { error: unknown }).error)
            : `HTTP ${response.status} on ${path}`;
        throw new ApiError(msg, response.status, false);
      }
      return parsed as T;
    } catch (err) {
      if (err instanceof ApiError) throw err;
      const message =
        err instanceof DOMException && err.name === 'AbortError'
          ? `Request timed out calling ${path}`
          : `Backend unreachable at ${getApiBaseUrl()} (${err instanceof Error ? err.message : 'network error'})`;
      throw new ApiError(message, 0, true);
    } finally {
      clearTimeout(timer);
      if (dedupeKey) inflightGets.delete(dedupeKey);
    }
  };

  const promise = execute();
  if (dedupeKey) inflightGets.set(dedupeKey, promise);
  return promise;
}
