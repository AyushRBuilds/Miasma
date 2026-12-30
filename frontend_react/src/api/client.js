const API_BASE = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/+$/, "");
// Allow headroom for Render Free cold starts (~45–50s) plus upstream telemetry fetch.
const DEFAULT_TIMEOUT_MS = 75000;

async function requestJson(path, { signal, timeoutMs = DEFAULT_TIMEOUT_MS } = {}) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort("timeout"), timeoutMs);

  const onExternalAbort = () => controller.abort(signal?.reason || "aborted");
  if (signal) {
    if (signal.aborted) {
      clearTimeout(timeoutId);
      throw new DOMException("Request aborted", "AbortError");
    }
    signal.addEventListener("abort", onExternalAbort, { once: true });
  }

  try {
    const res = await fetch(`${API_BASE}${path}`, { signal: controller.signal });
    if (!res.ok) {
      let detail = `Request failed (${res.status})`;
      try {
        const errBody = await res.json();
        if (errBody?.detail) {
          detail = typeof errBody.detail === "string" ? errBody.detail : JSON.stringify(errBody.detail);
        }
      } catch {
        // keep default message
      }
      throw new Error(detail);
    }
    return await res.json();
  } catch (err) {
    if (controller.signal.aborted && controller.signal.reason === "timeout") {
      throw new Error("Request timed out while waiting for telemetry API.");
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
    if (signal) signal.removeEventListener("abort", onExternalAbort);
  }
}

export const api = {
  baseUrl: API_BASE,
  health: (opts) => requestJson("/", opts),
  stations: (opts) => requestJson("/stations", opts),
  geocode: (query, opts) => requestJson(`/geocode?q=${encodeURIComponent(query)}`, opts),
  current: (lat, lon, opts) => requestJson(`/current?latitude=${lat}&longitude=${lon}`, opts),
  forecast: (lat, lon, opts) => requestJson(`/forecast?latitude=${lat}&longitude=${lon}`, opts),
  hourly: (lat, lon, opts) => requestJson(`/hourly?latitude=${lat}&longitude=${lon}`, opts),
  leaderboard: (scope = "india", sort = "worst", limit = 100, opts, coords = null, q = "", sortBy = "us") => {
    const coordQs =
      scope === "nearby" && coords
        ? `&latitude=${coords.latitude}&longitude=${coords.longitude}`
        : "";
    const qQs = q && q.trim() ? `&q=${encodeURIComponent(q.trim())}` : "";
    return requestJson(`/leaderboard?scope=${scope}&sort=${sort}&sort_by=${sortBy}&limit=${limit}${coordQs}${qQs}`, opts);
  },
  cleanpath: ({ startLat, startLon, endLat, endLon, mode = "walking" }, opts) =>
    requestJson(
      `/cleanpath?start_lat=${startLat}&start_lon=${startLon}&end_lat=${endLat}&end_lon=${endLon}&mode=${mode}`,
      opts
    ),
};
