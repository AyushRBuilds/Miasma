import React, { useEffect, useMemo, useRef, useState } from "react";
import { MapContainer, TileLayer, CircleMarker, Popup, useMap } from "react-leaflet";
import { Trophy, Loader2, Search, MapPin, Globe2, Radio, Clock, Maximize2, Minimize2 } from "lucide-react";
import { api } from "../api/client";
import { formatObservedTime, getCategoryStyle } from "../utils/aqiTheme";

function FitScopeView({ scope, lat, lon }) {
  const map = useMap();
  useEffect(() => {
    if (scope === "world") {
      map.setView([20, 15], 2, { animate: true });
    } else if (scope === "nearby") {
      map.setView([lat, lon], 10, { animate: true });
    } else {
      map.setView([22.5, 79.0], 5, { animate: true });
    }
  }, [map, scope, lat, lon]);

  useEffect(() => {
    const container = map.getContainer();
    if (typeof ResizeObserver === "undefined" || !container) return;
    const ro = new ResizeObserver(() => {
      map.invalidateSize({ pan: false });
    });
    ro.observe(container);
    return () => ro.disconnect();
  }, [map]);

  return null;
}

export default function StationLeaderboard({
  location,
  aqiScale = "in",
  onSelectStation,
  compact = false,
}) {
  const [scope, setScope] = useState("india");
  const [sort, setSort] = useState("worst");
  const [filterText, setFilterText] = useState("");
  const [debouncedQuery, setDebouncedQuery] = useState("");
  const [worldLimit, setWorldLimit] = useState(150);
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState("");
  const [mapExpanded, setMapExpanded] = useState(false);
  const loadingMoreRef = useRef(false);

  useEffect(() => {
    if (!mapExpanded) return;
    const prevBodyOverflow = document.body.style.overflow;
    const prevHtmlOverflow = document.documentElement.style.overflow;
    document.body.style.overflow = "hidden";
    document.documentElement.style.overflow = "hidden";
    const onKey = (e) => {
      if (e.key === "Escape") setMapExpanded(false);
    };
    window.addEventListener("keydown", onKey);
    return () => {
      document.body.style.overflow = prevBodyOverflow;
      document.documentElement.style.overflow = prevHtmlOverflow;
      window.removeEventListener("keydown", onKey);
    };
  }, [mapExpanded]);

  const lat = location?.latitude ?? 19.0176;
  const lon = location?.longitude ?? 72.8179;

  useEffect(() => {
    const timer = setTimeout(() => setDebouncedQuery(filterText.trim()), 250);
    return () => clearTimeout(timer);
  }, [filterText]);

  const effectiveLimit =
    scope === "india"
      ? 1000
      : scope === "world"
      ? worldLimit
      : 500;

  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();
    const isAppend = loadingMoreRef.current;
    loadingMoreRef.current = false;
    if (isAppend) {
      setLoadingMore(true);
    } else {
      setLoading(true);
    }
    setError("");
    api
      .leaderboard(
        scope,
        sort,
        effectiveLimit,
        { signal: controller.signal },
        scope === "nearby" ? { latitude: lat, longitude: lon } : null,
        debouncedQuery,
        aqiScale
      )
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err) => {
        if (!cancelled && err.name !== "AbortError") {
          setError(err.message || "Unable to load live station leaderboard.");
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
          setLoadingMore(false);
        }
      });
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [scope, sort, effectiveLimit, lat, lon, debouncedQuery, aqiScale]);

  const stations = data?.stations || [];
  const totalCount = data?.total_active_stations ?? 0;
  const cpcbCount = data?.cpcb_count ?? 0;
  const waqiCount = data?.waqi_count ?? 0;
  const activeScaleLabel = aqiScale === "in" && cpcbCount > 0 ? "IN/US AQI" : "US AQI";

  // Live summary stats computed strictly from returned stations (never hardcoded!)
  const liveStats = useMemo(() => {
    if (!stations.length) return null;
    const scored = stations.map((s) => {
      const useIn = aqiScale === "in" && s.in_aqi != null;
      return {
        name: s.name.split(",")[0].replace(" (CPCB Official)", ""),
        val: useIn ? s.in_aqi : s.us_aqi,
      };
    });
    const avg = Math.round(scored.reduce((acc, r) => acc + r.val, 0) / scored.length);
    const worst = scored.reduce((a, b) => (b.val > a.val ? b : a), scored[0]);
    const cleanest = scored.reduce((a, b) => (b.val < a.val ? b : a), scored[0]);
    return { avg, worst, cleanest };
  }, [stations, aqiScale]);

  const tableBlock = (darkTheme) => (
    <section
      className={`${
        darkTheme ? "miasma-obsidian" : "miasma-card"
      } flex h-full flex-col rounded-[22px] p-3.5 sm:rounded-[28px] sm:p-5`}
    >
      <div className={`flex flex-col gap-2.5 sm:gap-3 ${compact ? "" : "sm:flex-row sm:items-center sm:justify-between"}`}>
        <div className="min-w-0">
          <h2 className={`flex items-center gap-2 font-display text-base font-bold leading-snug sm:text-lg sm:font-extrabold ${darkTheme ? "text-white" : "text-[#051F20]"}`}>
            <Trophy className={`h-4.5 w-4.5 shrink-0 sm:h-5 sm:w-5 ${darkTheme ? "text-[#F8E347]" : "text-amber-500"}`} />
            Live Station Leaderboard
          </h2>
          <p className={`mt-0.5 text-[11.5px] sm:text-xs ${darkTheme ? "text-[#DAF1DE]/75" : "text-[#163832]/65"}`}>
            {totalCount > 0 ? (
              <>
                Showing {stations.length} of <strong className="tabular-nums">{totalCount.toLocaleString()}</strong>
                {cpcbCount > 0 ? ` · ${cpcbCount} CPCB` : ""}
                {waqiCount > 0 ? ` · ${waqiCount.toLocaleString()} WAQI` : ""}
              </>
            ) : (
              "Official CPCB India & global WAQI stations. Tap to inspect."
            )}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 sm:gap-2">
          <div className={`flex rounded-full border p-0.5 text-[11px] font-semibold sm:text-xs ${darkTheme ? "border-[#8EB69B]/25 bg-[#163832]" : "border-[#DCE6DF] bg-[#EAF1EC]"}`}>
            {[
              { id: "india", label: "India" },
              { id: "world", label: "World" },
              { id: "nearby", label: "Nearby" },
            ].map((sc) => (
              <button
                key={sc.id}
                type="button"
                onClick={() => {
                  setScope(sc.id);
                  setWorldLimit(150);
                }}
                className={`cursor-pointer rounded-full px-2.5 py-1 transition sm:px-3 ${
                  scope === sc.id
                    ? darkTheme
                      ? "bg-[#F8E347] text-[#051F20] shadow-xs"
                      : "bg-[#051F20] text-[#FAF7EE] shadow-xs"
                    : darkTheme
                    ? "text-[#DAF1DE]/75 hover:text-white"
                    : "text-[#163832]/75 hover:text-[#051F20]"
                }`}
              >
                {sc.label}
              </button>
            ))}
          </div>

          <div className={`flex rounded-full border p-0.5 text-[11px] font-semibold sm:text-xs ${darkTheme ? "border-[#8EB69B]/25 bg-[#163832]" : "border-[#DCE6DF] bg-[#EAF1EC]"}`}>
            {[
              { id: "worst", label: "Worst" },
              { id: "cleanest", label: "Cleanest" },
            ].map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setSort(opt.id)}
                className={`cursor-pointer rounded-full px-2.5 py-1 transition sm:px-3 ${
                  sort === opt.id
                    ? "bg-white text-[#051F20] shadow-xs"
                    : darkTheme
                    ? "text-[#DAF1DE]/70 hover:text-white"
                    : "text-[#163832]/75 hover:text-[#051F20]"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Search bar (16px on mobile prevents iOS Safari auto-zoom) */}
      <div
        className={`mt-3 flex items-center gap-2 rounded-full border px-3.5 py-2 sm:mt-3.5 ${
          darkTheme
            ? "border-[#8EB69B]/30 bg-[#163832]/85 focus-within:border-[#F8E347]"
            : "border-[#DCE6DF] bg-[#F7FAF8] focus-within:border-[#105243] focus-within:bg-white"
        }`}
      >
        <Search className={`h-3.5 w-3.5 shrink-0 ${darkTheme ? "text-[#8EB69B]" : "text-[#163832]/50"}`} />
        <input
          type="text"
          value={filterText}
          onChange={(e) => setFilterText(e.target.value)}
          placeholder={
            scope === "world"
              ? "Search global stations..."
              : "Search India stations..."
          }
          className={`w-full bg-transparent text-[16px] font-medium leading-tight outline-none sm:text-xs ${
            darkTheme
              ? "text-white placeholder:text-[#8EB69B]/70"
              : "text-[#051F20] placeholder:text-[#163832]/45"
          }`}
        />
      </div>

      {data?.has_delayed_data && (
        <div className="mt-2.5 rounded-xl border border-amber-300/60 bg-[#FEF7D6] px-3 py-1.5 text-[11px] font-medium text-amber-900">
          Showing last reported station readings (feed delayed upstream).
        </div>
      )}

      {error && (
        <div className="mt-3 rounded-2xl border border-[#D7340B]/30 bg-orange-50 px-3 py-2 text-xs text-[#D7340B]">
          {error}
        </div>
      )}

      {loading ? (
        <div className={`flex items-center justify-center py-14 text-xs ${darkTheme ? "text-[#DAF1DE]" : "text-[#163832]/70"}`}>
          <Loader2 className={`mr-2 h-4 w-4 animate-spin ${darkTheme ? "text-[#F8E347]" : "text-[#105243]"}`} />
          {scope === "world"
            ? "Sweeping global stations (Americas, Europe, Asia, Oceania)..."
            : "Fetching live station rankings..."}
        </div>
      ) : (
        <>
          <div
            className={`mt-3 flex-1 overflow-x-auto overflow-y-auto rounded-2xl border ${
              stations.length > 0 ? "min-h-[360px]" : "min-h-0"
            } ${
              darkTheme ? "border-[#8EB69B]/20" : "border-[#DCE6DF]"
            } ${compact ? "max-h-[480px] xl:max-h-[560px]" : "max-h-[460px] sm:max-h-[520px]"}`}
          >
            <table className="w-full text-left text-xs">
              <thead
                className={`sticky top-0 z-10 text-[10px] font-bold uppercase tracking-wider ${
                  darkTheme ? "bg-[#0B2B26] text-[#8EB69B]" : "bg-[#F7FAF8] text-[#163832]/65"
                }`}
              >
                <tr>
                  <th className="w-8 px-2.5 py-2.5 sm:w-auto sm:px-3.5">#</th>
                  <th className="px-1.5 py-2.5 sm:px-2">Station</th>
                  <th className="hidden px-2 py-2.5 text-right sm:table-cell">PM2.5</th>
                  <th className="px-2.5 py-2.5 text-right sm:px-3.5">{activeScaleLabel}</th>
                </tr>
              </thead>
              <tbody className={`divide-y ${darkTheme ? "divide-[#8EB69B]/15" : "divide-[#EAF1EC]"}`}>
                {stations.map((s) => {
                  const useIn = aqiScale === "in" && s.in_aqi != null;
                  const displayVal = useIn ? s.in_aqi : s.us_aqi;
                  const displayCat = useIn ? s.in_category : s.category;
                  const st = getCategoryStyle(displayCat);
                  const isCpcb = s.source === "cpcb_official";
                  return (
                    <tr
                      key={`${s.source}-${s.name}-${s.latitude}-${s.longitude}`}
                      onClick={() => {
                        const shortName = s.name.split(",")[0].replace(" (CPCB Official)", "");
                        onSelectStation({
                          name: shortName,
                          latitude: s.latitude,
                          longitude: s.longitude,
                        });
                      }}
                      className={`cursor-pointer transition ${
                        darkTheme ? "hover:bg-[#163832]/70" : "hover:bg-[#F2F6F3]"
                      }`}
                    >
                      <td className={`tabular-nums px-2.5 py-2.5 font-medium sm:px-3.5 ${darkTheme ? "text-[#8EB69B]" : "text-[#163832]/50"}`}>
                        {s.rank}
                      </td>
                      <td className="min-w-0 px-1.5 py-2.5 sm:px-2">
                        <div className={`flex items-center gap-1.5 font-semibold ${darkTheme ? "text-[#FAF7EE]" : "text-[#051F20]"}`}>
                          <MapPin
                            className={`h-3.5 w-3.5 shrink-0 ${
                              isCpcb ? "text-[#10B981]" : darkTheme ? "text-[#F8E347]" : "text-indigo-500"
                            }`}
                          />
                          <span className="line-clamp-1">{s.name}</span>
                          <span
                            className={`shrink-0 rounded-full px-1.5 py-0.5 text-[9px] font-bold ${
                              isCpcb
                                ? "bg-[#105243] text-[#DAF1DE]"
                                : darkTheme
                                ? "bg-[#163832] text-[#8EB69B]"
                                : "bg-slate-100 text-slate-600"
                            }`}
                          >
                            {isCpcb ? "CPCB" : "WAQI"}
                          </span>
                        </div>
                        <div className={`ml-5 mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[10px] ${
                          darkTheme ? "text-[#8EB69B]/75" : "text-[#163832]/55"
                        }`}>
                          {s.est_pm25_ug_m3 != null && (
                            <span className="tabular-nums font-semibold sm:hidden">
                              PM2.5 {s.est_pm25_ug_m3.toFixed(0)} µg/m³
                            </span>
                          )}
                          {s.is_delayed && s.age_hours != null ? (
                            <span className="font-medium text-amber-400">
                              ~{Math.round(s.age_hours)}h ago
                            </span>
                          ) : s.observed_at ? (
                            <span className="inline-flex items-center gap-1">
                              <Clock className="h-2.5 w-2.5 shrink-0" />
                              <span>{formatObservedTime(s.observed_at)}</span>
                            </span>
                          ) : null}
                        </div>
                      </td>
                      <td className={`tabular-nums hidden whitespace-nowrap px-2 py-2.5 text-right sm:table-cell ${darkTheme ? "text-[#DAF1DE]/75" : "text-[#163832]/65"}`}>
                        {s.est_pm25_ug_m3 != null ? `${s.est_pm25_ug_m3.toFixed(0)} µg/m³` : "—"}
                      </td>
                      <td className="px-2.5 py-2.5 text-right sm:px-3.5">
                        <span
                          title={useIn ? `CPCB NAQI (${displayCat}) · US EPA ${s.us_aqi}` : `US EPA (${displayCat})`}
                          className={`tabular-nums inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-bold sm:px-2.5 sm:text-xs ${st.bg} ${st.text} ${st.border}`}
                        >
                          {displayVal}
                          <span className="text-[9px] font-semibold opacity-75">{useIn ? "IN" : "US"}</span>
                        </span>
                      </td>
                    </tr>
                  );
                })}
                {!stations.length && (
                  <tr>
                    <td colSpan={4} className={`px-4 py-8 text-center ${darkTheme ? "text-[#8EB69B]" : "text-[#163832]/60"}`}>
                      {debouncedQuery
                        ? `No stations matching "${debouncedQuery}" in ${scope}.`
                        : scope === "nearby"
                        ? `No stations currently reporting near ${location?.name || "this area"} — try India or World.`
                        : "No matching active stations found."}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>

            {scope === "world" && totalCount > stations.length && stations.length < 1000 && (
              <div
                className={`flex justify-center border-t p-3 ${
                  darkTheme ? "border-[#8EB69B]/15 bg-[#051F20]/40" : "border-[#EAF1EC] bg-[#F7FAF8]/70"
                }`}
              >
                <button
                  type="button"
                  disabled={loadingMore}
                  onClick={() => {
                    loadingMoreRef.current = true;
                    setWorldLimit((prev) => Math.min(1000, prev + 350));
                  }}
                  className={`inline-flex cursor-pointer items-center gap-1.5 rounded-full px-4 py-1.5 text-xs font-semibold transition disabled:opacity-75 ${
                    darkTheme
                      ? "bg-[#163832] text-[#F8E347] hover:bg-[#105243]"
                      : "bg-[#051F20] text-[#F8E347] hover:bg-[#105243]"
                  }`}
                >
                  {loadingMore && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                  {loadingMore
                    ? "Loading more stations..."
                    : `Load more (${stations.length} / ${Math.min(1000, totalCount).toLocaleString()} shown)`}
                </button>
              </div>
            )}
          </div>
        </>
      )}
    </section>
  );

  if (compact) return tableBlock(false);

  // Full Stations Tab: Crextio + GeoWeather Twin (KPI Ribbon + Warm Ivory Pin Map + Evergreen Obsidian Leaderboard)
  return (
    <div className="space-y-3.5 sm:space-y-4">
      {/* Live Status + KPI Ribbon */}
      <div className="miasma-card flex flex-wrap items-center justify-between gap-2.5 rounded-2xl p-3 sm:gap-3 sm:px-4 sm:py-3">
        <div className="flex flex-wrap items-center gap-2 text-[11.5px] font-semibold text-[#051F20] sm:text-xs">
          <span className="inline-flex items-center gap-1 rounded-full bg-[#105243] px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-[#DAF1DE]">
            <Radio className="h-3 w-3 animate-pulse text-[#F8E347]" />
            Live Feed
          </span>
          <span className="tabular-nums">
            {totalCount.toLocaleString()} active stations
            {cpcbCount > 0 ? ` · ${cpcbCount} CPCB India` : ""}
            {waqiCount > 0 ? ` · ${waqiCount.toLocaleString()} WAQI Global` : ""}
          </span>
        </div>

        {liveStats && (
          <div className="flex flex-wrap items-center gap-1.5 text-[11px] sm:gap-2 sm:text-xs">
            <span className="tabular-nums rounded-full bg-[#EAF1EC] px-2.5 py-1 font-bold text-[#051F20] sm:px-3">
              Avg: {liveStats.avg}
            </span>
            <span className="tabular-nums rounded-full bg-[#F5E2E4] px-2.5 py-1 font-bold text-[#6C151E] sm:px-3">
              Worst: {liveStats.worst.name} ({liveStats.worst.val})
            </span>
            <span className="tabular-nums rounded-full bg-[#DAF1DE] px-2.5 py-1 font-bold text-[#105243] sm:px-3">
              Cleanest: {liveStats.cleanest.name} ({liveStats.cleanest.val})
            </span>
          </div>
        )}
      </div>

      <div className="grid gap-3.5 sm:gap-5 xl:grid-cols-[1.15fr_1fr]">
        {/* Left: Crextio-inspired Warm Ivory Interactive Map Pin Explorer */}
        {mapExpanded && (
          <div
            aria-hidden="true"
            onClick={() => setMapExpanded(false)}
            className="fixed inset-0 z-[1190] bg-[#051F20]/65 backdrop-blur-sm"
          />
        )}
        <section
          className={`miasma-cream flex flex-col transition-[box-shadow,border-radius] duration-200 ${
            mapExpanded
              ? "fixed inset-2 z-[1200] overscroll-none rounded-[22px] p-3 pt-[max(0.75rem,env(safe-area-inset-top))] pb-[max(0.75rem,env(safe-area-inset-bottom))] shadow-2xl sm:inset-4 sm:rounded-[28px] sm:p-4"
              : "relative z-0 h-full rounded-[22px] p-3.5 sm:rounded-[28px] sm:p-5"
          }`}
        >
          <div className="mb-2.5 flex items-start justify-between gap-2 sm:mb-3 sm:items-center">
            <div className="min-w-0">
              <h2 className="flex items-center gap-2 font-display text-base font-bold leading-snug text-[#051F20] sm:text-lg sm:font-extrabold">
                <Globe2 className="h-4.5 w-4.5 shrink-0 text-[#105243] sm:h-5 sm:w-5" />
                {scope === "world"
                  ? "Global Station Map"
                  : scope === "nearby"
                  ? `Stations Near ${location?.name || "You"}`
                  : "India Official CPCB Map"}
              </h2>
              <p className="mt-0.5 text-[11.5px] text-[#163832]/65 sm:text-xs">
                Plotting top {Math.min(250, stations.length)} active stations — tap any pin to forecast.
              </p>
            </div>
            <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
              <span className="tabular-nums hidden rounded-full bg-white px-2.5 py-1 text-[10.5px] font-bold text-[#105243] shadow-xs sm:inline-block sm:px-3 sm:text-[11px]">
                {scope.toUpperCase()} · {stations.length} visible
              </span>
              <button
                type="button"
                onClick={() => setMapExpanded((v) => !v)}
                aria-label={mapExpanded ? "Exit expanded map" : "Expand map"}
                title={mapExpanded ? "Exit expanded view (Esc)" : "Expand map full screen"}
                className={`flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-full border transition ${
                  mapExpanded
                    ? "border-[#F8E347] bg-[#051F20] text-[#F8E347] shadow-sm"
                    : "border-[#DCE6DF] bg-white text-[#105243] hover:bg-[#DAF1DE]/70 hover:text-[#051F20]"
                }`}
              >
                {mapExpanded ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
              </button>
            </div>
          </div>

          <div
            className={`isolate flex-1 overflow-hidden rounded-2xl border border-[#DCE6DF] ${
              mapExpanded ? "min-h-[260px]" : "h-[320px] min-h-[320px] sm:h-[440px] xl:h-auto xl:min-h-[520px]"
            }`}
          >
            <MapContainer
              center={[22.5, 79.0]}
              zoom={5}
              scrollWheelZoom
              className="miasma-light-tiles h-full w-full"
            >
              <TileLayer
                attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
                url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
              />
              <FitScopeView scope={scope} lat={lat} lon={lon} />

              {stations.slice(0, 250).map((s) => {
                const useIn = aqiScale === "in" && s.in_aqi != null;
                const displayVal = useIn ? s.in_aqi : s.us_aqi;
                const displayCat = useIn ? s.in_category : s.category;
                const st = getCategoryStyle(displayCat);
                return (
                  <CircleMarker
                    key={`pin-${s.source}-${s.name}-${s.latitude}-${s.longitude}`}
                    center={[s.latitude, s.longitude]}
                    radius={6.5}
                    pathOptions={{
                      color: "#ffffff",
                      weight: 1.5,
                      fillColor: st.hex,
                      fillOpacity: 0.92,
                    }}
                  >
                    <Popup>
                      <div className="space-y-1 text-xs">
                        <div className="font-bold text-white">{s.name}</div>
                        <div className="text-[#DAF1DE]">
                          {useIn ? "CPCB" : "US EPA"} AQI: <strong className="text-[#F8E347]">{displayVal}</strong> ({displayCat})
                        </div>
                        {s.in_aqi != null && s.us_aqi != null && (
                          <div className="text-[10px] text-[#8EB69B]">
                            {useIn ? `US EPA: ${s.us_aqi}` : `CPCB IN: ${s.in_aqi}`}
                            {s.observed_at ? ` · ${formatObservedTime(s.observed_at)}` : ""}
                          </div>
                        )}
                        {(!s.in_aqi || !s.us_aqi) && s.observed_at && (
                          <div className="text-[10px] text-[#8EB69B]">
                            Updated {formatObservedTime(s.observed_at)}
                          </div>
                        )}
                        <button
                          type="button"
                          onClick={() => {
                            const shortName = s.name.split(",")[0].replace(" (CPCB Official)", "");
                            onSelectStation({
                              name: shortName,
                              latitude: s.latitude,
                              longitude: s.longitude,
                            });
                          }}
                          className="mt-1 cursor-pointer rounded-full bg-[#F8E347] px-2.5 py-0.5 text-[10px] font-extrabold text-[#051F20]"
                        >
                          Forecast This Location →
                        </button>
                      </div>
                    </Popup>
                  </CircleMarker>
                );
              })}
            </MapContainer>
          </div>
        </section>

        {/* Right: Crextio Evergreen Obsidian Leaderboard Panel */}
        {tableBlock(true)}
      </div>
    </div>
  );
}
