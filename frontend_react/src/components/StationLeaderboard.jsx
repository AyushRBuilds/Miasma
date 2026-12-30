import React, { useEffect, useMemo, useState } from "react";
import { MapContainer, TileLayer, CircleMarker, Popup, useMap } from "react-leaflet";
import { Trophy, Loader2, Search, MapPin, Globe2, Radio, Clock } from "lucide-react";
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
  const [error, setError] = useState("");

  const lat = location?.latitude ?? 19.0176;
  const lon = location?.longitude ?? 72.8179;

  useEffect(() => {
    const timer = setTimeout(() => setDebouncedQuery(filterText.trim()), 250);
    return () => clearTimeout(timer);
  }, [filterText]);

  const effectiveLimit = compact
    ? 40
    : scope === "india"
    ? 700
    : scope === "world"
    ? worldLimit
    : 200;

  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();
    setLoading(true);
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
        if (!cancelled) setLoading(false);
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
      } rounded-[28px] p-5`}
    >
      <div className={`flex flex-col gap-3 ${compact ? "" : "sm:flex-row sm:items-center sm:justify-between"}`}>
        <div>
          <h2 className={`flex items-center gap-2 whitespace-nowrap font-display text-lg font-extrabold ${darkTheme ? "text-white" : "text-[#051F20]"}`}>
            <Trophy className={`h-5 w-5 shrink-0 ${darkTheme ? "text-[#F8E347]" : "text-amber-500"}`} />
            Live Station Leaderboard
          </h2>
          <p className={`text-xs ${darkTheme ? "text-[#DAF1DE]/75" : "text-[#163832]/65"}`}>
            {totalCount > 0 ? (
              <>
                Showing {stations.length} of <strong className="tabular-nums">{totalCount.toLocaleString()}</strong>
                {cpcbCount > 0 ? ` · ${cpcbCount} CPCB` : ""}
                {waqiCount > 0 ? ` · ${waqiCount.toLocaleString()} WAQI` : ""}
              </>
            ) : (
              "Official CPCB India & global WAQI stations. Click to inspect."
            )}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className={`flex rounded-full border p-0.5 text-xs font-semibold ${darkTheme ? "border-[#8EB69B]/25 bg-[#163832]" : "border-[#DCE6DF] bg-[#EAF1EC]"}`}>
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
                className={`cursor-pointer rounded-full px-3 py-1 transition ${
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

          <div className={`flex rounded-full border p-0.5 text-xs font-semibold ${darkTheme ? "border-[#8EB69B]/25 bg-[#163832]" : "border-[#DCE6DF] bg-[#EAF1EC]"}`}>
            {[
              { id: "worst", label: "Worst" },
              { id: "cleanest", label: "Cleanest" },
            ].map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setSort(opt.id)}
                className={`cursor-pointer rounded-full px-3 py-1 transition ${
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

      {/* Search bar */}
      <div
        className={`mt-3.5 flex items-center gap-2 rounded-full border px-3.5 py-2 ${
          darkTheme
            ? "border-[#8EB69B]/30 bg-[#163832]/85 focus-within:border-[#F8E347]"
            : "border-[#DCE6DF] bg-[#F7FAF8] focus-within:border-[#105243] focus-within:bg-white"
        }`}
      >
        <Search className={`h-3.5 w-3.5 ${darkTheme ? "text-[#8EB69B]" : "text-[#163832]/50"}`} />
        <input
          type="text"
          value={filterText}
          onChange={(e) => setFilterText(e.target.value)}
          placeholder={
            scope === "world"
              ? "Search global stations (e.g. London, Delhi, Patna)..."
              : "Search CPCB India stations (e.g. Worli, Jaipur, Patna)..."
          }
          className={`w-full bg-transparent text-xs font-medium outline-none ${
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
            className={`mt-3 overflow-y-auto rounded-2xl border ${
              darkTheme ? "border-[#8EB69B]/20" : "border-[#DCE6DF]"
            } ${compact ? "max-h-[430px]" : "max-h-[500px]"}`}
          >
            <table className="w-full text-left text-xs">
              <thead
                className={`sticky top-0 z-10 text-[10px] font-bold uppercase tracking-wider ${
                  darkTheme ? "bg-[#0B2B26] text-[#8EB69B]" : "bg-[#F7FAF8] text-[#163832]/65"
                }`}
              >
                <tr>
                  <th className="px-3.5 py-2.5">#</th>
                  <th className="px-2 py-2.5">Station</th>
                  <th className="px-2 py-2.5 text-right">PM2.5</th>
                  <th className="px-3.5 py-2.5 text-right">{activeScaleLabel}</th>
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
                      <td className={`tabular-nums px-3.5 py-2.5 font-medium ${darkTheme ? "text-[#8EB69B]" : "text-[#163832]/50"}`}>
                        {s.rank}
                      </td>
                      <td className="px-2 py-2.5">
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
                        {s.is_delayed && s.age_hours != null ? (
                          <div className="ml-5 text-[10px] font-medium text-amber-400">
                            Last reported ~{Math.round(s.age_hours)}h ago
                          </div>
                        ) : s.observed_at ? (
                          <div
                            className={`ml-5 flex items-center gap-1 text-[10px] ${
                              darkTheme ? "text-[#8EB69B]/75" : "text-[#163832]/50"
                            }`}
                          >
                            <Clock className="h-2.5 w-2.5 shrink-0" />
                            <span>{formatObservedTime(s.observed_at)}</span>
                          </div>
                        ) : null}
                      </td>
                      <td className={`tabular-nums px-2 py-2.5 text-right ${darkTheme ? "text-[#DAF1DE]/75" : "text-[#163832]/65"}`}>
                        {s.est_pm25_ug_m3 != null ? `${s.est_pm25_ug_m3.toFixed(0)} µg/m³` : "—"}
                      </td>
                      <td className="px-3.5 py-2.5 text-right">
                        <span
                          title={useIn ? `CPCB NAQI (${displayCat}) · US EPA ${s.us_aqi}` : `US EPA (${displayCat})`}
                          className={`tabular-nums inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-bold ${st.bg} ${st.text} ${st.border}`}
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
          </div>

          {!compact && scope === "world" && totalCount > stations.length && stations.length < 1000 && (
            <div className="mt-3 flex justify-center">
              <button
                type="button"
                onClick={() => setWorldLimit((prev) => Math.min(1000, prev + 350))}
                className="cursor-pointer rounded-full bg-[#163832] px-4 py-1.5 text-xs font-semibold text-[#F8E347] transition hover:bg-[#105243]"
              >
                Load more ({stations.length} / {Math.min(1000, totalCount).toLocaleString()} shown)
              </button>
            </div>
          )}
        </>
      )}
    </section>
  );

  if (compact) return tableBlock(false);

  // Full Stations Tab: Crextio + GeoWeather Twin (KPI Ribbon + Warm Ivory Pin Map + Evergreen Obsidian Leaderboard)
  return (
    <div className="space-y-4">
      {/* Live Status + KPI Ribbon */}
      <div className="miasma-card flex flex-wrap items-center justify-between gap-3 rounded-2xl px-4 py-3">
        <div className="flex items-center gap-2 text-xs font-semibold text-[#051F20]">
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
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="tabular-nums rounded-full bg-[#EAF1EC] px-3 py-1 font-bold text-[#051F20]">
              Avg: {liveStats.avg}
            </span>
            <span className="tabular-nums rounded-full bg-[#F5E2E4] px-3 py-1 font-bold text-[#6C151E]">
              Worst: {liveStats.worst.name} ({liveStats.worst.val})
            </span>
            <span className="tabular-nums rounded-full bg-[#DAF1DE] px-3 py-1 font-bold text-[#105243]">
              Cleanest: {liveStats.cleanest.name} ({liveStats.cleanest.val})
            </span>
          </div>
        )}
      </div>

      <div className="grid gap-5 xl:grid-cols-[1.15fr_1fr]">
        {/* Left: Crextio-inspired Warm Ivory Interactive Map Pin Explorer */}
        <section className="miasma-cream flex flex-col justify-between rounded-[28px] p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="flex items-center gap-2 font-display text-lg font-extrabold text-[#051F20]">
                <Globe2 className="h-5 w-5 text-[#105243]" />
                {scope === "world"
                  ? "Global Station Map"
                  : scope === "nearby"
                  ? `Stations Near ${location?.name || "You"}`
                  : "India Official CPCB Map"}
              </h2>
              <p className="text-xs text-[#163832]/65">
                Plotting top {Math.min(250, stations.length)} active stations — click any pin to forecast.
              </p>
            </div>
            <span className="tabular-nums rounded-full bg-white px-3 py-1 text-[11px] font-bold text-[#105243] shadow-xs">
              {scope.toUpperCase()} · {stations.length} visible
            </span>
          </div>

          <div className="isolate h-[520px] overflow-hidden rounded-2xl border border-[#DCE6DF]">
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
