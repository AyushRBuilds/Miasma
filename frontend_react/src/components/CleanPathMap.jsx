import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  MapContainer,
  TileLayer,
  GeoJSON,
  Marker,
  Popup,
  CircleMarker,
  useMap,
  useMapEvents,
} from "react-leaflet";
import L from "leaflet";
import {
  Loader2,
  ArrowUpDown,
  Footprints,
  Bike,
  Car,
  Plus,
  Minus,
  LocateFixed,
  Eye,
  EyeOff,
  Info,
  Crosshair,
  Clock,
} from "lucide-react";
import { api } from "../api/client";

function resolveOrigin(defaultOrigin) {
  if (!defaultOrigin) {
    return { name: "Worli, Mumbai", latitude: 19.0176, longitude: 72.8179 };
  }
  if (
    defaultOrigin.name === "Mumbai" &&
    Math.abs(Number(defaultOrigin.latitude) - 19.0176) < 0.01 &&
    Math.abs(Number(defaultOrigin.longitude) - 72.8179) < 0.01
  ) {
    return { ...defaultOrigin, name: "Worli, Mumbai" };
  }
  return defaultOrigin;
}

function formatDuration(minutes) {
  const num = Number(minutes ?? 0);
  if (num >= 60) {
    const total = Math.round(num);
    const h = Math.floor(total / 60);
    const m = total % 60;
    return m ? `${h}h ${m}m` : `${h}h`;
  }
  if (num > 0 && num < 10 && Math.abs(num - Math.round(num)) >= 0.05) {
    return `${num.toFixed(1)} min`;
  }
  return `${Math.round(num)} min`;
}

function formatDose(ug) {
  if (ug == null) return "—";
  return `${Number(ug).toFixed(1)} µg`;
}

function makePinIcon(color, label) {
  return L.divIcon({
    className: "miasma-pin",
    html: `<div style="display:flex;align-items:center;justify-content:center;width:28px;height:28px;border-radius:9999px;background:${color};color:#FAF7EE;font-weight:700;font-size:12px;border:2.5px solid #fff;box-shadow:0 6px 16px rgba(5,31,32,.32);">${label}</div>`,
    iconSize: [28, 28],
    iconAnchor: [14, 14],
  });
}

function haversineKm(lat1, lon1, lat2, lon2) {
  const r = 6371.0;
  const toRad = (d) => (d * Math.PI) / 180;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) ** 2;
  return 2 * r * Math.asin(Math.min(1, Math.sqrt(a)));
}

function geoKey(prefix, route) {
  const coords = route?.geometry?.coordinates || [];
  const first = coords[0] || [0, 0];
  const last = coords[coords.length - 1] || [0, 0];
  return `${prefix}-${route?.id}-${route?.distance_km}-${route?.duration_min}-${coords.length}-${first[0].toFixed(4)}-${first[1].toFixed(4)}-${last[0].toFixed(4)}-${last[1].toFixed(4)}`;
}

function getRouteLatLngs(fastest, cleanest, start, end) {
  const pts = [];
  for (const r of [fastest, cleanest]) {
    const coords = r?.geometry?.coordinates || [];
    for (const [lon, lat] of coords) pts.push([lat, lon]);
  }
  if (!pts.length) {
    if (start) pts.push([start.latitude, start.longitude]);
    if (end) pts.push([end.latitude, end.longitude]);
  }
  return pts;
}

function FitBoundsController({ fastest, cleanest, start, end, fitSignal, mapInstanceRef }) {
  const map = useMap();

  useEffect(() => {
    mapInstanceRef.current = map;
  }, [map, mapInstanceRef]);

  useEffect(() => {
    const pts = getRouteLatLngs(fastest, cleanest, start, end);
    if (pts.length >= 2) {
      map.fitBounds(L.latLngBounds(pts), {
        paddingTopLeft: [48, 64],
        paddingBottomRight: [56, 72],
        maxZoom: 15,
      });
    } else if (pts.length === 1) {
      map.setView(pts[0], 12, { animate: true });
    }
  }, [map, fastest, cleanest, start, end, fitSignal]);

  return null;
}

function MapClickHandler({ pickTarget, onPick }) {
  useMapEvents({
    click(e) {
      onPick(pickTarget, {
        latitude: Number(e.latlng.lat.toFixed(5)),
        longitude: Number(e.latlng.lng.toFixed(5)),
      });
    },
  });
  return null;
}

const MODE_META = [
  { id: "walking", label: "Walking", icon: Footprints },
  { id: "cycling", label: "Cycling", icon: Bike },
  { id: "driving", label: "Driving", icon: Car },
];

export default function CleanPathMap({ defaultOrigin, activeLocation }) {
  const initialStart = useMemo(() => resolveOrigin(defaultOrigin), [defaultOrigin]);

  const [start, setStart] = useState(initialStart);
  const [end, setEnd] = useState({ name: "BKC", latitude: 19.0653, longitude: 72.8687 });
  const [startQuery, setStartQuery] = useState(initialStart.name);
  const [endQuery, setEndQuery] = useState("BKC");
  const [mode, setMode] = useState("walking");
  const [pickTarget, setPickTarget] = useState("end");
  const [routeData, setRouteData] = useState(null);
  const [selectedRoute, setSelectedRoute] = useState("cleanest");
  const [showSamples, setShowSamples] = useState(true);
  const [infoOpen, setInfoOpen] = useState(false);
  const [fitSignal, setFitSignal] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [hint, setHint] = useState("");
  const abortRef = useRef(null);
  const mapRef = useRef(null);

  const startIcon = useMemo(() => makePinIcon("#051F20", "A"), []);
  const endIcon = useMemo(() => makePinIcon("#105243", "B"), []);

  const handleCalculate = async (s = start, e = end, m = mode) => {
    if (!s || !e) {
      setError("Enter both Origin (A) and Destination (B), or click on the map.");
      return;
    }
    const straightKm = haversineKm(s.latitude, s.longitude, e.latitude, e.longitude);
    if (straightKm > 100) {
      setHint(`Long route (~${straightKm.toFixed(0)} km) — CleanPath works best under 100 km.`);
    } else {
      setHint("");
    }

    if (abortRef.current) abortRef.current.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setLoading(true);
    setError("");
    try {
      const data = await api.cleanpath(
        {
          startLat: s.latitude,
          startLon: s.longitude,
          endLat: e.latitude,
          endLon: e.longitude,
          mode: m,
        },
        { signal: controller.signal }
      );
      if (abortRef.current === controller) {
        setRouteData(data);
        setSelectedRoute(data?.tradeoff?.exposure_saved_ug > 0 ? "cleanest" : "fastest");
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        setError(err.message || "Could not calculate CleanPath route.");
      }
    } finally {
      if (abortRef.current === controller) {
        setLoading(false);
      }
    }
  };

  useEffect(() => {
    handleCalculate(start, end, mode);
    return () => {
      if (abortRef.current) abortRef.current.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const resolveAndRoute = async (ev) => {
    ev.preventDefault();
    setError("");
    if (!startQuery.trim() || !endQuery.trim()) {
      setError("Please enter both an Origin and a Destination.");
      return;
    }
    setLoading(true);
    try {
      let nextStart = start;
      let nextEnd = end;
      if (!start || startQuery.trim().toLowerCase() !== start.name.toLowerCase()) {
        const res = await api.geocode(startQuery.trim());
        if (!res.results?.[0]) throw new Error(`Could not find "${startQuery.trim()}".`);
        nextStart = {
          name: res.results[0].display_name.split(",")[0],
          latitude: res.results[0].latitude,
          longitude: res.results[0].longitude,
        };
        setStart(nextStart);
      }
      if (!end || endQuery.trim().toLowerCase() !== end.name.toLowerCase()) {
        const res = await api.geocode(endQuery.trim());
        if (!res.results?.[0]) throw new Error(`Could not find "${endQuery.trim()}".`);
        nextEnd = {
          name: res.results[0].display_name.split(",")[0],
          latitude: res.results[0].latitude,
          longitude: res.results[0].longitude,
        };
        setEnd(nextEnd);
      }
      await handleCalculate(nextStart, nextEnd, mode);
    } catch (err) {
      setError(err.message || "Failed resolving coordinates.");
      setLoading(false);
    }
  };

  const handleSwap = () => {
    if (!end) return;
    const nextStart = end;
    const nextEnd = start;
    setStart(nextStart);
    setEnd(nextEnd);
    setStartQuery(endQuery);
    setEndQuery(startQuery);
    handleCalculate(nextStart, nextEnd, mode);
  };

  const handleUseCurrentCity = () => {
    if (!activeLocation) return;
    const resolved = resolveOrigin(activeLocation);
    setStart(resolved);
    setStartQuery(resolved.name);
    if (
      end &&
      haversineKm(resolved.latitude, resolved.longitude, end.latitude, end.longitude) > 60
    ) {
      setEnd(null);
      setEndQuery("");
      setRouteData(null);
      setPickTarget("end");
      setHint(`Origin set to ${resolved.name} — enter or click a destination nearby.`);
    } else if (end) {
      handleCalculate(resolved, end, mode);
    }
  };

  const handleMapPick = (target, coords) => {
    const label = `${coords.latitude.toFixed(3)}, ${coords.longitude.toFixed(3)}`;
    if (target === "start") {
      const nextStart = { name: label, ...coords };
      setStart(nextStart);
      setStartQuery(label);
      setPickTarget("end");
      if (end) handleCalculate(nextStart, end, mode);
    } else {
      const nextEnd = { name: label, ...coords };
      setEnd(nextEnd);
      setEndQuery(label);
      setPickTarget("start");
      if (start) handleCalculate(start, nextEnd, mode);
    }
  };

  const fastest = routeData?.fastest_route;
  const cleanest = routeData?.cleanest_route;
  const tradeoff = routeData?.tradeoff;
  const bestDep = tradeoff?.best_departure;
  const finalRec = tradeoff?.final_recommendation;
  const savesExposure = (tradeoff?.exposure_saved_ug ?? 0) > 0;
  const activeRoute = selectedRoute === "cleanest" && cleanest ? cleanest : fastest;
  const cleanLineColor = savesExposure ? "#105243" : "#4f46e5";

  const sourceShort =
    tradeoff?.pm25_source === "cpcb_waqi_idw"
      ? `CPCB + WAQI (${tradeoff.stations_used} st)`
      : tradeoff?.pm25_source === "cpcb_idw"
      ? `CPCB (${tradeoff.stations_used} st)`
      : tradeoff?.pm25_source === "waqi_idw"
      ? `WAQI (${tradeoff.stations_used} st)`
      : "Open-Meteo CAMS";

  const cityChanged =
    activeLocation &&
    (!start ||
      Math.abs(activeLocation.latitude - start.latitude) > 0.01 ||
      Math.abs(activeLocation.longitude - start.longitude) > 0.01);

  const hourlyWindow = bestDep?.hourly_pm25_window || [];
  const winMin = hourlyWindow.length ? Math.min(...hourlyWindow.map((h) => h.pm25_ug_m3)) : 0;
  const winMax = hourlyWindow.length ? Math.max(...hourlyWindow.map((h) => h.pm25_ug_m3)) : 1;
  const maxDose = Math.max(fastest?.inhaled_pm25_ug || 0, cleanest?.inhaled_pm25_ug || 0, 1);

  return (
    <div className="space-y-3.5">
      {/* Main Unified Split Workbench — fits completely inside 1280x800 & 1440x900 above the fold */}
      <section className="miasma-card grid overflow-hidden rounded-[24px] lg:min-h-[540px] lg:grid-cols-[368px_1fr]">
        {/* Left Control, Verdict & Route Selection Rail */}
        <div className="flex flex-col justify-between gap-3 border-b border-[#DCE6DF] bg-white p-4 lg:border-b-0 lg:border-r">
          <div className="space-y-2.5">
            {/* Travel Mode Segmented Control */}
            <div className="grid grid-cols-3 gap-1 rounded-xl bg-[#EEF3EF] p-1">
              {MODE_META.map(({ id, label, icon: Icon }) => {
                const active = mode === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => {
                      setMode(id);
                      if (start && end) handleCalculate(start, end, id);
                    }}
                    className={`flex h-8 cursor-pointer items-center justify-center gap-1.5 rounded-lg text-xs font-semibold transition ${
                      active
                        ? "bg-white text-[#051F20] shadow-xs ring-1 ring-black/5"
                        : "text-[#163832]/70 hover:text-[#051F20]"
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    {label}
                  </button>
                );
              })}
            </div>

            {cityChanged && (
              <div className="flex items-center justify-between px-0.5 text-[11px] text-[#163832]/70">
                <span className="truncate">Viewing {activeLocation.name.split(" (")[0]}</span>
                <button
                  type="button"
                  onClick={handleUseCurrentCity}
                  className="shrink-0 cursor-pointer font-semibold text-[#105243] hover:underline"
                >
                  Use as Origin →
                </button>
              </div>
            )}

            {/* Connected Origin (A) -> Destination (B) Form */}
            <form onSubmit={resolveAndRoute} className="space-y-2">
              <div className="relative overflow-hidden rounded-2xl border border-[#DCE6DF] bg-[#F7FAF8]">
                <div className="flex items-center gap-2.5 border-b border-[#DCE6DF] px-3 py-2 focus-within:bg-white">
                  <span className="h-2.5 w-2.5 shrink-0 rounded-full bg-[#051F20]" />
                  <input
                    type="text"
                    value={startQuery}
                    onChange={(e) => setStartQuery(e.target.value)}
                    placeholder="Origin (e.g. Worli, Connaught Place)"
                    aria-label="Origin location"
                    className="w-full bg-transparent text-[13px] font-medium text-[#051F20] outline-none placeholder:text-[#163832]/45"
                  />
                  <button
                    type="button"
                    onClick={() => setPickTarget("start")}
                    title="Click map to place Origin A"
                    aria-label="Arm Pin A map click"
                    className={`mr-6 flex h-6 w-6 shrink-0 cursor-pointer items-center justify-center rounded-full transition ${
                      pickTarget === "start"
                        ? "bg-[#051F20] text-[#F8E347]"
                        : "text-[#163832]/45 hover:bg-[#EAF1EC] hover:text-[#051F20]"
                    }`}
                  >
                    <Crosshair className="h-3 w-3" />
                  </button>
                </div>

                <div className="flex items-center gap-2.5 px-3 py-2 focus-within:bg-white">
                  <span className="h-2.5 w-2.5 shrink-0 rounded-full border-2 border-[#105243] bg-white" />
                  <input
                    type="text"
                    value={endQuery}
                    onChange={(e) => setEndQuery(e.target.value)}
                    placeholder="Destination (e.g. BKC, India Gate)"
                    aria-label="Destination location"
                    className="w-full bg-transparent text-[13px] font-medium text-[#051F20] outline-none placeholder:text-[#163832]/45"
                  />
                  <button
                    type="button"
                    onClick={() => setPickTarget("end")}
                    title="Click map to place Destination B"
                    aria-label="Arm Pin B map click"
                    className={`mr-6 flex h-6 w-6 shrink-0 cursor-pointer items-center justify-center rounded-full transition ${
                      pickTarget === "end"
                        ? "bg-[#105243] text-[#DAF1DE]"
                        : "text-[#163832]/45 hover:bg-[#EAF1EC] hover:text-[#051F20]"
                    }`}
                  >
                    <Crosshair className="h-3 w-3" />
                  </button>
                </div>

                <button
                  type="button"
                  onClick={handleSwap}
                  disabled={!end}
                  title="Swap origin and destination"
                  aria-label="Swap origin and destination"
                  className="absolute right-2.5 top-1/2 flex h-7 w-7 -translate-y-1/2 cursor-pointer items-center justify-center rounded-full border border-[#DCE6DF] bg-white text-[#051F20] shadow-xs transition hover:bg-[#EAF1EC] disabled:opacity-40"
                >
                  <ArrowUpDown className="h-3.5 w-3.5" />
                </button>
              </div>

              <button
                type="submit"
                disabled={loading}
                className="flex h-9.5 w-full cursor-pointer items-center justify-center gap-2 rounded-xl bg-[#051F20] px-4 text-[13px] font-semibold text-[#FAF7EE] transition hover:bg-[#105243] disabled:opacity-60"
              >
                {loading && <Loader2 className="h-3.5 w-3.5 animate-spin text-[#F8E347]" />}
                Optimize Route
              </button>
            </form>

            {hint && (
              <div className="rounded-xl border border-amber-300/70 bg-[#FEF7D6] px-3 py-1.5 text-[11.5px] font-medium text-amber-900">
                {hint}
              </div>
            )}
            {error && (
              <div className="rounded-xl border border-[#D7340B]/30 bg-orange-50 px-3 py-1.5 text-xs text-[#D7340B]">
                {error}
              </div>
            )}
          </div>

          {/* Focal Obsidian Recommendation + Clean Route Comparison */}
          <div className="space-y-2">
            {(finalRec || bestDep) && (
              <div className="miasma-obsidian rounded-2xl p-3.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-semibold text-[#8EB69B]">
                    Recommendation
                  </span>
                  {bestDep && (
                    <span className="flex items-center gap-1 text-[11px] font-semibold text-[#F8E347]">
                      <Clock className="h-3 w-3" />
                      {bestDep.hours_from_now > 0 && bestDep.saving_pct >= 3
                        ? `Wait until ${bestDep.hour_label}`
                        : "Leave Now"}
                    </span>
                  )}
                </div>

                {finalRec ? (
                  <>
                    <div className="mt-1 flex items-baseline justify-between gap-2">
                      <h3 className="font-display text-sm font-bold leading-snug text-white">
                        {finalRec.headline}
                      </h3>
                      <span className="tabular-nums shrink-0 font-display text-sm font-bold text-[#DAF1DE]">
                        {formatDose(finalRec.projected_inhaled_ug)}
                      </span>
                    </div>
                    <p className="mt-1 text-[11.5px] leading-relaxed text-[#DAF1DE]/78">
                      {finalRec.reason}
                    </p>
                    {finalRec.mask_or_mode_tip && (
                      <p className="mt-2 border-t border-white/10 pt-2 text-[11px] font-medium text-[#F8E347]/95">
                        {finalRec.mask_or_mode_tip}
                      </p>
                    )}
                  </>
                ) : (
                  <p className="mt-1 text-xs leading-relaxed text-[#DAF1DE]/80">{bestDep.summary}</p>
                )}
              </div>
            )}

            {fastest && (
              <RouteOptionRow
                selected={selectedRoute === "fastest"}
                onSelect={() => setSelectedRoute("fastest")}
                title="Fastest Route"
                dashed
                lineColor="#d97706"
                tag={!savesExposure ? "Lowest dose" : null}
                tagCls="bg-[#FEF7D6] text-amber-900"
                route={fastest}
                maxDose={maxDose}
              />
            )}

            {cleanest && (
              <RouteOptionRow
                selected={selectedRoute === "cleanest"}
                onSelect={() => setSelectedRoute("cleanest")}
                title={
                  !tradeoff?.routes_distinct
                    ? "Single Available Path"
                    : savesExposure
                    ? "Cleanest Alternative"
                    : "Alternative Route"
                }
                dashed={false}
                lineColor={cleanLineColor}
                tag={
                  savesExposure && tradeoff?.exposure_saved_pct > 0
                    ? `-${tradeoff.exposure_saved_pct}%`
                    : null
                }
                tagCls="bg-[#DAF1DE] text-[#105243]"
                route={cleanest}
                maxDose={maxDose}
              />
            )}
          </div>
        </div>

        {/* Right Uncluttered Route Map Canvas */}
        <div className="relative isolate h-[430px] lg:h-full">
          <MapContainer
            center={[start.latitude, start.longitude]}
            zoom={12}
            scrollWheelZoom
            zoomControl={false}
            className="miasma-light-tiles h-full w-full"
          >
            <TileLayer
              attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
              url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
            />
            <MapClickHandler pickTarget={pickTarget} onPick={handleMapPick} />
            <FitBoundsController
              fastest={fastest}
              cleanest={cleanest}
              start={start}
              end={end}
              fitSignal={fitSignal}
              mapInstanceRef={mapRef}
            />

            {/* White Halo Casing underneath Polylines for crisp cartographic legibility */}
            {fastest && (
              <GeoJSON
                key={geoKey("fast-casing", fastest)}
                data={fastest.geometry}
                style={{
                  color: "#ffffff",
                  weight: 8,
                  opacity: selectedRoute === "fastest" ? 0.94 : 0.7,
                }}
              />
            )}
            {cleanest && tradeoff?.routes_distinct && (
              <GeoJSON
                key={geoKey("clean-casing", cleanest)}
                data={cleanest.geometry}
                style={{
                  color: "#ffffff",
                  weight: 8.5,
                  opacity: selectedRoute === "cleanest" ? 0.94 : 0.72,
                }}
              />
            )}

            {/* Primary Colored Route Strokes */}
            {fastest && (
              <GeoJSON
                key={geoKey("fast", fastest)}
                data={fastest.geometry}
                style={{
                  color: "#d97706",
                  weight: 4.5,
                  opacity: selectedRoute === "fastest" ? 0.98 : 0.72,
                  dashArray: "8 7",
                }}
              />
            )}
            {cleanest && tradeoff?.routes_distinct && (
              <GeoJSON
                key={geoKey("clean", cleanest)}
                data={cleanest.geometry}
                style={{
                  color: cleanLineColor,
                  weight: 5,
                  opacity: selectedRoute === "cleanest" ? 0.98 : 0.76,
                }}
              />
            )}

            {showSamples &&
              activeRoute?.samples?.map((pt, i) => (
                <CircleMarker
                  key={`sample-${selectedRoute}-${i}-${pt.latitude}`}
                  center={[pt.latitude, pt.longitude]}
                  radius={4}
                  pathOptions={{
                    color: "#ffffff",
                    weight: 1.5,
                    fillColor: selectedRoute === "fastest" ? "#d97706" : cleanLineColor,
                    fillOpacity: 0.95,
                  }}
                >
                  <Popup>
                    <div className="text-xs">
                      <div className="font-bold text-[#F8E347]">Route Sample #{i + 1}</div>
                      <div>
                        PM2.5:{" "}
                        <strong>{pt.pm25_ug_m3 != null ? `${pt.pm25_ug_m3} µg/m³` : "N/A"}</strong>
                      </div>
                    </div>
                  </Popup>
                </CircleMarker>
              ))}

            {start && (
              <Marker position={[start.latitude, start.longitude]} icon={startIcon}>
                <Popup>
                  <div className="text-xs font-bold">Origin: {start.name}</div>
                </Popup>
              </Marker>
            )}
            {end && (
              <Marker position={[end.latitude, end.longitude]} icon={endIcon}>
                <Popup>
                  <div className="text-xs font-bold">Destination: {end.name}</div>
                </Popup>
              </Marker>
            )}
          </MapContainer>

          {/* Top-Left Minimal Legend & Pin-Drop Toggle Pill */}
          <div className="pointer-events-none absolute left-3.5 top-3.5 z-[500] max-w-[calc(100%-64px)]">
            <div className="miasma-glass pointer-events-auto inline-flex flex-wrap items-center gap-2.5 rounded-full px-3.5 py-1.5 text-xs">
              <span className="inline-flex items-center gap-1.5 font-medium text-[#051F20]">
                <svg width="16" height="4" aria-hidden="true">
                  <line
                    x1="0"
                    y1="2"
                    x2="16"
                    y2="2"
                    stroke="#d97706"
                    strokeWidth="3"
                    strokeDasharray="4 3"
                  />
                </svg>
                Fastest
              </span>
              {tradeoff?.routes_distinct && (
                <span className="inline-flex items-center gap-1.5 font-medium text-[#051F20]">
                  <svg width="16" height="4" aria-hidden="true">
                    <line x1="0" y1="2" x2="16" y2="2" stroke={cleanLineColor} strokeWidth="3" />
                  </svg>
                  {savesExposure ? "Cleanest" : "Alternative"}
                </span>
              )}
              <span className="h-3.5 w-px bg-[#DCE6DF]" />
              <button
                type="button"
                onClick={() => setPickTarget((t) => (t === "start" ? "end" : "start"))}
                className="cursor-pointer font-semibold text-[#105243] hover:text-[#051F20]"
                title="Click to switch which pin drops on map click"
              >
                Click map: Pin {pickTarget === "start" ? "A" : "B"}
              </button>
            </div>
          </div>

          {/* Top-Right Compact Map Tool Stack */}
          <div className="pointer-events-auto absolute right-3.5 top-3.5 z-[520] flex flex-col overflow-hidden rounded-2xl miasma-glass">
            <button
              type="button"
              onClick={() => mapRef.current?.zoomIn()}
              title="Zoom in"
              aria-label="Zoom in route map"
              className="flex h-8 w-8 cursor-pointer items-center justify-center border-b border-[#DCE6DF] text-[#051F20] hover:bg-[#DAF1DE]"
            >
              <Plus className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => mapRef.current?.zoomOut()}
              title="Zoom out"
              aria-label="Zoom out route map"
              className="flex h-8 w-8 cursor-pointer items-center justify-center border-b border-[#DCE6DF] text-[#051F20] hover:bg-[#DAF1DE]"
            >
              <Minus className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setFitSignal((n) => n + 1)}
              title="Fit route to screen"
              aria-label="Fit route in view"
              className="flex h-8 w-8 cursor-pointer items-center justify-center border-b border-[#DCE6DF] text-[#105243] hover:bg-[#DAF1DE]"
            >
              <LocateFixed className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setShowSamples((s) => !s)}
              title={showSamples ? "Hide PM2.5 route samples" : "Show PM2.5 route samples"}
              aria-label="Toggle route PM2.5 samples"
              className={`flex h-8 w-8 cursor-pointer items-center justify-center border-b border-[#DCE6DF] hover:bg-[#DAF1DE] ${
                showSamples ? "text-[#105243]" : "text-[#163832]/40"
              }`}
            >
              {showSamples ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
            </button>
            <button
              type="button"
              onClick={() => setInfoOpen((v) => !v)}
              title="Exposure calculation & provenance"
              aria-label="Toggle route methodology details"
              className={`flex h-8 w-8 cursor-pointer items-center justify-center hover:bg-[#DAF1DE] ${
                infoOpen ? "bg-[#051F20] text-[#F8E347]" : "text-[#051F20]"
              }`}
            >
              <Info className="h-3.5 w-3.5" />
            </button>
          </div>

          {/* Optional Methodology Popover (only shown when user clicks (i)) */}
          {infoOpen && tradeoff && (
            <div className="miasma-glass absolute right-14 top-3.5 z-[520] w-72 rounded-2xl p-3.5 text-xs text-[#163832]">
              <div className="flex items-center justify-between font-bold text-[#051F20]">
                <span>Exposure Methodology</span>
                <button
                  type="button"
                  onClick={() => setInfoOpen(false)}
                  className="cursor-pointer text-[11px] font-semibold text-[#105243] hover:underline"
                >
                  Close
                </button>
              </div>
              {tradeoff.data_note && <p className="mt-1.5 leading-relaxed">{tradeoff.data_note}</p>}
              {activeRoute && (
                <div className="mt-2 border-t border-[#DCE6DF] pt-2 text-[11px] text-[#163832]/80">
                  Corridor multiplier: <strong>×{activeRoute.corridor_factor?.toFixed(2) ?? "1.00"}</strong>
                  {activeRoute.highway_pct > 0 ? ` (${activeRoute.highway_pct}% arterial)` : ""}
                </div>
              )}
            </div>
          )}

          {/* Slim Single-Line Bottom Summary Dock (clears OpenStreetMap attribution) */}
          {activeRoute && (
            <div className="pointer-events-none absolute bottom-3 left-3.5 z-[500] hidden max-w-[calc(100%-205px)] sm:flex">
              <div className="miasma-glass pointer-events-auto flex items-center gap-2.5 truncate rounded-full px-3.5 py-1.5 text-xs">
                <span className="truncate font-semibold text-[#051F20]">
                  {start?.name?.split(",")[0]} → {end?.name?.split(",")[0]}
                </span>
                {activeRoute.avg_no2_ug_m3 != null && (
                  <>
                    <span className="text-[#163832]/30">·</span>
                    <span className="tabular-nums shrink-0 text-[#163832]/80">
                      NO₂ <strong className="text-[#051F20]">{activeRoute.avg_no2_ug_m3}</strong> µg/m³
                    </span>
                  </>
                )}
                <span className="text-[#163832]/30">·</span>
                <span className="shrink-0 font-medium text-[#105243]">{sourceShort}</span>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Proportional 12-Hour Departure Timing Chart */}
      {hourlyWindow.length > 0 && (
        <section className="miasma-card rounded-[24px] px-4 py-3.5 sm:px-5">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div className="flex flex-wrap items-baseline gap-2">
              <h3 className="font-display text-sm font-bold text-[#051F20]">
                Best Time to Leave
              </h3>
              <span className="text-xs text-[#163832]/60">
                12h PM2.5 outlook (µg/m³) · {bestDep.anchored_to_waqi ? "Anchored to live stations" : "Open-Meteo CAMS"}
              </span>
            </div>
            {bestDep && (
              <span className="text-xs font-semibold text-[#105243]">
                {bestDep.hours_from_now > 0 && bestDep.saving_pct >= 3
                  ? `Optimal at ${bestDep.hour_label} (−${bestDep.saving_pct}% PM2.5)`
                  : `Leave now (${bestDep.hour_label})`}
              </span>
            )}
          </div>

          <div className="no-scrollbar mt-2.5 overflow-x-auto">
            <div className="grid min-w-[580px] grid-cols-[repeat(13,minmax(0,1fr))] items-end gap-1.5 pt-1">
              {hourlyWindow.map((slot, idx) => {
                const span = Math.max(1, winMax - winMin);
                const norm = (slot.pm25_ug_m3 - winMin) / span;
                const barHeightPx = Math.round(16 + norm * 32);
                const barColor = slot.is_best
                  ? "bg-[#105243]"
                  : norm > 0.68
                  ? "bg-[#D96B27]"
                  : "bg-[#E2B93B]";
                return (
                  <div
                    key={`${slot.time}-${idx}`}
                    title={`${slot.hour_label}: ~${slot.pm25_ug_m3} µg/m³ PM2.5`}
                    className={`flex flex-col items-center rounded-xl px-1 py-1.5 transition ${
                      slot.is_best ? "bg-[#DAF1DE]/70 ring-1 ring-[#105243]/35" : ""
                    }`}
                  >
                    <span
                      className={`tabular-nums text-[11px] font-bold ${
                        slot.is_best ? "text-[#105243]" : "text-[#051F20]"
                      }`}
                    >
                      {Math.round(slot.pm25_ug_m3)}
                    </span>
                    <div className="mt-1 flex h-[50px] w-full items-end justify-center">
                      <div
                        className={`w-5 rounded-t-md transition-all ${barColor}`}
                        style={{ height: `${barHeightPx}px` }}
                      />
                    </div>
                    <span
                      className={`mt-1.5 text-[10.5px] font-semibold ${
                        idx === 0
                          ? "text-[#051F20]"
                          : slot.is_best
                          ? "text-[#105243]"
                          : "text-[#163832]/65"
                      }`}
                    >
                      {idx === 0 ? "Now" : slot.hour_label}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </section>
      )}
    </div>
  );
}

function RouteOptionRow({
  selected,
  onSelect,
  title,
  dashed,
  lineColor,
  tag,
  tagCls,
  route,
  maxDose,
}) {
  const pct = Math.max(8, Math.min(100, (route.inhaled_pm25_ug / (maxDose || 1)) * 100));

  return (
    <button
      type="button"
      onClick={onSelect}
      className={`w-full cursor-pointer rounded-xl border p-3 text-left transition ${
        selected
          ? "border-[#051F20] bg-white ring-1 ring-[#051F20] shadow-xs"
          : "border-[#E1EAE4] bg-[#F8FBF9] hover:border-[#8EB69B] hover:bg-white"
      }`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="flex items-center gap-2 text-xs font-bold text-[#051F20]">
          <svg width="16" height="4" aria-hidden="true" className="shrink-0">
            <line
              x1="0"
              y1="2"
              x2="16"
              y2="2"
              stroke={lineColor}
              strokeWidth="3"
              strokeDasharray={dashed ? "4 3" : undefined}
            />
          </svg>
          {title}
          {tag && (
            <span className={`rounded-full px-1.5 py-0.5 text-[10px] font-semibold ${tagCls}`}>
              {tag}
            </span>
          )}
        </span>
        <span className="tabular-nums shrink-0 text-xs font-semibold text-[#163832]/85">
          {formatDuration(route.duration_min)} · {route.distance_km} km
        </span>
      </div>

      <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-[#E9EFEA]">
        <div
          className="h-full rounded-full transition-all"
          style={{ width: `${pct}%`, backgroundColor: lineColor }}
        />
      </div>

      <div className="mt-2 flex items-baseline justify-between gap-2">
        <span className="tabular-nums font-display text-[15px] font-bold text-[#051F20]">
          {formatDose(route.inhaled_pm25_ug)}{" "}
          <span className="text-[11px] font-medium text-[#163832]/60">inhaled</span>
        </span>
        <span className="tabular-nums text-[11px] font-medium text-[#163832]/70">
          {route.avg_pm25_ug_m3} µg/m³ avg
        </span>
      </div>
    </button>
  );
}
