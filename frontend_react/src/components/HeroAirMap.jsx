import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { MapContainer, TileLayer, Circle, Marker, Popup, useMap } from "react-leaflet";
import L from "leaflet";
import {
  Search,
  Loader2,
  Eye,
  EyeOff,
  MapPin,
  SlidersHorizontal,
  Crosshair,
  Radio,
  ExternalLink,
  Plus,
  Minus,
  LocateFixed,
  Maximize2,
  Minimize2,
} from "lucide-react";
import { api } from "../api/client";
import { POLLUTANT_META, getCategoryStyle, pickAqi } from "../utils/aqiTheme";

// Classic circular orbit flanking the location pin; both offsets and orb scale shrink
// proportionally together whenever open sky height is tight so nothing ever overlaps.
// SO₂ sits on the right equatorial arc so toggling it ON never changes the vertical
// envelope or shrinks the other four orbs.
const ORB_OFFSETS_DESKTOP = [
  { key: "pm2_5", dx: -128, dy: -60 },
  { key: "pm10", dx: 128, dy: -60 },
  { key: "no2", dx: -122, dy: 62 },
  { key: "o3", dx: 122, dy: 62 },
  { key: "so2", dx: 228, dy: 1 },
];

// Compact circular layout for narrow viewports (< 680px wide, no bottom dock overlay).
const ORB_OFFSETS_COMPACT = [
  { key: "pm2_5", dx: -88, dy: -62 },
  { key: "pm10", dx: 88, dy: -62 },
  { key: "no2", dx: -88, dy: 62 },
  { key: "o3", dx: 88, dy: 62 },
  { key: "so2", dx: 0, dy: 122 },
];

const DEFAULT_ZOOM = 11;
const DOCK_BOTTOM_OFFSET_PX = 14;
const TOP_CLEARANCE_PX = 10;
const BOTTOM_CLEARANCE_PX = 12;
const MOBILE_CONTROLS_RESERVE_PX = 56;
const MOBILE_SIDE_MARGIN_PX = 12;

function computeXBias(size) {
  // Reserve the right-edge zoom/recenter/layers/expand column on narrow screens
  // so the pin and orbital pollutant bubbles sit centered in the clear map canvas.
  if (!size || size.x >= 680) return 0;
  return Math.round((MOBILE_CONTROLS_RESERVE_PX - MOBILE_SIDE_MARGIN_PX) / 2);
}

function computeYBias(size, safeBounds, dockVisible) {
  const top = safeBounds?.top ?? 88;
  const bottom = dockVisible && size.x >= 1280 ? safeBounds?.bottom ?? 304 : DOCK_BOTTOM_OFFSET_PX;
  return (bottom - top) / 2;
}

function getAnchoredCenter(map, lat, lon, zoom = DEFAULT_ZOOM, safeBounds = null, dockVisible = true) {
  const size = map.getSize();
  // Shift camera so the pin sits mathematically dead-center in the open sky band
  // (between top chrome & bottom dock on desktop, and clear of right controls on mobile).
  const xBiasPx = computeXBias(size);
  const yBiasPx = computeYBias(size, safeBounds, dockVisible);
  if (Math.abs(xBiasPx) < 1 && Math.abs(yBiasPx) < 1) return [lat, lon];
  const projected = map.project([lat, lon], zoom);
  const shifted = projected.add([xBiasPx, yBiasPx]);
  const unprojected = map.unproject(shifted, zoom);
  return [unprojected.lat, unprojected.lng];
}

function MapViewportController({
  lat,
  lon,
  recenterSignal,
  mapInstanceRef,
  dockVisibleRef,
  safeBoundsRef,
  onSyncPoint,
  onZoomChange,
}) {
  const map = useMap();

  useEffect(() => {
    mapInstanceRef.current = map;
  }, [map, mapInstanceRef]);

  const syncState = useCallback(() => {
    const pt = map.latLngToContainerPoint([lat, lon]);
    const size = map.getSize();
    const xBiasPx = computeXBias(size);
    const yBiasPx = computeYBias(size, safeBoundsRef.current, dockVisibleRef.current);
    const expectedX = size.x / 2 - xBiasPx;
    const expectedY = size.y / 2 - yBiasPx;
    const distPx = Math.hypot(pt.x - expectedX, pt.y - expectedY);
    const z = map.getZoom();
    onSyncPoint({
      x: pt.x,
      y: pt.y,
      width: size.x,
      height: size.y,
      zoom: z,
      offCenter: distPx > 36 || Math.abs(z - DEFAULT_ZOOM) >= 1,
    });
    onZoomChange(z);
  }, [map, lat, lon, dockVisibleRef, safeBoundsRef, onSyncPoint, onZoomChange]);

  useEffect(() => {
    const target = getAnchoredCenter(map, lat, lon, DEFAULT_ZOOM, safeBoundsRef.current, dockVisibleRef.current);
    map.setView(target, DEFAULT_ZOOM, { animate: true });
    const id = requestAnimationFrame(syncState);
    return () => cancelAnimationFrame(id);
  }, [map, lat, lon, recenterSignal, dockVisibleRef, safeBoundsRef, syncState]);

  useEffect(() => {
    syncState();
    const events = ["move", "zoom", "zoomend", "moveend", "resize"];
    events.forEach((ev) => map.on(ev, syncState));

    const container = map.getContainer();
    let resizeObserver;
    if (typeof ResizeObserver !== "undefined" && container) {
      resizeObserver = new ResizeObserver(() => {
        map.invalidateSize({ pan: false });
        syncState();
      });
      resizeObserver.observe(container);
    }

    return () => {
      events.forEach((ev) => map.off(ev, syncState));
      resizeObserver?.disconnect();
    };
  }, [map, syncState]);

  return null;
}

function MapControlsOverlay({
  onZoomIn,
  onZoomOut,
  onRecenter,
  offCenter,
  locationName,
  zoom,
  optionsOpen,
  onToggleOptions,
  hasDock,
  showDock,
  onToggleDock,
  expanded,
  onToggleExpand,
  layersRef,
  optionsMenu,
}) {
  return (
    <div className="pointer-events-auto flex flex-col items-end gap-2">
      <div className="miasma-glass flex flex-col overflow-hidden rounded-2xl">
        <button
          type="button"
          onClick={onZoomIn}
          title="Zoom in"
          aria-label="Zoom in map"
          className="flex h-8.5 w-8.5 cursor-pointer items-center justify-center border-b border-[#DCE6DF] text-[#051F20] transition hover:bg-[#DAF1DE]"
        >
          <Plus className="h-4 w-4" />
        </button>
        <div className="tabular-nums flex h-6 items-center justify-center border-b border-[#DCE6DF] bg-[#F2F6F3]/80 text-[10px] font-bold text-[#105243]">
          z{Math.round(zoom)}
        </div>
        <button
          type="button"
          onClick={onZoomOut}
          title="Zoom out"
          aria-label="Zoom out map"
          className="flex h-8.5 w-8.5 cursor-pointer items-center justify-center text-[#051F20] transition hover:bg-[#DAF1DE]"
        >
          <Minus className="h-4 w-4" />
        </button>
      </div>

      <button
        type="button"
        onClick={onRecenter}
        title={`Recenter map on ${locationName}`}
        aria-label={`Recenter map on ${locationName}`}
        className={`flex h-9 w-9 cursor-pointer items-center justify-center rounded-full border transition ${
          offCenter
            ? "border-[#F8E347] bg-[#051F20] text-[#F8E347] shadow-lg shadow-[#051F20]/30"
            : "miasma-glass border-[#DCE6DF] text-[#105243] hover:bg-white"
        }`}
      >
        <LocateFixed className="h-4 w-4" />
      </button>

      <div ref={layersRef} className="relative">
        <button
          type="button"
          onClick={onToggleOptions}
          aria-expanded={optionsOpen}
          title="Pollutant layers & view options"
          aria-label="Pollutant layers and view options"
          className={`flex h-9 w-9 cursor-pointer items-center justify-center rounded-full border transition ${
            optionsOpen
              ? "border-[#F8E347] bg-[#051F20] text-[#F8E347] shadow-lg shadow-[#051F20]/30"
              : "miasma-glass border-[#DCE6DF] text-[#105243] hover:bg-white"
          }`}
        >
          <SlidersHorizontal className="h-4 w-4" />
        </button>
        {optionsMenu}
      </div>

      {hasDock && !expanded && (
        <button
          type="button"
          onClick={onToggleDock}
          aria-pressed={!showDock}
          title={showDock ? "Hide floating overview cards" : "Show floating overview cards"}
          aria-label={showDock ? "Hide floating overview cards" : "Show floating overview cards"}
          className={`hidden h-9 w-9 cursor-pointer items-center justify-center rounded-full border transition xl:flex ${
            showDock
              ? "miasma-glass border-[#DCE6DF] text-[#105243] hover:bg-white"
              : "border-[#F8E347] bg-[#051F20] text-[#F8E347] shadow-lg shadow-[#051F20]/30"
          }`}
        >
          {showDock ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
        </button>
      )}

      <button
        type="button"
        onClick={onToggleExpand}
        aria-label={expanded ? "Exit expanded map" : "Expand overview map"}
        title={expanded ? "Exit expanded view (Esc)" : "Expand map full screen"}
        className={`flex h-9 w-9 cursor-pointer items-center justify-center rounded-full border transition ${
          expanded
            ? "border-[#F8E347] bg-[#051F20] text-[#F8E347] shadow-lg shadow-[#051F20]/30"
            : "miasma-glass border-[#DCE6DF] text-[#105243] hover:bg-white"
        }`}
      >
        {expanded ? <Minimize2 className="h-4 w-4" /> : <Maximize2 className="h-4 w-4" />}
      </button>
    </div>
  );
}

export default function HeroAirMap({
  location,
  targetLocationName,
  current,
  loading = false,
  aqiScale = "in",
  cities = [],
  onSelectLocation,
  navCollapsed = false,
  children,
}) {
  const [visibleLayers, setVisibleLayers] = useState({
    pm2_5: true,
    pm10: true,
    o3: true,
    no2: true,
    so2: false,
    halo: true,
  });
  const [optionsOpen, setOptionsOpen] = useState(false);
  const [showDock, setShowDock] = useState(true);
  const [expanded, setExpanded] = useState(false);
  const sectionRef = useRef(null);
  const topBarRef = useRef(null);
  const searchRef = useRef(null);
  const dockRef = useRef(null);
  const layersRef = useRef(null);
  const mobileLayersRef = useRef(null);
  const safeBoundsRef = useRef({ top: 88, bottom: 304 });
  const [safeBounds, setSafeBounds] = useState({ top: 88, bottom: 304 });
  const dockVisibleRef = useRef(Boolean(children && showDock && !expanded));
  const initialDockAnchoredRef = useRef(false);
  const initialTopAnchoredRef = useRef(false);

  useEffect(() => {
    dockVisibleRef.current = Boolean(children && showDock && !expanded);
  }, [children, showDock, expanded]);

  useEffect(() => {
    if (!expanded) return;
    const prevBodyOverflow = document.body.style.overflow;
    const prevHtmlOverflow = document.documentElement.style.overflow;
    document.body.style.overflow = "hidden";
    document.documentElement.style.overflow = "hidden";
    const onKey = (e) => {
      if (e.key === "Escape") setExpanded(false);
    };
    window.addEventListener("keydown", onKey);
    return () => {
      document.body.style.overflow = prevBodyOverflow;
      document.documentElement.style.overflow = prevHtmlOverflow;
      window.removeEventListener("keydown", onKey);
    };
  }, [expanded]);

  // Measure real rendered top overlay & bottom dock heights so orbs always sit inside the open sky band.
  useEffect(() => {
    const measure = () => {
      const sectionEl = sectionRef.current;
      const topEl = topBarRef.current;
      const searchEl = searchRef.current;
      const dockEl = dockRef.current;
      const isNarrow = window.innerWidth < 1024;
      const topOffset = navCollapsed && isNarrow ? 32 : 14;
      const sectionTop = sectionEl ? sectionEl.getBoundingClientRect().top : 0;

      // On mobile/tablet (< lg), the search bar stacks directly under the Live pill & city pills,
      // so include the search pill's rendered bottom edge (excluding its dropdown) in safeBounds.top.
      let nextTop = 88;
      const searchFormEl = searchEl ? searchEl.querySelector("form") || searchEl : null;
      if (isNarrow && searchFormEl && searchFormEl.offsetHeight > 0 && sectionEl) {
        nextTop = Math.round(searchFormEl.getBoundingClientRect().bottom - sectionTop + TOP_CLEARANCE_PX);
      } else if (topEl && topEl.offsetHeight > 0) {
        nextTop = Math.round(topOffset + topEl.offsetHeight + TOP_CLEARANCE_PX);
      }

      const dockHeight = dockEl && dockEl.offsetHeight > 0 ? dockEl.offsetHeight : 0;
      const nextBottom = dockHeight > 0
        ? Math.round(DOCK_BOTTOM_OFFSET_PX + dockHeight + BOTTOM_CLEARANCE_PX)
        : 304;

      const prev = safeBoundsRef.current;
      const topChanged = Math.abs(nextTop - prev.top) > 2;
      const bottomChanged = Math.abs(nextBottom - prev.bottom) > 2;
      if (topChanged || bottomChanged) {
        safeBoundsRef.current = { top: nextTop, bottom: nextBottom };
        setSafeBounds({ top: nextTop, bottom: nextBottom });
      }

      // Re-anchor once after the real dock height (desktop) or stacked search height (mobile) resolves.
      if (dockHeight > 0 && !initialDockAnchoredRef.current) {
        initialDockAnchoredRef.current = true;
        setRecenterSignal((n) => n + 1);
      } else if (isNarrow && topChanged && !initialTopAnchoredRef.current) {
        initialTopAnchoredRef.current = true;
        setRecenterSignal((n) => n + 1);
      }
    };

    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    if (topBarRef.current) ro.observe(topBarRef.current);
    if (searchRef.current) ro.observe(searchRef.current);
    if (dockRef.current) ro.observe(dockRef.current);
    window.addEventListener("resize", measure);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, [navCollapsed, current, children]);

  const mapRef = useRef(null);
  const [pinPoint, setPinPoint] = useState(null);
  const [zoomLevel, setZoomLevel] = useState(DEFAULT_ZOOM);
  const [recenterSignal, setRecenterSignal] = useState(0);

  // Floating global search state cleanly inside map container z-[600]
  const [query, setQuery] = useState("");
  const [results, setResults] = useState([]);
  const [searching, setSearching] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [searchError, setSearchError] = useState("");
  const [hasSearched, setHasSearched] = useState(false);
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [geoLoading, setGeoLoading] = useState(false);
  const [geoError, setGeoError] = useState("");

  useEffect(() => {
    const onOutside = (e) => {
      if (searchRef.current && !searchRef.current.contains(e.target)) setDropdownOpen(false);
      if (
        layersRef.current &&
        !layersRef.current.contains(e.target) &&
        !(mobileLayersRef.current && mobileLayersRef.current.contains(e.target))
      ) {
        setOptionsOpen(false);
      }
    };
    document.addEventListener("mousedown", onOutside);
    return () => document.removeEventListener("mousedown", onOutside);
  }, []);

  useEffect(() => {
    const trimmed = query.trim();
    if (trimmed.length < 2) {
      setResults([]);
      setSearching(false);
      setSearchError("");
      setHasSearched(false);
      return;
    }
    let cancelled = false;
    const controller = new AbortController();
    setSearching(true);
    setSearchError("");
    const timer = setTimeout(async () => {
      try {
        const data = await api.geocode(trimmed, { signal: controller.signal });
        if (!cancelled) {
          setResults(data.results || []);
          setHasSearched(true);
          setDropdownOpen(true);
        }
      } catch (err) {
        if (!cancelled && err.name !== "AbortError") {
          setResults([]);
          setHasSearched(true);
          setSearchError("Location search is temporarily unavailable. Please try again.");
          setDropdownOpen(true);
        }
      } finally {
        if (!cancelled) setSearching(false);
      }
    }, 350);

    return () => {
      cancelled = true;
      clearTimeout(timer);
      controller.abort();
    };
  }, [query]);

  const selectSearchResult = (item) => {
    const shortName = item.display_name.split(",")[0];
    onSelectLocation({
      name: shortName,
      latitude: Number(item.latitude.toFixed(4)),
      longitude: Number(item.longitude.toFixed(4)),
    });
    setQuery("");
    setResults([]);
    setSearchError("");
    setHasSearched(false);
    setDropdownOpen(false);
  };

  const handleSearchSubmit = async (e) => {
    e.preventDefault();
    const trimmed = query.trim();
    if (trimmed.length < 2) return;
    if (results.length > 0 && !searching) {
      selectSearchResult(results[0]);
      return;
    }
    setSubmitting(true);
    setSearchError("");
    setDropdownOpen(true);
    try {
      const data = await api.geocode(trimmed);
      const list = data.results || [];
      setResults(list);
      setHasSearched(true);
      if (list.length > 0) {
        selectSearchResult(list[0]);
      }
    } catch {
      setResults([]);
      setHasSearched(true);
      setSearchError("Location search is temporarily unavailable. Please try again.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleUseLocation = () => {
    setGeoError("");
    if (!navigator.geolocation) {
      setGeoError("Geolocation is not supported in this browser.");
      return;
    }
    setGeoLoading(true);
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        onSelectLocation({
          name: "My Location",
          latitude: Number(pos.coords.latitude.toFixed(4)),
          longitude: Number(pos.coords.longitude.toFixed(4)),
        });
        setQuery("");
        setGeoLoading(false);
      },
      (err) => {
        setGeoLoading(false);
        setGeoError(
          err.code === 1
            ? "Location permission denied — use the search bar instead."
            : "Could not detect your location right now."
        );
      },
      { timeout: 8000 }
    );
  };

  const aqi = pickAqi(current, aqiScale);
  const style = getCategoryStyle(aqi?.category);
  const pollutants = current?.raw_pollutants_ug_m3 || {};
  const lat = Number(location?.latitude ?? 19.0176);
  const lon = Number(location?.longitude ?? 72.8179);

  const pinIcon = useMemo(
    () =>
      L.divIcon({
        className: "miasma-hero-pin",
        html: `
          <div style="position:relative;display:flex;align-items:center;justify-content:center;width:46px;height:46px;">
            <span class="miasma-pin-pulse" style="position:absolute;inset:0;border-radius:9999px;background:${style.hex};"></span>
            <span style="position:relative;display:flex;align-items:center;justify-content:center;width:30px;height:30px;border-radius:9999px;background:${style.hex};border:3px solid #fff;box-shadow:0 8px 20px rgba(5,31,32,.35);">
              <span style="width:9px;height:9px;border-radius:9999px;background:#fff;"></span>
            </span>
          </div>`,
        iconSize: [46, 46],
        iconAnchor: [23, 23],
      }),
    [style.hex]
  );

  const toggleLayer = (key) => {
    setVisibleLayers((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const handleRecenter = () => {
    const map = mapRef.current;
    if (map) {
      const target = getAnchoredCenter(map, lat, lon, DEFAULT_ZOOM, safeBoundsRef.current, dockVisibleRef.current);
      map.flyTo(target, DEFAULT_ZOOM, { duration: 0.65 });
    } else {
      setRecenterSignal((n) => n + 1);
    }
  };

  const handleZoomIn = () => mapRef.current?.zoomIn();
  const handleZoomOut = () => mapRef.current?.zoomOut();

  // Gently compress orb spacing when zoomed very far out so orbs stay clear of the pin at any zoom.
  const zoomSpreadFactor = Math.max(0.75, Math.min(1.18, 1 + (zoomLevel - DEFAULT_ZOOM) * 0.05));

  const isGroundStation =
    current?.station_info &&
    ["live_cpcb_datagov", "live_openaq_station", "live_waqi_station"].includes(current.source);
  const providerName =
    current?.source === "live_cpcb_datagov"
      ? "CPCB Official"
      : current?.source === "live_openaq_station"
      ? "OpenAQ v3"
      : "WAQI";

  const renderOptionsItems = () => (
    <div className="space-y-1">
      {Object.entries(POLLUTANT_META).map(([key, meta]) => {
        const on = visibleLayers[key];
        const hasReading = pollutants[key] != null;
        return (
          <button
            key={key}
            type="button"
            onClick={() => toggleLayer(key)}
            className="flex w-full cursor-pointer items-center justify-between rounded-xl px-2.5 py-2 transition hover:bg-[#DAF1DE]/55 lg:py-1.5"
          >
            <span className={`flex items-center gap-2 font-medium ${on ? "text-[#051F20]" : "text-[#163832]/40"}`}>
              <span className="h-2 w-2 rounded-full" style={{ backgroundColor: meta.color, opacity: on ? 1 : 0.35 }} />
              {meta.label}
              {current && !hasReading && (
                <span className="rounded-full bg-[#EAF1EC] px-1.5 py-0.5 text-[9px] font-bold text-[#163832]/65">
                  N/A
                </span>
              )}
            </span>
            {on ? <Eye className="h-3.5 w-3.5 text-[#105243]" /> : <EyeOff className="h-3.5 w-3.5 text-[#163832]/35" />}
          </button>
        );
      })}
      <div className="my-1.5 border-t border-[#DCE6DF]" />
      <button
        type="button"
        onClick={() => toggleLayer("halo")}
        className="flex w-full cursor-pointer items-center justify-between rounded-xl px-2.5 py-2 transition hover:bg-[#DAF1DE]/55 lg:py-1.5"
      >
        <span className={`font-medium ${visibleLayers.halo ? "text-[#051F20]" : "text-[#163832]/40"}`}>
          AQI Contour Halo
        </span>
        {visibleLayers.halo ? (
          <Eye className="h-3.5 w-3.5 text-[#105243]" />
        ) : (
          <EyeOff className="h-3.5 w-3.5 text-[#163832]/35" />
        )}
      </button>
      {children && !expanded && (
        <button
          type="button"
          onClick={() => setShowDock((v) => !v)}
          className="hidden w-full cursor-pointer items-center justify-between rounded-xl px-2.5 py-1.5 transition hover:bg-[#DAF1DE]/55 xl:flex"
        >
          <span className={`font-medium ${showDock ? "text-[#051F20]" : "text-[#163832]/40"}`}>
            Overview Cards
          </span>
          {showDock ? (
            <Eye className="h-3.5 w-3.5 text-[#105243]" />
          ) : (
            <EyeOff className="h-3.5 w-3.5 text-[#163832]/35" />
          )}
        </button>
      )}
    </div>
  );

  return (
    <>
      {expanded && (
        <div
          aria-hidden="true"
          onClick={() => setExpanded(false)}
          className="fixed inset-0 z-[1190] bg-[#051F20]/65 backdrop-blur-sm"
        />
      )}
      <section
        ref={sectionRef}
        className={`miasma-card overflow-hidden transition-[height,border-radius] duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] ${
          expanded
            ? "fixed inset-2 z-[1200] overscroll-none rounded-[24px] shadow-2xl sm:inset-4"
            : navCollapsed
            ? "relative isolate h-[calc(100svh-20px)] min-h-[500px] max-h-[1040px] rounded-[24px]"
            : "relative isolate h-[calc(100svh-220px)] min-h-[470px] max-h-[700px] rounded-[24px] sm:h-[calc(100svh-210px)] sm:min-h-[580px] sm:max-h-[740px] sm:rounded-[26px] xl:h-[calc(100svh-70px)] xl:min-h-[620px] xl:max-h-[980px]"
        }`}
      >
      <MapContainer
        ref={mapRef}
        center={[lat, lon]}
        zoom={DEFAULT_ZOOM}
        minZoom={3}
        maxZoom={17}
        scrollWheelZoom
        doubleClickZoom
        touchZoom
        dragging
        zoomControl={false}
        className="miasma-light-tiles h-full w-full"
      >
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
          url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
        />
        <MapViewportController
          lat={lat}
          lon={lon}
          recenterSignal={recenterSignal}
          mapInstanceRef={mapRef}
          dockVisibleRef={dockVisibleRef}
          safeBoundsRef={safeBoundsRef}
          onSyncPoint={setPinPoint}
          onZoomChange={setZoomLevel}
        />

        {/* Geographic concentric AQI contour halos (pan & zoom natively with coordinates) */}
        {visibleLayers.halo && (
          <>
            <Circle
              center={[lat, lon]}
              radius={13000}
              pathOptions={{ color: style.hex, weight: 1, opacity: 0.26, fillColor: "#8EB69B", fillOpacity: 0.14 }}
            />
            <Circle
              center={[lat, lon]}
              radius={8000}
              pathOptions={{ color: style.hex, weight: 1.2, opacity: 0.36, fillColor: style.hex, fillOpacity: 0.15 }}
            />
            <Circle
              center={[lat, lon]}
              radius={3800}
              pathOptions={{ color: style.hex, weight: 1.6, opacity: 0.55, fillColor: style.hex, fillOpacity: 0.24 }}
            />
          </>
        )}

        <Marker position={[lat, lon]} icon={pinIcon}>
          <Popup>
            <div className="text-xs">
              <div className="font-bold">{location.name}</div>
              <div className="mt-0.5 text-[#DAF1DE]">
                {aqiScale === "us" ? "US EPA" : "CPCB"} AQI: <strong>{aqi?.aqi ?? "—"}</strong> ({aqi?.category ?? "Loading"})
              </div>
              {current?.station_info && (
                <div className="mt-0.5 text-[11px] text-[#8EB69B]">
                  {current.station_info.name}
                </div>
              )}
            </div>
          </Popup>
        </Marker>
      </MapContainer>

      {/* Geo-Anchored Pollutant Orbs — circular orbit scaled proportionally inside the open sky band */}
      {current && pinPoint && (() => {
        const isCompact = (pinPoint.width || 1280) < 680;
        const orbOffsets = isCompact ? ORB_OFFSETS_COMPACT : ORB_OFFSETS_DESKTOP;
        const isDockActive = Boolean(children && showDock && !expanded && (pinPoint.width || 0) >= 1280);
        const effectiveBottom = isDockActive ? safeBounds.bottom : DOCK_BOTTOM_OFFSET_PX;
        const openHeight = Math.max(140, (pinPoint.height || 680) - safeBounds.top - effectiveBottom);
        const envelopeHeight = isCompact ? 248 : 252;
        const heightFitScale = (openHeight - 16) / envelopeHeight;
        const openWidth = isCompact
          ? Math.max(180, (pinPoint.width || 370) - MOBILE_SIDE_MARGIN_PX - MOBILE_CONTROLS_RESERVE_PX)
          : Infinity;
        const widthFitScale = isCompact ? (openWidth - 8) / 278 : Infinity;
        const fitScale = Math.max(0.62, Math.min(1, heightFitScale, widthFitScale));
        const orbScale = Math.min(fitScale, 1);
        const offsetScale = isDockActive
          ? Math.min(zoomSpreadFactor * fitScale, fitScale)
          : Math.min(zoomSpreadFactor, 1.15) * fitScale;

        return (
          <div className="pointer-events-none absolute inset-0 z-[450] overflow-hidden">
            {orbOffsets.map(({ key, dx, dy }) => {
              if (!visibleLayers[key]) return null;
              const meta = POLLUTANT_META[key];
              const val = pollutants[key];
              if (val == null) return null;
              const si = aqi?.sub_indices?.[key];
              const isDom = aqi?.dominant_pollutant === key;
              // Always lay out each orb at its proven intrinsic canvas size, then scale uniformly
              // so badges and numbers never clip the circle edge at smaller viewport heights.
              const baseSizePx = isDom ? 116 : 88;
              const left = pinPoint.x + dx * offsetScale - baseSizePx / 2;
              const top = pinPoint.y + dy * offsetScale - baseSizePx / 2;

              return (
                <div
                  key={key}
                  style={{
                    left: `${left}px`,
                    top: `${top}px`,
                    width: `${baseSizePx}px`,
                    height: `${baseSizePx}px`,
                    transform: `scale(${orbScale})`,
                    transformOrigin: "center center",
                  }}
                  className={`miasma-glass absolute flex flex-col items-center justify-center rounded-full text-center transition-transform duration-200 ease-out ${
                    isDom ? "ring-2 ring-[#105243]/40" : ""
                  }`}
                >
                  <span className="flex items-center gap-1">
                    <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: meta.color }} />
                    <span className="text-[10px] font-bold tracking-wide text-[#163832]">{meta.label}</span>
                    {si != null && (
                      <span className="tabular-nums rounded-full bg-[#DAF1DE] px-1.5 py-0.5 text-[8.5px] font-bold text-[#105243]">
                        SI {si}
                      </span>
                    )}
                  </span>
                  <span
                    className={`tabular-nums font-display font-extrabold leading-none text-[#051F20] ${
                      isDom ? "mt-1 text-2xl sm:text-[26px]" : "mt-1 text-lg"
                    }`}
                  >
                    {Number(val).toFixed(val < 10 ? 1 : 0)}
                  </span>
                  <span className="mt-0.5 text-[8.5px] font-medium text-[#163832]/65">{meta.unit}</span>
                </div>
              );
            })}
          </div>
        );
      })()}

      {/* Top Overlay Bar: Live Attribution + City Pills + Controls (flow-stacked to prevent overlap) */}
      <div
        className={`pointer-events-none absolute inset-x-3.5 z-[600] flex flex-col gap-2.5 lg:flex-row lg:items-start lg:justify-between ${
          navCollapsed ? "top-8 lg:top-3.5" : "top-3.5"
        }`}
      >
        <div className="pointer-events-auto flex min-w-0 max-w-full flex-col items-start gap-2">
          <div ref={topBarRef} className="flex min-w-0 max-w-full flex-col items-start gap-2">
            {/* Live Attribution Pill */}
          <div className="miasma-glass inline-flex w-fit max-w-full flex-nowrap items-center gap-2 rounded-full px-3 py-1.5 text-[11px] sm:px-3.5">
            <span className="inline-flex shrink-0 items-center gap-1 rounded-full bg-[#105243] px-2 py-0.5 text-[9px] font-bold uppercase tracking-wider text-[#DAF1DE]">
              <Radio className="h-2.5 w-2.5 animate-pulse text-[#F8E347]" />
              Live
            </span>
            {loading ? (
              <span className="inline-flex min-w-0 items-center gap-1.5 truncate font-medium text-[#163832]">
                <Loader2 className="h-3 w-3 shrink-0 animate-spin text-[#105243]" />
                <span className="truncate">
                  Loading <strong className="text-[#051F20]">{targetLocationName || location.name}</strong>…
                </span>
              </span>
            ) : isGroundStation ? (
              <span className="min-w-0 truncate font-medium text-[#163832]">
                <a
                  href={current.station_info.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline items-center gap-0.5 font-bold text-[#051F20] underline-offset-2 hover:underline"
                >
                  {current.station_info.name}
                  <ExternalLink className="ml-0.5 inline h-2.5 w-2.5 align-[-1px] text-[#105243]" />
                </a>
                <span className="hidden sm:inline">
                  {" "}· {providerName} · {current.station_info.distance_km} km
                </span>
              </span>
            ) : (
              <span className="min-w-0 truncate font-medium text-[#163832]">
                <strong className="text-[#051F20]">{location.name}</strong> ·{" "}
                {current ? "Open-Meteo CAMS live grid" : "Loading telemetry..."}
              </span>
            )}
          </div>

          {/* Pan-India City Quick Pills */}
          {cities.length > 0 && (
            <div className="no-scrollbar flex w-full max-w-[calc(100vw-2.5rem)] items-center gap-1.5 overflow-x-auto pb-0.5 pr-4 [mask-image:linear-gradient(to_right,black_calc(100%-24px),transparent)] lg:max-w-2xl lg:[mask-image:none]">
              {cities.map((c) => {
                const active =
                  Math.abs(lat - c.latitude) < 0.01 &&
                  Math.abs(lon - c.longitude) < 0.01;
                return (
                  <button
                    key={c.id}
                    type="button"
                    onClick={() => onSelectLocation({ name: c.name, latitude: c.latitude, longitude: c.longitude })}
                    className={`shrink-0 cursor-pointer rounded-full px-3 py-1 text-[11px] font-semibold transition ${
                      active
                        ? "bg-[#051F20] text-[#F8E347] shadow-md shadow-[#051F20]/20"
                        : "miasma-glass text-[#163832] hover:bg-white hover:text-[#051F20]"
                    }`}
                  >
                    {c.name}
                  </button>
                );
              })}
            </div>
          )}
          </div>
        </div>

        {/* Top-Right Column: Global Search Pill + Circular Map Controls Sidebar */}
        <div className="flex shrink-0 flex-col items-end gap-2.5">
          <div ref={searchRef} className="pointer-events-auto relative z-20 w-full shrink-0 lg:w-80 lg:max-w-xs">
            <form onSubmit={handleSearchSubmit} className="miasma-glass flex items-center gap-1.5 rounded-full p-1 pl-4">
              <input
                type="text"
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setGeoError("");
                }}
                onFocus={() => (results.length > 0 || searchError || hasSearched) && setDropdownOpen(true)}
                placeholder="Search any city worldwide..."
                aria-label="Search city or area"
                className="w-full bg-transparent text-[16px] font-medium text-[#051F20] outline-none placeholder:text-[#163832]/55 sm:text-xs"
              />
              <button
                type="button"
                onClick={handleUseLocation}
                disabled={geoLoading}
                title="Use my current location"
                aria-label="Use my current location"
                className="flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-full text-[#163832]/70 transition hover:bg-[#DAF1DE] hover:text-[#051F20] disabled:opacity-60"
              >
                {geoLoading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Crosshair className="h-3.5 w-3.5" />}
              </button>
              <button
                type="submit"
                disabled={searching || submitting}
                title="Search location"
                aria-label="Search location"
                className="flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-full bg-[#051F20] text-[#F8E347] shadow-sm transition hover:bg-[#105243] disabled:opacity-80"
              >
                {searching || submitting || loading ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Search className="h-3.5 w-3.5" />
                )}
              </button>
            </form>

            {geoError && (
              <div className="mt-1.5 rounded-2xl border border-[#D7340B]/30 bg-white/95 px-3 py-1.5 text-[11px] font-medium text-[#D7340B] shadow-sm">
                {geoError}
              </div>
            )}

            {dropdownOpen && query.trim().length >= 2 && (searching || submitting || searchError || hasSearched) && (
              <div className="mt-2 max-h-60 overflow-y-auto rounded-2xl border border-[#DCE6DF] bg-white/95 p-1.5 shadow-xl backdrop-blur-xl">
                {(searching || submitting) && results.length === 0 ? (
                  <div className="flex items-center gap-2 px-3 py-2.5 text-xs font-medium text-[#163832]">
                    <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[#105243]" />
                    Searching locations for &ldquo;{query.trim()}&rdquo;…
                  </div>
                ) : searchError ? (
                  <div className="px-3 py-2 text-xs font-medium text-[#D7340B]">{searchError}</div>
                ) : results.length > 0 ? (
                  <ul>
                    {results.map((item, idx) => (
                      <li key={`${item.latitude}-${item.longitude}-${idx}`}>
                        <button
                          type="button"
                          onClick={() => selectSearchResult(item)}
                          className="flex w-full cursor-pointer items-start gap-2 rounded-xl px-3 py-2 text-left text-xs text-[#163832] transition hover:bg-[#DAF1DE]/60 hover:text-[#051F20]"
                        >
                          <MapPin className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#105243]" />
                          <span className="line-clamp-2">{item.display_name}</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <div className="px-3 py-2 text-xs text-[#163832]/70">
                    No matching places found for &ldquo;{query.trim()}&rdquo;.
                  </div>
                )}
              </div>
            )}
          </div>

          <MapControlsOverlay
            onZoomIn={handleZoomIn}
            onZoomOut={handleZoomOut}
            onRecenter={handleRecenter}
            offCenter={Boolean(pinPoint?.offCenter)}
            locationName={location.name}
            zoom={zoomLevel}
            optionsOpen={optionsOpen}
            onToggleOptions={() => setOptionsOpen((v) => !v)}
            hasDock={Boolean(children)}
            showDock={showDock}
            onToggleDock={() => setShowDock((v) => !v)}
            expanded={expanded}
            onToggleExpand={() => setExpanded((v) => !v)}
            layersRef={layersRef}
            optionsMenu={
              optionsOpen && (
                <div className="miasma-glass absolute right-11 top-0 z-30 hidden w-56 rounded-2xl p-3 text-xs lg:block">
                  <div className="mb-2 flex items-center justify-between font-bold text-[#051F20]">
                    <span className="flex items-center gap-1.5">
                      <Eye className="h-3.5 w-3.5 text-[#105243]" />
                      View Options
                    </span>
                    <button
                      type="button"
                      onClick={() => setOptionsOpen(false)}
                      className="cursor-pointer text-[11px] font-semibold text-[#163832]/60 hover:text-[#051F20]"
                    >
                      Done
                    </button>
                  </div>
                  {renderOptionsItems()}
                </div>
              )
            }
          />
        </div>
      </div>

      {/* Bottom 3-Card Floating Dock on Desktop xl+ (WeatherSwim + BreatheairMind) */}
      {children && (
        <div
          ref={dockRef}
          aria-hidden={!showDock || expanded}
          className={`pointer-events-none absolute inset-x-3.5 bottom-3.5 z-[550] hidden items-stretch gap-3.5 transition-all duration-300 xl:grid xl:grid-cols-[0.92fr_1.48fr_0.92fr] ${
            showDock && !expanded
              ? "visible translate-y-0 opacity-100"
              : "invisible translate-y-4 opacity-0 [&_*]:!pointer-events-none"
          }`}
        >
          {children}
        </div>
      )}
    </section>

      {/* Mobile / Tablet Layers Bottom Sheet (outside overflow-hidden so nothing ever clips) */}
      {optionsOpen && (
        <div className="fixed inset-0 z-[1250] flex items-end justify-center bg-[#051F20]/45 p-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] backdrop-blur-[2px] lg:hidden">
          <div
            ref={mobileLayersRef}
            role="dialog"
            aria-label="Pollutant layers and view options"
            className="miasma-glass max-h-[80svh] w-full max-w-sm overflow-y-auto rounded-3xl p-4 text-xs shadow-2xl"
          >
            <div className="mb-2.5 flex items-center justify-between font-bold text-[#051F20]">
              <span className="flex items-center gap-1.5 text-sm">
                <Eye className="h-4 w-4 text-[#105243]" />
                View Options
              </span>
              <button
                type="button"
                onClick={() => setOptionsOpen(false)}
                className="cursor-pointer rounded-full bg-[#051F20] px-3 py-1 text-[11px] font-semibold text-[#F8E347]"
              >
                Done
              </button>
            </div>
            {renderOptionsItems()}
          </div>
        </div>
      )}
    </>
  );
}
