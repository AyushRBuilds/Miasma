import React, { useEffect, useRef, useState } from "react";
import { Map as MapIcon, Globe, LocateFixed, ExternalLink, Info, Maximize2, Minimize2 } from "lucide-react";

const MAPLET_ORIGIN = "https://aqicn.org";

// Accurate US EPA AQI bands (aqicn.org maplet always displays US EPA scale).
const LEGEND_BANDS = [
  { label: "Good 0–50", dot: "#105243" },
  { label: "Moderate 51–100", dot: "#facc15" },
  { label: "USG 101–150", dot: "#f97316" },
  { label: "Unhealthy 151–200", dot: "#dc2626" },
  { label: "Very Unhealthy 201–300", dot: "#9333ea" },
  { label: "Hazardous 301+", dot: "#6c151e" },
];

export default function LiveStationMap({
  location,
  aqiScale = "in",
  onChangeAqiScale,
  onInspectCoordinates,
}) {
  const iframeRef = useRef(null);
  const [lang, setLang] = useState("en");
  const [pannedView, setPannedView] = useState(null);
  const [expanded, setExpanded] = useState(false);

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

  const lat = Number(location?.latitude);
  const lng = Number(location?.longitude);
  const hasValidCoords =
    Number.isFinite(lat) && lat >= -90 && lat <= 90 && Number.isFinite(lng) && lng >= -180 && lng <= 180;

  const langSegment = lang === "en" ? "" : `${lang}/`;
  const iframeSrc = hasValidCoords
    ? `https://aqicn.org/maplet/india/${langSegment}?lat=${lat.toFixed(4)}&lng=${lng.toFixed(4)}&zoom=10.5`
    : `https://aqicn.org/maplet/india/${langSegment}`;

  const externalMapUrl = hasValidCoords
    ? `https://aqicn.org/map/@${lat.toFixed(4)},${lng.toFixed(4)},11z`
    : "https://aqicn.org/map/india/";

  useEffect(() => {
    setPannedView(null);
  }, [lat, lng, lang]);

  useEffect(() => {
    const handleMessage = (e) => {
      if (e.origin !== MAPLET_ORIGIN) return;
      const d = e.data;
      if (!d || d.source !== "aqicn-maplet" || d.type !== "view") return;
      if (iframeRef.current && e.source !== iframeRef.current.contentWindow) return;
      if (typeof d.lat === "number" && typeof d.lng === "number") {
        setPannedView({ lat: d.lat, lng: d.lng, zoom: d.zoom });
      }
    };
    window.addEventListener("message", handleMessage);
    return () => window.removeEventListener("message", handleMessage);
  }, []);

  const viewChanged =
    pannedView &&
    (Math.abs(pannedView.lat - lat) > 0.015 || Math.abs(pannedView.lng - lng) > 0.015);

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
        className={`miasma-card flex flex-col transition-[box-shadow,border-radius] duration-200 ${
          expanded
            ? "fixed inset-2 z-[1200] overscroll-none rounded-[22px] p-3 pt-[max(0.75rem,env(safe-area-inset-top))] pb-[max(0.75rem,env(safe-area-inset-bottom))] shadow-2xl sm:inset-4 sm:rounded-[28px] sm:p-4"
            : "relative z-0 h-full rounded-[22px] p-3.5 sm:rounded-[28px] sm:p-5"
        }`}
      >
        <div className="flex items-start justify-between gap-2 sm:items-center sm:gap-3">
          <div className="min-w-0 flex-1">
            <h2 className="flex items-center gap-2 font-display text-base font-bold leading-snug text-[#051F20] sm:text-lg sm:font-extrabold">
              <MapIcon className="h-4.5 w-4.5 shrink-0 text-[#105243] sm:h-5 sm:w-5" />
              Live Government Stations Map
            </h2>
            <p className={`mt-0.5 text-[11.5px] leading-relaxed text-[#163832]/65 sm:text-xs ${expanded ? "hidden sm:block" : ""}`}>
              Real-time CPCB, MPCB &amp; global reference pins powered by WAQI / aqicn.org (always displayed in{" "}
              <strong className="text-[#051F20]">US EPA AQI</strong>).
            </p>
          </div>

          <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
            <div className="hidden items-center gap-1 rounded-full border border-[#DCE6DF] bg-[#EAF1EC] p-0.5 text-xs font-semibold sm:flex">
              <Globe className="ml-2 mr-0.5 h-3.5 w-3.5 text-[#105243]" />
              {[
                { code: "en", label: "EN" },
                { code: "hi", label: "HI" },
              ].map((opt) => (
                <button
                  key={opt.code}
                  type="button"
                  onClick={() => setLang(opt.code)}
                  className={`cursor-pointer rounded-full px-2.5 py-1 transition ${
                    lang === opt.code ? "bg-[#051F20] text-[#F8E347] shadow-xs" : "text-[#163832]/75 hover:text-[#051F20]"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            {viewChanged && onInspectCoordinates && (
              <button
                type="button"
                onClick={() => {
                  setExpanded(false);
                  onInspectCoordinates({
                    name: `${pannedView.lat.toFixed(3)}, ${pannedView.lng.toFixed(3)}`,
                    latitude: Number(pannedView.lat.toFixed(4)),
                    longitude: Number(pannedView.lng.toFixed(4)),
                  });
                }}
                className="hidden cursor-pointer items-center gap-1.5 rounded-full bg-[#051F20] px-3.5 py-1.5 text-xs font-semibold text-[#FAF7EE] transition hover:bg-[#105243] sm:flex"
              >
                <LocateFixed className="h-3.5 w-3.5 text-[#F8E347]" />
                Forecast This Area
              </button>
            )}

            <button
              type="button"
              onClick={() => setExpanded((v) => !v)}
              aria-label={expanded ? "Exit expanded map" : "Expand map"}
              title={expanded ? "Exit expanded view (Esc)" : "Expand map full screen"}
              className={`flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-full border transition ${
                expanded
                  ? "border-[#F8E347] bg-[#051F20] text-[#F8E347] shadow-sm"
                  : "border-[#DCE6DF] bg-white text-[#105243] hover:bg-[#DAF1DE]/70 hover:text-[#051F20]"
              }`}
            >
              {expanded ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
            </button>
          </div>
        </div>

        {/* Mobile secondary controls row (hidden while expanded to maximize map canvas) */}
        {!expanded && (
          <div className="mt-2 flex flex-wrap items-center gap-2 sm:hidden">
            <div className="flex items-center gap-1 rounded-full border border-[#DCE6DF] bg-[#EAF1EC] p-0.5 text-[11px] font-semibold">
              <Globe className="ml-2 mr-0.5 h-3.5 w-3.5 text-[#105243]" />
              {[
                { code: "en", label: "EN" },
                { code: "hi", label: "HI" },
              ].map((opt) => (
                <button
                  key={opt.code}
                  type="button"
                  onClick={() => setLang(opt.code)}
                  className={`cursor-pointer rounded-full px-2.5 py-0.5 transition ${
                    lang === opt.code ? "bg-[#051F20] text-[#F8E347] shadow-xs" : "text-[#163832]/75 hover:text-[#051F20]"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
            {viewChanged && onInspectCoordinates && (
              <button
                type="button"
                onClick={() =>
                  onInspectCoordinates({
                    name: `${pannedView.lat.toFixed(3)}, ${pannedView.lng.toFixed(3)}`,
                    latitude: Number(pannedView.lat.toFixed(4)),
                    longitude: Number(pannedView.lng.toFixed(4)),
                  })
                }
                className="flex cursor-pointer items-center gap-1.5 rounded-full bg-[#051F20] px-3 py-1 text-[11px] font-semibold text-[#FAF7EE] transition hover:bg-[#105243]"
              >
                <LocateFixed className="h-3.5 w-3.5 text-[#F8E347]" />
                Forecast This Area
              </button>
            )}
          </div>
        )}

        {aqiScale === "in" && (
          <div
            className={`mt-2.5 flex-col items-start gap-2 rounded-2xl border border-amber-300/70 bg-[#FEF7D6] px-3 py-2 text-[11px] text-amber-950 sm:mt-3 sm:flex-row sm:items-center sm:justify-between sm:px-3.5 ${
              expanded ? "hidden sm:flex" : "flex"
            }`}
          >
            <div className="flex items-start gap-2 sm:items-center">
              <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-700 sm:mt-0" />
              <span className="leading-snug">
                WAQI map pins use <strong>US EPA AQI</strong>, while your Overview is set to{" "}
                <strong>IN · CPCB NAQI</strong> (so the same PM2.5 shows a different number).
              </span>
            </div>
            {onChangeAqiScale && (
              <button
                type="button"
                onClick={() => onChangeAqiScale("us")}
                className="shrink-0 cursor-pointer rounded-full bg-[#051F20] px-3 py-1 text-[10.5px] font-bold text-[#F8E347] transition hover:bg-[#105243]"
              >
                Switch Overview to US EPA
              </button>
            )}
          </div>
        )}

        <div
          className={`relative z-0 isolate mt-2.5 flex-1 overflow-hidden rounded-2xl border border-[#DCE6DF] bg-[#EAF1EC] sm:mt-4 ${
            expanded ? "min-h-[300px]" : "min-h-[360px] sm:min-h-[460px] xl:min-h-[520px]"
          }`}
        >
          <iframe
            ref={iframeRef}
            src={iframeSrc}
            allowFullScreen
            className="absolute inset-0 block h-full w-full border-0"
            loading="lazy"
            sandbox="allow-scripts allow-same-origin allow-popups"
            title="Real-time air quality monitoring stations map"
          />
        </div>

        <div
          className={`mt-2.5 flex flex-col gap-1.5 text-[10.5px] text-[#163832]/70 sm:mt-3 sm:flex-row sm:items-center sm:justify-between ${
            expanded ? "sm:flex" : ""
          }`}
        >
          <div className={`items-center gap-x-2.5 gap-y-1 ${expanded ? "no-scrollbar flex flex-nowrap overflow-x-auto sm:flex-wrap" : "flex flex-wrap"}`}>
            <span className="shrink-0 font-bold text-[#051F20]">US EPA:</span>
            {LEGEND_BANDS.map((b) => (
              <span key={b.label} className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap font-medium">
                <span className="h-2 w-2 rounded-full" style={{ backgroundColor: b.dot }} />
                {b.label}
              </span>
            ))}
          </div>

          <a
            href={externalMapUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex w-fit shrink-0 items-center gap-1 whitespace-nowrap font-bold text-[#105243] hover:underline"
          >
            Open full WAQI map
            <ExternalLink className="h-3 w-3" />
          </a>
        </div>
      </section>
    </>
  );
}
