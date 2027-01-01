import React, { useId } from "react";
import { Thermometer, Droplets, Wind, Gauge, Radio, FlaskConical, Clock } from "lucide-react";
import { formatObservedTime, getCategoryStyle, getScaleTicks, pickAqi } from "../utils/aqiTheme";

export default function AqiGaugeCard({
  location,
  current,
  aqiScale = "in",
  onOpenInsights,
  className = "miasma-card",
}) {
  const gradUid = useId().replace(/:/g, "");
  const arcGradId = `miasmaBotanicalArc-${gradUid}`;

  if (!current) return null;

  const aqi = pickAqi(current, aqiScale);
  const altScale = aqiScale === "us" ? "in" : "us";
  const altAqi = pickAqi(current, altScale);
  const altLabel = altScale === "us" ? "US EPA" : "CPCB NAQI";
  const reportedUsAqi = current.station_info?.reported_us_aqi;
  const observedLabel = formatObservedTime(current.observed_at);
  const stationTitle = current.station_info?.name || location.name;
  const style = getCategoryStyle(aqi.category);
  const wx = current.weather || {};
  const scaleLabel = aqiScale === "us" ? "US EPA AQI" : "CPCB AQI";
  const pct = Math.max(0, Math.min(1, aqi.aqi / 500));

  const r = 74;
  const cx = 105;
  const cy = 96;
  const startDeg = 150;
  const sweepDeg = 240;
  const toRad = (d) => (d * Math.PI) / 180;
  const pt = (deg) => ({
    x: cx + r * Math.cos(toRad(deg)),
    y: cy + r * Math.sin(toRad(deg)),
  });
  const s = pt(startDeg);
  const e = pt(startDeg + sweepDeg);
  const marker = pt(startDeg + sweepDeg * pct);
  const arcPath = `M ${s.x.toFixed(1)} ${s.y.toFixed(1)} A ${r} ${r} 0 1 1 ${e.x.toFixed(1)} ${e.y.toFixed(1)}`;
  const ticks = getScaleTicks(aqiScale);

  const isGroundStation =
    current.source === "live_cpcb_datagov" ||
    current.source === "live_openaq_station" ||
    current.source === "live_waqi_station";
  const providerTag =
    current.source === "live_cpcb_datagov"
      ? "CPCB Official"
      : current.source === "live_openaq_station"
      ? "OpenAQ · CPCB"
      : "WAQI";

  return (
    <div className={`${className} pointer-events-auto flex flex-col justify-between rounded-[24px] p-4`}>
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex items-center gap-1.5">
            <h2 className="truncate font-display text-base font-extrabold text-[#051F20]">
              {location.name}
            </h2>
            {onOpenInsights && (
              <button
                type="button"
                onClick={onOpenInsights}
                title="View model benchmark & accuracy"
                className="flex h-5 w-5 shrink-0 cursor-pointer items-center justify-center rounded-full bg-[#EAF1EC] text-[#105243] transition hover:bg-[#DAF1DE]"
              >
                <FlaskConical className="h-3 w-3" />
              </button>
            )}
          </div>
          <p
            title={
              isGroundStation && current.station_info
                ? `Matched station: ${stationTitle}${observedLabel ? ` · Updated ${observedLabel}` : ""}`
                : `Open-Meteo CAMS${observedLabel ? ` · Updated ${observedLabel}` : ""}`
            }
            className="mt-0.5 flex items-center gap-1.5 text-[11px] text-[#163832]/70"
          >
            <Radio className={`h-3 w-3 shrink-0 ${isGroundStation ? "text-[#105243]" : "text-sky-600"}`} />
            <span className="truncate">
              {isGroundStation && current.station_info
                ? `${providerTag} · ${current.station_info.distance_km} km`
                : "Open-Meteo CAMS (Day 0)"}
            </span>
          </p>
          {(isGroundStation && current.station_info?.name) || observedLabel ? (
            <p className="mt-0.5 flex items-center gap-1 text-[9.5px] text-[#163832]/55" title={stationTitle}>
              <Clock className="h-2.5 w-2.5 shrink-0" />
              <span className="truncate">
                {observedLabel ? observedLabel : "Live"}
                {isGroundStation && current.station_info?.name
                  ? ` · ${current.station_info.name.replace(" (CPCB Official)", "").split(",")[0]}`
                  : ""}
              </span>
            </p>
          ) : null}
        </div>
        <span className={`shrink-0 rounded-full border px-2.5 py-0.5 text-[11px] font-bold ${style.bg} ${style.text} ${style.border}`}>
          {aqi.category}
        </span>
      </div>

      {/* BreatheairMind-inspired Arc Gauge over subtle pale skyline silhouette */}
      <div className="relative mx-auto mt-1 flex w-full max-w-[215px] flex-col items-center">
        <svg viewBox="0 0 210 144" className="w-full overflow-visible" aria-label={`${scaleLabel} gauge showing ${aqi.aqi}`}>
          <defs>
            <linearGradient id={arcGradId} x1="0%" y1="100%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#105243" />
              <stop offset="28%" stopColor="#65a30d" />
              <stop offset="52%" stopColor="#F8E347" />
              <stop offset="72%" stopColor="#D7340B" />
              <stop offset="100%" stopColor="#6C151E" />
            </linearGradient>
          </defs>
          {/* Minimal ambient skyline silhouette */}
          <g fill="#8EB69B" fillOpacity="0.16">
            <rect x="24" y="106" width="14" height="32" rx="2" />
            <rect x="42" y="92" width="16" height="46" rx="2" />
            <rect x="62" y="100" width="12" height="38" rx="2" />
            <rect x="136" y="96" width="13" height="42" rx="2" />
            <rect x="153" y="88" width="17" height="50" rx="2" />
            <rect x="174" y="104" width="12" height="34" rx="2" />
          </g>

          <path d={arcPath} fill="none" stroke="#E2EBE5" strokeWidth="12" strokeLinecap="round" />
          <path d={arcPath} fill="none" stroke={`url(#${arcGradId})`} strokeWidth="12" strokeLinecap="round" />
          <circle
            cx={marker.x}
            cy={marker.y}
            r="8.5"
            fill="#ffffff"
            stroke={style.hex}
            strokeWidth="3.5"
            style={{ filter: "drop-shadow(0 3px 6px rgba(5,31,32,.24))" }}
          />
          <text x="105" y="90" textAnchor="middle" className="tabular-nums fill-[#051F20] font-display text-[36px] font-extrabold">
            {aqi.aqi}
          </text>
          <text x="105" y="109" textAnchor="middle" className="fill-[#163832]/65 text-[9.5px] font-bold tracking-widest">
            {scaleLabel}
          </text>
        </svg>

        <div className="-mt-1 flex w-full justify-between px-1.5 text-[9px] font-semibold text-[#163832]/55">
          {ticks.map((t) => (
            <span key={t.v}>{t.label}</span>
          ))}
        </div>

        {/* Dual-scale transparency badge so WAQI (US EPA) vs CPCB (IN) differences stay crystal clear */}
        {altAqi && (
          <div className="tabular-nums mt-1.5 flex flex-wrap items-center justify-center gap-1.5 rounded-full border border-[#DCE6DF] bg-[#F2F6F3] px-2.5 py-0.5 text-[9.5px] font-semibold text-[#163832]/80">
            <span>
              {altLabel}: <strong className="text-[#051F20]">{altAqi.aqi}</strong>
            </span>
            {reportedUsAqi != null && (
              <>
                <span className="opacity-40">·</span>
                <span>
                  WAQI pin: <strong className="text-[#051F20]">{reportedUsAqi}</strong>
                </span>
              </>
            )}
          </div>
        )}
      </div>

      {/* Crisp Weather Micro-Chips */}
      <div className="mt-2.5 grid grid-cols-4 gap-1.5 border-t border-[#DCE6DF]/80 pt-2.5 text-center">
        <MiniStat icon={Thermometer} label="Temp" value={wx.at != null ? `${Math.round(wx.at)}°C` : "—"} />
        <MiniStat icon={Droplets} label="Humid" value={wx.rh != null ? `${Math.round(wx.rh)}%` : "—"} />
        <MiniStat icon={Wind} label="Wind" value={wx.ws != null ? `${wx.ws} m/s` : "—"} />
        <MiniStat icon={Gauge} label="Press" value={wx.bp != null ? `${Math.round(wx.bp)}` : "—"} />
      </div>
    </div>
  );
}

function MiniStat({ icon: Icon, label, value }) {
  return (
    <div className="rounded-xl bg-[#F2F6F3] px-1 py-1.5">
      <Icon className="mx-auto h-3 w-3 text-[#105243]" />
      <div className="tabular-nums mt-0.5 font-display text-[11px] font-bold text-[#051F20]">{value}</div>
      <div className="text-[8.5px] font-medium text-[#163832]/55">{label}</div>
    </div>
  );
}
