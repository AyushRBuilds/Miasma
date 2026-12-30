import React from "react";
import { Wind, Navigation2, ArrowRight, ShieldCheck } from "lucide-react";
import { formatCompassDir, pickAdvisories } from "../utils/aqiTheme";

export default function AirFlowCompassCard({
  weather,
  day,
  aqiScale = "in",
  onOpenHealth,
  className = "miasma-card",
}) {
  const wsMs = Number(weather?.ws);
  const wdDeg = Number(weather?.wd);
  const hasWs = weather?.ws != null && Number.isFinite(wsMs);
  const hasWd = weather?.wd != null && Number.isFinite(wdDeg);
  const kmh = hasWs ? (wsMs * 3.6).toFixed(1) : "—";
  const dirLabel = hasWd ? formatCompassDir(wdDeg) : "—";

  const topAdv = pickAdvisories(day, aqiScale)?.[0];

  let statusTitle = "Wind Telemetry Unavailable";
  let badgeCls = "bg-slate-100 text-slate-600";
  if (hasWs) {
    if (wsMs >= 3.0) {
      statusTitle = "Fresh Air Movement!";
      badgeCls = "bg-[#DAF1DE] text-[#105243]";
    } else if (wsMs >= 1.5) {
      statusTitle = "Moderate Air Flow";
      badgeCls = "bg-[#FEF7D6] text-amber-900";
    } else {
      statusTitle = "Low Wind — Trapping";
      badgeCls = "bg-orange-50 text-[#D7340B]";
    }
  }

  return (
    <div className={`${className} pointer-events-auto flex flex-col justify-between rounded-[24px] p-4`}>
      <div className="flex items-center justify-between gap-2">
        <div>
          <h3 className="font-display text-sm font-extrabold text-[#051F20]">Air Flow Status</h3>
          <p className="text-[11px] text-[#163832]/65">Live wind vector &amp; dispersion</p>
        </div>
        <span className="flex h-7 w-7 items-center justify-center rounded-full bg-[#EAF1EC] text-[#105243]">
          <Wind className="h-3.5 w-3.5" />
        </span>
      </div>

      <div className="my-2 flex items-center justify-between gap-3">
        <div>
          <div className="tabular-nums font-display text-3xl font-extrabold tracking-tight text-[#051F20]">
            {kmh}
            <span className="ml-1 text-xs font-semibold text-[#163832]/65">km/h</span>
          </div>
          <div className="mt-1 inline-flex items-center gap-1 rounded-full bg-[#F2F6F3] px-2.5 py-0.5 text-[10.5px] font-semibold text-[#163832]">
            From {dirLabel} {hasWd ? `· ${Math.round(wdDeg)}°` : ""}
          </div>
          <div className={`mt-2 w-fit rounded-full px-2.5 py-0.5 text-[10.5px] font-bold ${badgeCls}`}>
            {statusTitle}
          </div>
        </div>

        {/* Circular 8-dot Compass Dial (WeatherSwim inspired) */}
        <div className="relative flex h-24 w-24 shrink-0 items-center justify-center rounded-full border border-[#DCE6DF] bg-gradient-to-br from-[#F7FAF8] to-white shadow-inner">
          <span className="absolute top-1 text-[8.5px] font-bold text-[#051F20]">N</span>
          <span className="absolute bottom-1 text-[8.5px] font-bold text-[#163832]/45">S</span>
          <span className="absolute left-1.5 text-[8.5px] font-bold text-[#163832]/45">W</span>
          <span className="absolute right-1.5 text-[8.5px] font-bold text-[#163832]/45">E</span>

          <div
            className="absolute inset-2.5 flex items-start justify-center rounded-full border border-dashed border-[#8EB69B]/60 transition-transform duration-500"
            style={{ transform: `rotate(${hasWd ? wdDeg : 0}deg)` }}
          >
            <span className="-mt-1.5 flex h-4.5 w-4.5 items-center justify-center rounded-full bg-[#105243] text-[#FAF7EE] shadow">
              <Navigation2 className="h-2.5 w-2.5 fill-current" />
            </span>
          </div>

          <div className="z-10 flex h-10 w-10 flex-col items-center justify-center rounded-full bg-white shadow-sm ring-1 ring-[#DCE6DF]">
            <span className="tabular-nums font-display text-[11px] font-extrabold text-[#051F20]">
              {hasWs ? wsMs.toFixed(1) : "—"}
            </span>
            <span className="text-[7.5px] font-semibold uppercase text-[#163832]/55">m/s</span>
          </div>
        </div>
      </div>

      {/* Slim Evergreen Obsidian CTA Bar */}
      {onOpenHealth && (
        <button
          type="button"
          onClick={onOpenHealth}
          className="mt-1 flex w-full cursor-pointer items-center justify-between gap-2 rounded-full bg-[#051F20] px-3.5 py-2 text-[11px] font-bold text-[#FAF7EE] transition hover:bg-[#105243]"
        >
          <span className="flex items-center gap-1.5 truncate">
            <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-[#F8E347]" />
            {topAdv ? `${topAdv.risk_level} Risk · View Health Plan` : "Explore 4 Persona Health Plans"}
          </span>
          <ArrowRight className="h-3.5 w-3.5 shrink-0 text-[#DAF1DE]" />
        </button>
      )}
    </div>
  );
}
