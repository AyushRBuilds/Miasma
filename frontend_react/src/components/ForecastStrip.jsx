import React from "react";
import { Radio, Sparkles } from "lucide-react";
import { formatShortDate, getCategoryStyle, pickAqi } from "../utils/aqiTheme";

export default function ForecastStrip({ forecast, selectedDayIndex, onSelectDay, aqiScale = "in" }) {
  if (!forecast?.length) return null;

  return (
    <div className="no-scrollbar flex gap-2.5 overflow-x-auto pb-1 lg:grid lg:grid-cols-8">
      {forecast.map((day, idx) => {
        const a = pickAqi(day, aqiScale);
        const st = getCategoryStyle(a.category);
        const selected = idx === selectedDayIndex;
        const pct = Math.max(6, Math.min(100, (a.aqi / 500) * 100));

        return (
          <button
            key={day.date}
            type="button"
            onClick={() => onSelectDay(idx)}
            className={`flex min-w-[138px] shrink-0 cursor-pointer flex-col rounded-2xl p-3 text-left transition lg:min-w-0 ${
              selected
                ? "miasma-obsidian ring-2 ring-[#F8E347]"
                : "miasma-card hover:border-[#8EB69B]"
            }`}
          >
            <div className="flex items-center justify-between gap-1">
              <span className={`truncate text-[11px] font-bold ${selected ? "text-[#FAF7EE]" : "text-[#051F20]"}`}>
                {formatShortDate(day.date, day.day_offset)}
              </span>
              {day.is_live ? (
                <span title="Live Day-0 telemetry" className="shrink-0">
                  <Radio className={`h-3 w-3 ${selected ? "text-[#F8E347]" : "text-[#105243]"}`} />
                </span>
              ) : (
                <span title="XGBoost (delta) AI forecast" className="shrink-0">
                  <Sparkles className={`h-3 w-3 ${selected ? "text-[#DAF1DE]" : "text-[#105243]/75"}`} />
                </span>
              )}
            </div>

            <div className="mt-2 flex items-baseline gap-1">
              <span className={`tabular-nums font-display text-2xl font-extrabold ${selected ? "text-white" : "text-[#051F20]"}`}>
                {a.aqi}
              </span>
              <span className={`text-[10px] font-semibold ${selected ? "text-[#8EB69B]" : "text-[#163832]/50"}`}>
                {aqiScale === "us" ? "US" : "IN"}
              </span>
            </div>

            <span className={`mt-1 inline-flex w-fit max-w-full items-center truncate rounded-full border px-2 py-0.5 text-[9px] font-bold ${st.bg} ${st.text} ${st.border}`}>
              {a.category}
            </span>

            <div className={`mt-2.5 h-1.5 w-full overflow-hidden rounded-full ${selected ? "bg-[#163832]" : "bg-[#EAF1EC]"}`}>
              <div
                className="h-full rounded-full transition-all"
                style={{ width: `${pct}%`, backgroundColor: selected ? "#F8E347" : st.hex }}
              />
            </div>

            <div className={`mt-1.5 flex items-center justify-between text-[10px] ${selected ? "text-[#DAF1DE]/80" : "text-[#163832]/65"}`}>
              <span>PM2.5</span>
              <strong className={`tabular-nums ${selected ? "text-white" : "text-[#051F20]"}`}>
                {day.raw_pollutants_ug_m3?.pm2_5?.toFixed(0) ?? "—"} µg/m³
              </strong>
            </div>
          </button>
        );
      })}
    </div>
  );
}
