import React, { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  Bike,
  Footprints,
  HeartPulse,
  ShieldAlert,
  Clock,
  CheckCircle2,
  Baby,
  Check,
} from "lucide-react";
import { formatShortDate, getCategoryStyle, getRiskStyle, pickAdvisories, pickAqi } from "../utils/aqiTheme";

const ICONS = {
  daily_commuters: Footprints,
  outdoor_athletes: Bike,
  respiratory_sensitive: HeartPulse,
  children_elderly: Baby,
};

export default function PersonaGuardrails({
  day,
  forecast = [],
  selectedDayIndex = 0,
  onSelectDay,
  aqiScale = "in",
}) {
  const [selectedPersona, setSelectedPersona] = useState("daily_commuters");
  const advisories = pickAdvisories(day, aqiScale);
  if (!advisories.length) return null;

  const active = advisories.find((a) => a.persona === selectedPersona) || advisories[0];
  const dayLabel = formatShortDate(day.date, day.day_offset);
  const aqi = pickAqi(day, aqiScale);
  const catStyle = getCategoryStyle(aqi.category);
  const scaleLabel = aqiScale === "us" ? "US EPA" : "CPCB";

  // Estimated PM2.5 lung intake over a reference 30-min outdoor walk (1.6 m³/hr ventilation):
  // Standard fitted N95 retains ~20% (~80% reduction); closed indoor filtered/AC lowers ~85%.
  const pm25 = Math.max(2, Number(day.raw_pollutants_ug_m3?.pm2_5 ?? 30));
  const doseNoMask = Math.round(pm25 * 0.5 * 1.6);
  const doseN95 = Math.max(1, Math.round(doseNoMask * 0.2));
  const doseIndoor = Math.max(1, Math.round(doseNoMask * 0.15));
  const maxBar = Math.max(1, doseNoMask);

  return (
    <div className="space-y-4">
      <div className="grid gap-4 xl:grid-cols-[1.65fr_0.9fr]">
        {/* Left Signature Evergreen Obsidian Command Card (Automatic Payment aesthetic) */}
        <section className="miasma-obsidian rounded-[30px] p-5 sm:p-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="font-display text-lg font-extrabold text-white sm:text-xl">
                {aqi.category} Air Action Plan · {scaleLabel} AQI{" "}
                <span className="tabular-nums text-[#F8E347]">{aqi.aqi}</span>
              </h3>
              <p className="mt-0.5 text-xs text-[#DAF1DE]/75">
                Personalized guardrails synchronized for <strong className="text-white">{dayLabel}</strong>
              </p>
            </div>
            <span className={`rounded-full border px-3 py-1 text-[11px] font-bold ${catStyle.bg} ${catStyle.text} ${catStyle.border}`}>
              Active Plan · {active.risk_level} Risk
            </span>
          </div>

          {/* Connected 3-Dot Green Horizontal Stepper Line */}
          <div className="relative mt-5 hidden items-center justify-between px-16 md:flex">
            <div className="absolute left-20 right-20 top-1/2 h-px -translate-y-1/2 bg-[#8EB69B]/35" />
            {[1, 2, 3].map((dot) => (
              <span
                key={dot}
                className="relative z-10 flex h-3 w-3 items-center justify-center rounded-full bg-[#051F20] ring-2 ring-[#8EB69B]"
              >
                <span className="h-1.5 w-1.5 rounded-full bg-[#F8E347]" />
              </span>
            ))}
          </div>

          {/* 3 Nested Charcoal Panels */}
          <div className="mt-3 grid gap-3 md:grid-cols-3">
            {/* Panel 1: Select Day Grid */}
            <div className="miasma-charcoal rounded-2xl p-4">
              <div className="text-xs font-bold text-[#DAF1DE]">Select Forecast Day</div>
              <div className="mt-3 grid grid-cols-4 gap-2">
                {forecast.map((d, idx) => {
                  const isSel = idx === selectedDayIndex;
                  const num = d.date?.slice(8, 10) || `+${d.day_offset}`;
                  return (
                    <button
                      key={d.date}
                      type="button"
                      onClick={() => onSelectDay && onSelectDay(idx)}
                      title={formatShortDate(d.date, d.day_offset)}
                      className={`tabular-nums flex h-9 w-9 cursor-pointer items-center justify-center rounded-full text-xs font-bold transition ${
                        isSel
                          ? "bg-[#FAF7EE] text-[#051F20] shadow-md ring-2 ring-[#F8E347]"
                          : "bg-[#051F20]/55 text-[#DAF1DE]/80 hover:bg-[#105243] hover:text-white"
                      }`}
                    >
                      {num}
                    </button>
                  );
                })}
              </div>
              <div className="mt-3 text-[10px] text-[#8EB69B]">
                Selected: <strong className="text-white">{dayLabel}</strong>
              </div>
            </div>

            {/* Panel 2: Persona Selector Pills */}
            <div className="miasma-charcoal rounded-2xl p-4">
              <div className="text-xs font-bold text-[#DAF1DE]">Persona Plan</div>
              <div className="mt-2.5 space-y-1.5">
                {advisories.map((item) => {
                  const Icon = ICONS[item.persona] || ShieldAlert;
                  const isSelected = item.persona === active.persona;
                  return (
                    <button
                      key={item.persona}
                      type="button"
                      onClick={() => setSelectedPersona(item.persona)}
                      className={`flex w-full cursor-pointer items-center gap-2 rounded-full px-3 py-1.5 text-left text-[11px] font-bold transition ${
                        isSelected
                          ? "bg-[#FAF7EE] text-[#051F20] shadow-sm"
                          : "bg-[#051F20]/45 text-[#DAF1DE]/80 hover:bg-[#105243] hover:text-white"
                      }`}
                    >
                      <Icon className={`h-3.5 w-3.5 shrink-0 ${isSelected ? "text-[#105243]" : "text-[#8EB69B]"}`} />
                      <span className="truncate">{item.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Panel 3: 3-Bar Protection Dose Comparison (Automatic Payment Pay-from visual) */}
            <div className="miasma-charcoal flex flex-col justify-between rounded-2xl p-4">
              <div>
                <div className="text-xs font-bold text-[#DAF1DE]">Protection Comparison</div>
                <div className="text-[10px] text-[#8EB69B]">Est. 30-min walk PM2.5 intake</div>
              </div>

              <div className="mt-3 grid h-28 grid-cols-3 items-end gap-2 pt-2">
                {[
                  {
                    label: "No Mask",
                    val: doseNoMask,
                    pct: 100,
                    cls: "bg-[#8EB69B]/80 text-[#051F20]",
                  },
                  {
                    label: "N95 Mask",
                    val: doseN95,
                    pct: Math.max(16, (doseN95 / maxBar) * 100),
                    cls: "bg-[#051F20] text-[#F8E347] ring-1 ring-[#F8E347]/65",
                  },
                  {
                    label: "Indoors",
                    val: doseIndoor,
                    pct: Math.max(14, (doseIndoor / maxBar) * 100),
                    cls: "bg-[#A3E635] text-[#051F20]",
                  },
                ].map((bar) => (
                  <div key={bar.label} className="flex h-full flex-col items-center justify-end gap-1">
                    <span className="tabular-nums text-[10px] font-bold text-white">{bar.val} µg</span>
                    <div
                      className={`flex w-full items-end justify-center rounded-xl transition-all ${bar.cls}`}
                      style={{ height: `${bar.pct}%` }}
                    />
                    <span className="text-[9.5px] font-semibold text-[#DAF1DE]/80">{bar.label}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Bottom Metric Strip + Circular Lime Check */}
          <div className="mt-4 flex flex-wrap items-center justify-between gap-4 border-t border-[#8EB69B]/20 pt-3.5">
            <div className="grid flex-1 grid-cols-2 gap-3 sm:grid-cols-4">
              <div>
                <div className="text-[10px] font-medium text-[#8EB69B]">Risk Level</div>
                <div className="font-display text-sm font-extrabold text-white">{active.risk_level}</div>
              </div>
              <div>
                <div className="text-[10px] font-medium text-[#8EB69B]">Active Index</div>
                <div className="tabular-nums font-display text-sm font-extrabold text-[#F8E347]">
                  {aqi.aqi} {aqiScale === "us" ? "US" : "IN"}
                </div>
              </div>
              <div>
                <div className="text-[10px] font-medium text-[#8EB69B]">Dominant Gas</div>
                <div className="font-display text-sm font-extrabold text-white">
                  {aqi.dominant_pollutant_label || "PM2.5"}
                </div>
              </div>
              <div>
                <div className="text-[10px] font-medium text-[#8EB69B]">PM2.5 Mean</div>
                <div className="tabular-nums font-display text-sm font-extrabold text-white">
                  {day.raw_pollutants_ug_m3?.pm2_5?.toFixed(0) ?? "—"} µg/m³
                </div>
              </div>
            </div>

            <span
              aria-hidden="true"
              className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-[#A3E635] text-[#051F20] shadow-lg shadow-[#A3E635]/20"
            >
              <Check className="h-5 w-5 stroke-[2.8]" />
            </span>
          </div>
        </section>

        {/* Right Stack: 2 Warm Cream Ivory Action Cards */}
        <div className="flex flex-col justify-between gap-4">
          <div className="miasma-cream flex flex-1 flex-col justify-between rounded-[26px] p-5">
            <div className="flex items-start justify-between gap-3">
              <span className="flex h-10 w-10 items-center justify-center rounded-2xl bg-[#DAF1DE] text-[#105243]">
                <ShieldAlert className="h-5 w-5" />
              </span>
              <span className={`rounded-full border px-2.5 py-0.5 text-[10px] font-bold ${getRiskStyle(active.risk_level)}`}>
                {active.risk_level} Risk
              </span>
            </div>
            <div className="mt-4">
              <div className="text-[10px] font-bold uppercase tracking-wider text-[#105243]">
                Mask &amp; Filtration
              </div>
              <h4 className="mt-1 font-display text-base font-extrabold text-[#051F20]">
                {active.mask_recommendation}
              </h4>
              <p className="mt-1.5 text-xs leading-relaxed text-[#163832]/80">{active.headline}</p>
            </div>
          </div>

          <div className="miasma-card flex flex-1 flex-col justify-between rounded-[26px] p-5">
            <div className="flex items-start justify-between gap-3">
              <span className="flex h-10 w-10 items-center justify-center rounded-2xl bg-[#FEF7D6] text-amber-900">
                <Clock className="h-5 w-5" />
              </span>
              <span className="rounded-full bg-[#EAF1EC] px-2.5 py-0.5 text-[10px] font-bold text-[#105243]">
                {dayLabel}
              </span>
            </div>
            <div className="mt-4">
              <div className="text-[10px] font-bold uppercase tracking-wider text-[#105243]">
                Best Outdoor Window
              </div>
              <h4 className="mt-1 font-display text-base font-extrabold text-[#051F20]">
                {active.best_time_tip}
              </h4>
              <p className="mt-1.5 text-xs leading-relaxed text-[#163832]/80">
                Keep workouts and errands aligned to lower total particulate ventilation.
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Crisp Action Checklist Strip */}
      <AnimatePresence mode="wait">
        <motion.div
          key={`${day.date}-${aqiScale}-${active.persona}`}
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -4 }}
          transition={{ duration: 0.2 }}
          className="miasma-card rounded-[24px] p-4 sm:px-6"
        >
          <div className="grid gap-3 md:grid-cols-3">
            {active.guidance.map((tip, idx) => (
              <div key={idx} className="flex items-start gap-2.5 rounded-2xl bg-[#F7FAF8] p-3 text-xs leading-relaxed text-[#163832]">
                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#105243]" />
                <span>{tip}</span>
              </div>
            ))}
          </div>
        </motion.div>
      </AnimatePresence>
    </div>
  );
}
