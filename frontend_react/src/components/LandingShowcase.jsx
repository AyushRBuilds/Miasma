import React from "react";
import {
  ArrowRight,
  Route,
  Trophy,
  HeartPulse,
  FlaskConical,
  Radio,
  Sparkles,
  Globe2,
  ShieldCheck,
} from "lucide-react";
import { getCategoryStyle, pickAqi } from "../utils/aqiTheme";

export default function LandingShowcase({
  location,
  current,
  health,
  aqiScale = "in",
  cities = [],
  onSelectLocation,
  onNavigateTab,
  onOpenInsights,
}) {
  const aqi = pickAqi(current, aqiScale);
  const style = aqi ? getCategoryStyle(aqi.category) : getCategoryStyle("Moderate");
  const totalModels = (health?.loaded_models ?? 35) + (health?.global_loaded_models ?? 35);
  const pm25 = current?.raw_pollutants_ug_m3?.pm2_5;
  const pm10 = current?.raw_pollutants_ug_m3?.pm10;
  const quickCities = cities.length
    ? cities.slice(0, 4)
    : [
        { id: "delhi", name: "Delhi", latitude: 28.6139, longitude: 77.209 },
        { id: "mumbai", name: "Mumbai", latitude: 19.0176, longitude: 72.8179 },
        { id: "bengaluru", name: "Bengaluru", latitude: 12.9716, longitude: 77.5946 },
        { id: "pune", name: "Pune", latitude: 18.5204, longitude: 73.8567 },
      ];

  return (
    <div className="space-y-6">
      {/* SnapTrips + AgroPulse Inspired Botanical Editorial Hero */}
      <section className="relative overflow-hidden rounded-[32px] bg-gradient-to-br from-[#051F20] via-[#0B2B26] to-[#105243] p-6 text-[#FAF7EE] shadow-2xl shadow-[#051F20]/25 sm:p-10">
        {/* Subtle atmospheric botanical glow overlays */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -right-24 -top-24 h-80 w-80 rounded-full bg-[#8EB69B]/20 blur-3xl"
        />
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -bottom-24 left-1/3 h-72 w-72 rounded-full bg-[#F8E347]/10 blur-3xl"
        />

        <div className="relative grid items-center gap-8 lg:grid-cols-[1.25fr_0.9fr]">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full border border-[#8EB69B]/35 bg-[#163832]/80 px-3.5 py-1 text-[11px] font-semibold tracking-wide text-[#DAF1DE]">
              <Radio className="h-3 w-3 animate-pulse text-[#F8E347]" />
              {totalModels} Regional XGBoost Models · CPCB · OpenAQ v3 · WAQI
            </div>

            <h1 className="mt-4 font-display text-3xl font-extrabold leading-tight tracking-tight text-white sm:text-5xl">
              Atmospheric intelligence built for{" "}
              <span className="text-[#F8E347]">clean everyday breathing.</span>
            </h1>

            <p className="mt-3.5 max-w-2xl text-sm leading-relaxed text-[#DAF1DE]/85 sm:text-base">
              Real-time 4-tier ground-station telemetry paired with dual India-12 &amp; Global 122-zone
              7-day AI forecasts, CPCB/EPA health guardrails, and inhaled-dose CleanPath commute routing.
            </p>

            {/* Primary & Secondary Actions */}
            <div className="mt-6 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => onNavigateTab("overview")}
                className="flex cursor-pointer items-center gap-2 rounded-full bg-[#F8E347] px-5 py-2.5 text-xs font-extrabold text-[#051F20] shadow-lg shadow-[#F8E347]/20 transition hover:bg-[#faf070]"
              >
                Open Spatial Observatory
                <ArrowRight className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => onNavigateTab("cleanpath")}
                className="flex cursor-pointer items-center gap-2 rounded-full border border-[#8EB69B]/40 bg-[#163832]/80 px-5 py-2.5 text-xs font-bold text-[#DAF1DE] transition hover:bg-[#235347]"
              >
                <Route className="h-4 w-4 text-[#F8E347]" />
                Optimize a CleanPath Route
              </button>
            </div>

            {/* Instant Metro Jump Pills */}
            <div className="mt-6 flex flex-wrap items-center gap-2">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[#8EB69B]">
                Jump live:
              </span>
              {quickCities.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  onClick={() => {
                    onSelectLocation({ name: c.name, latitude: c.latitude, longitude: c.longitude });
                    onNavigateTab("overview");
                  }}
                  className="cursor-pointer rounded-full border border-[#8EB69B]/30 bg-white/10 px-3 py-1 text-[11px] font-semibold text-white transition hover:bg-white/20"
                >
                  {c.name}
                </button>
              ))}
              <button
                type="button"
                onClick={() => {
                  onSelectLocation({ name: "London", latitude: 51.5074, longitude: -0.1278 });
                  onNavigateTab("overview");
                }}
                className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-[#F8E347]/35 bg-[#F8E347]/10 px-3 py-1 text-[11px] font-semibold text-[#F8E347] transition hover:bg-[#F8E347]/20"
              >
                <Globe2 className="h-3 w-3" />
                London (Global AI)
              </button>
            </div>
          </div>

          {/* Right Live Telemetry Card Preview (AgroPulse aesthetic with real data!) */}
          <div className="miasma-glass rounded-[28px] p-5 text-[#051F20]">
            <div className="flex items-center justify-between gap-2">
              <div>
                <div className="text-[10px] font-bold uppercase tracking-wider text-[#105243]">
                  Live Telemetry Snapshot
                </div>
                <div className="mt-0.5 font-display text-lg font-extrabold text-[#051F20]">
                  {location?.name || "Mumbai"}
                </div>
              </div>
              {aqi && (
                <span className={`rounded-full border px-3 py-1 text-[11px] font-bold ${style.bg} ${style.text} ${style.border}`}>
                  {aqi.category}
                </span>
              )}
            </div>

            <div className="mt-4 grid grid-cols-3 gap-2.5">
              <div className="rounded-2xl bg-[#051F20] p-3 text-[#FAF7EE]">
                <div className="text-[10px] font-medium text-[#8EB69B]">
                  {aqiScale === "us" ? "US EPA" : "CPCB NAQI"}
                </div>
                <div className="tabular-nums mt-1 font-display text-3xl font-extrabold text-[#F8E347]">
                  {aqi?.aqi ?? "—"}
                </div>
              </div>
              <div className="rounded-2xl border border-[#DCE6DF] bg-white p-3">
                <div className="text-[10px] font-medium text-[#163832]/65">PM2.5</div>
                <div className="tabular-nums mt-1 font-display text-2xl font-extrabold text-[#051F20]">
                  {pm25 != null ? pm25.toFixed(0) : "—"}
                </div>
                <div className="text-[9px] text-[#163832]/55">µg/m³</div>
              </div>
              <div className="rounded-2xl border border-[#DCE6DF] bg-white p-3">
                <div className="text-[10px] font-medium text-[#163832]/65">PM10</div>
                <div className="tabular-nums mt-1 font-display text-2xl font-extrabold text-[#051F20]">
                  {pm10 != null ? pm10.toFixed(0) : "—"}
                </div>
                <div className="text-[9px] text-[#163832]/55">µg/m³</div>
              </div>
            </div>

            <div className="mt-3 rounded-2xl border border-[#DCE6DF] bg-[#FAF7EE] px-3.5 py-2.5 text-[11px] text-[#163832]">
              <strong className="text-[#051F20]">Source:</strong>{" "}
              {current?.station_info?.name
                ? `${current.station_info.name} (${current.station_info.distance_km} km)`
                : "Open-Meteo CAMS Fallback"}
            </div>
          </div>
        </div>
      </section>

      {/* Numbered 3-Pillar Feature Architecture ("Why Miasma" / SnapTrips stepped list) */}
      <section className="miasma-card rounded-[28px] p-6 sm:p-7">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-display text-xl font-extrabold text-[#051F20]">
              How Miasma Turns Telemetry Into Decisions
            </h2>
            <p className="mt-0.5 text-xs text-[#163832]/70">
              Verified scientific breakpoints paired with zero-TensorFlow deterministic gradient boosting.
            </p>
          </div>
          <button
            type="button"
            onClick={onOpenInsights}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-[#DCE6DF] bg-[#FAF7EE] px-3.5 py-1.5 text-xs font-bold text-[#051F20] transition hover:border-[#8EB69B]"
          >
            <FlaskConical className="h-3.5 w-3.5 text-[#105243]" />
            Inspect Worli Benchmark (4.21 vs 4.84 RMSE)
          </button>
        </div>

        <div className="mt-5 grid gap-4 md:grid-cols-3">
          {[
            {
              num: "01",
              title: "4-Tier Verified Day 0",
              desc: "Resolves official CPCB data.gov.in stations first (exact NAQI pass-through), then OpenAQ v3 raw µg/m³, WAQI stations, and Open-Meteo CAMS backfill.",
            },
            {
              num: "02",
              title: "Dual Regional XGBoost AI",
              desc: "Routes India coordinates to our 12-city India specialist and non-India coordinates to our 122-zone Global ensemble across all 9 world regions.",
            },
            {
              num: "03",
              title: "CleanPath Dose Minimizer",
              desc: "Uses dedicated pedestrian, cycling & driving profiles with CPCB + WAQI IDW and a live 12-hour departure timeline to cut inhaled µg PM2.5.",
            },
          ].map((item) => (
            <div
              key={item.num}
              className="rounded-2xl border border-[#DCE6DF] bg-[#F7FAF8] p-4 transition hover:border-[#8EB69B]"
            >
              <span className="inline-flex h-7 w-7 items-center justify-center rounded-xl bg-[#105243] font-display text-xs font-extrabold text-[#DAF1DE]">
                {item.num}
              </span>
              <h3 className="mt-3 font-display text-sm font-extrabold text-[#051F20]">{item.title}</h3>
              <p className="mt-1.5 text-xs leading-relaxed text-[#163832]/80">{item.desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* 3-Card Bento Explorer (Crextio / SnapTrips Center-Obsidian Spotlight) */}
      <section className="grid gap-4 md:grid-cols-3">
        <div className="miasma-cream flex flex-col justify-between rounded-[26px] p-5">
          <div>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-[#DAF1DE] px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-[#105243]">
              <Trophy className="h-3 w-3" />
              Stations &amp; Map
            </span>
            <h3 className="mt-3 font-display text-lg font-extrabold text-[#051F20]">
              India + World Live Rankings
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-[#163832]/80">
              Browse every active official CPCB India station alongside our 3,000+ global WAQI sweep with instant search.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigateTab("stations")}
            className="mt-5 flex w-fit cursor-pointer items-center gap-1.5 rounded-full border border-[#051F20]/15 bg-white px-4 py-2 text-xs font-bold text-[#051F20] transition hover:bg-[#DAF1DE]"
          >
            Explore Stations
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="miasma-obsidian flex flex-col justify-between rounded-[26px] p-5">
          <div>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-[#163832] px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-[#F8E347]">
              <Sparkles className="h-3 w-3" />
              Core Decision Engine
            </span>
            <h3 className="mt-3 font-display text-lg font-extrabold text-white">
              CleanPath &amp; Dose Verdict
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-[#DAF1DE]/80">
              Don’t guess which road is cleaner. Compare Fastest vs. Cleanest corridors by total micrograms inhaled plus optimal departure timing.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigateTab("cleanpath")}
            className="mt-5 flex w-fit cursor-pointer items-center gap-1.5 rounded-full bg-[#F8E347] px-4 py-2 text-xs font-extrabold text-[#051F20] transition hover:bg-[#faf070]"
          >
            Plan Clean Route
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="miasma-card flex flex-col justify-between rounded-[26px] p-5">
          <div>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-[#EAF1EC] px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-[#105243]">
              <ShieldCheck className="h-3 w-3" />
              4 Personas
            </span>
            <h3 className="mt-3 font-display text-lg font-extrabold text-[#051F20]">
              CPCB &amp; EPA Health Plans
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-[#163832]/80">
              Actionable filtration guidance and outdoor windows tailored for Commuters, Athletes, Asthma-Sensitive riders, and Children &amp; Elderly.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigateTab("health")}
            className="mt-5 flex w-fit cursor-pointer items-center gap-1.5 rounded-full bg-[#051F20] px-4 py-2 text-xs font-bold text-[#FAF7EE] transition hover:bg-[#105243]"
          >
            <HeartPulse className="h-3.5 w-3.5 text-[#F8E347]" />
            Open Health Care
          </button>
        </div>
      </section>
    </div>
  );
}
