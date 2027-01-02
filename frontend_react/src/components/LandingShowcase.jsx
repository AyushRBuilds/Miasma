import React, { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  ArrowRight,
  ArrowDown,
  Route,
  Trophy,
  HeartPulse,
  FlaskConical,
  Radio,
  Sparkles,
  Globe2,
  ShieldCheck,
  Database,
  Cpu,
  Cloud,
  Smartphone,
  MapPin,
  Layers,
  Activity,
  GitBranch,
  Zap,
  CheckCircle2,
  Sigma,
  Wind,
} from "lucide-react";
import { getCategoryStyle, pickAqi } from "../utils/aqiTheme";

const PIPELINE_STEPS = [
  {
    id: "input",
    step: "01",
    title: "Location Input",
    subtitle: "GPS, Search or Metro",
    icon: MapPin,
    accent: "bg-[#DAF1DE] text-[#105243]",
    summary: "Any coordinate on Earth enters the FastAPI pipeline via GPS, quick metro pills, or resilient global search.",
    detail: "Geocoding chain: Nominatim → Photon (Komoot) → Open-Meteo Geocoding.",
    metric: "Global coverage",
  },
  {
    id: "fusion",
    step: "02",
    title: "4-Tier Live Fusion",
    subtitle: "CPCB → OpenAQ → WAQI",
    icon: Database,
    accent: "bg-[#FEF7D6] text-amber-900",
    summary: "Queries official ground stations first and merges missing gases from secondary feeds so partial sensors never hide bad air.",
    detail: "CPCB data.gov.in (3s cap) → OpenAQ v3 & WAQI merge → Open-Meteo CAMS grid backfill.",
    metric: "7 pollutants incl. CO/NH₃",
  },
  {
    id: "router",
    step: "03",
    title: "Dual AI Router",
    subtitle: "India-12 vs Global-122",
    icon: GitBranch,
    accent: "bg-[#051F20] text-[#F8E347]",
    summary: "Coordinates inside India use our specialized 12-city models; everywhere else streams through our 122-zone Global ensemble.",
    detail: "India BBox (6–37.5°N, 67.5–98°E): 35 warm models. Outside: LRU cache (max 7 of 35).",
    metric: "70 XGBoost models",
  },
  {
    id: "forecast",
    step: "04",
    title: "Delta Forecast",
    subtitle: "39 causal features",
    icon: Cpu,
    accent: "bg-[#E6F4EE] text-[#0B6E4F]",
    summary: "Instead of guessing raw AQI, each model predicts the daily change (Δ) from today's live anchor across Days 1–7.",
    detail: "7 lags + rolling stats + 4 co-pollutants + future weather deltas + cyclical sin/cos dates.",
    metric: "35/35 beat Naive",
  },
  {
    id: "output",
    step: "05",
    title: "Actionable Output",
    subtitle: "AQI, Routes & Health",
    icon: Activity,
    accent: "bg-[#105243] text-[#DAF1DE]",
    summary: "Returns dual IN/US AQI scores, 24h & 7-day curves, CleanPath lung-dose routes, and 4 persona health plans.",
    detail: "Served strictly live (NetworkOnly in PWA) with zero stale cached pollution warnings.",
    metric: "<1 ms CPU inference",
  },
];

const FALLBACK_LANES = [
  {
    title: "Day-0 Air Quality Fusion",
    badge: "Partial-station merge",
    icon: Wind,
    tiers: [
      { label: "1. CPCB Official", note: "data.gov.in · India BBox · 3s cap", tone: "primary" },
      { label: "2. OpenAQ v3", note: "Raw µg/m³ · fills missing gases", tone: "secondary" },
      { label: "3. WAQI / AQICN", note: "Global station pins · concurrent", tone: "secondary" },
      { label: "4. Open-Meteo CAMS", note: "~40 km atmospheric grid fallback", tone: "fallback" },
    ],
  },
  {
    title: "7-Day Weather Context",
    badge: "30-min cache",
    icon: Cloud,
    tiers: [
      { label: "1. Open-Meteo Forecast", note: "Hourly + daily · Retry-After aware", tone: "primary" },
      { label: "2. MET Norway 2.0", note: "Keyless ~9-day backup on 429/timeout", tone: "fallback" },
    ],
  },
  {
    title: "Geocoding & CleanPath Routing",
    badge: "Zero dead ends",
    icon: Route,
    tiers: [
      { label: "Nominatim (OSM)", note: "Primary global place search", tone: "primary" },
      { label: "Photon (Komoot)", note: "Auto-backup on 502 / rate limit", tone: "secondary" },
      { label: "Open-Meteo Geo", note: "Final geocoder safety net", tone: "fallback" },
      { label: "FOSSGIS → OSRM", note: "Foot/bike profiles + car fallback", tone: "accent" },
    ],
  },
];

const BENCHMARK_BARS = [
  {
    name: "Naive Persistence (y[t−1])",
    rmse: 4.08,
    r2: "0.858",
    tag: "Baseline",
    barClass: "bg-[#8EB69B]",
    highlight: false,
  },
  {
    name: "XGBoost (delta, 7×16)",
    rmse: 4.21,
    r2: "0.849",
    tag: "Production Winner",
    barClass: "bg-[#105243]",
    highlight: true,
  },
  {
    name: "Blend 50/50 (XGB + Hybrid)",
    rmse: 4.31,
    r2: "0.842",
    tag: "Best on 2024 (8.28)",
    barClass: "bg-[#235347]/75",
    highlight: false,
  },
  {
    name: "STL-CNN-BiLSTM-AM (delta, 3-seed)",
    rmse: 4.84,
    r2: "0.800",
    tag: "0.68 seed swing",
    barClass: "bg-amber-500/80",
    highlight: false,
  },
  {
    name: "XGBoost (raw target)",
    rmse: 6.79,
    r2: "0.607",
    tag: "No delta anchor",
    barClass: "bg-orange-400/80",
    highlight: false,
  },
  {
    name: "STL-CNN-BiLSTM-AM (raw, 3-seed)",
    rmse: 8.34,
    r2: "0.406",
    tag: "No 2025 peeking",
    barClass: "bg-[#D7340B]/75",
    highlight: false,
  },
];

const MATH_CARDS = [
  {
    title: "Direct Delta Forecast",
    badge: "39 Features",
    formula: "ŷ(t+h) = max(0, y(t) + Δ̂(t, h))",
    desc: "Predicts change from today’s live sensor anchor instead of drifting toward old seasonal averages — cutting error ~38–42%.",
  },
  {
    title: "Dual AQI Sub-Index",
    badge: "CPCB & EPA 2024",
    formula: "Iₚ = [(Iₕᵢ − Iₗₒ) / (Cₕᵢ − Cₗₒ)] · (Cₚ − Cₗₒ) + Iₗₒ",
    desc: "Piecewise linear interpolation across official concentration breakpoints for PM2.5, PM10, NO₂, SO₂, O₃, CO & NH₃; overall AQI = max(Iₚ).",
  },
  {
    title: "Spatial Field Interpolation",
    badge: "WAQI IDW",
    formula: "wₖ = 1 / (dₖ + 0.05)²,  Ĉ = ΣwₖCₖ / Σwₖ",
    desc: "Inverse-distance weighting blends nearby live monitoring pins along each route segment, softened by ε = 0.05 km near stations.",
  },
  {
    title: "CleanPath Inhaled Dose",
    badge: "Lung Exposure",
    formula: "Dose (µg) = C̄ × (Tₘᵢₙ / 60) × Vₘₒdₑ",
    desc: "Multiplies route PM2.5 by trip duration and breathing rate (1.6 walk · 2.5 cycle · 0.6 drive m³/hr) plus road-class weights.",
  },
];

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
  const [archView, setArchView] = useState("pipeline");
  const [activeStepId, setActiveStepId] = useState("fusion");

  const aqi = pickAqi(current, aqiScale);
  const style = aqi ? getCategoryStyle(aqi.category) : getCategoryStyle("Moderate");
  const totalModels = (health?.loaded_models ?? 35) + (health?.global_loaded_models ?? 35);
  const pm25 = current?.raw_pollutants_ug_m3?.pm2_5;
  const pm10 = current?.raw_pollutants_ug_m3?.pm10;
  const activeStep = PIPELINE_STEPS.find((s) => s.id === activeStepId) || PIPELINE_STEPS[0];

  const quickCities = cities.length
    ? cities.slice(0, 4)
    : [
        { id: "delhi", name: "Delhi", latitude: 28.6139, longitude: 77.209 },
        { id: "mumbai", name: "Mumbai", latitude: 19.0176, longitude: 72.8179 },
        { id: "bengaluru", name: "Bengaluru", latitude: 12.9716, longitude: 77.5946 },
        { id: "pune", name: "Pune", latitude: 18.5204, longitude: 73.8567 },
      ];

  return (
    <div className="space-y-5 pb-4 sm:space-y-6">
      {/* 1. Botanical Editorial Hero + Live Telemetry Snapshot */}
      <section className="relative overflow-hidden rounded-[30px] bg-gradient-to-br from-[#051F20] via-[#0B2B26] to-[#105243] p-5 text-[#FAF7EE] shadow-2xl shadow-[#051F20]/25 sm:rounded-[32px] sm:p-9">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -right-24 -top-24 h-80 w-80 rounded-full bg-[#8EB69B]/20 blur-3xl"
        />
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -bottom-24 left-1/3 h-72 w-72 rounded-full bg-[#F8E347]/10 blur-3xl"
        />

        <div className="relative grid items-center gap-7 lg:grid-cols-[1.25fr_0.9fr]">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full border border-[#8EB69B]/35 bg-[#163832]/85 px-3 py-1 text-[11px] font-semibold tracking-wide text-[#DAF1DE]">
              <img
                src="/icons/icon-192x192.png"
                alt=""
                aria-hidden="true"
                className="h-4 w-4 rounded-full object-cover"
              />
              <Radio className="h-3 w-3 animate-pulse text-[#F8E347]" />
              <span>{totalModels} Regional XGBoost Models · CPCB · OpenAQ · WAQI</span>
            </div>

            <h1 className="mt-4 font-display text-3xl font-extrabold leading-tight tracking-tight text-white sm:text-5xl">
              Atmospheric intelligence built for{" "}
              <span className="text-[#F8E347]">clean everyday breathing.</span>
            </h1>

            <p className="mt-3.5 max-w-2xl text-sm leading-relaxed text-[#DAF1DE]/85 sm:text-base">
              Multi-tier ground-station fusion paired with dual India-12 &amp; Global 122-zone
              7-day AI forecasts, CPCB/EPA health guardrails, and inhaled-dose CleanPath routing.
            </p>

            <div className="mt-5 flex flex-wrap items-center gap-2.5 sm:gap-3">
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

            <div className="mt-5 flex flex-wrap items-center gap-2">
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

          {/* Right Live Telemetry Card */}
          <div className="miasma-glass rounded-[26px] p-4.5 text-[#051F20] sm:rounded-[28px] sm:p-5">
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

        {/* Hero KPI Ribbon */}
        <div className="relative mt-6 grid grid-cols-2 gap-2.5 border-t border-white/10 pt-5 sm:grid-cols-4 sm:gap-3">
          {[
            { label: "Production Models", val: `${totalModels}`, sub: "35 India-12 + 35 Global-122" },
            { label: "Beat Naive Persistence", val: "35 / 35", sub: "Both ensembles (t+1..t+7)" },
            { label: "Live Station Network", val: "3,500+", sub: "CPCB India + WAQI Global" },
            { label: "Cloud Runtime", val: "512 MB", sub: "Zero TensorFlow · PWA Ready" },
          ].map((k) => (
            <div
              key={k.label}
              className="rounded-2xl border border-[#8EB69B]/20 bg-[#163832]/55 px-3.5 py-2.5 backdrop-blur-sm"
            >
              <div className="tabular-nums font-display text-lg font-extrabold text-[#F8E347] sm:text-xl">
                {k.val}
              </div>
              <div className="text-[11px] font-bold text-white">{k.label}</div>
              <div className="text-[10px] text-[#DAF1DE]/70">{k.sub}</div>
            </div>
          ))}
        </div>
      </section>

      {/* 2. Interactive Visual System Architecture Explorer */}
      <section className="miasma-card rounded-[28px] p-5 sm:p-7">
        <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-[#DAF1DE] px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-[#105243]">
              <Layers className="h-3 w-3" />
              System Blueprint
            </div>
            <h2 className="mt-2 font-display text-xl font-extrabold text-[#051F20]">
              How Miasma Works Under the Hood
            </h2>
            <p className="mt-0.5 text-xs text-[#163832]/70">
              Switch views to explore the end-to-end AI pipeline, API fallback resilience, and PWA cloud architecture.
            </p>
          </div>

          <div
            role="tablist"
            aria-label="Architecture diagram view"
            className="flex w-fit shrink-0 flex-wrap gap-1 rounded-full border border-[#DCE6DF] bg-[#EAF1EC] p-1"
          >
            {[
              { id: "pipeline", label: "Live Pipeline" },
              { id: "fallbacks", label: "Fallback Chains" },
              { id: "deploy", label: "Cloud & PWA" },
            ].map((t) => {
              const active = archView === t.id;
              return (
                <button
                  key={t.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => setArchView(t.id)}
                  className={`cursor-pointer rounded-full px-3 py-1 text-[11px] font-bold transition ${
                    active
                      ? "bg-[#051F20] text-[#F8E347] shadow-xs"
                      : "text-[#163832]/75 hover:text-[#051F20]"
                  }`}
                >
                  {t.label}
                </button>
              );
            })}
          </div>
        </div>

        <AnimatePresence mode="wait">
          {archView === "pipeline" && (
            <motion.div
              key="pipeline"
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.2 }}
              className="mt-5 space-y-4"
            >
              {/* Responsive 5-step Flowchart (vertical on mobile, horizontal on lg+) */}
              <div className="flex flex-col items-stretch gap-2 lg:flex-row lg:items-center lg:gap-1.5">
                {PIPELINE_STEPS.map((node, idx) => {
                  const Icon = node.icon;
                  const selected = node.id === activeStepId;
                  return (
                    <React.Fragment key={node.id}>
                      <button
                        type="button"
                        onClick={() => setActiveStepId(node.id)}
                        className={`flex flex-1 cursor-pointer items-center gap-3 rounded-2xl border p-3.5 text-left transition lg:flex-col lg:items-start lg:gap-2 ${
                          selected
                            ? "border-[#051F20] bg-[#051F20] text-white shadow-lg shadow-[#051F20]/20"
                            : "border-[#DCE6DF] bg-[#F7FAF8] text-[#051F20] hover:border-[#8EB69B] hover:bg-white"
                        }`}
                      >
                        <div className="flex w-full items-center justify-between gap-2 lg:w-full">
                          <span
                            className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-xl ${
                              selected ? "bg-[#F8E347] text-[#051F20]" : node.accent
                            }`}
                          >
                            <Icon className="h-4 w-4" />
                          </span>
                          <span
                            className={`tabular-nums text-[10px] font-extrabold ${
                              selected ? "text-[#8EB69B]" : "text-[#163832]/45"
                            }`}
                          >
                            {node.step}
                          </span>
                        </div>
                        <div className="min-w-0 flex-1 lg:w-full">
                          <div className="font-display text-xs font-extrabold">{node.title}</div>
                          <div
                            className={`mt-0.5 text-[10.5px] ${
                              selected ? "text-[#DAF1DE]/80" : "text-[#163832]/65"
                            }`}
                          >
                            {node.subtitle}
                          </div>
                        </div>
                      </button>

                      {idx < PIPELINE_STEPS.length - 1 && (
                        <div
                          aria-hidden="true"
                          className="flex items-center justify-center text-[#8EB69B]"
                        >
                          <ArrowDown className="h-4 w-4 lg:hidden" />
                          <ArrowRight className="hidden h-4 w-4 shrink-0 lg:block" />
                        </div>
                      )}
                    </React.Fragment>
                  );
                })}
              </div>

              {/* Selected Step Deep-Dive Strip */}
              <div className="flex flex-col justify-between gap-3 rounded-2xl border border-[#DCE6DF] bg-[#FAF7EE] p-4 sm:flex-row sm:items-center">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-[#051F20] px-2.5 py-0.5 text-[10px] font-bold text-[#F8E347]">
                      Step {activeStep.step} · {activeStep.title}
                    </span>
                    <span className="rounded-full bg-[#DAF1DE] px-2.5 py-0.5 text-[10px] font-bold text-[#105243]">
                      {activeStep.metric}
                    </span>
                  </div>
                  <p className="mt-2 text-xs leading-relaxed text-[#051F20]">{activeStep.summary}</p>
                  <p className="mt-1 text-[11px] font-medium text-[#163832]/75">
                    <strong className="text-[#105243]">Tech detail:</strong> {activeStep.detail}
                  </p>
                </div>
                <span className="hidden shrink-0 text-[10px] font-semibold uppercase tracking-wider text-[#163832]/45 sm:block">
                  Tap any stage
                </span>
              </div>
            </motion.div>
          )}

          {archView === "fallbacks" && (
            <motion.div
              key="fallbacks"
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.2 }}
              className="mt-5 grid gap-3.5 lg:grid-cols-3"
            >
              {FALLBACK_LANES.map((lane) => {
                const Icon = lane.icon;
                return (
                  <div
                    key={lane.title}
                    className="rounded-2xl border border-[#DCE6DF] bg-[#F7FAF8] p-4"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="flex items-center gap-2 font-display text-xs font-extrabold text-[#051F20]">
                        <Icon className="h-4 w-4 text-[#105243]" />
                        {lane.title}
                      </span>
                      <span className="rounded-full bg-[#DAF1DE] px-2 py-0.5 text-[9.5px] font-bold text-[#105243]">
                        {lane.badge}
                      </span>
                    </div>

                    <div className="mt-3 space-y-1.5">
                      {lane.tiers.map((tier, idx) => (
                        <React.Fragment key={tier.label}>
                          <div
                            className={`rounded-xl border px-3 py-2 ${
                              tier.tone === "primary"
                                ? "border-[#051F20]/15 bg-[#051F20] text-white"
                                : tier.tone === "accent"
                                ? "border-[#105243]/25 bg-[#DAF1DE]/70 text-[#051F20]"
                                : tier.tone === "fallback"
                                ? "border-[#DCE6DF] bg-[#FAF7EE] text-[#051F20]"
                                : "border-[#DCE6DF] bg-white text-[#051F20]"
                            }`}
                          >
                            <div className="text-[11px] font-bold">{tier.label}</div>
                            <div
                              className={`text-[10px] ${
                                tier.tone === "primary" ? "text-[#DAF1DE]/80" : "text-[#163832]/70"
                              }`}
                            >
                              {tier.note}
                            </div>
                          </div>
                          {idx < lane.tiers.length - 1 && (
                            <div aria-hidden="true" className="flex justify-center text-[#8EB69B]">
                              <ArrowDown className="h-3.5 w-3.5" />
                            </div>
                          )}
                        </React.Fragment>
                      ))}
                    </div>
                  </div>
                );
              })}
            </motion.div>
          )}

          {archView === "deploy" && (
            <motion.div
              key="deploy"
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.2 }}
              className="mt-5 grid gap-3.5 lg:grid-cols-3"
            >
              <div className="rounded-2xl border border-[#DCE6DF] bg-[#F7FAF8] p-4">
                <div className="flex items-center gap-2 font-display text-xs font-extrabold text-[#051F20]">
                  <Smartphone className="h-4 w-4 text-[#105243]" />
                  1. Device &amp; Workbox PWA
                </div>
                <ul className="mt-3 space-y-2 text-[11px] text-[#163832]">
                  <li className="flex items-start gap-2">
                    <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#105243]" />
                    <span>
                      <strong>Precached App Shell:</strong> 22 static files (~1.17 MiB) open instantly on Android &amp; iOS.
                    </span>
                  </li>
                  <li className="flex items-start gap-2">
                    <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#105243]" />
                    <span>
                      <strong>Strictly Live APIs:</strong> <code className="rounded bg-white px-1 text-[#051F20]">NetworkOnly</code> strategy guarantees AQI &amp; health advice are never stale.
                    </span>
                  </li>
                  <li className="flex items-start gap-2">
                    <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#105243]" />
                    <span>
                      <strong>Smart Tile Cache:</strong> OSM map tiles &amp; fonts use bounded SWR/CacheFirst for smooth scrolling.
                    </span>
                  </li>
                </ul>
              </div>

              <div className="rounded-2xl border border-[#DCE6DF] bg-[#FAF7EE] p-4">
                <div className="flex items-center gap-2 font-display text-xs font-extrabold text-[#051F20]">
                  <Zap className="h-4 w-4 text-[#105243]" />
                  2. Vercel Global Edge CDN
                </div>
                <ul className="mt-3 space-y-2 text-[11px] text-[#163832]">
                  <li className="flex items-start gap-2">
                    <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#105243]" />
                    <span>
                      <strong>Instant Updates:</strong> <code className="rounded bg-white px-1 text-[#051F20]">index.html</code> &amp; <code className="rounded bg-white px-1 text-[#051F20]">sw.js</code> served <code className="rounded bg-white px-1 text-[#051F20]">no-cache</code> so deploys roll out fast.
                    </span>
                  </li>
                  <li className="flex items-start gap-2">
                    <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#105243]" />
                    <span>
                      <strong>1-Year Immutable Assets:</strong> Hashed JS/CSS bundles &amp; PWA icons cached at the edge.
                    </span>
                  </li>
                  <li className="flex items-start gap-2">
                    <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#105243]" />
                    <span>
                      <strong>Cold-Start Friendly:</strong> 75s client timeout + wake-up indicator handles sleeping API nodes cleanly.
                    </span>
                  </li>
                </ul>
              </div>

              <div className="miasma-obsidian rounded-2xl p-4">
                <div className="flex items-center gap-2 font-display text-xs font-extrabold text-white">
                  <Cloud className="h-4 w-4 text-[#F8E347]" />
                  3. Render Free 512 MB Docker
                </div>
                <ul className="mt-3 space-y-2 text-[11px] text-[#DAF1DE]/85">
                  <li className="flex items-start gap-2">
                    <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#F8E347]" />
                    <span>
                      <strong className="text-white">35 India-12 Models Warm:</strong> 39.6 MB on disk (~220 MB base Python + FastAPI RAM).
                    </span>
                  </li>
                  <li className="flex items-start gap-2">
                    <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#F8E347]" />
                    <span>
                      <strong className="text-white">Bounded Global LRU Cache:</strong> Streams 158.4 MB Global-122 models (max 7 loaded, ~270–310 MB peak).
                    </span>
                  </li>
                  <li className="flex items-start gap-2">
                    <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#F8E347]" />
                    <span>
                      <strong className="text-white">Lean Runtime:</strong> Non-root <code className="rounded bg-white/10 px-1 text-[#F8E347]">python:3.11-slim</code>, 1 worker, zero TensorFlow.
                    </span>
                  </li>
                </ul>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </section>

      {/* 3. Visual Model Showdown (Worli Fair 2x2 Benchmark — Pure CSS Bar Chart) */}
      <section className="miasma-card rounded-[28px] p-5 sm:p-7">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-[#EAF1EC] px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-[#105243]">
              <FlaskConical className="h-3 w-3" />
              Evidence-Based Model Selection
            </div>
            <h2 className="mt-2 font-display text-xl font-extrabold text-[#051F20]">
              Why We Chose XGBoost (delta) Over Deep Learning
            </h2>
            <p className="mt-0.5 text-xs text-[#163832]/70">
              Strictly leak-free Worli CPCB showdown (2021–2023 train → 2024 val → untouched 2025 test, lower RMSE is better).
            </p>
          </div>
          <button
            type="button"
            onClick={onOpenInsights}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-[#DCE6DF] bg-[#FAF7EE] px-4 py-1.5 text-xs font-bold text-[#051F20] transition hover:border-[#8EB69B] hover:bg-[#DAF1DE]/40"
          >
            <FlaskConical className="h-3.5 w-3.5 text-[#105243]" />
            Open Full Benchmark Table
          </button>
        </div>

        <div className="mt-5 grid gap-5 lg:grid-cols-[1.2fr_0.9fr]">
          {/* Horizontal Bar Race */}
          <div className="rounded-2xl border border-[#DCE6DF] bg-[#F7FAF8] p-4">
            <div className="mb-3 flex items-center justify-between text-[10.5px] font-bold uppercase tracking-wider text-[#163832]/65">
              <span>Model (Untouched 2025 PM2.5)</span>
              <span>RMSE (µg/m³) · R²</span>
            </div>
            <div className="space-y-3">
              {BENCHMARK_BARS.map((m) => {
                const widthPct = Math.round((m.rmse / 8.8) * 100);
                return (
                  <div key={m.name}>
                    <div className="mb-1 flex items-center justify-between gap-2 text-[11px]">
                      <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                        <span className={`truncate font-bold ${m.highlight ? "text-[#051F20]" : "text-[#163832]"}`}>
                          {m.name}
                        </span>
                        <span
                          className={`shrink-0 rounded-full px-2 py-0.5 text-[9.5px] font-bold ${
                            m.highlight
                              ? "bg-[#051F20] text-[#F8E347]"
                              : "bg-white text-[#163832]/70 ring-1 ring-[#DCE6DF]"
                          }`}
                        >
                          {m.tag}
                        </span>
                      </div>
                      <span className="tabular-nums shrink-0 font-display text-[11.5px] font-extrabold text-[#051F20]">
                        {m.rmse.toFixed(2)}{" "}
                        <span className="font-sans text-[10px] font-semibold text-[#163832]/60">
                          · R² {m.r2}
                        </span>
                      </span>
                    </div>
                    <div className="h-2.5 w-full overflow-hidden rounded-full bg-[#E3ECE6]">
                      <div
                        className={`h-full rounded-full transition-all duration-500 ${m.barClass}`}
                        style={{ width: `${widthPct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* 4 Plain-English Takeaways */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-1">
            {[
              {
                title: "Delta Anchor Cut Error by ~38–42%",
                desc: "2025 had 2.68× lower variance than 2021–2024. Predicting Δ = yₜ − yₜ₋₁ adapted immediately for both architectures.",
              },
              {
                title: "Deterministic & Zero Seed Lottery",
                desc: "STL-CNN-BiLSTM-AM swung by 0.68 µg/m³ across random seeds; XGBoost reproduced the exact 4.21 RMSE every run.",
              },
              {
                title: "India-12 + Global-122 Beat Naive 35/35",
                desc: "With future weather forecasts added, India-12 achieves R² 0.47–0.90 (wins 23/35 vs Global on India) and Global-122 hits R² 0.72–0.90.",
              },
              {
                title: "CPU-Fast & TensorFlow-Free",
                desc: "39.6 MB warm models run in <1 ms on free containers with native NaN handling and exact TreeSHAP explainability.",
              },
            ].map((item) => (
              <div key={item.title} className="rounded-2xl border border-[#DCE6DF] bg-white p-3.5">
                <div className="font-display text-xs font-extrabold text-[#051F20]">{item.title}</div>
                <p className="mt-1 text-[11px] leading-relaxed text-[#163832]/75">{item.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* 4. The Core Math Behind Miasma */}
      <section className="miasma-card rounded-[28px] p-5 sm:p-7">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-[#FEF7D6] px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-amber-900">
              <Sigma className="h-3 w-3" />
              Core Equations
            </div>
            <h2 className="mt-2 font-display text-xl font-extrabold text-[#051F20]">
              The Math Driving Every Number on Screen
            </h2>
          </div>
        </div>

        <div className="mt-4 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {MATH_CARDS.map((card) => (
            <div
              key={card.title}
              className="flex flex-col justify-between rounded-2xl border border-[#DCE6DF] bg-[#F7FAF8] p-4"
            >
              <div>
                <div className="flex items-center justify-between gap-2">
                  <h3 className="font-display text-xs font-extrabold text-[#051F20]">{card.title}</h3>
                  <span className="shrink-0 rounded-full bg-white px-2 py-0.5 text-[9.5px] font-bold text-[#105243] ring-1 ring-[#DCE6DF]">
                    {card.badge}
                  </span>
                </div>
                <div className="mt-2.5 overflow-x-auto rounded-xl bg-[#051F20] px-3 py-2 font-mono text-[11px] font-semibold whitespace-nowrap text-[#F8E347]">
                  {card.formula}
                </div>
                <p className="mt-2.5 text-[11px] leading-relaxed text-[#163832]/80">{card.desc}</p>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* 5. 3-Card Bento Explorer */}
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
