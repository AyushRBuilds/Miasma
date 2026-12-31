import React, { Suspense, lazy, useEffect, useState } from "react";
import { Loader2, AlertTriangle } from "lucide-react";
import { api } from "./api/client";
import Header from "./components/Header";
import HeroAirMap from "./components/HeroAirMap";
import AqiGaugeCard from "./components/AqiGaugeCard";
import TrendChartCard from "./components/TrendChartCard";
import AirFlowCompassCard from "./components/AirFlowCompassCard";
import ForecastStrip from "./components/ForecastStrip";

// Lazy-load secondary tabs & drawer so initial Overview paint stays ultra-fast.
const LandingShowcase = lazy(() => import("./components/LandingShowcase"));
const LiveStationMap = lazy(() => import("./components/LiveStationMap"));
const StationLeaderboard = lazy(() => import("./components/StationLeaderboard"));
const CleanPathMap = lazy(() => import("./components/CleanPathMap"));
const PersonaGuardrails = lazy(() => import("./components/PersonaGuardrails"));
const ModelInsightsDrawer = lazy(() => import("./components/ModelInsightsDrawer"));

const DEFAULT_LOCATION = {
  name: "Mumbai",
  latitude: 19.0176,
  longitude: 72.8179,
};

const FALLBACK_CITIES = [
  { id: "delhi", name: "Delhi", latitude: 28.6139, longitude: 77.209 },
  { id: "mumbai", name: "Mumbai", latitude: 19.0176, longitude: 72.8179 },
  { id: "bengaluru", name: "Bengaluru", latitude: 12.9716, longitude: 77.5946 },
  { id: "pune", name: "Pune", latitude: 18.5204, longitude: 73.8567 },
  { id: "chennai", name: "Chennai", latitude: 13.0827, longitude: 80.2707 },
  { id: "kolkata", name: "Kolkata", latitude: 22.5726, longitude: 88.3639 },
  { id: "hyderabad", name: "Hyderabad", latitude: 17.385, longitude: 78.4867 },
  { id: "ahmedabad", name: "Ahmedabad", latitude: 23.0225, longitude: 72.5714 },
];

function TabFallback({ label = "Loading module..." }) {
  return (
    <div className="miasma-card flex items-center justify-center rounded-[28px] py-20 text-xs font-medium text-[#163832]/75">
      <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#105243]" />
      {label}
    </div>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState("overview");
  const [health, setHealth] = useState(null);
  const [stationsData, setStationsData] = useState(null);
  const [location, setLocation] = useState(DEFAULT_LOCATION);
  const [displayedLocation, setDisplayedLocation] = useState(DEFAULT_LOCATION);
  const [current, setCurrent] = useState(null);
  const [hourly, setHourly] = useState(null);
  const [forecast, setForecast] = useState([]);
  const [selectedDayIndex, setSelectedDayIndex] = useState(0);
  const [aqiScale, setAqiScale] = useState("in");
  const [loading, setLoading] = useState(true);
  const [slowLoad, setSlowLoad] = useState(false);
  const [error, setError] = useState("");
  const [retryTick, setRetryTick] = useState(0);
  const [insightsOpen, setInsightsOpen] = useState(false);
  const [navCollapsed, setNavCollapsed] = useState(() => {
    try {
      return localStorage.getItem("miasma:navCollapsed") === "1";
    } catch {
      return false;
    }
  });
  const [theme, setTheme] = useState(() => {
    try {
      const saved = localStorage.getItem("miasma:theme");
      return saved === "dark" || saved === "outdoor" ? saved : "light";
    } catch {
      return "light";
    }
  });

  useEffect(() => {
    try {
      localStorage.setItem("miasma:navCollapsed", navCollapsed ? "1" : "0");
    } catch {
      // ignore storage errors in restricted browsing contexts
    }
  }, [navCollapsed]);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "light") {
      delete root.dataset.theme;
    } else {
      root.dataset.theme = theme;
    }
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {
      meta.setAttribute(
        "content",
        theme === "dark" ? "#041415" : theme === "outdoor" ? "#FFFFFF" : "#051F20"
      );
    }
    try {
      localStorage.setItem("miasma:theme", theme);
    } catch {
      // ignore storage errors in restricted browsing contexts
    }
  }, [theme]);

  useEffect(() => {
    Promise.all([api.health(), api.stations()])
      .then(([h, s]) => {
        setHealth(h);
        setStationsData(s);
      })
      .catch(() => {
        setHealth({ status: "offline", loaded_models: 0, global_loaded_models: 0 });
      });
  }, []);

  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();
    setLoading(true);
    setError("");

    Promise.allSettled([
      api.hourly(location.latitude, location.longitude, { signal: controller.signal }),
      api.forecast(location.latitude, location.longitude, { signal: controller.signal }),
    ])
      .then(([hrRes, fcRes]) => {
        if (cancelled) return;
        if (fcRes.status === "rejected") {
          throw fcRes.reason;
        }
        const hr = hrRes.status === "fulfilled" ? hrRes.value : null;
        const fc = fcRes.value;
        const days = fc.forecast || [];
        const day0 = days[0] || null;
        // Derive Day-0 `current` directly from `/forecast` to avoid duplicate `/current` calls.
        setCurrent(
          day0
            ? {
                latitude: fc.latitude,
                longitude: fc.longitude,
                observed_at: fc.observed_at,
                source: fc.source || day0.source,
                station_info: fc.station_info ?? null,
                raw_pollutants_ug_m3: day0.raw_pollutants_ug_m3,
                aqi_assessment: day0.aqi_assessment,
                us_aqi_assessment: day0.us_aqi_assessment,
                weather: day0.weather,
                advisories: day0.advisories,
                us_advisories: day0.us_advisories,
              }
            : null
        );
        setHourly(hr);
        setForecast(days);
        setDisplayedLocation(location);
        setSelectedDayIndex(0);
      })
      .catch((err) => {
        if (cancelled || err.name === "AbortError") return;
        setError(err.message || "Unable to fetch air quality data from backend API.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [location, retryTick]);

  useEffect(() => {
    if (!loading || current) {
      setSlowLoad(false);
      return;
    }
    const timer = setTimeout(() => setSlowLoad(true), 5000);
    return () => clearTimeout(timer);
  }, [loading, current]);

  const cities = stationsData?.cities?.length ? stationsData.cities : FALLBACK_CITIES;
  const selectedDay = forecast[selectedDayIndex] || null;

  const inspectAndJump = (nextLoc) => {
    setLocation(nextLoc);
    setActiveTab("overview");
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  return (
    <div className="min-h-screen pb-[max(2.5rem,env(safe-area-inset-bottom))]">
      <Header
        activeTab={activeTab}
        onChangeTab={setActiveTab}
        health={health}
        aqiScale={aqiScale}
        onChangeAqiScale={setAqiScale}
        onOpenInsights={() => setInsightsOpen(true)}
        collapsed={navCollapsed}
        onToggleCollapse={() => setNavCollapsed((v) => !v)}
        theme={theme}
        onChangeTheme={setTheme}
      />

      <main
        className={`mx-auto max-w-[1600px] space-y-4 px-2.5 transition-[padding-top] duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] sm:px-4 ${
          navCollapsed ? (error ? "pt-8" : "pt-1.5") : "pt-1"
        }`}
      >
        {error && (
          <div className="flex items-start justify-between gap-3 overflow-hidden rounded-2xl border border-[#D7340B]/35 bg-orange-50 p-4 text-sm text-[#D7340B]">
            <div className="flex min-w-0 flex-1 items-start gap-2.5">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <div className="min-w-0 flex-1">
                <p className="font-bold">Backend request error</p>
                <p className="mt-0.5 text-xs leading-relaxed opacity-90 [overflow-wrap:anywhere]">
                  {error} — Ensure FastAPI is running at{" "}
                  <code className="whitespace-nowrap rounded bg-white px-1.5 py-0.5 text-[#051F20]">{api.baseUrl}</code>.
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => setRetryTick((n) => n + 1)}
              className="shrink-0 cursor-pointer rounded-full border border-[#D7340B]/35 bg-white px-3 py-1 text-xs font-semibold text-[#D7340B] transition hover:bg-[#D7340B] hover:text-white"
            >
              Retry
            </button>
          </div>
        )}

        {/* TAB 0: SHOWCASE (Botanical Editorial Landing View) */}
        {activeTab === "home" && (
          <Suspense fallback={<TabFallback label="Loading Botanical Showcase..." />}>
            <LandingShowcase
              location={displayedLocation}
              current={current}
              health={health}
              aqiScale={aqiScale}
              cities={cities}
              onSelectLocation={setLocation}
              onNavigateTab={setActiveTab}
              onOpenInsights={() => setInsightsOpen(true)}
            />
          </Suspense>
        )}

        {/* TAB 1: OVERVIEW (Full-Bleed Spatial Map + Floating 3-Card Glass Dock) */}
        {activeTab === "overview" && (
          <>
            <HeroAirMap
              location={displayedLocation}
              targetLocationName={location.name}
              current={current}
              loading={loading}
              aqiScale={aqiScale}
              cities={cities}
              onSelectLocation={setLocation}
              navCollapsed={navCollapsed}
            >
              {loading && !current ? (
                <div className="miasma-dock-glass col-span-3 flex items-center justify-center rounded-[24px] py-10 text-xs font-medium text-[#163832]">
                  <Loader2 className="mr-2 h-4 w-4 shrink-0 animate-spin text-[#105243]" />
                  <span>
                    {slowLoad
                      ? "Waking up live server (~45s on first load) — fetching live telemetry & 70 regional XGBoost models..."
                      : "Loading live CPCB, OpenAQ, WAQI & 70 regional XGBoost models..."}
                  </span>
                </div>
              ) : !current ? (
                <div className="miasma-dock-glass col-span-3 flex items-center justify-between gap-4 rounded-[24px] px-6 py-8 text-xs text-[#163832]">
                  <div className="flex items-center gap-2.5">
                    <AlertTriangle className="h-4 w-4 shrink-0 text-[#D7340B]" />
                    <span>
                      Live telemetry is temporarily unavailable (upstream provider rate-limited or unreachable). Please retry in a moment.
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setRetryTick((n) => n + 1)}
                    className="shrink-0 cursor-pointer rounded-full bg-[#051F20] px-4 py-1.5 text-xs font-semibold text-[#FAF7EE] transition hover:bg-[#105243]"
                  >
                    Retry
                  </button>
                </div>
              ) : (
                <>
                  <AqiGaugeCard
                    className="miasma-dock-glass"
                    location={displayedLocation}
                    current={current}
                    aqiScale={aqiScale}
                    onOpenInsights={() => setInsightsOpen(true)}
                  />
                  <TrendChartCard
                    className="miasma-dock-glass"
                    hourly={hourly}
                    forecast={forecast}
                    aqiScale={aqiScale}
                  />
                  <AirFlowCompassCard
                    className="miasma-dock-glass"
                    weather={current?.weather}
                    day={selectedDay}
                    aqiScale={aqiScale}
                    onOpenHealth={() => setActiveTab("health")}
                  />
                </>
              )}
            </HeroAirMap>

            {/* Stacked 3-Card Dock for Mobile / Tablet (< xl) */}
            <div className="grid gap-4 md:grid-cols-3 xl:hidden">
              {loading && !current ? (
                <div className="miasma-card col-span-3 flex items-center justify-center rounded-[24px] px-4 py-12 text-center text-xs text-[#163832]">
                  <Loader2 className="mr-2 h-4 w-4 shrink-0 animate-spin text-[#105243]" />
                  <span>
                    {slowLoad
                      ? "Waking up live server (~45s on first load)..."
                      : "Loading live telemetry & 70 XGBoost models..."}
                  </span>
                </div>
              ) : !current ? (
                <div className="miasma-card col-span-3 flex flex-col items-center justify-center gap-3 rounded-[24px] px-4 py-10 text-center text-xs text-[#163832]">
                  <div className="flex items-center gap-2">
                    <AlertTriangle className="h-4 w-4 shrink-0 text-[#D7340B]" />
                    <span>Live telemetry is temporarily unavailable.</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setRetryTick((n) => n + 1)}
                    className="cursor-pointer rounded-full bg-[#051F20] px-4 py-1.5 text-xs font-semibold text-[#FAF7EE] transition hover:bg-[#105243]"
                  >
                    Retry
                  </button>
                </div>
              ) : (
                <>
                  <AqiGaugeCard
                    location={displayedLocation}
                    current={current}
                    aqiScale={aqiScale}
                    onOpenInsights={() => setInsightsOpen(true)}
                  />
                  <TrendChartCard
                    hourly={hourly}
                    forecast={forecast}
                    aqiScale={aqiScale}
                  />
                  <AirFlowCompassCard
                    weather={current?.weather}
                    day={selectedDay}
                    aqiScale={aqiScale}
                    onOpenHealth={() => setActiveTab("health")}
                  />
                </>
              )}
            </div>

            {current && (
              <div>
                <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 px-1">
                  <h3 className="font-display text-sm font-extrabold text-[#051F20]">
                    8-Day Forecast Horizon (click any day to sync Health Plans)
                  </h3>
                  <span className="text-[11px] font-semibold text-[#105243]">
                    {aqiScale === "us" ? "US EPA scale" : "CPCB NAQI scale"}
                  </span>
                </div>
                <ForecastStrip
                  forecast={forecast}
                  selectedDayIndex={selectedDayIndex}
                  onSelectDay={setSelectedDayIndex}
                  aqiScale={aqiScale}
                />
              </div>
            )}
          </>
        )}

        {/* TAB 2: AIR MAP */}
        {activeTab === "airmap" && (
          <Suspense fallback={<TabFallback label="Loading live India stations map..." />}>
            <div className="grid gap-3.5 sm:gap-5 xl:grid-cols-[1.55fr_1fr]">
              <LiveStationMap
                location={location}
                aqiScale={aqiScale}
                onChangeAqiScale={setAqiScale}
                onInspectCoordinates={inspectAndJump}
              />
              <StationLeaderboard location={location} aqiScale={aqiScale} onSelectStation={inspectAndJump} compact />
            </div>
          </Suspense>
        )}

        {/* TAB 3: CLEANPATH */}
        {activeTab === "cleanpath" && (
          <Suspense fallback={<TabFallback label="Loading CleanPath router..." />}>
            <CleanPathMap defaultOrigin={DEFAULT_LOCATION} activeLocation={location} />
          </Suspense>
        )}

        {/* TAB 4: STATIONS (Crextio Pin Map + Dark Leaderboard) */}
        {activeTab === "stations" && (
          <Suspense fallback={<TabFallback label="Loading India & World stations explorer..." />}>
            <StationLeaderboard location={location} aqiScale={aqiScale} onSelectStation={inspectAndJump} />
          </Suspense>
        )}

        {/* TAB 5: HEALTH CARE (Botanical Obsidian Command Card) */}
        {activeTab === "health" && (
          <Suspense fallback={<TabFallback label="Loading personalized health action plan..." />}>
            <div className="space-y-5">
              <ForecastStrip
                forecast={forecast}
                selectedDayIndex={selectedDayIndex}
                onSelectDay={setSelectedDayIndex}
                aqiScale={aqiScale}
              />
              {selectedDay ? (
                <PersonaGuardrails
                  day={selectedDay}
                  forecast={forecast}
                  selectedDayIndex={selectedDayIndex}
                  onSelectDay={setSelectedDayIndex}
                  aqiScale={aqiScale}
                />
              ) : (
                <TabFallback label="Loading personalized health advisories..." />
              )}
            </div>
          </Suspense>
        )}

        <footer className="pt-4 text-center text-[11px] text-[#163832]/65">
          Miasma Botanical Observatory · 70 Regional XGBoost Models · CPCB data.gov.in · OpenAQ v3 · WAQI / AQICN · Open-Meteo · OSRM / FOSSGIS · Nominatim
        </footer>
      </main>

      {insightsOpen && (
        <Suspense fallback={null}>
          <ModelInsightsDrawer
            open={insightsOpen}
            onClose={() => setInsightsOpen(false)}
            stationsData={stationsData}
          />
        </Suspense>
      )}
    </div>
  );
}
