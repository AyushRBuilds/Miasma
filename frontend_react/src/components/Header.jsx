import React from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Wind,
  FlaskConical,
  LayoutDashboard,
  Map as MapIcon,
  Route,
  Trophy,
  HeartPulse,
  Radio,
  Sparkles,
  PanelTopClose,
  ChevronDown,
} from "lucide-react";
import InstallAppButton from "./InstallAppButton";
import ThemeToggle from "./ThemeToggle";

const NAV_ITEMS = [
  { id: "home", label: "Showcase", icon: Sparkles },
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "airmap", label: "Air Map", icon: MapIcon },
  { id: "cleanpath", label: "CleanPath", icon: Route },
  { id: "stations", label: "Stations", icon: Trophy },
  { id: "health", label: "Health Care", icon: HeartPulse },
];

export default function Header({
  activeTab,
  onChangeTab,
  health,
  aqiScale,
  onChangeAqiScale,
  onOpenInsights,
  collapsed = false,
  onToggleCollapse,
  theme = "light",
  onChangeTheme,
}) {
  const totalModels =
    (health?.loaded_models ?? 0) + (health?.global_loaded_models ?? 0);
  const isOnline = health?.status === "ok";
  const activeItem = NAV_ITEMS.find((item) => item.id === activeTab) || NAV_ITEMS[1];

  return (
    <>
      <header
        aria-hidden={collapsed}
        className={`miasma-header-scrim sticky top-0 z-[1000] w-full overflow-hidden transition-[max-height,opacity,padding] duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] ${
          collapsed
            ? "pointer-events-none max-h-0 py-0 opacity-0"
            : "max-h-40 pt-[max(0.375rem,env(safe-area-inset-top))] pb-2 opacity-100"
        }`}
      >
        <div className="mx-auto max-w-[1600px] px-2.5 sm:px-4">
          <div className="miasma-header-pill rounded-[20px] px-2.5 py-1 backdrop-blur-xl sm:rounded-full sm:px-3">
            <div className="flex h-8 items-center justify-between gap-2">
              {/* Brand */}
              <button
                type="button"
                onClick={() => onChangeTab("overview")}
                title="Miasma · Botanical Observatory"
                tabIndex={collapsed ? -1 : undefined}
                className="flex shrink-0 cursor-pointer items-center gap-2 text-left"
              >
                <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-[#051F20] text-[#DAF1DE] shadow-sm shadow-[#051F20]/20">
                  <Wind className="h-3.5 w-3.5 stroke-[2.5]" />
                </div>
                <span className="font-display whitespace-nowrap text-[15px] font-extrabold tracking-tight text-[#051F20]">
                  Miasma
                </span>
              </button>

              {/* Center Sliding Pill Navigation (desktop) */}
              <nav
                aria-label="Primary Navigation"
                className="hidden items-center gap-0.5 rounded-full border border-[#DCE6DF]/90 bg-[#E8EFEA]/90 p-0.5 lg:flex"
              >
                {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
                  const active = activeTab === id;
                  return (
                    <button
                      key={id}
                      type="button"
                      onClick={() => onChangeTab(id)}
                      tabIndex={collapsed ? -1 : undefined}
                      className={`relative flex cursor-pointer items-center gap-1.5 rounded-full px-2.5 py-1 text-[11.5px] font-semibold transition-colors xl:px-3 ${
                        active
                          ? "text-[#FAF7EE]"
                          : "text-[#163832]/75 hover:text-[#051F20]"
                      }`}
                    >
                      {active && (
                        <motion.span
                          layoutId="miasmaNavPill"
                          transition={{ type: "spring", stiffness: 440, damping: 34 }}
                          className="absolute inset-0 rounded-full bg-[#051F20] shadow-xs"
                        />
                      )}
                      <Icon className={`relative z-10 h-3.5 w-3.5 ${active ? "text-[#F8E347]" : ""}`} />
                      <span className="relative z-10 whitespace-nowrap">{label}</span>
                    </button>
                  );
                })}
              </nav>

              {/* Right Controls */}
              <div className="flex shrink-0 items-center gap-1.5">
                {/* IN / US Toggle */}
                <div
                  className="flex shrink-0 items-center rounded-full border border-[#DCE6DF]/90 bg-[#E8EFEA]/90 p-0.5 text-[10.5px] font-semibold"
                  role="group"
                  aria-label="AQI Scale"
                >
                  <button
                    type="button"
                    onClick={() => onChangeAqiScale("in")}
                    tabIndex={collapsed ? -1 : undefined}
                    className={`cursor-pointer whitespace-nowrap rounded-full px-2 py-0.5 transition ${
                      aqiScale === "in"
                        ? "bg-[#051F20] text-[#DAF1DE] shadow-xs"
                        : "text-[#163832]/75 hover:text-[#051F20]"
                    }`}
                    title="Indian CPCB National Air Quality Index"
                  >
                    IN<span className="hidden xl:inline"> · CPCB</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onChangeAqiScale("us")}
                    tabIndex={collapsed ? -1 : undefined}
                    className={`cursor-pointer whitespace-nowrap rounded-full px-2 py-0.5 transition ${
                      aqiScale === "us"
                        ? "bg-[#051F20] text-[#F8E347] shadow-xs"
                        : "text-[#163832]/75 hover:text-[#051F20]"
                    }`}
                    title="US EPA Air Quality Index (2024 PM2.5 standard)"
                  >
                    US<span className="hidden xl:inline"> · EPA</span>
                  </button>
                </div>

                {/* Live Models Pill */}
                <div
                  title={
                    isOnline
                      ? `${health?.loaded_models ?? 0} India-12 + ${health?.global_loaded_models ?? 0} Global 122-zone XGBoost models loaded`
                      : "Backend API offline"
                  }
                  className={`hidden items-center gap-1 rounded-full border px-2 py-0.5 text-[10.5px] font-semibold xl:flex ${
                    isOnline
                      ? "border-[#8EB69B]/60 bg-[#DAF1DE]/90 text-[#105243]"
                      : "border-[#D7340B]/30 bg-orange-50 text-[#D7340B]"
                  }`}
                >
                  <Radio className={`h-2.5 w-2.5 ${isOnline ? "animate-pulse" : ""}`} />
                  <span className="tabular-nums">{isOnline ? `${totalModels} Models` : "Offline"}</span>
                </div>

                {/* Model Insights */}
                <button
                  type="button"
                  onClick={onOpenInsights}
                  tabIndex={collapsed ? -1 : undefined}
                  aria-label="Model Insights"
                  className="flex cursor-pointer items-center gap-1.5 rounded-full border border-[#DCE6DF]/90 bg-white/90 px-2.5 py-1 text-[11.5px] font-semibold text-[#051F20] transition hover:border-[#8EB69B] hover:bg-[#FAF7EE]"
                >
                  <FlaskConical className="h-3.5 w-3.5 text-[#105243]" />
                  <span className="hidden sm:inline">Insights</span>
                </button>

                {/* Display Mode Switcher (Light / Dark / Outdoor) */}
                {onChangeTheme && (
                  <ThemeToggle
                    theme={theme}
                    onChangeTheme={onChangeTheme}
                    collapsed={collapsed}
                  />
                )}

                {/* Subtle Install App Button (Android prompt / iOS Safari tip) */}
                <InstallAppButton collapsed={collapsed} />

                {/* Collapse Navbar (Focus Map Mode) */}
                {onToggleCollapse && (
                  <button
                    type="button"
                    onClick={onToggleCollapse}
                    tabIndex={collapsed ? -1 : undefined}
                    aria-label="Hide navigation bar"
                    aria-expanded={!collapsed}
                    title="Hide navbar for more map space"
                    className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-full border border-[#DCE6DF]/90 bg-white/85 text-[#163832]/75 transition hover:border-[#8EB69B] hover:bg-white hover:text-[#051F20]"
                  >
                    <PanelTopClose className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            </div>

            {/* Mobile / Tablet Scrollable Pill Tabs */}
            <div className="no-scrollbar mt-1 flex items-center gap-1 overflow-x-auto border-t border-[#DCE6DF]/70 pt-1.5 pb-0.5 pr-4 [mask-image:linear-gradient(to_right,black_calc(100%-22px),transparent)] lg:hidden">
              {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
                const active = activeTab === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => onChangeTab(id)}
                    tabIndex={collapsed ? -1 : undefined}
                    className={`flex shrink-0 cursor-pointer items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-semibold transition ${
                      active
                        ? "bg-[#051F20] text-[#FAF7EE] shadow-xs"
                        : "border border-[#DCE6DF]/85 bg-white/85 text-[#163832]"
                    }`}
                  >
                    <Icon className={`h-3 w-3 ${active ? "text-[#F8E347]" : ""}`} />
                    {label}
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </header>

      {/* Top-Edge Reopen Pull-Tab when Navbar is Collapsed */}
      <AnimatePresence>
        {collapsed && onToggleCollapse && (
          <div className="pointer-events-none fixed inset-x-0 top-0 z-[1001] flex justify-center pt-[env(safe-area-inset-top)]">
            <motion.button
              type="button"
              onClick={onToggleCollapse}
              initial={{ y: -32, opacity: 0 }}
              animate={{ y: 0, opacity: 1 }}
              exit={{ y: -32, opacity: 0 }}
              transition={{ type: "spring", stiffness: 420, damping: 32 }}
              aria-label="Show navigation bar"
              aria-expanded={false}
              title="Show navigation bar"
              className="pointer-events-auto flex h-7 cursor-pointer items-center gap-1.5 rounded-b-2xl border border-t-0 border-[#DCE6DF] bg-[#F4F8F5]/92 px-3.5 text-[11px] font-semibold text-[#051F20] shadow-[0_8px_22px_-8px_rgba(5,31,32,0.3)] backdrop-blur-xl transition-colors hover:border-[#8EB69B] hover:bg-white"
            >
              <span className="flex h-4 w-4 items-center justify-center rounded-full bg-[#051F20] text-[#F8E347]">
                <Wind className="h-2.5 w-2.5 stroke-[2.6]" />
              </span>
              <span className="font-display font-extrabold tracking-tight">Miasma</span>
              <span className="hidden text-[#163832]/50 sm:inline">·</span>
              <span className="hidden text-[#163832]/80 sm:inline">{activeItem.label}</span>
              <ChevronDown className="h-3.5 w-3.5 text-[#105243]" />
            </motion.button>
          </div>
        )}
      </AnimatePresence>
    </>
  );
}
