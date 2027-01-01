import React, { useEffect, useId, useState } from "react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ReferenceLine,
} from "recharts";
import { TrendingUp, TrendingDown } from "lucide-react";
import { POLLUTANT_META, formatShortDate, pickAqi } from "../utils/aqiTheme";

export default function TrendChartCard({
  hourly,
  forecast,
  aqiScale = "in",
  className = "miasma-card",
}) {
  const gradUid = useId().replace(/:/g, "");
  const [range, setRange] = useState("daily");
  const [metric, setMetric] = useState("aqi");
  const [isCompact, setIsCompact] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth < 640 : false
  );
  const strokeGradId = `miasmaStrokeGrad-${gradUid}-${metric}`;
  const fillGradId = `miasmaFillGrad-${gradUid}-${metric}`;

  useEffect(() => {
    const mq = window.matchMedia("(max-width: 639px)");
    const onChange = (e) => setIsCompact(e.matches);
    setIsCompact(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  const scaleUnit = aqiScale === "us" ? "US EPA" : "CPCB";
  const TABS = [
    { key: "aqi", label: "AQI", color: "#105243", unit: scaleUnit },
    ...Object.entries(POLLUTANT_META).map(([key, m]) => ({
      key,
      label: m.label,
      color: m.color,
      unit: m.unit,
    })),
  ];
  const activeTab = TABS.find((t) => t.key === metric) || TABS[0];

  const hourlyPoints = (hourly?.hours || []).map((h, i) => ({
    label: h.hour_label,
    tag: i === 0 ? "Now (Live)" : "Hourly",
    value: metric === "aqi" ? pickAqi(h, aqiScale)?.aqi ?? null : h.raw_pollutants_ug_m3?.[metric] ?? null,
    isLive: i === 0,
  }));

  const dailyPoints = (forecast || []).map((day) => {
    const a = pickAqi(day, aqiScale);
    return {
      label: formatShortDate(day.date, day.day_offset),
      tag: day.is_live ? "Live Day 0" : `AI Day +${day.day_offset}`,
      value: metric === "aqi" ? a?.aqi ?? null : day.raw_pollutants_ug_m3?.[metric] ?? null,
      isLive: day.is_live,
    };
  });

  const data = range === "hourly" ? hourlyPoints : dailyPoints;
  const valid = data.filter((d) => typeof d.value === "number");
  const peak = valid.length ? valid.reduce((a, b) => (b.value > a.value ? b : a), valid[0]) : null;
  const low = valid.length ? valid.reduce((a, b) => (b.value < a.value ? b : a), valid[0]) : null;
  const markerLabel = data[0]?.label;

  return (
    <div className={`${className} pointer-events-auto flex flex-col gap-3 rounded-[24px] p-4`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="font-display text-sm font-extrabold text-[#051F20]">
            Pollution Trend Analysis
          </h3>
          <p className="text-[11px] text-[#163832]/65">
            {range === "hourly"
              ? "24-hour intraday curve via Open-Meteo dispersion."
              : "Live Day 0 anchored + Days 1–7 XGBoost (delta) AI curve."}
          </p>
        </div>

        <div className="flex w-fit rounded-full border border-[#DCE6DF] bg-[#EAF1EC] p-0.5 text-[11px] font-semibold">
          {[
            { id: "hourly", label: "Hourly" },
            { id: "daily", label: "7-Day AI" },
          ].map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => setRange(opt.id)}
              className={`cursor-pointer rounded-full px-3 py-1 transition ${
                range === opt.id
                  ? "bg-[#051F20] text-[#F8E347] shadow-xs"
                  : "text-[#163832]/75 hover:text-[#051F20]"
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Pollutant pills + Peak/Best micro badges */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap gap-1">
          {TABS.map((tab) => (
            <button
              key={tab.key}
              type="button"
              onClick={() => setMetric(tab.key)}
              className={`cursor-pointer rounded-full px-2.5 py-0.5 text-[10.5px] font-semibold transition ${
                metric === tab.key
                  ? "bg-[#051F20] text-[#FAF7EE] shadow-xs"
                  : "bg-[#EEF4F0] text-[#163832] hover:bg-[#DAF1DE]"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {peak && low && (
          <div className="flex flex-wrap gap-1 text-[10.5px]">
            <span className="tabular-nums inline-flex items-center gap-1 rounded-full bg-[#FEF7D6] px-2 py-0.5 font-bold text-amber-900">
              <TrendingUp className="h-3 w-3 text-[#D7340B]" />
              Peak {Number(peak.value).toFixed(metric === "aqi" ? 0 : 1)} ({peak.label})
            </span>
            <span className="tabular-nums inline-flex items-center gap-1 rounded-full bg-[#DAF1DE] px-2 py-0.5 font-bold text-[#105243]">
              <TrendingDown className="h-3 w-3" />
              Best {Number(low.value).toFixed(metric === "aqi" ? 0 : 1)} ({low.label})
            </span>
          </div>
        )}
      </div>

      <div className="h-[195px] w-full min-w-0 shrink-0 sm:h-[210px] xl:h-auto xl:min-h-[175px] xl:flex-1">
        {data.length > 0 ? (
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={data} margin={{ top: 12, right: isCompact ? 14 : 28, left: -14, bottom: 2 }}>
              <defs>
                <linearGradient id={strokeGradId} x1="0" y1="0" x2="1" y2="0">
                  <stop offset="0%" stopColor="#105243" />
                  <stop offset="52%" stopColor="#D97706" />
                  <stop offset="100%" stopColor="#D7340B" />
                </linearGradient>
                <linearGradient id={fillGradId} x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor={metric === "aqi" ? "#105243" : activeTab.color} stopOpacity={0.26} />
                  <stop offset="95%" stopColor={metric === "aqi" ? "#105243" : activeTab.color} stopOpacity={0.02} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 4" stroke="#DCE6DF" vertical={false} />
              <XAxis
                dataKey="label"
                interval={range === "hourly" ? 3 : 0}
                padding={{ left: 6, right: 10 }}
                height={isCompact ? 6 : 30}
                tick={isCompact ? false : { fill: "#163832", fillOpacity: 0.65, fontSize: 10 }}
                axisLine={false}
                tickLine={false}
              />
              <YAxis tick={{ fill: "#163832", fillOpacity: 0.6, fontSize: 10 }} axisLine={false} tickLine={false} />
              {markerLabel && (
                <ReferenceLine
                  x={markerLabel}
                  stroke="#D97706"
                  strokeDasharray="4 4"
                  label={{
                    value: range === "hourly" ? "Now" : "Live",
                    position: "insideTopLeft",
                    fill: "#D97706",
                    fontSize: 9.5,
                    fontWeight: 700,
                  }}
                />
              )}
              <Tooltip
                contentStyle={{
                  backgroundColor: "#051F20",
                  border: "1px solid rgba(142,182,155,.3)",
                  borderRadius: "14px",
                  boxShadow: "0 14px 32px -10px rgba(5,31,32,.48)",
                  fontSize: "11.5px",
                  color: "#FAF7EE",
                }}
                itemStyle={{ color: "#F8E347", fontWeight: 700 }}
                labelStyle={{ color: "#DAF1DE", fontSize: "10.5px", marginBottom: "2px" }}
                formatter={(value, _name, props) => [
                  `${value} ${activeTab.unit} · ${props?.payload?.tag || ""}`,
                  activeTab.label,
                ]}
              />
              <Area
                type="monotone"
                dataKey="value"
                stroke={metric === "aqi" ? `url(#${strokeGradId})` : activeTab.color}
                strokeWidth={2.5}
                strokeDasharray={range === "daily" ? "6 4" : undefined}
                fill={`url(#${fillGradId})`}
                dot={
                  range === "daily"
                    ? { r: 3.5, fill: "#ffffff", stroke: activeTab.color, strokeWidth: 2, strokeDasharray: "0" }
                    : false
                }
                activeDot={{ r: 5.5, fill: "#F8E347", stroke: "#051F20", strokeWidth: 2.5, strokeDasharray: "0" }}
              />
            </AreaChart>
          </ResponsiveContainer>
        ) : (
          <div className="flex h-full items-center justify-center text-xs text-[#163832]/55">
            No trend readings loaded yet.
          </div>
        )}
      </div>
    </div>
  );
}
