export const POLLUTANT_META = {
  pm2_5: { label: "PM2.5", unit: "µg/m³", color: "#0ea5e9", soft: "bg-sky-50", text: "text-sky-700", desc: "Fine respirable particles (≤2.5 µm)" },
  pm10: { label: "PM10", unit: "µg/m³", color: "#7c3aed", soft: "bg-violet-50", text: "text-violet-700", desc: "Coarse inhalable dust (≤10 µm)" },
  no2: { label: "NO₂", unit: "µg/m³", color: "#f97316", soft: "bg-orange-50", text: "text-orange-700", desc: "Traffic & combustion nitrogen dioxide" },
  so2: { label: "SO₂", unit: "µg/m³", color: "#eab308", soft: "bg-amber-50", text: "text-amber-700", desc: "Industrial & fuel sulfur dioxide" },
  o3: { label: "O₃", unit: "µg/m³", color: "#10b981", soft: "bg-emerald-50", text: "text-emerald-700", desc: "Photochemical ground-level ozone" },
};

export function getCategoryStyle(category) {
  switch (category) {
    case "Good":
      return { bg: "bg-[#DAF1DE]", text: "text-[#105243]", border: "border-[#8EB69B]/70", dot: "bg-[#105243]", hex: "#105243" };
    case "Satisfactory":
      return { bg: "bg-lime-50", text: "text-lime-800", border: "border-lime-200", dot: "bg-lime-500", hex: "#65a30d" };
    case "Moderate":
      return { bg: "bg-[#FEF7D6]", text: "text-amber-900", border: "border-amber-300/80", dot: "bg-amber-500", hex: "#d97706" };
    case "Poor":
    case "Unhealthy for Sensitive Groups":
      return { bg: "bg-orange-50", text: "text-[#D7340B]", border: "border-orange-200", dot: "bg-[#D7340B]", hex: "#d7340b" };
    case "Very Poor":
    case "Unhealthy":
      return { bg: "bg-red-50", text: "text-red-800", border: "border-red-200", dot: "bg-red-600", hex: "#dc2626" };
    case "Very Unhealthy":
      return { bg: "bg-purple-50", text: "text-purple-800", border: "border-purple-200", dot: "bg-purple-600", hex: "#9333ea" };
    case "Severe":
    case "Hazardous":
      return { bg: "bg-[#F5E2E4]", text: "text-[#6C151E]", border: "border-[#6C151E]/35", dot: "bg-[#6C151E]", hex: "#6c151e" };
    default:
      return { bg: "bg-slate-100", text: "text-slate-600", border: "border-slate-200", dot: "bg-slate-400", hex: "#64748b" };
  }
}

export function pickAqi(entry, scale = "in") {
  if (!entry) return null;
  return scale === "us" && entry.us_aqi_assessment ? entry.us_aqi_assessment : entry.aqi_assessment;
}

export function pickAdvisories(entry, scale = "in") {
  if (!entry) return [];
  if (scale === "us" && Array.isArray(entry.us_advisories) && entry.us_advisories.length > 0) {
    return entry.us_advisories;
  }
  return entry.advisories || [];
}

export function getRiskStyle(risk) {
  switch (risk) {
    case "Low":
      return "bg-emerald-50 text-emerald-700 border-emerald-200";
    case "Moderate":
      return "bg-amber-50 text-amber-800 border-amber-200";
    case "High":
      return "bg-orange-50 text-orange-700 border-orange-200";
    case "Very High":
      return "bg-red-50 text-red-700 border-red-200";
    case "Critical":
      return "bg-rose-100 text-rose-900 border-rose-300";
    default:
      return "bg-slate-100 text-slate-700 border-slate-200";
  }
}

export function getScaleTicks(scale = "in") {
  if (scale === "us") {
    return [
      { v: 0, label: "Good" },
      { v: 100, label: "Mod" },
      { v: 150, label: "USG" },
      { v: 300, label: "V. Unh" },
      { v: 500, label: "Haz" },
    ];
  }
  return [
    { v: 0, label: "Good" },
    { v: 100, label: "Sat" },
    { v: 200, label: "Mod" },
    { v: 300, label: "Poor" },
    { v: 500, label: "Severe" },
  ];
}

export function formatCompassDir(deg) {
  if (deg == null || !Number.isFinite(Number(deg))) return "—";
  const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  const idx = Math.round((((Number(deg) % 360) + 360) % 360) / 45) % 8;
  return dirs[idx];
}

export function formatShortDate(isoDate, dayOffset) {
  if (dayOffset === 0) return "Today";
  if (dayOffset === 1) return "Tomorrow";
  const d = new Date(`${isoDate}T00:00:00`);
  return d.toLocaleDateString("en-IN", { weekday: "short", day: "numeric", month: "short" });
}

export function formatObservedTime(raw) {
  if (!raw) return "";
  const str = String(raw).trim();
  if (!str) return "";
  // CPCB format: "27-12-2026 19:00:00 IST"
  const cpcbMatch = str.match(/^(\d{2})-(\d{2})-(\d{4})\s+(\d{2}:\d{2})/);
  if (cpcbMatch) {
    return `${cpcbMatch[1]}/${cpcbMatch[2]} ${cpcbMatch[4]} IST`;
  }
  const parsed = new Date(str);
  if (!Number.isNaN(parsed.getTime())) {
    return parsed.toLocaleString("en-IN", {
      day: "2-digit",
      month: "short",
      hour: "2-digit",
      minute: "2-digit",
      hour12: true,
    });
  }
  return str.slice(0, 22);
}
