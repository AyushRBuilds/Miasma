"""Official CPCB National Air Quality Index (NAQI) sub-index and category calculator.

Uses continuous linear interpolation across the Central Pollution Control Board (India)
breakpoints for PM2.5 (24h), PM10 (24h), NO2 (24h), SO2 (24h), and O3 (8h), all in µg/m³.
"""

from __future__ import annotations

from typing import Mapping

from backend.config import POLLUTANT_LABELS

# Each tuple: (c_low, c_high, i_low, i_high)
CPCB_BREAKPOINTS: dict[str, list[tuple[float, float, int, int]]] = {
    "pm2_5": [
        (0.0, 30.0, 0, 50),
        (30.0, 60.0, 51, 100),
        (60.0, 90.0, 101, 200),
        (90.0, 120.0, 201, 300),
        (120.0, 250.0, 301, 400),
        (250.0, 500.0, 401, 500),
    ],
    "pm10": [
        (0.0, 50.0, 0, 50),
        (50.0, 100.0, 51, 100),
        (100.0, 250.0, 101, 200),
        (250.0, 350.0, 201, 300),
        (350.0, 430.0, 301, 400),
        (430.0, 600.0, 401, 500),
    ],
    "no2": [
        (0.0, 40.0, 0, 50),
        (40.0, 80.0, 51, 100),
        (80.0, 180.0, 101, 200),
        (180.0, 280.0, 201, 300),
        (280.0, 400.0, 301, 400),
        (400.0, 800.0, 401, 500),
    ],
    "so2": [
        (0.0, 40.0, 0, 50),
        (40.0, 80.0, 51, 100),
        (80.0, 380.0, 101, 200),
        (380.0, 800.0, 201, 300),
        (800.0, 1600.0, 301, 400),
        (1600.0, 2400.0, 401, 500),
    ],
    "o3": [
        (0.0, 50.0, 0, 50),
        (50.0, 100.0, 51, 100),
        (100.0, 168.0, 101, 200),
        (168.0, 208.0, 201, 300),
        (208.0, 748.0, 301, 400),
        (748.0, 1000.0, 401, 500),
    ],
    # CO (8h, mg/m³) & NH3 (24h, µg/m³) — included when ground stations (OpenAQ/CPCB) report them.
    "co": [
        (0.0, 1.0, 0, 50),
        (1.0, 2.0, 51, 100),
        (2.0, 10.0, 101, 200),
        (10.0, 17.0, 201, 300),
        (17.0, 34.0, 301, 400),
        (34.0, 50.0, 401, 500),
    ],
    "nh3": [
        (0.0, 200.0, 0, 50),
        (200.0, 400.0, 51, 100),
        (400.0, 800.0, 101, 200),
        (800.0, 1200.0, 201, 300),
        (1200.0, 1800.0, 301, 400),
        (1800.0, 2400.0, 401, 500),
    ],
}

AQI_BANDS: list[tuple[int, str, str, str]] = [
    (50, "Good", "#10b981", "Minimal impact. Air quality is clean for outdoor activity."),
    (100, "Satisfactory", "#84cc16", "Minor breathing discomfort possible for unusually sensitive people."),
    (200, "Moderate", "#f59e0b", "May cause breathing discomfort to people with lung disease, asthma, or heart conditions."),
    (300, "Poor", "#f97316", "Breathing discomfort to most people on prolonged exposure."),
    (400, "Very Poor", "#ef4444", "Respiratory illness likely on prolonged exposure; stronger effect on sensitive groups."),
    (500, "Severe", "#991b1b", "Health effects even for healthy people; serious risk for sensitive groups."),
]

# US EPA AQI breakpoints (updated 2024 PM2.5 standard).
# Concentrations converted from µg/m³ to EPA native units (ppb for NO2/SO2, ppm for O3 at 25°C, 1 atm).
US_EPA_BREAKPOINTS: dict[str, tuple[float, list[tuple[float, float, int, int]]]] = {
    "pm2_5": (
        1.0,
        [
            (0.0, 9.0, 0, 50),
            (9.0, 35.4, 51, 100),
            (35.4, 55.4, 101, 150),
            (55.4, 125.4, 151, 200),
            (125.4, 225.4, 201, 300),
            (225.4, 325.4, 301, 500),
        ],
    ),
    "pm10": (
        1.0,
        [
            (0.0, 54.0, 0, 50),
            (54.0, 154.0, 51, 100),
            (154.0, 254.0, 101, 150),
            (254.0, 354.0, 151, 200),
            (354.0, 424.0, 201, 300),
            (424.0, 604.0, 301, 500),
        ],
    ),
    "no2": (
        1.0 / 1.88,  # µg/m³ -> ppb
        [
            (0.0, 53.0, 0, 50),
            (53.0, 100.0, 51, 100),
            (100.0, 360.0, 101, 150),
            (360.0, 649.0, 151, 200),
            (649.0, 1249.0, 201, 300),
            (1249.0, 2049.0, 301, 500),
        ],
    ),
    "so2": (
        1.0 / 2.62,  # µg/m³ -> ppb
        [
            (0.0, 35.0, 0, 50),
            (35.0, 75.0, 51, 100),
            (75.0, 185.0, 101, 150),
            (185.0, 304.0, 151, 200),
            (304.0, 604.0, 201, 300),
            (604.0, 1004.0, 301, 500),
        ],
    ),
    "o3": (
        1.0 / 1962.0,  # µg/m³ -> ppm
        [
            (0.0, 0.054, 0, 50),
            (0.054, 0.070, 51, 100),
            (0.070, 0.085, 101, 150),
            (0.085, 0.105, 151, 200),
            (0.105, 0.200, 201, 300),
            (0.200, 0.400, 301, 500),
        ],
    ),
    "co": (
        0.873,  # mg/m³ -> ppm (at 25°C, 1 atm)
        [
            (0.0, 4.4, 0, 50),
            (4.4, 9.4, 51, 100),
            (9.4, 12.4, 101, 150),
            (12.4, 15.4, 151, 200),
            (15.4, 30.4, 201, 300),
            (30.4, 50.4, 301, 500),
        ],
    ),
}

US_EPA_BANDS: list[tuple[int, str, str, str]] = [
    (50, "Good", "#10b981", "Air quality is satisfactory, and air pollution poses little or no risk."),
    (100, "Moderate", "#facc15", "Acceptable air quality; moderate risk for unusually sensitive people."),
    (150, "Unhealthy for Sensitive Groups", "#f97316", "Sensitive groups may experience health effects; general public less likely."),
    (200, "Unhealthy", "#ef4444", "Everyone may begin to experience health effects; sensitive groups more seriously."),
    (300, "Very Unhealthy", "#a855f7", "Health alert: risk of health effects is increased for everyone."),
    (500, "Hazardous", "#991b1b", "Health warning of emergency conditions; everyone is more likely to be affected."),
]


def _interp(val: float, bps: list[tuple[float, float, int, int]]) -> int:
    val = max(0.0, float(val))
    for idx, (c_lo, c_hi, i_lo, i_hi) in enumerate(bps):
        if val <= c_hi or idx == len(bps) - 1:
            if val >= c_hi and idx == len(bps) - 1:
                return 500
            raw = i_lo + ((i_hi - i_lo) / (c_hi - c_lo)) * (val - c_lo)
            return int(max(0, min(500, round(raw))))
    return 500


def invert_cpcb_sub_index(pollutant: str, sub_index: float | None) -> float | None:
    """Invert an official CPCB NAQI sub-index (0..500) back into concentration (µg/m³; CO in mg/m³)."""
    if sub_index is None:
        return None
    bps = CPCB_BREAKPOINTS.get(pollutant)
    if bps is None:
        return None
    idx_val = max(0.0, min(500.0, float(sub_index)))
    for band_i, (c_lo, c_hi, i_lo, i_hi) in enumerate(bps):
        if idx_val <= i_hi or band_i == len(bps) - 1:
            conc = c_lo + ((c_hi - c_lo) / (i_hi - i_lo)) * (idx_val - i_lo)
            return round(max(0.0, conc), 3 if pollutant == "co" else 2)
    return None


def invert_us_epa_sub_index(pollutant: str, sub_index: float | None) -> float | None:
    """Invert a WAQI / US EPA sub-index (0..500) back into approximate concentration (µg/m³)."""
    if sub_index is None:
        return None
    entry = US_EPA_BREAKPOINTS.get(pollutant)
    if entry is None:
        return None
    factor, bps = entry
    idx_val = max(0.0, min(500.0, float(sub_index)))
    for band_i, (c_lo, c_hi, i_lo, i_hi) in enumerate(bps):
        if idx_val <= i_hi or band_i == len(bps) - 1:
            native = c_lo + ((c_hi - c_lo) / (i_hi - i_lo)) * (idx_val - i_lo)
            ug_m3 = native / factor
            return round(max(0.0, ug_m3), 2)
    return None


def compute_sub_index(
    pollutant: str,
    concentration_ug_m3: float | None,
    scale: str = "in",
) -> int | None:
    """Compute linear-interpolated sub-index (0..500) under `'in'` (CPCB) or `'us'` (EPA)."""
    if concentration_ug_m3 is None:
        return None
    if scale.lower() == "us":
        entry = US_EPA_BREAKPOINTS.get(pollutant)
        if entry is None:
            return None
        factor, bps = entry
        return _interp(float(concentration_ug_m3) * factor, bps)

    bps = CPCB_BREAKPOINTS.get(pollutant)
    if bps is None:
        return None
    return _interp(float(concentration_ug_m3), bps)


def get_category(aqi_value: int, scale: str = "in") -> tuple[str, str, str]:
    """Return `(category, hex_color, health_impact)` for `'in'` (CPCB) or `'us'` (EPA)."""
    bands = US_EPA_BANDS if scale.lower() == "us" else AQI_BANDS
    capped = max(0, min(500, int(aqi_value)))
    for upper, label, color, impact in bands:
        if capped <= upper:
            return label, color, impact
    return bands[-1][1], bands[-1][2], bands[-1][3]


def assess_aqi(
    pollutants_ug_m3: Mapping[str, float | None],
    scale: str = "in",
    official_sub_indices: Mapping[str, int] | None = None,
) -> dict[str, object]:
    """Evaluate overall AQI, dominant pollutant, category, and sub-indices (`'in'` or `'us'`).

    When `scale='in'` and `official_sub_indices` are supplied (from India's official CPCB
    `data.gov.in` feed), those exact sub-indices are preserved directly to eliminate ±1
    rounding drift from invert → re-score; any missing pollutant falls back to normal math.
    """
    norm_scale = "us" if scale.lower() == "us" else "in"
    sub_indices: dict[str, int] = {}
    for key in CPCB_BREAKPOINTS:
        if norm_scale == "in" and official_sub_indices and official_sub_indices.get(key) is not None:
            sub_indices[key] = int(max(0, min(500, official_sub_indices[key])))
            continue
        si = compute_sub_index(key, pollutants_ug_m3.get(key), scale=norm_scale)
        if si is not None:
            sub_indices[key] = si

    if not sub_indices:
        return {
            "aqi": 0,
            "category": "Unavailable",
            "color": "#64748b",
            "dominant_pollutant": None,
            "dominant_pollutant_label": None,
            "health_impact": "Insufficient pollutant readings to calculate AQI.",
            "sub_indices": {},
        }

    dominant_key = max(sub_indices, key=lambda k: sub_indices[k])
    overall_aqi = sub_indices[dominant_key]
    category, color, impact = get_category(overall_aqi, scale=norm_scale)

    return {
        "aqi": int(overall_aqi),
        "category": category,
        "color": color,
        "dominant_pollutant": dominant_key,
        "dominant_pollutant_label": POLLUTANT_LABELS.get(dominant_key, dominant_key.upper()),
        "health_impact": impact,
        "sub_indices": sub_indices,
    }
