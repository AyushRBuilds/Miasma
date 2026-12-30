"""Persona-based, CPCB-aligned health guardrails for Miasma.

Supports the 4 core personas described in the Miasma README:
  - daily_commuters
  - outdoor_athletes
  - respiratory_sensitive
  - children_elderly
"""

from __future__ import annotations

PERSONA_META: list[tuple[str, str]] = [
    ("daily_commuters", "Daily Commuters"),
    ("outdoor_athletes", "Outdoor Athletes"),
    ("respiratory_sensitive", "Respiratory Sensitive (Asthma)"),
    ("children_elderly", "Children & Elderly"),
]

_DOMINANT_TIPS: dict[str, str] = {
    "pm2_5": "Fine PM2.5 particles penetrate deep into lungs — N95/KF94 filtration is strongly preferred over cloth masks.",
    "pm10": "Coarse PM10 dust dominates — keep windows shut near construction corridors and rinse face/eyes after travel.",
    "no2": "Traffic-linked NO2 is elevated — avoid lingering along congested junctions, flyovers, and idling bus lanes.",
    "so2": "SO2 is elevated — avoid strenuous exertion downwind of industrial or port zones.",
    "o3": "Ground-level ozone (O3) peaks in sunny afternoon hours — shift outdoor tasks to early morning or post-sunset.",
    "co": "Carbon monoxide (CO) is elevated — avoid enclosed parking garages, tunnels, and congested idling traffic corridors.",
    "nh3": "Ammonia (NH3) is elevated — limit prolonged outdoor exertion near agricultural, waste, or industrial plumes.",
}

_RULES: dict[str, dict[str, dict[str, object]]] = {
    "daily_commuters": {
        "Good": {
            "risk_level": "Low",
            "headline": "Clear commute across local corridors.",
            "guidance": [
                "Normal walking, cycling, or open-window travel is comfortable.",
                "Great day to choose active commutes over short cab trips.",
            ],
            "mask_recommendation": "Not required",
            "best_time_tip": "All day suitable",
        },
        "Satisfactory": {
            "risk_level": "Low",
            "headline": "Comfortable commute with minor dust awareness.",
            "guidance": [
                "Standard travel is safe for most commuters.",
                "Keep vehicle recirculation on briefly inside heavy traffic bottlenecks.",
            ],
            "mask_recommendation": "Optional for sensitive riders",
            "best_time_tip": "Prefer off-peak traffic hours",
        },
        "Moderate": {
            "risk_level": "Moderate",
            "headline": "Prefer cleaner parallel lanes over arterial highways.",
            "guidance": [
                "Use CleanPath to compare quieter side streets against high-emission corridors.",
                "Keep car/cab windows closed in bumper-to-bumper stretches.",
            ],
            "mask_recommendation": "Recommended for 2-wheeler & walking commutes >20 min",
            "best_time_tip": "Before 9:00 AM or after 8:00 PM",
        },
        "Poor": {
            "risk_level": "High",
            "headline": "High commute exposure — reduce time on open roads.",
            "guidance": [
                "Switch from open 2-wheelers/walking to closed AC transit or metro where possible.",
                "Always pick the Cleanest Route alternative to cut inhaled PM2.5.",
            ],
            "mask_recommendation": "N95/KN95 strongly recommended outdoors",
            "best_time_tip": "Early morning (6–8 AM) avoids peak traffic buildup",
        },
        "Very Poor": {
            "risk_level": "Very High",
            "headline": "Limit non-essential road travel today.",
            "guidance": [
                "Consolidate errands and work remotely if your role permits.",
                "Use closed-cabin transport on recirculation mode; avoid long waits at open junctions.",
            ],
            "mask_recommendation": "Well-fitted N95/FFP2 mandatory outdoors",
            "best_time_tip": "Minimize all outdoor commuting",
        },
        "Severe": {
            "risk_level": "Critical",
            "headline": "Hazardous road air — stay indoors whenever possible.",
            "guidance": [
                "Cancel non-essential outdoor trips and use enclosed transit only for emergencies.",
                "Keep home and office windows tightly sealed while running filtration.",
            ],
            "mask_recommendation": "Tightly sealed N95/N99 essential for unavoidable trips",
            "best_time_tip": "Avoid outdoor travel entirely",
        },
    },
    "outdoor_athletes": {
        "Good": {
            "risk_level": "Low",
            "headline": "Ideal air for endurance training and tempo runs.",
            "guidance": [
                "All outdoor cardio, cycling, and HIIT sessions are safe at full intensity.",
                "Open parks and waterfront paths offer crisp conditions.",
            ],
            "mask_recommendation": "Not required",
            "best_time_tip": "Anytime — sunrise offers coolest temperatures",
        },
        "Satisfactory": {
            "risk_level": "Low",
            "headline": "Safe for normal workouts with light monitoring.",
            "guidance": [
                "Proceed with planned outdoor workouts; stay well hydrated.",
                "Athletes with exercise-induced asthma should keep a rescue inhaler handy.",
            ],
            "mask_recommendation": "Not required",
            "best_time_tip": "Early morning (5:30–8:00 AM)",
        },
        "Moderate": {
            "risk_level": "Moderate",
            "headline": "Dial back peak intensity during midday traffic/haze.",
            "guidance": [
                "Trim high-intensity interval durations by 20–30% if you feel throat irritation.",
                "Train inside parks or waterfront paths away from arterial roads.",
            ],
            "mask_recommendation": "Not advised during heavy exertion; relocate indoors if needed",
            "best_time_tip": "Early morning before traffic spikes",
        },
        "Poor": {
            "risk_level": "High",
            "headline": "Move vigorous workouts indoors today.",
            "guidance": [
                "High breathing rates multiply inhaled PM2.5 dose dramatically outdoors.",
                "Swap outdoor runs for treadmill, indoor cycling, or strength sessions.",
            ],
            "mask_recommendation": "Exercise indoors in filtered air",
            "best_time_tip": "Postpone outdoor runs to a lower-AQI day",
        },
        "Very Poor": {
            "risk_level": "Very High",
            "headline": "No outdoor training — protect lung capacity.",
            "guidance": [
                "Cancel outdoor group runs, football matches, and long rides.",
                "Stick to light indoor mobility/recovery in a closed, air-purified space.",
            ],
            "mask_recommendation": "Indoor air filtration only",
            "best_time_tip": "Skip outdoor sessions entirely",
        },
        "Severe": {
            "risk_level": "Critical",
            "headline": "Suspend strenuous exercise outdoors immediately.",
            "guidance": [
                "Heavy ventilation in severe air causes acute airway inflammation.",
                "Keep all workouts strictly indoors with minimal intensity.",
            ],
            "mask_recommendation": "Stay indoors with air purification",
            "best_time_tip": "Rest day / light indoor stretching",
        },
    },
    "respiratory_sensitive": {
        "Good": {
            "risk_level": "Low",
            "headline": "Low trigger risk for asthma and COPD today.",
            "guidance": [
                "Safe for regular outdoor routines; maintain prescribed controller medications.",
                "Carry your rescue inhaler as standard precaution during long outings.",
            ],
            "mask_recommendation": "Not required",
            "best_time_tip": "All day suitable",
        },
        "Satisfactory": {
            "risk_level": "Low",
            "headline": "Generally safe — watch for dust or humidity triggers.",
            "guidance": [
                "Continue routine medication and avoid standing next to diesel exhaust.",
                "Monitor symptoms if exercising near construction or coastal construction dust.",
            ],
            "mask_recommendation": "Optional near dusty roads",
            "best_time_tip": "Late morning after fog/haze lifts",
        },
        "Moderate": {
            "risk_level": "High",
            "headline": "Elevated trigger risk — keep rescue inhaler accessible.",
            "guidance": [
                "Limit prolonged outdoor stays (>30–45 min) near high-traffic zones.",
                "Close street-facing windows during morning and evening rush hours.",
            ],
            "mask_recommendation": "N95/KF94 recommended outdoors",
            "best_time_tip": "Brief outings only during lower-traffic windows",
        },
        "Poor": {
            "risk_level": "Very High",
            "headline": "Avoid prolonged outdoor exposure today.",
            "guidance": [
                "Stay indoors with HEPA filtration if available; avoid incense or smoke indoors.",
                "Follow your asthma action plan immediately at the first sign of wheezing.",
            ],
            "mask_recommendation": "Well-fitted N95/FFP2 whenever stepping outside",
            "best_time_tip": "Minimize outdoor time",
        },
        "Very Poor": {
            "risk_level": "Critical",
            "headline": "Strict indoor precaution advised.",
            "guidance": [
                "Keep doors and windows sealed; run air purifier continuously on medium/high.",
                "Contact your physician proactively if rescue inhaler use increases.",
            ],
            "mask_recommendation": "N95/N99 essential even for short outdoor errands",
            "best_time_tip": "Stay indoors all day",
        },
        "Severe": {
            "risk_level": "Critical",
            "headline": "Emergency-level respiratory hazard.",
            "guidance": [
                "Remain completely indoors in the cleanest, filtered room available.",
                "Seek prompt medical care for persistent cough, chest tightness, or breathlessness.",
            ],
            "mask_recommendation": "N95/N99 if leaving home for medical care",
            "best_time_tip": "Zero non-essential outdoor exposure",
        },
    },
    "children_elderly": {
        "Good": {
            "risk_level": "Low",
            "headline": "Safe day for parks, school play, and morning walks.",
            "guidance": [
                "Encourage normal outdoor playtime and social walks.",
                "Good window to ventilate bedrooms and classrooms naturally.",
            ],
            "mask_recommendation": "Not required",
            "best_time_tip": "Morning and late afternoon are pleasant",
        },
        "Satisfactory": {
            "risk_level": "Low",
            "headline": "Comfortable with mild awareness for older adults.",
            "guidance": [
                "School sports and short family walks are safe.",
                "Older adults with heart or lung history should take easy pacing breaks.",
            ],
            "mask_recommendation": "Optional for sensitive individuals",
            "best_time_tip": "Mid-morning to late afternoon",
        },
        "Moderate": {
            "risk_level": "Moderate",
            "headline": "Shorten outdoor play near busy roads.",
            "guidance": [
                "Choose shaded parks away from main arterial streets for kids and seniors.",
                "Keep hydration up and watch for coughing or eye irritation.",
            ],
            "mask_recommendation": "Child-sized/adult N95 optional for roadside travel",
            "best_time_tip": "Limit peak rush-hour exposure (8–10 AM, 6–9 PM)",
        },
        "Poor": {
            "risk_level": "High",
            "headline": "Keep children and seniors mostly indoors today.",
            "guidance": [
                "Shift outdoor school PE and evening walks to indoor hallways/recreation spaces.",
                "Run an air purifier in sleeping rooms and close street-facing windows.",
            ],
            "mask_recommendation": "N95/KF94 recommended for unavoidable commutes",
            "best_time_tip": "Brief outdoor time only if essential",
        },
        "Very Poor": {
            "risk_level": "Very High",
            "headline": "Cancel outdoor play and senior walks.",
            "guidance": [
                "Maintain clean indoor air — avoid frying smoke, mosquito coils, and candles.",
                "Check in on elderly relatives managing cardiac or respiratory conditions.",
            ],
            "mask_recommendation": "Well-fitted N95 for essential medical/school trips",
            "best_time_tip": "Stay indoors throughout the day",
        },
        "Severe": {
            "risk_level": "Critical",
            "headline": "Hazardous conditions — strict indoor sheltering.",
            "guidance": [
                "Keep infants, children, and elderly adults indoors in filtered rooms.",
                "Watch closely for fatigue, dizziness, coughing, or shortness of breath.",
            ],
            "mask_recommendation": "N95/N99 required for any emergency outdoor movement",
            "best_time_tip": "Avoid going outside completely",
        },
    },
}


_US_EPA_TO_BAND: dict[str, str] = {
    "Good": "Good",
    "Moderate": "Satisfactory",
    "Unhealthy for Sensitive Groups": "Moderate",
    "Unhealthy": "Poor",
    "Very Unhealthy": "Very Poor",
    "Hazardous": "Severe",
}


def build_advisories(
    aqi_category: str,
    dominant_pollutant: str | None = None,
    scale: str = "in",
) -> list[dict[str, object]]:
    """Return dynamic CPCB- or US-EPA-aligned guidance for all 4 Miasma personas."""
    if scale.lower() == "us":
        band = _US_EPA_TO_BAND.get(aqi_category, "Moderate")
    else:
        band = aqi_category if aqi_category in _RULES["daily_commuters"] else "Moderate"
    dominant_tip = _DOMINANT_TIPS.get(dominant_pollutant or "")

    results: list[dict[str, object]] = []
    for key, label in PERSONA_META:
        rule = _RULES[key][band]
        guidance = list(rule["guidance"])  # type: ignore[arg-type]
        if dominant_tip and band in {"Moderate", "Poor", "Very Poor", "Severe"}:
            guidance.append(dominant_tip)
        results.append(
            {
                "persona": key,
                "label": label,
                "risk_level": rule["risk_level"],
                "headline": rule["headline"],
                "guidance": guidance,
                "mask_recommendation": rule["mask_recommendation"],
                "best_time_tip": rule["best_time_tip"],
            }
        )
    return results
