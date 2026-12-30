"""Unit tests for the 4-persona CPCB-aligned health advisory engine."""

from backend.services.advisories import build_advisories

EXPECTED_PERSONAS = {
    "daily_commuters",
    "outdoor_athletes",
    "respiratory_sensitive",
    "children_elderly",
}


def test_all_four_personas_across_all_bands():
    for band in ("Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"):
        adv = build_advisories(band, dominant_pollutant="pm2_5")
        assert {item["persona"] for item in adv} == EXPECTED_PERSONAS
        for item in adv:
            assert item["risk_level"]
            assert item["headline"]
            assert len(item["guidance"]) >= 2
            assert item["mask_recommendation"]
            assert item["best_time_tip"]


def test_dominant_pollutant_tip_appended_when_moderate_or_worse():
    adv_good = build_advisories("Good", dominant_pollutant="o3")
    adv_mod = build_advisories("Moderate", dominant_pollutant="o3")
    assert not any("ozone (O3)" in g for g in adv_good[0]["guidance"])
    assert any("ozone (O3)" in g for g in adv_mod[0]["guidance"])
    adv_co = build_advisories("Moderate", dominant_pollutant="co")
    adv_nh3 = build_advisories("Moderate", dominant_pollutant="nh3")
    assert any("Carbon monoxide (CO)" in g for g in adv_co[0]["guidance"])
    assert any("Ammonia (NH3)" in g for g in adv_nh3[0]["guidance"])


def test_us_epa_category_mapping():
    expected_commuter_risk = {
        "Good": "Low",
        "Moderate": "Low",
        "Unhealthy for Sensitive Groups": "Moderate",
        "Unhealthy": "High",
        "Very Unhealthy": "Very High",
        "Hazardous": "Critical",
    }
    for us_cat, expected_risk in expected_commuter_risk.items():
        adv = build_advisories(us_cat, dominant_pollutant="pm2_5", scale="us")
        commuter = next(item for item in adv if item["persona"] == "daily_commuters")
        assert commuter["risk_level"] == expected_risk
