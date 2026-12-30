"""Unit tests for CPCB NAQI sub-index and category calculations."""

from backend.services.aqi import assess_aqi, compute_sub_index, get_category


def test_pm25_breakpoints():
    assert compute_sub_index("pm2_5", 0) == 0
    assert compute_sub_index("pm2_5", 30) == 50
    assert compute_sub_index("pm2_5", 60) == 100
    assert compute_sub_index("pm2_5", 90) == 200
    assert compute_sub_index("pm2_5", 120) == 300
    assert compute_sub_index("pm2_5", 250) == 400
    assert compute_sub_index("pm2_5", 600) == 500


def test_categories():
    assert get_category(25)[0] == "Good"
    assert get_category(75)[0] == "Satisfactory"
    assert get_category(150)[0] == "Moderate"
    assert get_category(250)[0] == "Poor"
    assert get_category(350)[0] == "Very Poor"
    assert get_category(450)[0] == "Severe"


def test_dominant_pollutant_and_missing():
    result = assess_aqi({"pm2_5": 110.0, "pm10": 80.0, "no2": None, "so2": 10.0, "o3": 30.0})
    assert result["dominant_pollutant"] == "pm2_5"
    assert result["dominant_pollutant_label"] == "PM2.5"
    assert result["category"] == "Poor"
    assert "no2" not in result["sub_indices"]


def test_all_missing_returns_unavailable():
    result = assess_aqi({"pm2_5": None, "pm10": None})
    assert result["category"] == "Unavailable"
    assert result["aqi"] == 0


def test_us_epa_breakpoints_and_scale_difference():
    # At PM2.5 = 50 µg/m3, IN CPCB is Satisfactory (~83) while US EPA (2024) is USG (~137)
    assert compute_sub_index("pm2_5", 9.0, scale="us") == 50
    assert compute_sub_index("pm2_5", 35.4, scale="us") == 100
    assert compute_sub_index("pm2_5", 55.4, scale="us") == 150
    in_res = assess_aqi({"pm2_5": 50.0}, scale="in")
    us_res = assess_aqi({"pm2_5": 50.0}, scale="us")
    assert in_res["category"] == "Satisfactory"
    assert us_res["category"] == "Unhealthy for Sensitive Groups"
    assert us_res["aqi"] > in_res["aqi"]


def test_us_epa_inverse_roundtrip():
    from backend.services.aqi import invert_us_epa_sub_index

    ug = invert_us_epa_sub_index("pm2_5", 164)
    assert ug is not None and 70.0 <= ug <= 78.0
    assert compute_sub_index("pm2_5", ug, scale="us") == 164


def test_cpcb_sub_index_inverse_roundtrip():
    from backend.services.aqi import invert_cpcb_sub_index

    for pollutant, sub_idx in (("pm2_5", 91), ("pm10", 117), ("no2", 46), ("so2", 39), ("o3", 41), ("co", 62), ("nh3", 8)):
        conc = invert_cpcb_sub_index(pollutant, sub_idx)
        assert conc is not None and conc > 0
        recomputed = compute_sub_index(pollutant, conc, scale="in")
        assert abs(recomputed - sub_idx) <= 1
    # Verify CO=62 sub-index inverts to ~1.22 mg/m3 (NOT 62 mg/m3!)
    assert 1.0 <= invert_cpcb_sub_index("co", 62) <= 1.5


def test_official_cpcb_sub_indices_eliminate_rounding_drift():
    # Official Worli PM10=101 (Moderate) must NOT drift to 100 (Satisfactory) via invert -> re-score.
    res = assess_aqi(
        {"pm2_5": 47.76, "pm10": 100.0, "no2": 36.8, "so2": 32.9, "o3": 40.0, "co": 0.04, "nh3": 16.0},
        scale="in",
        official_sub_indices={"pm2_5": 82, "pm10": 101, "no2": 46, "o3": 40, "co": 2, "nh3": 4},
    )
    assert res["sub_indices"]["pm10"] == 101
    assert res["aqi"] == 101
    assert res["category"] == "Moderate"
    # Backfilled pollutant (so2) not in official dict is still computed from concentration.
    assert res["sub_indices"]["so2"] == compute_sub_index("so2", 32.9, scale="in")
    # US EPA ignores official CPCB sub-indices.
    us_res = assess_aqi({"pm10": 100.0}, scale="us", official_sub_indices={"pm10": 101})
    assert us_res["sub_indices"]["pm10"] == compute_sub_index("pm10", 100.0, scale="us")
