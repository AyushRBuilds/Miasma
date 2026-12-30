"""Unit tests for shared feature contract and XGBoost (delta) forecasting service."""

from datetime import date

from backend.config import HORIZONS, POLLUTANTS
from backend.services.features import build_inference_row, get_feature_columns
from backend.services.forecasting import ForecasterService


def test_feature_columns_stable_and_unique():
    for p in POLLUTANTS:
        cols = get_feature_columns(p)
        assert len(cols) == len(set(cols))
        assert f"{p}_lag0" in cols
        assert "ws_fut" in cols and "lat" in cols and "lon" in cols


def test_inference_row_matches_schema():
    recent = {p: [40.0 + i for i in range(7)] for p in POLLUTANTS}
    wx = {"at": 27.5, "rh": 62.0, "ws": 2.4, "wd": 280.0, "bp": 1011.0}
    row = build_inference_row("pm2_5", recent, wx, wx, date(2026, 12, 26), 19.0176, 72.8179)
    expected_cols = get_feature_columns("pm2_5")
    assert set(expected_cols) == set(row.keys())
    assert row["at_delta"] == 0.0


def test_forecaster_day0_overwrite_and_7day_output():
    service = ForecasterService()
    loaded = service.load()
    assert loaded == len(POLLUTANTS) * len(HORIZONS)

    aq_ctx = {
        "origin_date": "2026-12-25",
        "current": {"pm2_5": 52.3, "pm10": 108.4, "no2": 29.1, "so2": 11.2, "o3": 68.5},
        "o3_max8h_today": 74.0,
        "recent_by_lag": {
            "pm2_5": [52.3, 49.0, 47.5, 45.2, 50.1, 53.0, 48.0],
            "pm10": [108.4, 102.0, 98.0, 95.0, 104.0, 110.0, 99.0],
            "no2": [29.1, 27.5, 28.0, 26.2, 30.0, 31.1, 27.0],
            "so2": [11.2, 10.5, 10.8, 9.9, 11.0, 12.1, 10.4],
            "o3": [68.5, 65.0, 62.0, 60.5, 66.0, 69.0, 63.0],
        },
    }
    wx_day = {"at": 26.8, "rh": 58.0, "ws": 2.3, "wd": 300.0, "bp": 1012.0}
    wx_ctx = {
        "current": wx_day,
        "daily_by_date": {f"2026-12-{d:02d}": wx_day for d in range(25, 32)} | {"2027-01-01": wx_day},
    }

    days = service.build_7day_forecast(19.0176, 72.8179, aq_ctx, wx_ctx)
    assert len(days) == 8
    # Day 0 strictly matches live Open-Meteo telemetry
    assert days[0]["day_offset"] == 0
    assert days[0]["is_live"] is True
    assert days[0]["raw_pollutants_ug_m3"]["pm2_5"] == 52.3
    # Days 1..7 come from XGBoost (delta) and remain non-negative
    for off in range(1, 8):
        assert days[off]["day_offset"] == off
        assert days[off]["is_live"] is False
        assert days[off]["source"] == "xgboost_delta"
        assert len(days[off]["advisories"]) == 4
        for p in POLLUTANTS:
            assert days[off]["raw_pollutants_ug_m3"][p] >= 0.0


def test_zero_weather_values_preserved_not_replaced_by_defaults():
    service = ForecasterService()
    service.load()
    aq_ctx = {
        "origin_date": "2026-12-25",
        "current": {p: 20.0 for p in POLLUTANTS},
        "o3_max8h_today": 20.0,
        "recent_by_lag": {p: [20.0] * 7 for p in POLLUTANTS},
    }
    zero_wx = {"at": 0.0, "rh": 0.0, "ws": 0.0, "wd": 0.0, "bp": 900.0}
    wx_ctx = {"current": zero_wx, "daily_by_date": {}}
    days = service.build_7day_forecast(34.1526, 77.5771, aq_ctx, wx_ctx)
    assert days[0]["weather"]["at"] == 0.0
    assert days[0]["weather"]["ws"] == 0.0
    assert days[0]["weather"]["wd"] == 0.0


def test_regional_model_router_india_vs_global():
    service = ForecasterService()
    service.load()
    assert service.model_count == 35
    assert service.global_model_count == 35

    aq_ctx = {
        "origin_date": "2026-12-25",
        "current": {p: 30.0 for p in POLLUTANTS},
        "o3_max8h_today": 30.0,
        "recent_by_lag": {p: [30.0] * 7 for p in POLLUTANTS},
    }
    wx_day = {"at": 15.0, "rh": 65.0, "ws": 3.0, "wd": 210.0, "bp": 1012.0}
    wx_ctx = {"current": wx_day, "daily_by_date": {}}

    india_days = service.build_7day_forecast(19.0176, 72.8179, aq_ctx, wx_ctx)
    assert india_days[1]["source"] == "xgboost_delta"

    global_days = service.build_7day_forecast(51.5074, -0.1278, aq_ctx, wx_ctx)
    assert global_days[1]["source"] == "xgboost_global_delta"


def test_lazy_global_lru_mode_bounds_resident_models():
    eager = ForecasterService(loading_mode="eager")
    eager.load()

    lazy = ForecasterService(loading_mode="lazy", global_cache_size=5)
    lazy.load()
    assert lazy.model_count == 35
    assert lazy.global_model_count == 35
    assert lazy.resident_global_count == 0

    aq_ctx = {
        "origin_date": "2026-12-25",
        "current": {p: 30.0 for p in POLLUTANTS},
        "o3_max8h_today": 30.0,
        "recent_by_lag": {p: [30.0] * 7 for p in POLLUTANTS},
    }
    wx_day = {"at": 15.0, "rh": 65.0, "ws": 3.0, "wd": 210.0, "bp": 1012.0}
    wx_ctx = {"current": wx_day, "daily_by_date": {}}

    eager_days = eager.build_7day_forecast(51.5074, -0.1278, aq_ctx, wx_ctx)
    lazy_days = lazy.build_7day_forecast(51.5074, -0.1278, aq_ctx, wx_ctx)

    assert lazy.resident_global_count == 5
    for off in range(1, 8):
        assert lazy_days[off]["raw_pollutants_ug_m3"] == eager_days[off]["raw_pollutants_ug_m3"]
