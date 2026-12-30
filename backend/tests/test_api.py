"""FastAPI endpoint integration tests using TestClient and mocked upstream APIs."""

from fastapi.testclient import TestClient

from backend import api_server


async def _async_none():
    return None

FAKE_AQ = {
    "observed_at": "2026-12-25T15:00",
    "origin_date": "2026-12-25",
    "current": {"pm2_5": 48.0, "pm10": 95.0, "no2": 26.0, "so2": 9.5, "o3": 62.0},
    "o3_max8h_today": 70.0,
    "daily_by_date": {},
    "recent_by_lag": {
        "pm2_5": [48.0] * 7,
        "pm10": [95.0] * 7,
        "no2": [26.0] * 7,
        "so2": [9.5] * 7,
        "o3": [62.0] * 7,
    },
}
FAKE_WX_DAY = {"at": 27.0, "rh": 60.0, "ws": 2.2, "wd": 290.0, "bp": 1011.5}
FAKE_WX = {
    "current": FAKE_WX_DAY,
    "daily_by_date": {f"2026-12-{d:02d}": FAKE_WX_DAY for d in range(25, 32)} | {"2027-01-01": FAKE_WX_DAY},
}


def test_health_and_stations():
    with TestClient(api_server.app) as client:
        r = client.get("/")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["loaded_models"] == 35

        st = client.get("/stations")
        assert st.status_code == 200
        st_body = st.json()
        assert len(st_body["cities"]) == 8
        assert len(st_body["zones"]) == 5
        assert len(st_body["worli_paper_benchmark"]) > 0


def test_current_and_forecast_mocked(monkeypatch):
    async def mock_aq(lat, lon):
        return FAKE_AQ

    async def mock_wx(lat, lon):
        return FAKE_WX

    async def mock_no_station(lat, lon):
        return None

    monkeypatch.setattr(api_server.open_meteo_client, "get_live_and_recent_aq", mock_aq)
    monkeypatch.setattr(api_server.open_meteo_client, "get_weather_context", mock_wx)
    monkeypatch.setattr(api_server.cpcb_client, "get_nearest_station", lambda _lat, _lon: _async_none())
    monkeypatch.setattr(api_server.openaq_client, "get_nearest_station", mock_no_station)
    monkeypatch.setattr(api_server.waqi_client, "get_nearest_station", mock_no_station)

    with TestClient(api_server.app) as client:
        cur = client.get("/current?latitude=19.0176&longitude=72.8179")
        assert cur.status_code == 200
        cur_body = cur.json()
        assert cur_body["source"] == "live_open_meteo"
        assert len(cur_body["advisories"]) == 4
        assert "us_aqi_assessment" in cur_body
        # US EPA PM2.5 (48 µg/m3 -> ~132) should exceed CPCB (48 µg/m3 -> ~80)
        assert cur_body["us_aqi_assessment"]["aqi"] > cur_body["aqi_assessment"]["aqi"]

        fc = client.get("/forecast?latitude=19.0176&longitude=72.8179")
        assert fc.status_code == 200
        days = fc.json()["forecast"]
        assert len(days) == 8
        assert days[0]["is_live"] is True
        assert days[0]["raw_pollutants_ug_m3"]["pm2_5"] == 48.0
        assert "us_aqi_assessment" in days[0]
        assert days[7]["is_live"] is False


def test_day0_uses_strict_8hr_o3_not_1hr_spike(monkeypatch):
    spike_aq = dict(FAKE_AQ)
    spike_aq["current"] = {"pm2_5": 48.0, "pm10": 80.0, "no2": 20.0, "so2": 10.0, "o3": 224.0}
    spike_aq["o3_max8h_today"] = 95.0

    async def mock_aq(lat, lon):
        return spike_aq

    async def mock_wx(lat, lon):
        return FAKE_WX

    async def mock_no_station(lat, lon):
        return None

    monkeypatch.setattr(api_server.open_meteo_client, "get_live_and_recent_aq", mock_aq)
    monkeypatch.setattr(api_server.open_meteo_client, "get_weather_context", mock_wx)
    monkeypatch.setattr(api_server.cpcb_client, "get_nearest_station", lambda _lat, _lon: _async_none())
    monkeypatch.setattr(api_server.openaq_client, "get_nearest_station", mock_no_station)
    monkeypatch.setattr(api_server.waqi_client, "get_nearest_station", mock_no_station)

    with TestClient(api_server.app) as client:
        cur = client.get("/current?latitude=19.0176&longitude=72.8179").json()
        # O3 sub-index must reflect 8h avg (95 -> 95), NOT 1h spike (224 -> 304)
        assert cur["aqi_assessment"]["sub_indices"]["o3"] < 105


def test_waqi_fusion_and_openmeteo_backfill(monkeypatch):
    async def mock_aq(lat, lon):
        return FAKE_AQ

    async def mock_wx(lat, lon):
        return FAKE_WX

    async def mock_waqi(lat, lon):
        return {
            "station_name": "Siddharth Nagar-Worli, Mumbai, India",
            "station_url": "https://aqicn.org/city/india/mumbai/siddharth-nagar-worli",
            "station_lat": 19.0001,
            "station_lon": 72.814,
            "distance_km": 1.99,
            "observed_at": "2026-12-25T11:00:00+05:30",
            "reported_us_aqi": 164,
            "dominant_pollutant_raw": "pm25",
            "pollutants_ug_m3": {"pm2_5": 73.97, "pm10": 139.71, "no2": 29.1, "so2": None, "o3": 25.9},
            "raw_us_iaqi": {"pm2_5": 164, "pm10": 93, "no2": 14.6, "o3": 12.2},
            "weather": {"at": 28.0, "rh": 54.0, "ws": 4.6, "bp": 1013.0},
        }

    monkeypatch.setattr(api_server.open_meteo_client, "get_live_and_recent_aq", mock_aq)
    monkeypatch.setattr(api_server.open_meteo_client, "get_weather_context", mock_wx)
    monkeypatch.setattr(api_server.cpcb_client, "get_nearest_station", lambda _lat, _lon: _async_none())
    monkeypatch.setattr(api_server.openaq_client, "get_nearest_station", lambda _lat, _lon: _async_none())
    monkeypatch.setattr(api_server.waqi_client, "get_nearest_station", mock_waqi)

    with TestClient(api_server.app) as client:
        cur = client.get("/current?latitude=19.0176&longitude=72.8179").json()
        assert cur["source"] == "live_waqi_station"
        assert cur["station_info"]["name"] == "Siddharth Nagar-Worli, Mumbai, India"
        assert cur["station_info"]["backfilled_pollutants"] == ["so2"]
        assert cur["raw_pollutants_ug_m3"]["pm2_5"] == 73.97
        # Backfilled from FAKE_AQ
        assert cur["raw_pollutants_ug_m3"]["so2"] == 9.5
        assert cur["us_aqi_assessment"]["aqi"] == 164

        fc = client.get("/forecast?latitude=19.0176&longitude=72.8179").json()
        assert fc["source"] == "live_waqi_station"
        assert fc["forecast"][0]["raw_pollutants_ug_m3"]["pm2_5"] == 73.97
        assert fc["forecast"][1]["source"] == "xgboost_delta_calibrated"


def test_cleanpath_validation_and_bad_coords():
    with TestClient(api_server.app) as client:
        same = client.get("/cleanpath?start_lat=19.0176&start_lon=72.8179&end_lat=19.0176&end_lon=72.8179")
        assert same.status_code == 422

        oob = client.get("/current?latitude=120&longitude=72.8")
        assert oob.status_code == 422


def test_hourly_and_leaderboard_mocked(monkeypatch):
    aq_with_hourly = dict(FAKE_AQ)
    aq_with_hourly["hourly_24h"] = [
        {
            "time": f"2026-12-25T{hr:02d}:00",
            "raw_pollutants_ug_m3": {"pm2_5": 40.0 + hr, "pm10": 80.0, "no2": 20.0, "so2": 10.0, "o3": 35.0},
        }
        for hr in range(24)
    ]

    async def mock_aq(lat, lon):
        return aq_with_hourly

    async def mock_bounds(lat_min, lon_min, lat_max, lon_max):
        return [
            {"uid": 1, "name": "Worli, Mumbai", "latitude": 19.0, "longitude": 72.81, "us_aqi": 163, "est_pm25_ug_m3": 72.5},
            {"uid": 2, "name": "Sion, Mumbai", "latitude": 19.05, "longitude": 72.87, "us_aqi": 156, "est_pm25_ug_m3": 62.5},
            {"uid": 3, "name": "Powai, Mumbai", "latitude": 19.14, "longitude": 72.92, "us_aqi": 172, "est_pm25_ug_m3": 85.4},
        ]

    async def mock_india():
        return [
            {"uid": 10, "name": "Mandir Marg, Delhi, India", "latitude": 28.63, "longitude": 77.2, "us_aqi": 225, "est_pm25_ug_m3": 150.0},
            {"uid": 11, "name": "Worli, Mumbai, India", "latitude": 19.0, "longitude": 72.81, "us_aqi": 155, "est_pm25_ug_m3": 62.0},
        ]

    async def mock_world():
        return [
            {"uid": 100, "name": "Tokyo Shibuya, Japan", "latitude": 35.66, "longitude": 139.70, "us_aqi": 45, "est_pm25_ug_m3": 8.0},
            {"uid": 101, "name": "Worli, Mumbai, India", "latitude": 19.0, "longitude": 72.81, "us_aqi": 155, "est_pm25_ug_m3": 62.0},
        ]

    async def mock_cpcb_all(wait_timeout=None):
        return [
            {
                "source": "live_cpcb_datagov",
                "station_name": "Siddharth Nagar-Worli, Mumbai - IITM (CPCB Official)",
                "station_lat": 19.0001,
                "station_lon": 72.814,
                "observed_at": "26-12-2026 23:00:00 IST",
                "pollutants_ug_m3": {"pm2_5": 47.76, "pm10": 100.0, "no2": 36.8, "so2": None, "o3": 40.0},
                "extra_pollutants": {"co": 0.04, "nh3": 16.0},
                "official_cpcb_sub_indices": {"pm2_5": 82, "pm10": 101, "no2": 46, "o3": 40, "co": 2, "nh3": 4},
            }
        ]

    async def mock_cpcb_empty_bounds(lat_min, lon_min, lat_max, lon_max, wait_timeout=None):
        return []

    monkeypatch.setattr(api_server.open_meteo_client, "get_live_and_recent_aq", mock_aq)
    monkeypatch.setattr(api_server.waqi_client, "get_stations_in_bounds", mock_bounds)
    monkeypatch.setattr(api_server.waqi_client, "get_india_stations", mock_india)
    monkeypatch.setattr(api_server.waqi_client, "get_world_stations", mock_world)
    monkeypatch.setattr(api_server.cpcb_client, "get_all_stations", mock_cpcb_all)
    monkeypatch.setattr(api_server.cpcb_client, "get_stations_in_bounds", mock_cpcb_empty_bounds)

    with TestClient(api_server.app) as client:
        hr = client.get("/hourly?latitude=19.0176&longitude=72.8179")
        assert hr.status_code == 200
        assert len(hr.json()["hours"]) == 24
        assert hr.json()["hours"][0]["hour_label"] == "12 AM"

        lb = client.get("/leaderboard?scope=mumbai&sort=worst&limit=10")
        assert lb.status_code == 200
        stations = lb.json()["stations"]
        assert len(stations) == 3
        assert stations[0]["name"] == "Powai, Mumbai"
        assert stations[0]["rank"] == 1

        lb_clean = client.get("/leaderboard?scope=mumbai&sort=cleanest&limit=10").json()["stations"]
        assert lb_clean[0]["name"] == "Sion, Mumbai"

        # India scope pulls official CPCB first (with exact IN=101 sub-index preserved).
        lb_india = client.get("/leaderboard?scope=india&sort=worst&limit=10").json()
        assert lb_india["source"] == "cpcb_official"
        assert lb_india["cpcb_count"] == 1
        assert lb_india["stations"][0]["in_aqi"] == 101

        # World scope merges CPCB + WAQI global sweep, deduplicating ~1.1 km Worli cell (CPCB wins).
        lb_world = client.get("/leaderboard?scope=world&sort=worst&limit=10").json()
        assert lb_world["source"] == "cpcb_waqi_merged"
        assert lb_world["total_active_stations"] == 2
        assert lb_world["cpcb_count"] == 1
        assert lb_world["waqi_count"] == 1

        # Server-side search finds stations across the whole universe.
        lb_q = client.get("/leaderboard?scope=world&q=tokyo").json()
        assert lb_q["total_active_stations"] == 1
        assert "Tokyo" in lb_q["stations"][0]["name"]

        lb_nearby_err = client.get("/leaderboard?scope=nearby&sort=worst&limit=10")
        assert lb_nearby_err.status_code == 422

        lb_nearby = client.get("/leaderboard?scope=nearby&latitude=19.01&longitude=72.82&sort=worst&limit=10")
        assert lb_nearby.status_code == 200
        assert len(lb_nearby.json()["stations"]) == 3


def test_openaq_priority_and_co_breakpoint(monkeypatch):
    from backend.services.openaq import normalize_openaq_value

    assert normalize_openaq_value("co", 2040.0, "µg/m³") == 2.04
    assert normalize_openaq_value("pm2_5", 63.02, "µg/m³") == 63.02
    assert normalize_openaq_value("no2", 20.0, "ppb") == 37.6

    async def mock_aq(lat, lon):
        return FAKE_AQ

    async def mock_wx(lat, lon):
        return FAKE_WX

    async def mock_oaq(lat, lon):
        return {
            "source": "live_openaq_station",
            "station_name": "Kurla, Mumbai - MPCB (CPCB)",
            "station_url": "https://explore.openaq.org/locations/6945",
            "station_lat": 19.08,
            "station_lon": 72.88,
            "distance_km": 10.65,
            "observed_at": "2026-12-26T11:30:00Z",
            "reported_us_aqi": None,
            "pollutants_ug_m3": {"pm2_5": 63.02, "pm10": 192.5, "no2": None, "so2": 31.5, "o3": 29.89},
            "extra_pollutants": {"co": 2.04, "nh3": 18.0},
            "weather": {"rh": 71.08},
        }

    async def mock_waqi_should_lose(lat, lon):
        return {
            "station_name": "Should Not Win",
            "station_url": "https://aqicn.org/",
            "station_lat": 19.0,
            "station_lon": 72.81,
            "distance_km": 2.0,
            "observed_at": "2026-12-26T11:00:00+05:30",
            "reported_us_aqi": 150,
            "pollutants_ug_m3": {"pm2_5": 55.0, "pm10": None, "no2": None, "so2": None, "o3": None},
            "weather": {},
        }

    monkeypatch.setattr(api_server.open_meteo_client, "get_live_and_recent_aq", mock_aq)
    monkeypatch.setattr(api_server.open_meteo_client, "get_weather_context", mock_wx)
    monkeypatch.setattr(api_server.cpcb_client, "get_nearest_station", lambda _lat, _lon: _async_none())
    monkeypatch.setattr(api_server.openaq_client, "get_nearest_station", mock_oaq)
    monkeypatch.setattr(api_server.waqi_client, "get_nearest_station", mock_waqi_should_lose)

    with TestClient(api_server.app) as client:
        cur = client.get("/current?latitude=19.0176&longitude=72.8179").json()
        assert cur["source"] == "live_openaq_station"
        assert cur["raw_pollutants_ug_m3"]["pm2_5"] == 63.02
        assert cur["station_info"]["backfilled_pollutants"] == ["no2"]
        # CO & NH3 passed straight into CPCB NAQI sub-index calculation & response values!
        assert "co" in cur["aqi_assessment"]["sub_indices"]
        assert "nh3" in cur["aqi_assessment"]["sub_indices"]
        assert cur["raw_pollutants_ug_m3"]["co"] == 2.04
        assert cur["raw_pollutants_ug_m3"]["nh3"] == 18.0


def test_cpcb_official_passthrough_and_non_india_skips_cpcb(monkeypatch):
    cpcb_calls = {"count": 0}

    async def mock_aq(lat, lon):
        return FAKE_AQ

    async def mock_wx(lat, lon):
        return FAKE_WX

    async def mock_cpcb(lat, lon):
        cpcb_calls["count"] += 1
        return {
            "source": "live_cpcb_datagov",
            "station_name": "Siddharth Nagar-Worli, Mumbai - IITM (CPCB Official)",
            "station_url": "https://data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69",
            "station_lat": 19.0,
            "station_lon": 72.81,
            "distance_km": 1.99,
            "observed_at": "26-12-2026 23:00:00 IST",
            "reported_us_aqi": None,
            "pollutants_ug_m3": {"pm2_5": 47.76, "pm10": 100.0, "no2": 36.8, "so2": None, "o3": 40.0},
            "extra_pollutants": {"co": 0.04, "nh3": 16.0},
            "official_cpcb_sub_indices": {"pm2_5": 82, "pm10": 101, "no2": 46, "o3": 40, "co": 2, "nh3": 4},
            "weather": {},
        }

    async def mock_oaq(lat, lon):
        return None

    monkeypatch.setattr(api_server.open_meteo_client, "get_live_and_recent_aq", mock_aq)
    monkeypatch.setattr(api_server.open_meteo_client, "get_weather_context", mock_wx)
    monkeypatch.setattr(api_server.cpcb_client, "api_key", "test-key")
    monkeypatch.setattr(api_server.cpcb_client, "get_nearest_station", mock_cpcb)
    monkeypatch.setattr(api_server.openaq_client, "get_nearest_station", mock_oaq)
    monkeypatch.setattr(api_server.waqi_client, "get_nearest_station", mock_oaq)

    with TestClient(api_server.app) as client:
        mumbai = client.get("/current?latitude=19.0176&longitude=72.8179").json()
        assert cpcb_calls["count"] == 1
        assert mumbai["source"] == "live_cpcb_datagov"
        assert mumbai["aqi_assessment"]["sub_indices"]["pm10"] == 101
        assert mumbai["aqi_assessment"]["aqi"] == 101
        assert mumbai["aqi_assessment"]["category"] == "Moderate"
        assert mumbai["raw_pollutants_ug_m3"]["co"] == 0.04
        assert mumbai["raw_pollutants_ug_m3"]["nh3"] == 16.0

        # Ensure /forecast[0] matches /current exactly so the UI can safely drop the duplicate /current call.
        mumbai_fc = client.get("/forecast?latitude=19.0176&longitude=72.8179").json()
        d0 = mumbai_fc["forecast"][0]
        assert mumbai_fc["source"] == mumbai["source"]
        assert mumbai_fc["observed_at"] == mumbai["observed_at"]
        assert mumbai_fc["station_info"] == mumbai["station_info"]
        assert d0["aqi_assessment"] == mumbai["aqi_assessment"]
        assert d0["us_aqi_assessment"] == mumbai["us_aqi_assessment"]
        assert d0["raw_pollutants_ug_m3"] == mumbai["raw_pollutants_ug_m3"]

        # Non-India coordinates skip CPCB data.gov.in completely.
        london = client.get("/current?latitude=51.5074&longitude=-0.1278").json()
        assert cpcb_calls["count"] == 2
        assert london["source"] == "live_open_meteo"
