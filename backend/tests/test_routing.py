"""Unit tests for CleanPath geometry, offset waypoints, and exposure math."""

import asyncio

from backend.services.routing import (
    RoutingService,
    _build_best_departure,
    _build_final_recommendation,
    compute_corridor_exposure_factor,
    compute_exposure_ug,
    compute_offset_waypoint,
    haversine_km,
    routes_are_distinct,
    sample_polyline,
)


def test_offset_waypoint_distance():
    lat1, lon1 = 19.0176, 72.8179
    lat2, lon2 = 19.0653, 72.8687
    wp_lat, wp_lon = compute_offset_waypoint(lat1, lon1, lat2, lon2, offset_km=0.6, side=1)
    mid_lat, mid_lon = (lat1 + lat2) / 2, (lon1 + lon2) / 2
    dist = haversine_km(mid_lat, mid_lon, wp_lat, wp_lon)
    assert 0.5 <= dist <= 0.7


def test_sample_polyline_endpoints_preserved():
    coords = [[72.80 + i * 0.001, 19.00 + i * 0.001] for i in range(50)]
    sampled = sample_polyline(coords, max_points=8)
    assert len(sampled) == 8
    assert sampled[0] == (coords[0][1], coords[0][0])
    assert sampled[-1] == (coords[-1][1], coords[-1][0])


def test_exposure_calculation():
    # 50 µg/m3 * 0.5 hr * 1.6 m3/hr (walking) = 40.0 µg
    assert compute_exposure_ug(50.0, 30.0, "walking") == 40.0
    # cycling rate (2.5) > walking (1.6) > driving (0.6)
    assert compute_exposure_ug(50.0, 30.0, "cycling") > compute_exposure_ug(50.0, 30.0, "walking")
    assert compute_exposure_ug(50.0, 30.0, "walking") > compute_exposure_ug(50.0, 30.0, "driving")


def test_cleanpath_picks_lower_exposure_alternative():
    class FakeOpenMeteo:
        def __init__(self):
            self.calls = 0

        async def get_batch_pm25(self, points):
            self.calls += 1
            # Arc-length sampling always yields max_points=8 per route -> 8 direct + 8 parallel = 16 points.
            half = len(points) // 2
            return [80.0 if i < half else 40.0 for i in range(len(points))]

    service = RoutingService(FakeOpenMeteo())  # type: ignore[arg-type]

    direct = {
        "distance": 5000.0,
        "duration": 600.0,
        "geometry": {"type": "LineString", "coordinates": [[72.81, 19.01], [72.83, 19.03], [72.86, 19.06]]},
    }
    parallel = {
        "distance": 5600.0,
        "duration": 720.0,
        "geometry": {"type": "LineString", "coordinates": [[72.81, 19.01], [72.85, 19.02], [72.86, 19.06]]},
    }
    assert routes_are_distinct(direct, parallel)

    async def fake_osrm(waypoints, alternatives=True):
        return [direct, parallel]

    service._fetch_osrm_routes = fake_osrm  # type: ignore[method-assign]
    result = asyncio.run(service.compute_cleanpath(19.01, 72.81, 19.06, 72.86, mode="walking"))
    assert result["tradeoff"]["routes_distinct"] is True
    assert result["cleanest_route"]["avg_pm25_ug_m3"] == 40.0
    assert result["fastest_route"]["avg_pm25_ug_m3"] == 80.0
    assert result["tradeoff"]["exposure_saved_ug"] > 0
    # Verify all route samples were fetched in ONE single batched Open-Meteo call.
    assert service.open_meteo.calls == 1


def test_idw_interpolate_pm25_weights_closer_station():
    from backend.services.waqi import idw_interpolate_pm25

    stations = [
        {"latitude": 19.00, "longitude": 72.80, "est_pm25_ug_m3": 40.0},
        {"latitude": 19.20, "longitude": 72.80, "est_pm25_ug_m3": 100.0},
    ]
    # Close to first station -> closer to 40 than 100
    near_first = idw_interpolate_pm25(19.01, 72.80, stations)
    mid = idw_interpolate_pm25(19.10, 72.80, stations)
    assert near_first is not None and mid is not None
    assert near_first < 45.0
    assert 68.0 <= mid <= 72.0


def test_arc_length_sampling_ignores_vertex_clustering():
    # Dense cluster near start (0..0.005 deg) followed by long straight segment to 0.10 deg.
    coords = [[72.80, 19.00 + i * 0.001] for i in range(6)] + [[72.80, 19.10]]
    sampled = sample_polyline(coords, max_points=3)
    assert len(sampled) == 3
    assert sampled[0] == (19.00, 72.80)
    assert sampled[-1] == (19.10, 72.80)
    # True arc-length midpoint must be near 19.05, NOT stuck in the clustered 19.003 area!
    assert 19.048 <= sampled[1][0] <= 19.052


def test_corridor_exposure_factor_distinguishes_highway_vs_park():
    hw_route = {"legs": [{"steps": [{"name": "Western Express Highway", "distance": 1000.0}]}]}
    park_route = {"legs": [{"steps": [{"name": "Sanjay Gandhi Park Trail", "distance": 1000.0}]}]}
    plain_route = {"legs": [{"steps": [{"name": "Station Road", "distance": 1000.0}]}]}
    hw_f, hw_pct = compute_corridor_exposure_factor(hw_route)
    pk_f, pk_pct = compute_corridor_exposure_factor(park_route)
    pl_f, _ = compute_corridor_exposure_factor(plain_route)
    assert hw_f > pl_f == 1.0 > pk_f
    assert hw_pct == 100.0
    assert pk_pct == 0.0


def test_dose_first_selection_avoids_longer_higher_dose_detour():
    class FakeOpenMeteo:
        async def get_batch_pm25(self, points):
            # Arc-length sampling yields 8 points per route (3 routes -> 24 points).
            per = len(points) // 3
            out = []
            for i in range(len(points)):
                if i < per:
                    out.append(50.0)
                elif i < per * 2:
                    out.append(48.0)
                else:
                    out.append(32.0)
            return out

    service = RoutingService(FakeOpenMeteo())  # type: ignore[arg-type]
    r0 = {"distance": 4000.0, "duration": 600.0, "geometry": {"type": "LineString", "coordinates": [[72.81, 19.01], [72.82, 19.02], [72.84, 19.04]]}}
    r1 = {"distance": 9000.0, "duration": 1800.0, "geometry": {"type": "LineString", "coordinates": [[72.81, 19.01], [72.86, 19.02], [72.84, 19.04]]}}
    r2 = {"distance": 4600.0, "duration": 720.0, "geometry": {"type": "LineString", "coordinates": [[72.81, 19.01], [72.80, 19.03], [72.84, 19.04]]}}

    async def fake_osrm(waypoints, alternatives=True):
        return [r0, r1, r2]

    service._fetch_osrm_routes = fake_osrm  # type: ignore[method-assign]
    res = asyncio.run(service.compute_cleanpath(19.01, 72.81, 19.04, 72.84, mode="walking"))
    assert res["cleanest_route"]["avg_pm25_ug_m3"] == 32.0
    assert res["cleanest_route"]["inhaled_pm25_ug"] < res["fastest_route"]["inhaled_pm25_ug"]


def test_best_departure_window():
    aq_ctx = {
        "hourly_24h": [
            {"time": "2026-12-26T18:00", "raw_pollutants_ug_m3": {"pm2_5": 80.0}},
            {"time": "2026-12-26T19:00", "raw_pollutants_ug_m3": {"pm2_5": 70.0}},
            {"time": "2026-12-26T20:00", "raw_pollutants_ug_m3": {"pm2_5": 52.0}},
            {"time": "2026-12-26T21:00", "raw_pollutants_ug_m3": {"pm2_5": 60.0}},
        ]
    }
    bd = _build_best_departure(aq_ctx, route_pm25=60.0, route_inhaled_ug=200.0, anchored_to_waqi=True)
    assert bd is not None
    assert bd["hour_label"] == "8 PM"
    assert bd["hours_from_now"] == 2
    assert bd["saving_pct"] == 35.0
    assert bd["current_pm25_ug_m3"] == 60.0
    assert bd["pm25_ug_m3"] == 39.0
    assert bd["projected_inhaled_ug"] == 130.0
    assert bd["anchored_to_waqi"] is True
    assert len(bd["hourly_pm25_window"]) == 4
    assert bd["hourly_pm25_window"][2]["is_best"] is True
    assert bd["hourly_pm25_window"][2]["pm25_ug_m3"] == 39.0

    fastest = {"avg_pm25_ug_m3": 60.0, "inhaled_pm25_ug": 220.0, "duration_min": 30.0}
    cleanest = {"avg_pm25_ug_m3": 50.0, "inhaled_pm25_ug": 200.0, "duration_min": 33.0}
    rec = _build_final_recommendation(fastest, cleanest, True, bd, mode="walking")
    assert rec["recommended_route_id"] == "cleanest"
    assert "Cleanest Alternative" in rec["headline"]
    assert "Leave at 8 PM" in rec["headline"]
    assert rec["projected_inhaled_ug"] == 130.0
    assert rec["total_saving_vs_fastest_now_ug"] == 90.0


def test_cleanpath_merges_cpcb_and_waqi_stations_deduping_cell():
    class FakeOpenMeteo:
        async def get_batch_pm25(self, points):
            raise AssertionError("Should use CPCB + WAQI IDW instead of Open-Meteo CAMS")

    class FakeCPCB:
        configured = True

        async def get_stations_in_bounds(self, *args, **kwargs):
            return [{"name": "Worli CPCB"}]

        @staticmethod
        def to_station_rows(_raw):
            return [
                {
                    "uid": None,
                    "source": "cpcb_official",
                    "name": "Worli CPCB",
                    "latitude": 19.01,
                    "longitude": 72.81,
                    "est_pm25_ug_m3": 45.0,
                    "est_no2_ug_m3": 30.0,
                    "exact_pm25": True,
                }
            ]

    class FakeWAQI:
        configured = True

        async def get_stations_in_bounds(self, *args, **kwargs):
            return [
                # Same ~1.1 km cell as Worli CPCB -> must be deduplicated (CPCB wins).
                {"uid": 1, "name": "Worli WAQI Dup", "latitude": 19.0102, "longitude": 72.8102, "est_pm25_ug_m3": 80.0},
                # Distinct station near BKC -> kept & enriched.
                {"uid": 2, "name": "BKC WAQI", "latitude": 19.06, "longitude": 72.86, "est_pm25_ug_m3": 55.0},
            ]

        async def enrich_stations_exact_pm25(self, stations, max_stations=6):
            assert len(stations) == 1 and stations[0]["uid"] == 2
            return [{**stations[0], "est_pm25_ug_m3": 52.0, "est_no2_ug_m3": 40.0, "exact_pm25": True}], 1

    service = RoutingService(FakeOpenMeteo(), waqi_client=FakeWAQI(), cpcb_client=FakeCPCB())  # type: ignore[arg-type]
    r0 = {"distance": 5000.0, "duration": 600.0, "geometry": {"type": "LineString", "coordinates": [[72.81, 19.01], [72.86, 19.06]]}}

    async def fake_osrm(waypoints, alternatives=True):
        return [r0]

    service._fetch_osrm_routes = fake_osrm  # type: ignore[method-assign]
    res = asyncio.run(service.compute_cleanpath(19.01, 72.81, 19.06, 72.86, mode="walking"))
    assert res["tradeoff"]["pm25_source"] == "cpcb_waqi_idw"
    assert res["tradeoff"]["stations_used"] == 2
    assert res["tradeoff"]["exact_pm25_stations"] == 2
    assert res["fastest_route"]["avg_no2_ug_m3"] is not None
