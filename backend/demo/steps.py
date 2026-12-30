"""Individual, self-contained terminal demo steps showcasing Miasma's ML pipeline."""

from __future__ import annotations

import asyncio
import csv
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

from backend.api_server import _fuse_day0_with_waqi
from backend.config import BENCHMARKS_PLOTS_DIR, HORIZONS, POLLUTANTS
from backend.services.advisories import build_advisories
from backend.services.aqi import assess_aqi
from backend.services.features import build_inference_row, get_feature_columns
from backend.services.forecasting import ForecasterService
from backend.services.open_meteo import OpenMeteoClient, UpstreamAPIError
from backend.services.routing import RoutingService
from backend.services.waqi import WAQIClient

DEMO_DIR = Path(__file__).resolve().parent
STATE_PATH = DEMO_DIR / ".state.json"
OFFLINE_PATH = DEMO_DIR / "offline_snapshot.json"

DEFAULT_LAT = 19.0176
DEFAULT_LON = 72.8179


def _banner(step_num: int, title: str, subtitle: str = "") -> None:
    line = "=" * 72
    print(f"\n{line}")
    print(f"  STEP {step_num}: {title}")
    if subtitle:
        print(f"  {subtitle}")
    print(line)


def _next_hint(cmd: str) -> None:
    print(f"\n  Next command ->  {cmd}\n")


def _save_state(state: dict[str, Any]) -> None:
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _load_state(offline: bool = False) -> dict[str, Any]:
    if not offline and STATE_PATH.is_file():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    if offline:
        return json.loads(OFFLINE_PATH.read_text(encoding="utf-8"))
    print("  [info] No live state found yet; loading offline Worli snapshot (run `fetch` first for live data).")
    return json.loads(OFFLINE_PATH.read_text(encoding="utf-8"))


def step_fetch(lat: float = DEFAULT_LAT, lon: float = DEFAULT_LON, offline: bool = False) -> None:
    _banner(1, "Fetch Live Open-Meteo Telemetry (AQ History + 7-Day Weather)", f"Target coords: ({lat}, {lon})")
    if offline:
        snap = json.loads(OFFLINE_PATH.read_text(encoding="utf-8"))
        aq, wx = snap["aq"], snap["wx"]
        mode = "OFFLINE SNAPSHOT"
    else:
        client = OpenMeteoClient()
        try:
            async def _run():
                return await client.get_live_and_recent_aq(lat, lon), await client.get_weather_context(lat, lon)
            aq, wx = asyncio.run(_run())
            mode = "LIVE OPEN-METEO API"
        except UpstreamAPIError as exc:
            print(f"  [warn] Live fetch failed ({exc}); falling back to offline snapshot.")
            snap = json.loads(OFFLINE_PATH.read_text(encoding="utf-8"))
            aq, wx = snap["aq"], snap["wx"]
            mode = "OFFLINE FALLBACK"

    print(f"  Source      : {mode}")
    print(f"  Observed at : {aq['observed_at']}  (origin date: {aq['origin_date']})")
    print(f"  O3 8h max   : {aq.get('o3_max8h_today')} ug/m3")

    print("\n  Past 7 Daily Means (lag0 = today -> lag6 = 6 days ago, ug/m3):")
    print("    LAG  |  PM2.5 |   PM10 |    NO2 |    SO2 |     O3")
    print("    " + "-" * 48)
    for lag in range(7):
        vals = [aq["recent_by_lag"][p][lag] for p in POLLUTANTS]
        print(f"    lag{lag} | {vals[0]:6.1f} | {vals[1]:6.1f} | {vals[2]:6.1f} | {vals[3]:6.1f} | {vals[4]:6.1f}")

    origin_date = date.fromisoformat(aq["origin_date"])
    print("\n  Upcoming 7-Day Weather Forecast (fed as future features into XGBoost):")
    print("    DATE       | DAY |  TEMP(C) |  RH(%) |  WS(m/s) | WD(deg) | BP(hPa)")
    print("    " + "-" * 66)
    for h in range(8):
        ds = (origin_date + timedelta(days=h)).isoformat()
        w = wx["daily_by_date"].get(ds, wx["current"])
        print(
            f"    {ds} | t+{h} | {float(w.get('at') or 0):8.1f} | {float(w.get('rh') or 0):6.1f} | "
            f"{float(w.get('ws') or 0):8.2f} | {float(w.get('wd') or 0):7.1f} | {float(w.get('bp') or 0):7.1f}"
        )

    state = {"latitude": lat, "longitude": lon, "aq": aq, "wx": wx, "waqi_station": None}
    _save_state(state)
    print(f"\n  Saved state -> {STATE_PATH.name}")
    _next_hint("python -m backend.demo waqi")


def step_waqi(offline: bool = False) -> None:
    state = _load_state(offline=offline)
    lat, lon = float(state["latitude"]), float(state["longitude"])
    _banner(2, "WAQI Ground-Station Fusion & US-EPA -> ug/m3 Conversion", f"Searching within 25 km of ({lat}, {lon})")

    if offline:
        station = json.loads(OFFLINE_PATH.read_text(encoding="utf-8"))["waqi_station"]
        print("  Source : OFFLINE SNAPSHOT")
    else:
        waqi = WAQIClient()
        if not waqi.configured:
            print("  [info] WAQI_API_TOKEN is not set -> Day 0 stays on Open-Meteo.")
            station = None
        else:
            station = asyncio.run(waqi.get_nearest_station(lat, lon))

    if station is None:
        print("  Result : No fresh WAQI station found within 25 km (<= 24h old).")
        print("           Gracefully falling back to live Open-Meteo telemetry for Day 0.")
        state["waqi_station"] = None
    else:
        print(f"  Station      : {station['station_name']}")
        print(f"  Distance     : {station['distance_km']} km  |  Updated: {station['observed_at']}")
        print(f"  Reported AQI : {station['reported_us_aqi']} (US EPA scale)")

        override, info, source, _ = _fuse_day0_with_waqi(state["aq"], state["wx"], station)
        assert override is not None and info is not None
        print("\n  Unit Conversion (WAQI iaqi is US-EPA sub-index, NOT raw ug/m3):")
        print("    POLLUTANT | WAQI iaqi | Converted ug/m3 | Source Used")
        print("    " + "-" * 58)
        for p in POLLUTANTS:
            iaqi_v = station["raw_us_iaqi"].get(p)
            conv_v = override["pollutants"].get(p)
            src = "WAQI Station" if p in override["station_measured"] else "Open-Meteo backfill"
            iaqi_s = f"{iaqi_v:9.1f}" if iaqi_v is not None else "   (none)"
            conv_s = f"{float(conv_v):15.2f}" if conv_v is not None else "           (n/a)"
            print(f"    {p.upper():<9s} | {iaqi_s} | {conv_s} | {src}")
        print(f"\n  Active Day-0 source: {source} (backfill: {info['backfilled_pollutants'] or 'none'})")
        state["waqi_station"] = station

    _save_state(state)
    _next_hint("python -m backend.demo features")


def step_features(pollutant: str = "pm2_5", horizon: int = 1, offline: bool = False) -> None:
    state = _load_state(offline=offline)
    aq, wx = state["aq"], state["wx"]
    lat, lon = float(state["latitude"]), float(state["longitude"])
    origin_date = date.fromisoformat(aq["origin_date"])
    target_date = origin_date + timedelta(days=horizon)
    origin_wx = wx["daily_by_date"].get(aq["origin_date"], wx["current"])
    fut_wx = wx["daily_by_date"].get(target_date.isoformat(), origin_wx)

    cols = get_feature_columns(pollutant)
    row = build_inference_row(pollutant, aq["recent_by_lag"], origin_wx, fut_wx, target_date, lat, lon)

    _banner(
        3,
        f"Feature Engineering ({len(cols)} Leak-Free Features)",
        f"Target: {pollutant.upper()} change from {origin_date} -> {target_date} (t+{horizon})",
    )
    groups = [
        ("Target Pollutant Lags (origin=lag0 .. lag6)", [f"{pollutant}_lag{i}" for i in range(7)]),
        ("Rolling Stats & Momentum", [c for c in cols if "roll_" in c or "diff_" in c]),
        ("Other 4 Pollutants (lag0)", [c for c in cols if c.endswith("_lag0") and not c.startswith(pollutant)]),
        ("Weather Origin (t) & Forecast (t+h)", [c for c in cols if c.endswith("_0") or c.endswith("_fut")]),
        ("Weather Deltas (t+h minus t)", [c for c in cols if c.endswith("_delta")]),
        ("Calendar & Coordinates", ["doy_sin", "doy_cos", "dow_sin", "dow_cos", "month", "lat", "lon"]),
    ]
    for gname, gcols in groups:
        print(f"\n  [{gname}]")
        pairs = [f"{k}={row[k]:.3f}" for k in gcols if k in row]
        for i in range(0, len(pairs), 3):
            print("    " + "   |   ".join(f"{p:<24s}" for p in pairs[i : i + 3]))

    _next_hint(f"python -m backend.demo xgboost --pollutant {pollutant} --horizon {horizon}")


def step_xgboost(pollutant: str = "pm2_5", horizon: int = 1, offline: bool = False) -> None:
    state = _load_state(offline=offline)
    aq, wx = state["aq"], state["wx"]
    lat, lon = float(state["latitude"]), float(state["longitude"])
    origin_date = date.fromisoformat(aq["origin_date"])
    target_date = origin_date + timedelta(days=horizon)
    origin_wx = wx["daily_by_date"].get(aq["origin_date"], wx["current"])
    fut_wx = wx["daily_by_date"].get(target_date.isoformat(), origin_wx)

    svc = ForecasterService()
    svc.load()
    model = svc.models[(pollutant, horizon)]
    m_meta = svc.meta["models"][pollutant][str(horizon)]
    cols = svc.meta["feature_cols"][pollutant]
    row = build_inference_row(pollutant, aq["recent_by_lag"], origin_wx, fut_wx, target_date, lat, lon)
    X = np.asarray([[row[c] for c in cols]], dtype=np.float32)

    _banner(
        4,
        f"Inside XGBoost (delta): {pollutant.upper()} at t+{horizon}",
        f"Artifact: {m_meta['artifact']} | Trees: {m_meta['n_trees']} | Train rows: {m_meta['train_samples']}",
    )
    print(f"  Holdout RMSE : {m_meta['metrics']['rmse']:.3f} vs Naive {m_meta['naive_persistence']['rmse']:.3f} (R2 {m_meta['metrics']['r2']:+.3f})")

    booster = model.get_booster()
    dm = xgb.DMatrix(X, feature_names=cols)
    n_trees = int(m_meta["n_trees"])
    checkpoints = sorted({c for c in (1, 10, 50, 150, 300, 600, n_trees) if c <= n_trees})

    print("\n  Additive Tree Boosting Convergence (predicted delta_pred in ug/m3):")
    print("    TREES USED | PREDICTED DELTA")
    print("    " + "-" * 30)
    for k in checkpoints:
        d_k = float(booster.predict(dm, iteration_range=(0, k))[0])
        bar_len = int(min(20, abs(d_k) * 0.8))
        bar = ("+" * bar_len) if d_k >= 0 else ("-" * bar_len)
        print(f"    {k:10d} | {d_k:+8.3f} ug/m3  {bar}")

    delta_pred = float(model.predict(X)[0])

    # Exact TreeSHAP contributions built straight into XGBoost (zero extra deps!)
    contribs = booster.predict(dm, pred_contribs=True)[0]
    bias = float(contribs[-1])
    feat_contribs = sorted(zip(cols, contribs[:-1]), key=lambda x: abs(x[1]), reverse=True)
    print(f"\n  Exact TreeSHAP Explanation (base bias = {bias:+.3f} ug/m3):")
    print("    RANK | FEATURE                 | VALUE     | CONTRIBUTION TO DELTA")
    print("    " + "-" * 68)
    for rank, (fname, val) in enumerate(feat_contribs[:8], start=1):
        direction = "pushes UP" if val > 0 else "pushes DOWN"
        print(f"    #{rank:<3d} | {fname:<23s} | {row[fname]:9.3f} | {val:+8.3f} ug/m3 ({direction})")

    # Anchor equation comparison
    cams_base = float(aq["recent_by_lag"][pollutant][0])
    override, _, _, _ = _fuse_day0_with_waqi(aq, wx, state.get("waqi_station"))
    waqi_anchor = (
        float(override["pollutants"][pollutant])
        if override and pollutant in override["station_measured"] and override["pollutants"].get(pollutant) is not None
        else None
    )
    print("\n  Final Anchor Equation:  Forecast = max(0, Anchor_Day0 + delta_pred)")
    print(f"    Open-Meteo daily-mean anchor : max(0, {cams_base:6.2f} + ({delta_pred:+6.2f})) = {max(0.0, cams_base + delta_pred):6.2f} ug/m3")
    if waqi_anchor is not None:
        print(f"    WAQI station-calibrated      : max(0, {waqi_anchor:6.2f} + ({delta_pred:+6.2f})) = {max(0.0, waqi_anchor + delta_pred):6.2f} ug/m3")

    _next_hint("python -m backend.demo forecast")


def step_forecast(offline: bool = False) -> None:
    state = _load_state(offline=offline)
    aq, wx = state["aq"], state["wx"]
    lat, lon = float(state["latitude"]), float(state["longitude"])
    override, info, source, _ = _fuse_day0_with_waqi(aq, wx, state.get("waqi_station"))

    svc = ForecasterService()
    loaded = svc.load()
    days = svc.build_7day_forecast(lat, lon, aq, wx, day0_override=override)

    _banner(
        5,
        f"All {loaded} XGBoost Models -> 7-Day Multi-Pollutant Forecast",
        f"Day-0 source: {source}" + (f" ({info['name']})" if info else ""),
    )
    print("  DATE       | OFF | MODE  |  PM2.5 |   PM10 |    NO2 |    SO2 |     O3 | IN(CPCB) | US(EPA) | DOM")
    print("  " + "-" * 96)
    for d in days:
        p = d["raw_pollutants_ug_m3"]
        tag = "LIVE " if d["is_live"] else "AI   "
        print(
            f"  {d['date']} | t+{d['day_offset']} | {tag} | "
            f"{float(p['pm2_5'] or 0):6.1f} | {float(p['pm10'] or 0):6.1f} | "
            f"{float(p['no2'] or 0):6.1f} | {float(p['so2'] or 0):6.1f} | {float(p['o3'] or 0):6.1f} | "
            f"{d['aqi_assessment']['aqi']:8d} | {d['us_aqi_assessment']['aqi']:7d} | "
            f"{d['aqi_assessment']['dominant_pollutant_label'] or '-'}"
        )

    state["forecast"] = days
    _save_state(state)
    _next_hint("python -m backend.demo aqi")


def step_aqi(offline: bool = False) -> None:
    state = _load_state(offline=offline)
    days = state.get("forecast")
    if not days:
        override, _, _, _ = _fuse_day0_with_waqi(state["aq"], state["wx"], state.get("waqi_station"))
        svc = ForecasterService()
        svc.load()
        days = svc.build_7day_forecast(float(state["latitude"]), float(state["longitude"]), state["aq"], state["wx"], day0_override=override)

    day0 = days[0]
    raw_p = day0["raw_pollutants_ug_m3"]
    in_aqi = day0["aqi_assessment"]
    us_aqi = day0["us_aqi_assessment"]

    _banner(6, "CPCB NAQI vs US EPA Math + 4-Persona Health Guardrails", f"Date: {day0['date']} (Day 0)")
    print("  POLLUTANT | CONC (ug/m3) | IN (CPCB) SI | US (EPA) SI")
    print("  " + "-" * 54)
    for p in POLLUTANTS:
        c = raw_p.get(p)
        print(
            f"  {p.upper():<9s} | {float(c or 0):12.2f} | "
            f"{str(in_aqi['sub_indices'].get(p, '-')):>12s} | "
            f"{str(us_aqi['sub_indices'].get(p, '-')):>11s}"
        )
    print(f"\n  Overall = max(sub_indices):")
    print(f"    IN (CPCB) -> {in_aqi['aqi']} ({in_aqi['category']}, Dominant: {in_aqi['dominant_pollutant_label']})")
    print(f"    US (EPA)  -> {us_aqi['aqi']} ({us_aqi['category']}, Dominant: {us_aqi['dominant_pollutant_label']})")

    print("\n  Dynamic 4-Persona Guardrails:")
    for adv in build_advisories(str(in_aqi["category"]), in_aqi["dominant_pollutant"]):
        print(f"    - {adv['label']:<30s} [{adv['risk_level']}] {adv['headline']}")
        print(f"        Mask: {adv['mask_recommendation']} | Window: {adv['best_time_tip']}")

    _next_hint("python -m backend.demo benchmark")


def step_benchmark() -> None:
    svc = ForecasterService()
    svc.load()
    meta = svc.meta

    _banner(7, "Benchmark Proof: Why We Shipped XGBoost (delta)", "Strict holdout — zero test-set peeking")
    print(f"  Production Model : {meta.get('architecture')}  |  Zones: {len(meta.get('zones', []))} Indian cities")
    print(f"  Date Range       : {meta['date_range']['start']} -> {meta['date_range']['end']} (test >= {meta['date_range']['test_start']})")
    print(f"  Wins vs Naive    : {meta.get('wins_vs_naive')} pollutant-horizons")

    print("\n  Production Holdout Summary (t+1 and t+7):")
    print("    POLLUTANT | t+1 RMSE (vs Naive) | t+1 R2 | t+7 RMSE (vs Naive) | t+7 R2")
    print("    " + "-" * 72)
    for p in POLLUTANTS:
        h1 = meta["models"][p]["1"]
        h7 = meta["models"][p]["7"]
        print(
            f"    {p.upper():<9s} | {h1['metrics']['rmse']:6.2f} ({h1['naive_persistence']['rmse']:6.2f})    | "
            f"{h1['metrics']['r2']:+6.3f} | {h7['metrics']['rmse']:6.2f} ({h7['naive_persistence']['rmse']:6.2f})    | "
            f"{h7['metrics']['r2']:+6.3f}"
        )

    csv_path = BENCHMARKS_PLOTS_DIR / "fair_2x2_showdown.csv"
    if csv_path.is_file():
        print("\n  Worli CPCB Fair 2x2 Showdown (Hybrid STL-CNN-BiLSTM-AM vs XGBoost):")
        print("    MODEL                                    | 2024 VAL | 2025 RMSE | 2025 R2")
        print("    " + "-" * 76)
        with csv_path.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["model"].strip().startswith("└"):
                    continue
                v24 = r["val_2024_rmse"] or "-"
                print(f"    {r['model']:<40s} | {v24:>8s} | {r['test_all_rmse']:>9s} | {r['test_all_r2']:>7s}")

    _next_hint("python -m backend.demo cleanpath")


def step_cleanpath(
    start_lat: float = 19.0176,
    start_lon: float = 72.8179,
    end_lat: float = 19.0653,
    end_lon: float = 72.8687,
    mode: str = "walking",
) -> None:
    _banner(8, "CleanPath Commute Exposure Optimizer (OSRM + WAQI IDW)", f"({start_lat},{start_lon}) -> ({end_lat},{end_lon}) | mode={mode}")
    om = OpenMeteoClient()
    waqi = WAQIClient()
    router = RoutingService(om, waqi_client=waqi)
    try:
        res = asyncio.run(router.compute_cleanpath(start_lat, start_lon, end_lat, end_lon, mode=mode))
    except UpstreamAPIError as exc:
        print(f"  [warn] Live routing unavailable: {exc}")
        return

    f = res["fastest_route"]
    c = res["cleanest_route"]
    t = res["tradeoff"]
    print(f"  PM2.5 Source : {t['pm25_source']} (stations used: {t['stations_used']})")
    print(f"  Ventilation  : {res['ventilation_rate_m3_hr']} m3/hr ({res['mode']})")
    print("\n  ROUTE                  | DIST(km) | TIME(min) | AVG PM2.5 | INHALED (ug)")
    print("  " + "-" * 72)
    print(f"  {f['label']:<22s} | {f['distance_km']:8.2f} | {f['duration_min']:9.1f} | {f['avg_pm25_ug_m3']:9.2f} | {f['inhaled_pm25_ug']:12.2f}")
    print(f"  {c['label']:<22s} | {c['distance_km']:8.2f} | {c['duration_min']:9.1f} | {c['avg_pm25_ug_m3']:9.2f} | {c['inhaled_pm25_ug']:12.2f}")
    print(f"\n  Tradeoff : exposure_saved={t['exposure_saved_ug']:+.2f} ug | extra_time={t['extra_duration_min']:+.1f} min | distinct={t['routes_distinct']}")
    print(f"  Note     : {t['data_note']}\n")
