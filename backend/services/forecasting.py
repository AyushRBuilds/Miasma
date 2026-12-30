"""XGBoost (delta) 7-day multi-pollutant forecasting service with live Day-0 overwrite."""

from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from backend.config import (
    GLOBAL_MODEL_CACHE_SIZE,
    GLOBAL_MODELS_DIR,
    HORIZONS,
    MODEL_LOADING_MODE,
    MODELS_DIR,
    POLLUTANTS,
    is_in_india_bbox,
)
from backend.services.advisories import build_advisories
from backend.services.aqi import assess_aqi
from backend.services.features import build_inference_row, get_feature_columns

logger = logging.getLogger("miasma.forecasting")


def _index_model_paths(models_dir: Path) -> tuple[dict[tuple[str, int], Path], dict[str, Any]]:
    paths: dict[tuple[str, int], Path] = {}
    meta_path = models_dir / "meta.json"
    if not meta_path.is_file():
        return paths, {}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for pollutant in POLLUTANTS:
        p_entries = meta.get("models", {}).get(pollutant, {})
        for h in HORIZONS:
            entry = p_entries.get(str(h))
            if not entry:
                continue
            model_path = models_dir / entry["artifact"]
            if model_path.is_file():
                paths[(pollutant, h)] = model_path
    return paths, meta


def _load_model_bundle(models_dir: Path) -> tuple[dict[tuple[str, int], Any], dict[str, Any]]:
    paths, meta = _index_model_paths(models_dir)
    models = {key: joblib.load(path) for key, path in paths.items()}
    return models, meta


class ForecasterService:
    """Loads India-12 specialist + Global 122-zone XGBoost (delta) ensembles and routes by bbox."""

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        global_models_dir: Path = GLOBAL_MODELS_DIR,
        loading_mode: str = MODEL_LOADING_MODE,
        global_cache_size: int = GLOBAL_MODEL_CACHE_SIZE,
    ):
        self.models_dir = models_dir
        self.global_models_dir = global_models_dir
        self.loading_mode = loading_mode if loading_mode in {"eager", "lazy"} else "eager"
        self.global_cache_size = max(1, int(global_cache_size))
        self.models: dict[tuple[str, int], Any] = {}
        self.meta: dict[str, Any] = {}
        self._global_paths: dict[tuple[str, int], Path] = {}
        self._global_cache: OrderedDict[tuple[str, int], Any] = OrderedDict()
        self.global_models: OrderedDict[tuple[str, int], Any] = self._global_cache
        self.global_meta: dict[str, Any] = {}
        self._global_lock = threading.Lock()

    @property
    def model_count(self) -> int:
        return len(self.models)

    @property
    def global_model_count(self) -> int:
        return len(self._global_paths)

    @property
    def resident_global_count(self) -> int:
        return len(self._global_cache)

    def select_ensemble(self, lat: float, lon: float) -> tuple[bool, dict[tuple[str, int], Any], dict[str, Any]]:
        """Pick India-12 specialist inside India bbox, else 122-zone Global ensemble if available."""
        use_global = bool(self._global_paths) and not is_in_india_bbox(lat, lon)
        if use_global:
            return True, self._global_cache, self.global_meta
        return False, self.models, self.meta

    def _get_model(self, use_global: bool, pollutant: str, horizon: int) -> Any | None:
        key = (pollutant, horizon)
        if not use_global:
            return self.models.get(key)
        with self._global_lock:
            cached = self._global_cache.get(key)
            if cached is not None:
                self._global_cache.move_to_end(key)
                return cached
            path = self._global_paths.get(key)
            if path is None:
                return None
            model = joblib.load(path)
            if self.loading_mode == "lazy":
                while len(self._global_cache) >= self.global_cache_size:
                    self._global_cache.popitem(last=False)
            self._global_cache[key] = model
            return model

    def load(self) -> int:
        self.models, self.meta = _load_model_bundle(self.models_dir)
        if not self.models:
            logger.warning("Model metadata not found at %s; run train_xgboost.py first.", self.models_dir / "meta.json")
        else:
            logger.info("Loaded %d/%d India-12 XGBoost (delta) models from %s", len(self.models), len(POLLUTANTS) * len(HORIZONS), self.models_dir)

        self._global_paths, self.global_meta = _index_model_paths(self.global_models_dir)
        self._global_cache.clear()
        if self._global_paths:
            zone_count = int(self.global_meta.get("zone_count") or len(self.global_meta.get("zones") or []))
            if self.loading_mode == "lazy":
                logger.info(
                    "Indexed %d/%d Global %d-zone XGBoost (delta) models (lazy LRU cache max=%d) from %s",
                    len(self._global_paths),
                    len(POLLUTANTS) * len(HORIZONS),
                    zone_count,
                    self.global_cache_size,
                    self.global_models_dir,
                )
            else:
                for key, path in self._global_paths.items():
                    self._global_cache[key] = joblib.load(path)
                logger.info(
                    "Loaded %d/%d Global %d-zone XGBoost (delta) models from %s",
                    len(self._global_cache),
                    len(POLLUTANTS) * len(HORIZONS),
                    zone_count,
                    self.global_models_dir,
                )
        return len(self.models)

    def build_7day_forecast(
        self,
        lat: float,
        lon: float,
        aq_context: dict[str, Any],
        wx_context: dict[str, Any],
        day0_override: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Generate Day 0 (live WAQI ground-station or Open-Meteo) + Days 1..7 (XGBoost delta)."""
        origin_str: str = aq_context["origin_date"]
        origin_date = date.fromisoformat(origin_str)
        om_current: dict[str, float | None] = aq_context["current"]
        recent_by_lag: dict[str, list[float]] = aq_context["recent_by_lag"]
        wx_daily: dict[str, dict[str, float]] = wx_context["daily_by_date"]
        wx_current: dict[str, float | None] = wx_context["current"]

        def _num_or(val: float | None, default: float) -> float:
            return float(val) if val is not None else default

        origin_wx = wx_daily.get(origin_str) or {
            "at": _num_or(wx_current.get("at"), 27.0),
            "rh": _num_or(wx_current.get("rh"), 65.0),
            "ws": _num_or(wx_current.get("ws"), 2.0),
            "wd": _num_or(wx_current.get("wd"), 270.0),
            "bp": _num_or(wx_current.get("bp"), 1010.0),
        }

        forecast_days: list[dict[str, Any]] = []

        # Determine Day 0 readings and whether forecasts are calibrated onto a live ground station.
        official_sub_indices: dict[str, int] | None = None
        day0_extra: dict[str, float] = {}
        if day0_override is not None:
            day0_pollutants: dict[str, float | None] = day0_override["pollutants"]
            day0_extra = dict(day0_override.get("extra_pollutants") or {})
            official_sub_indices = day0_override.get("official_cpcb_sub_indices")
            day0_source = str(day0_override["source"])
            day0_wx = day0_override.get("weather") or origin_wx
            # Use physical station reading directly for AQI when measured; include CO/NH3 if provided.
            day0_aqi_inputs = dict(day0_pollutants)
            day0_aqi_inputs.update(day0_extra)
            if "o3" in day0_override.get("backfilled_pollutants", []) and aq_context.get("o3_max8h_today") is not None:
                day0_aqi_inputs["o3"] = float(aq_context["o3_max8h_today"])
            calibrated_from_station = set(day0_override.get("station_measured", []))
        else:
            day0_pollutants = om_current
            day0_source = "live_open_meteo"
            day0_wx = origin_wx
            day0_aqi_inputs = dict(om_current)
            if aq_context.get("o3_max8h_today") is not None:
                day0_aqi_inputs["o3"] = float(aq_context["o3_max8h_today"])
            calibrated_from_station = set()

        day0_aqi = assess_aqi(day0_aqi_inputs, scale="in", official_sub_indices=official_sub_indices)
        day0_us_aqi = assess_aqi(day0_aqi_inputs, scale="us")
        day0_adv = build_advisories(str(day0_aqi["category"]), day0_aqi["dominant_pollutant"], scale="in")  # type: ignore[arg-type]
        day0_us_adv = build_advisories(str(day0_us_aqi["category"]), day0_us_aqi["dominant_pollutant"], scale="us")  # type: ignore[arg-type]

        day0_raw_out: dict[str, float | None] = {
            p: round(float(day0_pollutants[p]), 2) if day0_pollutants.get(p) is not None else None
            for p in POLLUTANTS
        }
        for extra_k in ("co", "nh3"):
            if day0_extra.get(extra_k) is not None:
                day0_raw_out[extra_k] = round(float(day0_extra[extra_k]), 3 if extra_k == "co" else 2)

        forecast_days.append(
            {
                "day_offset": 0,
                "date": origin_str,
                "is_live": True,
                "source": day0_source,
                "raw_pollutants_ug_m3": day0_raw_out,
                "aqi_assessment": day0_aqi,
                "us_aqi_assessment": day0_us_aqi,
                "advisories": day0_adv,
                "us_advisories": day0_us_adv,
                "weather": {k: round(float(v), 2) if v is not None else None for k, v in day0_wx.items()},
            }
        )

        # Days 1..7: Direct multi-horizon XGBoost (delta) predictions routed by region.
        # India uses the 12-city specialist (wins on Indian PM10/PM2.5/O3); rest of world uses 122-zone Global.
        use_global, _active_models, active_meta = self.select_ensemble(lat, lon)
        pred_source = (
            ("xgboost_global_delta_calibrated" if calibrated_from_station else "xgboost_global_delta")
            if use_global
            else ("xgboost_delta_calibrated" if calibrated_from_station else "xgboost_delta")
        )
        meta_cols_map: dict[str, list[str]] = active_meta.get("feature_cols", {})
        for h in HORIZONS:
            target_date = origin_date + timedelta(days=h)
            target_str = target_date.isoformat()
            fut_wx = wx_daily.get(target_str, origin_wx)

            raw_preds: dict[str, float | None] = {}
            is_station_fallback = bool(aq_context.get("is_station_fallback"))
            for pollutant in POLLUTANTS:
                if is_station_fallback and day0_pollutants.get(pollutant) is None:
                    raw_preds[pollutant] = None
                    continue
                cams_base_val = float(recent_by_lag[pollutant][0])
                anchor_val = (
                    float(day0_pollutants[pollutant])
                    if pollutant in calibrated_from_station and day0_pollutants.get(pollutant) is not None
                    else cams_base_val
                )
                model = self._get_model(use_global, pollutant, h)
                if model is None:
                    raw_preds[pollutant] = round(max(0.0, anchor_val), 2)
                    continue

                feature_cols = meta_cols_map.get(pollutant) or get_feature_columns(pollutant)
                row_dict = build_inference_row(
                    target_pollutant=pollutant,
                    recent_aq_by_lag=recent_by_lag,
                    origin_weather=origin_wx,
                    future_weather=fut_wx,
                    target_date=target_date,
                    lat=lat,
                    lon=lon,
                )
                X = np.asarray([[row_dict[col] for col in feature_cols]], dtype=np.float32)
                delta_pred = float(model.predict(X)[0])
                raw_preds[pollutant] = round(max(0.0, anchor_val + delta_pred), 2)

            aqi_info = assess_aqi(raw_preds, scale="in")
            us_aqi_info = assess_aqi(raw_preds, scale="us")
            advisories = build_advisories(str(aqi_info["category"]), aqi_info["dominant_pollutant"], scale="in")  # type: ignore[arg-type]
            us_advisories = build_advisories(str(us_aqi_info["category"]), us_aqi_info["dominant_pollutant"], scale="us")  # type: ignore[arg-type]

            forecast_days.append(
                {
                    "day_offset": h,
                    "date": target_str,
                    "is_live": False,
                    "source": pred_source,
                    "raw_pollutants_ug_m3": raw_preds,
                    "aqi_assessment": aqi_info,
                    "us_aqi_assessment": us_aqi_info,
                    "advisories": advisories,
                    "us_advisories": us_advisories,
                    "weather": {k: round(float(v), 2) if v is not None else None for k, v in fut_wx.items()},
                }
            )

        return forecast_days
