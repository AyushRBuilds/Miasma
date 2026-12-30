"""CLI entrypoint: `python -m backend.demo <step>`."""

from __future__ import annotations

import argparse

from backend.config import HORIZONS, POLLUTANTS
from backend.demo.steps import (
    DEFAULT_LAT,
    DEFAULT_LON,
    step_aqi,
    step_benchmark,
    step_cleanpath,
    step_features,
    step_fetch,
    step_forecast,
    step_waqi,
    step_xgboost,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m backend.demo",
        description="Run individual Miasma ML pipeline steps live in the terminal.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("fetch", help="Step 1: Fetch Open-Meteo past 7d AQ + next 7d weather")
    p1.add_argument("--lat", type=float, default=DEFAULT_LAT)
    p1.add_argument("--lon", type=float, default=DEFAULT_LON)
    p1.add_argument("--offline", action="store_true")

    p2 = sub.add_parser("waqi", help="Step 2: WAQI ground-station fusion & EPA->ug/m3 math")
    p2.add_argument("--offline", action="store_true")

    p3 = sub.add_parser("features", help="Step 3: Print all 39 leak-free engineered features")
    p3.add_argument("--pollutant", default="pm2_5", choices=list(POLLUTANTS))
    p3.add_argument("--horizon", type=int, default=1, choices=list(HORIZONS))
    p3.add_argument("--offline", action="store_true")

    p4 = sub.add_parser("xgboost", help="Step 4: Boosting convergence + TreeSHAP + anchor math")
    p4.add_argument("--pollutant", default="pm2_5", choices=list(POLLUTANTS))
    p4.add_argument("--horizon", type=int, default=1, choices=list(HORIZONS))
    p4.add_argument("--offline", action="store_true")

    p5 = sub.add_parser("forecast", help="Step 5: Run all 35 models -> 7-day forecast table")
    p5.add_argument("--offline", action="store_true")

    p6 = sub.add_parser("aqi", help="Step 6: CPCB vs US EPA math + 4-persona guardrails")
    p6.add_argument("--offline", action="store_true")

    sub.add_parser("benchmark", help="Step 7: 12-city 35/35 + Worli 2x2 benchmark proof")

    p8 = sub.add_parser("cleanpath", help="Step 8: Live OSRM + WAQI IDW route exposure demo")
    p8.add_argument("--start-lat", type=float, default=19.0176)
    p8.add_argument("--start-lon", type=float, default=72.8179)
    p8.add_argument("--end-lat", type=float, default=19.0653)
    p8.add_argument("--end-lon", type=float, default=72.8687)
    p8.add_argument("--mode", default="walking", choices=["walking", "cycling", "driving"])

    args = parser.parse_args()
    if args.cmd == "fetch":
        step_fetch(lat=args.lat, lon=args.lon, offline=args.offline)
    elif args.cmd == "waqi":
        step_waqi(offline=args.offline)
    elif args.cmd == "features":
        step_features(pollutant=args.pollutant, horizon=args.horizon, offline=args.offline)
    elif args.cmd == "xgboost":
        step_xgboost(pollutant=args.pollutant, horizon=args.horizon, offline=args.offline)
    elif args.cmd == "forecast":
        step_forecast(offline=args.offline)
    elif args.cmd == "aqi":
        step_aqi(offline=args.offline)
    elif args.cmd == "benchmark":
        step_benchmark()
    elif args.cmd == "cleanpath":
        step_cleanpath(args.start_lat, args.start_lon, args.end_lat, args.end_lon, args.mode)


if __name__ == "__main__":
    main()
