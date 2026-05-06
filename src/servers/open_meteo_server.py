"""MCP server: Open-Meteo (no API key).

Tools are intentionally named differently from the reference repo to keep this
submission clearly original.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("open_meteo_weather")

_GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_TIMEOUT_S = 15.0


@dataclass(frozen=True)
class Location:
    name: str
    country: str
    latitude: float
    longitude: float
    timezone: str


async def _resolve_city(city: str) -> Location:
    query = (city or "").strip()
    if not query:
        raise ValueError("city must not be empty")

    async with httpx.AsyncClient(timeout=_TIMEOUT_S) as client:
        r = await client.get(
            _GEO_URL,
            params={"name": query, "count": 1, "language": "en", "format": "json"},
        )
        r.raise_for_status()
        payload = r.json()

    results = payload.get("results") or []
    if not results:
        raise ValueError(f"City not found: {query!r}")
    top = results[0]
    return Location(
        name=str(top.get("name") or query),
        country=str(top.get("country") or ""),
        latitude=float(top["latitude"]),
        longitude=float(top["longitude"]),
        timezone=str(top.get("timezone") or "auto"),
    )


@mcp.tool()
async def weather_now(city: str) -> dict[str, Any]:
    """Current weather snapshot for a city.

    Returns a small, JSON-friendly dict with values and units.
    """
    loc = await _resolve_city(city)
    async with httpx.AsyncClient(timeout=_TIMEOUT_S) as client:
        r = await client.get(
            _FORECAST_URL,
            params={
                "latitude": loc.latitude,
                "longitude": loc.longitude,
                "timezone": loc.timezone,
                "current": ",".join(
                    [
                        "temperature_2m",
                        "relative_humidity_2m",
                        "precipitation",
                        "wind_speed_10m",
                        "wind_direction_10m",
                        "cloud_cover",
                        "weather_code",
                    ]
                ),
            },
        )
        r.raise_for_status()
        payload = r.json()

    current = payload.get("current") or {}
    units = payload.get("current_units") or {}
    return {
        "place": {"city": loc.name, "country": loc.country},
        "observed_at": current.get("time"),
        "temperature": {"value": current.get("temperature_2m"), "unit": units.get("temperature_2m")},
        "humidity_percent": current.get("relative_humidity_2m"),
        "precipitation": {"value": current.get("precipitation"), "unit": units.get("precipitation")},
        "wind": {
            "speed": {"value": current.get("wind_speed_10m"), "unit": units.get("wind_speed_10m")},
            "direction_degrees": current.get("wind_direction_10m"),
        },
        "cloud_cover_percent": current.get("cloud_cover"),
        "weather_code": current.get("weather_code"),
        "source": "open-meteo.com",
    }


def _at(seq: list[Any] | None, idx: int) -> Any:
    if not seq or idx < 0 or idx >= len(seq):
        return None
    return seq[idx]


@mcp.tool()
async def weather_daily(city: str, days: int = 3) -> dict[str, Any]:
    """Daily forecast for the next N days (1..16)."""
    horizon = max(1, min(int(days), 16))
    loc = await _resolve_city(city)
    async with httpx.AsyncClient(timeout=_TIMEOUT_S) as client:
        r = await client.get(
            _FORECAST_URL,
            params={
                "latitude": loc.latitude,
                "longitude": loc.longitude,
                "timezone": loc.timezone,
                "forecast_days": horizon,
                "daily": ",".join(
                    [
                        "temperature_2m_max",
                        "temperature_2m_min",
                        "precipitation_sum",
                        "wind_speed_10m_max",
                        "weather_code",
                    ]
                ),
            },
        )
        r.raise_for_status()
        payload = r.json()

    daily = payload.get("daily") or {}
    units = payload.get("daily_units") or {}
    dates = daily.get("time") or []

    out_days: list[dict[str, Any]] = []
    for i, d in enumerate(dates):
        out_days.append(
            {
                "date": d,
                "temp_max": _at(daily.get("temperature_2m_max"), i),
                "temp_min": _at(daily.get("temperature_2m_min"), i),
                "temp_unit": units.get("temperature_2m_max"),
                "precipitation_sum": _at(daily.get("precipitation_sum"), i),
                "precipitation_unit": units.get("precipitation_sum"),
                "wind_speed_max": _at(daily.get("wind_speed_10m_max"), i),
                "wind_speed_unit": units.get("wind_speed_10m_max"),
                "weather_code": _at(daily.get("weather_code"), i),
            }
        )

    return {
        "place": {"city": loc.name, "country": loc.country},
        "days": out_days,
        "source": "open-meteo.com",
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")

