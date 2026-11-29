"""Flight search tool.

Uses a deterministic mock provider so the project runs for free and evals are
reproducible: the same route and date always return the same flights. Prices
are derived from great-circle distance. To use a real API, implement
`FlightProvider.search` against it and swap `_provider`.
"""

from __future__ import annotations

import hashlib
import math
import random
from datetime import date, datetime, timedelta

# IATA code -> (city, latitude, longitude)
AIRPORTS: dict[str, tuple[str, float, float]] = {
    "JFK": ("New York", 40.64, -73.78), "SFO": ("San Francisco", 37.62, -122.38),
    "LAX": ("Los Angeles", 33.94, -118.41), "ORD": ("Chicago", 41.97, -87.91),
    "SEA": ("Seattle", 47.45, -122.31), "BOS": ("Boston", 42.36, -71.01),
    "YYZ": ("Toronto", 43.68, -79.63), "LHR": ("London", 51.47, -0.45),
    "CDG": ("Paris", 49.01, 2.55), "FRA": ("Frankfurt", 50.04, 8.56),
    "AMS": ("Amsterdam", 52.31, 4.76), "FCO": ("Rome", 41.80, 12.25),
    "MAD": ("Madrid", 40.49, -3.57), "BCN": ("Barcelona", 41.30, 2.08),
    "DXB": ("Dubai", 25.25, 55.36), "DEL": ("Delhi", 28.56, 77.10),
    "BOM": ("Mumbai", 19.09, 72.87), "BLR": ("Bengaluru", 13.20, 77.71),
    "SIN": ("Singapore", 1.36, 103.99), "BKK": ("Bangkok", 13.69, 100.75),
    "HND": ("Tokyo", 35.55, 139.78), "NRT": ("Tokyo", 35.77, 140.39),
    "KIX": ("Osaka", 34.43, 135.24), "ICN": ("Seoul", 37.46, 126.44),
    "SYD": ("Sydney", -33.95, 151.18), "MEL": ("Melbourne", -37.67, 144.84),
}

AIRLINES = ["SkyBridge Air", "Meridian Airways", "Pacific Arc", "NorthStar", "Atlas Connect", "BlueJet"]


def _distance_km(a: str, b: str) -> float:
    _, lat1, lon1 = AIRPORTS[a]
    _, lat2, lon2 = AIRPORTS[b]
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


def _parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def search_flights(origin: str, destination: str, departure_date: str,
                   return_date: str = "", max_price_usd: float = 0, nonstop_only: bool = False) -> dict:
    """Search flights between two airports.

    Args:
        origin: IATA airport code of departure, e.g. "SFO".
        destination: IATA airport code of arrival, e.g. "HND".
        departure_date: Outbound date as YYYY-MM-DD.
        return_date: Optional return date as YYYY-MM-DD for a round trip.
        max_price_usd: Optional maximum total round-trip price per traveler (0 = no limit).
        nonstop_only: If true, only return nonstop flights.

    Returns:
        A dict with status and up to 5 flight options sorted by price.
    """
    origin, destination = origin.strip().upper(), destination.strip().upper()
    unknown = [c for c in (origin, destination) if c not in AIRPORTS]
    if unknown:
        return {"status": "error",
                "error": f"Unknown airport code(s): {', '.join(unknown)}.",
                "supported_airports": {k: v[0] for k, v in AIRPORTS.items()}}
    if origin == destination:
        return {"status": "error", "error": "Origin and destination must differ."}
    try:
        out_date = _parse_date(departure_date)
        ret_date = _parse_date(return_date) if return_date else None
    except ValueError:
        return {"status": "error", "error": "Dates must be in YYYY-MM-DD format."}
    if ret_date and ret_date < out_date:
        return {"status": "error", "error": "return_date is before departure_date."}

    seed = int(hashlib.md5(f"{origin}{destination}{departure_date}{return_date}".encode()).hexdigest(), 16)
    rng = random.Random(seed)
    km = _distance_km(origin, destination)
    base_hours = km / 830 + 0.5

    options = []
    for _ in range(8):
        stops = rng.choices([0, 1, 2], weights=[4, 4, 1])[0] if km > 1500 else 0
        hours = base_hours + stops * rng.uniform(1.5, 4.0)
        one_way = (60 + km * rng.uniform(0.06, 0.11)) * (0.8 if stops else 1.0)
        price = one_way * (1.85 if ret_date else 1.0)
        depart = datetime.combine(out_date, datetime.min.time()) + timedelta(
            hours=rng.randint(6, 22), minutes=rng.choice([0, 15, 30, 45]))
        options.append({
            "airline": rng.choice(AIRLINES),
            "flight_number": f"{rng.choice('SMPNAB')}{rng.choice('KAWSTJ')}{rng.randint(100, 999)}",
            "origin": origin, "destination": destination,
            "depart_local": depart.strftime("%Y-%m-%d %H:%M"),
            "duration_hours": round(hours, 1),
            "stops": stops,
            "cabin": "economy",
            "price_usd": round(price),
            "trip_type": "round_trip" if ret_date else "one_way",
            "return_date": return_date or None,
        })

    if nonstop_only:
        options = [o for o in options if o["stops"] == 0]
    if max_price_usd:
        options = [o for o in options if o["price_usd"] <= max_price_usd]
    options.sort(key=lambda o: o["price_usd"])
    return {
        "status": "ok",
        "route": f"{AIRPORTS[origin][0]} ({origin}) -> {AIRPORTS[destination][0]} ({destination})",
        "distance_km": round(km),
        "options": options[:5],
        "note": "Prices are per traveler from a simulated provider.",
    }
