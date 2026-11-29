from types import SimpleNamespace

from app.tools.flights import search_flights
from app.tools.trip import save_trip_details


def test_flights_are_deterministic_and_sorted():
    a = search_flights("SFO", "HND", "2027-04-10", "2027-04-17")
    b = search_flights("sfo", "hnd", "2027-04-10", "2027-04-17")
    assert a == b and a["status"] == "ok"
    prices = [o["price_usd"] for o in a["options"]]
    assert prices == sorted(prices) and 1 <= len(prices) <= 5
    assert all(o["trip_type"] == "round_trip" for o in a["options"])


def test_flight_filters():
    r = search_flights("JFK", "LHR", "2027-03-05", nonstop_only=True)
    assert all(o["stops"] == 0 for o in r["options"])
    cheap = search_flights("JFK", "LHR", "2027-03-05", max_price_usd=1)
    assert cheap["options"] == []


def test_flight_errors():
    assert search_flights("XXX", "HND", "2027-04-10")["status"] == "error"
    assert search_flights("SFO", "HND", "10/04/2027")["status"] == "error"
    assert search_flights("SFO", "HND", "2027-04-10", "2027-04-01")["status"] == "error"
    assert search_flights("SFO", "SFO", "2027-04-10")["status"] == "error"


def test_save_trip_details_merges_state():
    ctx = SimpleNamespace(state={})
    r = save_trip_details("Tokyo", "2027-04-10", "2027-04-14", ctx, budget_usd=3000, nationality="Indian", travelers=2)
    assert r["trip"]["days"] == 5 and ctx.state["trip"]["budget_usd"] == 3000
    # a later turn changes only the dates; budget is kept
    save_trip_details("Tokyo", "2027-04-10", "2027-04-12", ctx)
    assert ctx.state["trip"]["days"] == 3 and ctx.state["trip"]["budget_usd"] == 3000
    assert ctx.state["trip"]["travelers"] == 2
    assert save_trip_details("Tokyo", "2027-04-14", "2027-04-10", ctx)["status"] == "error"
