from concurrent.futures import ThreadPoolExecutor

import pytest

from db.database import connect
from tests.conftest import day
from tools.hotel_tools import TOOL_SCHEMAS, HotelTools


def book(tools, **changes):
    details = {"name": "Asha Rao", "phone": "98765 43210", "room_type": "Family Villa",
               "check_in": day(10), "check_out": day(12), "guests": 4, **changes}
    return tools.call("create_booking", details)


def rooms_left(tools, room="Family Villa", start=10, end=12):
    return tools.call("check_availability", {"room_type": room, "check_in": day(start), "check_out": day(end),
                                             "guests": 1}).get("rooms_left", 0)


@pytest.mark.parametrize("room, nights, total", [
    ("Deluxe Room", 1, 5040), ("Sea-View Suite", 2, 17920), ("Family Villa", 3, 40320)])
def test_price_includes_gst(tools, room, nights, total):
    r = tools.call("get_room_price", {"room_type": room, "check_in": day(1), "check_out": day(1 + nights)})
    assert (r["nights"], r["total_with_gst"]) == (nights, total)


def test_availability_for_one_type_and_any(tools):
    dates = {"check_in": day(3), "check_out": day(5)}
    assert tools.call("check_availability", {"room_type": "sea view suite", "guests": 2, **dates})["rooms_left"] == 6
    r = tools.call("check_availability", {"room_type": "any", "guests": 3, **dates})
    assert [o["room_type"] for o in r["options"]] == ["Sea-View Suite", "Family Villa"]


def test_too_many_guests_offers_alternatives(tools):
    r = tools.call("check_availability", {"room_type": "Deluxe", "check_in": day(3), "check_out": day(5), "guests": 4})
    assert not r["available"] and "2 guests" in r["reason"]
    assert [o["room_type"] for o in r["alternatives"]] == ["Family Villa"]


@pytest.mark.parametrize("check_in, check_out, words", [
    (day(-1), day(2), "past"), (day(3), day(3), "after"), (day(5), day(3), "after"),
    (day(59), day(61), "open only"), ("2027-02-30", day(3), "real calendar"), ("Friday", day(3), "real calendar")])
def test_bad_dates(tools, check_in, check_out, words):
    r = tools.call("get_room_price", {"room_type": "Deluxe Room", "check_in": check_in, "check_out": check_out})
    assert not r["ok"] and words in r["error"]


def test_last_night_can_be_booked(tools):
    assert book(tools, check_in=day(59), check_out=day(60))["ok"]


def test_booking_lifecycle(tools):
    r = book(tools)
    assert r["ok"] and r["total_with_gst"] == 26880 and r["phone"] == "9876543210"
    assert rooms_left(tools) == 2
    assert rooms_left(tools, start=12, end=13) == 3, "check-out night stays free"
    spoken_id = " ".join(r["booking_id"][3:])
    found = tools.call("get_booking", {"booking_id": spoken_id})
    assert found["name"] == "Asha Rao" and found["phone_ending"] == "3210" and "phone" not in found
    cancelled = tools.call("cancel_booking", {"booking_id": spoken_id})
    assert cancelled["status"] == "cancelled" and cancelled["cancellation_fee"] == 0
    assert rooms_left(tools) == 3
    assert "already" in tools.call("cancel_booking", {"booking_id": spoken_id})["error"]
    assert rooms_left(tools) == 3


def test_late_cancellation_costs_one_night(tools):
    early = book(tools, check_in=day(2), check_out=day(4))["booking_id"]   # 52 h before arrival
    late = book(tools, check_in=day(1), check_out=day(4))["booking_id"]    # 28 h before arrival
    assert tools.call("cancel_booking", {"booking_id": early})["cancellation_fee"] == 0
    assert tools.call("cancel_booking", {"booking_id": late})["cancellation_fee"] == 12000


@pytest.mark.parametrize("changes, words", [
    ({"phone": "12345"}, "phone"), ({"name": "guest"}, "name"), ({"guests": 6}, "at most 5"),
    ({"guests": 0}, "at least 1"), ({"room_type": "Penthouse"}, "Unknown room")])
def test_invalid_booking_is_refused(tools, changes, words):
    r = book(tools, **changes)
    assert not r["ok"] and words in r["error"]
    assert rooms_left(tools) == 3


def test_last_rooms_are_never_oversold(tools):
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: book(tools), range(8)))
    assert sum(r["ok"] for r in results) == 3
    assert rooms_left(tools) == 0


def test_preview_does_not_save(tools):
    r = tools.preview_booking(name="Asha", phone="9876543210", room_type="villa", check_in=day(1),
                              check_out=day(2), guests=2)
    assert r["ok"] and r["total_with_gst"] == 13440 and r["say_phone"] == "9 8 7 6 5, 4 3 2 1 0"
    with connect(tools.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0


def test_bad_calls_never_raise(tools):
    assert not tools.call("drop_tables", {})["ok"]
    assert not tools.call("_find", {"booking_id": "1"})["ok"]
    assert not tools.call("get_room_price", {"room": "x"})["ok"]
    assert not tools.call("get_booking", {"booking_id": "999999"})["ok"]
    assert not tools.call("get_booking", {"booking_id": "12"})["ok"]


def test_every_schema_matches_a_tool():
    for schema in TOOL_SCHEMAS:
        fn = getattr(HotelTools, schema["function"]["name"])
        params = fn.__code__.co_varnames[1:fn.__code__.co_argcount]
        assert set(params) == set(schema["function"]["parameters"]["properties"])
