"""The actions the agent can take. Every price and availability answer comes from here.

Each tool returns a JSON-friendly dict with `ok`. Expected problems (bad date, sold out)
are returned as {"ok": False, "error": ...} so the agent can explain them to the guest.
"""
import re
import secrets
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from config import HOTEL_TZ, settings
from db.database import connect, ensure_seeded

GST_PERCENT = 12
FREE_CANCEL_HOURS = 48
CHECK_IN_HOUR = 14

Result = dict[str, Any]


class ToolError(Exception):
    """A problem the guest can fix; the message is written for the agent to relay."""


def clean_phone(phone: str) -> str:
    digits = re.sub(r"\D", "", str(phone))
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if not 10 <= len(digits) <= 15 or len(set(digits)) == 1:
        raise ToolError("That phone number doesn't look complete. Ask for a 10-digit mobile number.")
    return digits


def room_name(text: str) -> str | None:
    """The official name for whatever the guest or the model called the room."""
    text = str(text).lower()
    for key, name in (("delux", "Deluxe Room"), ("suite", "Sea-View Suite"), ("sea", "Sea-View Suite"),
                      ("villa", "Family Villa"), ("family", "Family Villa")):
        if key in text:
            return name
    return None


def say_digits(number: str) -> str:
    """'9876543210' -> '9 8 7 6 5, 4 3 2 1 0', so speech reads it digit by digit with a pause."""
    half = len(number) // 2
    return ", ".join(" ".join(part) for part in (number[:half], number[half:]))


def clean_booking_id(booking_id: str) -> str:
    """Accept 'SB-482915', 'sb 482915' or '4 8 2 9 1 5'."""
    digits = re.sub(r"\D", "", str(booking_id))
    if len(digits) != 6:
        raise ToolError("Booking IDs have 6 digits. Ask the guest to repeat it.")
    return f"SB-{digits}"


def stay_dates(check_in: str | date, check_out: str | date) -> Result:
    """Dates for the next tool call, plus the wording to say, so the model never works out a weekday."""
    start, end = date.fromisoformat(str(check_in)), date.fromisoformat(str(check_out))
    say = lambda d: f"{d:%A} {d.day} {d:%B}"
    return {"check_in": str(start), "check_out": str(end), "say_dates": f"{say(start)} to {say(end)}"}


class HotelTools:
    def __init__(self, db_path: Path | str | None = None, search: Callable[[str], Result] | None = None,
                 now: Callable[[], datetime] | None = None) -> None:
        self.db_path = db_path or settings.db_path
        self._search = search
        self._now = now or (lambda: datetime.now(HOTEL_TZ))
        ensure_seeded(self.db_path, self.today)

    @property
    def today(self) -> date:
        return self._now().astimezone(HOTEL_TZ).date()

    def call(self, name: str, args: dict[str, Any]) -> Result:
        """Run a tool by name. Never raises."""
        if name not in TOOL_NAMES:
            return {"ok": False, "error": f"Unknown tool {name}"}
        try:
            return getattr(self, name)(**args)
        except ToolError as e:
            return {"ok": False, "error": str(e)}
        except TypeError:
            return {"ok": False, "error": "Some details are missing or not valid for this tool."}
        except sqlite3.Error:
            return {"ok": False, "error": "The booking system is not responding. Offer transfer_to_human."}

    # ---- validation -------------------------------------------------------

    def _room(self, conn: sqlite3.Connection, room_type: str) -> sqlite3.Row:
        name = room_name(room_type)
        if name:
            return conn.execute("SELECT * FROM room_types WHERE name = ?", (name,)).fetchone()
        raise ToolError("Unknown room type. We have Deluxe Room, Sea-View Suite and Family Villa.")

    def _dates(self, conn: sqlite3.Connection, check_in: str, check_out: str) -> tuple[date, date]:
        try:
            start, end = date.fromisoformat(str(check_in)), date.fromisoformat(str(check_out))
        except ValueError:
            raise ToolError("Dates must be real calendar dates in YYYY-MM-DD format.")
        if start < self.today:
            raise ToolError(f"Check-in {start} is in the past. Today is {self.today}.")
        if end <= start:
            raise ToolError("Check-out must be after check-in.")
        last = date.fromisoformat(conn.execute("SELECT MAX(night) FROM inventory").fetchone()[0])
        if end - timedelta(days=1) > last:
            raise ToolError(f"Bookings are open only for stays ending by {last + timedelta(days=1)}.")
        return start, end

    @staticmethod
    def _guests(guests: Any) -> int:
        try:
            count = int(guests)
        except (TypeError, ValueError):
            raise ToolError("Ask how many guests will stay.")
        if count < 1:
            raise ToolError("There must be at least 1 guest.")
        return count

    @staticmethod
    def _rooms_left(conn: sqlite3.Connection, room: str, start: date, end: date) -> int:
        row = conn.execute(
            "SELECT MIN(available) low, COUNT(*) nights FROM inventory WHERE room_type = ? AND night >= ? AND night < ?",
            (room, start.isoformat(), end.isoformat())).fetchone()
        return row["low"] if row["nights"] == (end - start).days else 0

    @staticmethod
    def _price(room: sqlite3.Row, start: date, end: date) -> Result:
        nights = (end - start).days
        subtotal = nights * room["price"]
        gst = round(subtotal * GST_PERCENT / 100)
        return {"nights": nights, "price_per_night": room["price"], "subtotal": subtotal,
                "gst": gst, "total_with_gst": subtotal + gst, "currency": "INR"}

    # ---- tools ------------------------------------------------------------

    def check_availability(self, room_type: str, check_in: str, check_out: str, guests: int) -> Result:
        with connect(self.db_path) as conn:
            start, end = self._dates(conn, check_in, check_out)
            guests = self._guests(guests)
            options = []
            for room in conn.execute("SELECT * FROM room_types ORDER BY price").fetchall():
                left = self._rooms_left(conn, room["name"], start, end)
                if left and guests <= room["max_guests"]:
                    options.append({"room_type": room["name"], "rooms_left": left, "max_guests": room["max_guests"],
                                    "total_with_gst": self._price(room, start, end)["total_with_gst"]})
            stay = {"ok": True, **stay_dates(start, end), "guests": guests}
            if str(room_type).strip().lower() in ("", "any", "all"):
                return {**stay, "available": bool(options), "options": options}

            wanted = self._room(conn, room_type)
            match = next((o for o in options if o["room_type"] == wanted["name"]), None)
            if match:
                return {**stay, "available": True, **match}
            too_many = guests > wanted["max_guests"]
            reason = f"It sleeps at most {wanted['max_guests']} guests" if too_many else "Sold out for those dates"
            return {**stay, "available": False, "room_type": wanted["name"], "reason": reason, "alternatives": options}

    def get_room_price(self, room_type: str, check_in: str, check_out: str) -> Result:
        with connect(self.db_path) as conn:
            room = self._room(conn, room_type)
            start, end = self._dates(conn, check_in, check_out)
            result = {"ok": True, "room_type": room["name"], **stay_dates(start, end),
                      **self._price(room, start, end), "available": bool(self._rooms_left(conn, room["name"], start, end))}
            return result if result["available"] else {**result, "reason": "Sold out for those dates"}

    def _checked_booking(self, conn: sqlite3.Connection, name: str, phone: str, room_type: str,
                         check_in: str, check_out: str, guests: int) -> Result:
        name = " ".join(str(name).split())
        if len(name) < 2 or len(name) > 80 or not any(c.isalpha() for c in name) \
                or name.lower() in ("guest", "unknown", "customer", "n/a", "none"):
            raise ToolError("Ask the guest for their name.")
        phone = clean_phone(phone)
        room = self._room(conn, room_type)
        start, end = self._dates(conn, check_in, check_out)
        guests = self._guests(guests)
        if guests > room["max_guests"]:
            raise ToolError(f"{room['name']} sleeps at most {room['max_guests']} guests.")
        if not self._rooms_left(conn, room["name"], start, end):
            raise ToolError(f"{room['name']} is sold out for those dates.")
        return {"name": name, "phone": phone, "room_type": room["name"],
                **stay_dates(start, end), "guests": guests,
                "total_with_gst": self._price(room, start, end)["total_with_gst"]}

    def preview_booking(self, **details: Any) -> Result:
        """Validate and price a booking without saving it (not exposed to the LLM)."""
        try:
            with connect(self.db_path) as conn:
                booking = self._checked_booking(conn, **details)
                return {"ok": True, **booking, "say_phone": say_digits(booking["phone"])}
        except ToolError as e:
            return {"ok": False, "error": str(e)}
        except TypeError:
            return {"ok": False, "error": "Still needed: name, phone, room type, dates and number of guests."}
        except sqlite3.Error:
            return {"ok": False, "error": "The booking system is not responding. Offer transfer_to_human."}

    def create_booking(self, name: str, phone: str, room_type: str, check_in: str, check_out: str,
                       guests: int) -> Result:
        with connect(self.db_path, write=True) as conn:
            b = self._checked_booking(conn, name, phone, room_type, check_in, check_out, guests)
            conn.execute("UPDATE inventory SET available = available - 1 WHERE room_type = ? AND night >= ? AND night < ?",
                         (b["room_type"], b["check_in"], b["check_out"]))
            while True:
                booking_id = f"SB-{secrets.randbelow(900000) + 100000}"
                if not conn.execute("SELECT 1 FROM bookings WHERE id = ?", (booking_id,)).fetchone():
                    break
            conn.execute(
                """INSERT INTO bookings (id, guest_name, phone, room_type, check_in, check_out, guests, total, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending')""",
                (booking_id, b["name"], b["phone"], b["room_type"], b["check_in"], b["check_out"], b["guests"],
                 b["total_with_gst"]))
        return {"ok": True, "status": "pending", "booking_id": booking_id, **b}

    def _find(self, conn: sqlite3.Connection, booking_id: str) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM bookings WHERE id = ?", (clean_booking_id(booking_id),)).fetchone()
        if not row:
            raise ToolError("No booking found with that ID. Ask the guest to check the number.")
        return row

    def _cancel_fee(self, conn: sqlite3.Connection, row: sqlite3.Row) -> int:
        arrival = datetime.fromisoformat(row["check_in"]).replace(hour=CHECK_IN_HOUR, tzinfo=HOTEL_TZ)
        if arrival - self._now() >= timedelta(hours=FREE_CANCEL_HOURS):
            return 0
        return conn.execute("SELECT price FROM room_types WHERE name = ?", (row["room_type"],)).fetchone()[0]

    def get_booking(self, booking_id: str) -> Result:
        with connect(self.db_path) as conn:
            row = self._find(conn, booking_id)
            result = {"ok": True, "booking_id": row["id"], "status": row["status"], "name": row["guest_name"],
                      "phone_ending": row["phone"][-4:], "room_type": row["room_type"],
                      **stay_dates(row["check_in"], row["check_out"]), "guests": row["guests"], "total_with_gst": row["total"]}
            if row["status"] == "pending":
                result["cancellation_fee_now"] = self._cancel_fee(conn, row)
            return result

    def cancel_booking(self, booking_id: str) -> Result:
        with connect(self.db_path, write=True) as conn:
            row = self._find(conn, booking_id)
            if row["status"] == "cancelled":
                raise ToolError("That booking is already cancelled.")
            if date.fromisoformat(row["check_in"]) < self.today:
                raise ToolError("That stay has already started, so it can't be cancelled here. Offer transfer_to_human.")
            fee = self._cancel_fee(conn, row)
            conn.execute("UPDATE bookings SET status = 'cancelled' WHERE id = ?", (row["id"],))
            conn.execute("UPDATE inventory SET available = available + 1 WHERE room_type = ? AND night >= ? AND night < ?",
                         (row["room_type"], row["check_in"], row["check_out"]))
        return {"ok": True, "status": "cancelled", "booking_id": row["id"], "cancellation_fee": fee}

    def search_hotel_info(self, query: str) -> Result:
        if self._search is None:
            from rag.hybrid import get_index
            self._search = get_index(self.db_path).search
        return self._search(str(query))

    def transfer_to_human(self, reason: str) -> Result:
        return {"ok": True, "message": "Connecting you to the front desk", "reason": str(reason)[:200]}


def _tool(name: str, description: str, /, **params: tuple[str, str]) -> dict[str, Any]:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "required": list(params), "properties": {
            key: {"type": kind, "description": text} if text else {"type": kind}
            for key, (kind, text) in params.items()}}}}


_ROOM = ("string", "Deluxe Room, Sea-View Suite or Family Villa")
_DAY = ("string", "YYYY-MM-DD")

TOOL_SCHEMAS = [
    _tool("check_availability", "Check free rooms for dates; also returns the total price.",
          room_type=("string", "Deluxe Room, Sea-View Suite, Family Villa, or 'any'"),
          check_in=_DAY, check_out=_DAY, guests=("integer", "")),
    _tool("get_room_price", "Total price for a stay including 12% GST, and whether the room is sold out.",
          room_type=_ROOM, check_in=_DAY, check_out=_DAY),
    _tool("create_booking", "Request a booking. Call once you have every detail; the first call has a summary "
          "read to the guest, and calling again after they say yes saves the request as pending.",
          name=("string", "Name the guest gave"), phone=("string", "Phone the guest gave"),
          room_type=_ROOM, check_in=_DAY, check_out=_DAY, guests=("integer", "")),
    _tool("get_booking", "Look up a booking.", booking_id=("string", "6 digits")),
    _tool("cancel_booking", "Cancel a booking. The first call has the details read to the guest; "
          "calling again after they say yes cancels it.", booking_id=("string", "6 digits")),
    _tool("search_hotel_info", "Search hotel facts: rooms, rates, amenities, policies, food, transport, attractions.",
          query=("string", "Short search query, always in English")),
    _tool("transfer_to_human", "Connect the guest to the front desk.", reason=("string", "")),
]
TOOL_NAMES = {schema["function"]["name"] for schema in TOOL_SCHEMAS}
