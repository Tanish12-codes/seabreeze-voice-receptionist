"""SQLite schema, seeding and connections."""
import random
import sqlite3
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path
from typing import Iterator

from config import hotel_today

INVENTORY_DAYS = 60

# name, price per night (INR, before GST), max guests, rooms, description
ROOM_TYPES = [
    ("Deluxe Room", 4500, 2, 10, "Garden-facing room with a queen bed, balcony, AC and Wi-Fi"),
    ("Sea-View Suite", 8000, 3, 6, "Suite with a king bed, living area and private sea-view balcony"),
    ("Family Villa", 12000, 5, 3, "Two-bedroom villa with a kitchenette, sit-out and garden"),
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS room_types (
    name TEXT PRIMARY KEY,
    price INTEGER NOT NULL,
    max_guests INTEGER NOT NULL,
    total_rooms INTEGER NOT NULL,
    description TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS inventory (
    room_type TEXT NOT NULL REFERENCES room_types(name),
    night TEXT NOT NULL,
    available INTEGER NOT NULL CHECK (available >= 0),
    PRIMARY KEY (room_type, night)
);
CREATE TABLE IF NOT EXISTS bookings (
    id TEXT PRIMARY KEY,
    guest_name TEXT NOT NULL,
    phone TEXT NOT NULL,
    room_type TEXT NOT NULL REFERENCES room_types(name),
    check_in TEXT NOT NULL,
    check_out TEXT NOT NULL,
    guests INTEGER NOT NULL,
    total INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'cancelled')),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


@contextmanager
def connect(path: Path | str, write: bool = False) -> Iterator[sqlite3.Connection]:
    """One short-lived connection. `write` takes the lock up front, so a
    check-then-update inside the block cannot race another booking."""
    conn = sqlite3.connect(path, timeout=5, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield conn
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def _starting_rooms(room_type: str, night: date, total: int, realistic: bool) -> int:
    """Rooms still free on a night. Same answer every run; weekends are busier."""
    if not realistic:
        return total
    rng = random.Random(f"{room_type}|{night.isoformat()}")
    if rng.random() < 0.06:
        return 0
    busiest = 0.8 if night.weekday() in (4, 5) else 0.5
    return max(1, total - round(total * rng.uniform(0, busiest)))


def _upgrade(conn: sqlite3.Connection) -> None:
    """Earlier versions saved bookings as 'confirmed'. SQLite can't change a CHECK, so copy the table."""
    old = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'bookings'").fetchone()
    if not old or "'confirmed'" not in old["sql"]:
        return
    columns = "id, guest_name, phone, room_type, check_in, check_out, guests, total, status, created_at"
    conn.execute("ALTER TABLE bookings RENAME TO old_bookings")
    conn.execute(next(s for s in SCHEMA.split(";") if "EXISTS bookings" in s))
    values = columns.replace("status", "REPLACE(status, 'confirmed', 'pending')")
    conn.execute(f"INSERT INTO bookings ({columns}) SELECT {values} FROM old_bookings")
    conn.execute("DROP TABLE old_bookings")


def ensure_seeded(path: Path | str, today: date | None = None, realistic: bool = True) -> None:
    """Create anything missing and roll the 60-day window forward. Safe to call on
    every start: existing nights and bookings are left alone."""
    today = today or hotel_today()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with connect(path, write=True) as conn:
        _upgrade(conn)
        for statement in SCHEMA.split(";"):
            if statement.strip():
                conn.execute(statement)
        conn.executemany("INSERT OR IGNORE INTO room_types VALUES (?, ?, ?, ?, ?)", ROOM_TYPES)
        conn.executemany(
            "INSERT OR IGNORE INTO inventory VALUES (?, ?, ?)",
            [
                (name, night.isoformat(), _starting_rooms(name, night, total, realistic))
                for name, _, _, total, _ in ROOM_TYPES
                for night in (today + timedelta(days=i) for i in range(INVENTORY_DAYS))
            ],
        )
