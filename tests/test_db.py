import sqlite3
from datetime import timedelta

import pytest

from db.database import connect, ensure_seeded
from tests.conftest import NOW


def rows(path, sql):
    with connect(path) as conn:
        return [tuple(r) for r in conn.execute(sql)]


def test_seed_creates_60_nights_per_room(tmp_path):
    path = tmp_path / "h.db"
    ensure_seeded(path, NOW.date())
    assert rows(path, "SELECT room_type, COUNT(*) FROM inventory GROUP BY 1 ORDER BY 1") == [
        ("Deluxe Room", 60), ("Family Villa", 60), ("Sea-View Suite", 60)]
    assert rows(path, "SELECT COUNT(*) FROM inventory i JOIN room_types r ON r.name = i.room_type "
                      "WHERE available > total_rooms") == [(0,)]


def test_reseeding_keeps_data_and_rolls_window_forward(tmp_path):
    path = tmp_path / "h.db"
    ensure_seeded(path, NOW.date())
    before = rows(path, "SELECT * FROM inventory ORDER BY 1, 2")
    ensure_seeded(path, NOW.date())
    assert rows(path, "SELECT * FROM inventory ORDER BY 1, 2") == before
    ensure_seeded(path, NOW.date() + timedelta(days=5))
    assert rows(path, "SELECT COUNT(*) FROM inventory") == [(65 * 3,)]


def test_failed_write_rolls_back(tmp_path):
    path = tmp_path / "h.db"
    ensure_seeded(path, NOW.date(), realistic=False)
    with pytest.raises(sqlite3.IntegrityError):
        with connect(path, write=True) as conn:
            conn.execute("UPDATE inventory SET available = 1")
            conn.execute("UPDATE inventory SET available = -1")
    assert rows(path, "SELECT MIN(available) FROM inventory") == [(3,)]
