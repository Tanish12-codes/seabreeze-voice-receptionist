from datetime import datetime, timedelta

import pytest

from config import HOTEL_TZ
from db.database import ensure_seeded
from tools.hotel_tools import HotelTools

# A fixed "now" keeps every date in the tests stable: Tuesday 10:00 in Goa.
NOW = datetime(2027, 3, 2, 10, 0, tzinfo=HOTEL_TZ)


def day(offset: int) -> str:
    return (NOW.date() + timedelta(days=offset)).isoformat()


@pytest.fixture
def tools(tmp_path):
    path = tmp_path / "hotel.db"
    ensure_seeded(path, NOW.date(), realistic=False)
    return HotelTools(path, now=lambda: NOW)
