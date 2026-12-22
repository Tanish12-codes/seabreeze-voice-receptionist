"""Create and fill the hotel database.

    python scripts/seed_db.py            # add whatever is missing
    python scripts/seed_db.py --reset    # delete all bookings and start fresh
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from db.database import connect, ensure_seeded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--reset", action="store_true", help="delete the database first")
    if parser.parse_args().reset:
        settings.db_path.unlink(missing_ok=True)

    ensure_seeded(settings.db_path)
    with connect(settings.db_path) as conn:
        print(f"Database ready: {settings.db_path}")
        for row in conn.execute(
            """SELECT r.name, r.price, r.max_guests, MIN(i.night) first, MAX(i.night) last,
                      SUM(i.available = 0) sold_out
               FROM room_types r JOIN inventory i ON i.room_type = r.name
               GROUP BY r.name ORDER BY r.price"""
        ):
            print(f"  {row['name']:<15} INR {row['price']:>6}/night  up to {row['max_guests']} guests  "
                  f"{row['first']} to {row['last']}  sold out on {row['sold_out']} nights")
        print(f"  Bookings: {conn.execute('SELECT COUNT(*) FROM bookings').fetchone()[0]}")


if __name__ == "__main__":
    main()
