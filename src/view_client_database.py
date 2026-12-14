"""Print all rows from the local client_profiles table for inspection."""

import sqlite3
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_DIR / "client_profiles.db"


def main() -> None:
    # Read the header names from SQLite so the display follows the actual
    # table schema rather than a separately maintained column list.
    with sqlite3.connect(DATABASE_PATH) as connection:
        cursor = connection.execute("SELECT * FROM client_profiles")
        headers = [column[0] for column in cursor.description]
        rows = cursor.fetchall()

    print(" | ".join(headers))
    for row in rows:
        print(" | ".join(str(value) for value in row))


if __name__ == "__main__":
    main()
