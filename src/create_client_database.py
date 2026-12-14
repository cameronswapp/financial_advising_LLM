"""Create the SQLite client table and insert any missing fictional seed rows."""

import sqlite3
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_DIR / "client_profiles.db"

# Seed records. Add more tuples here or insert generated records into SQLite later.
# Each tuple follows the client_profiles table column order below.
CLIENTS = [
    (1, "Michael Scott", 44, "Regional Manager", 250000, 20000, 400000, 100000, 21000, 23),
    (2, "Bob Vance", 58, "CEO of Vance Refrigeration", 1200000, 180000, 1850000, 2400000, 350000, 7),
    (3, "Jim Halpert", 36, "Sales Representative", 88000, 14000, 76000, 18000, 9000, 29),
    (4, "Pam Beesly", 35, "Office Administrator", 67000, 21000, 59000, 9000, 14500, 30),
    (5, "Dwight Schrute", 45, "Sales Representative", 170000, 42000, 360000, 85000, 48000, 20),
    (6, "Angela Martin", 52, "Accountant", 104000, 30000, 510000, 24000, 18000, 13),
    (7, "Stanley Hudson", 68, "Retired", 0, 36000, 620000, 45000, 6000, 0),
    (8, "Phyllis Vance", 63, "Sales Representative", 72000, 27000, 430000, 16000, 22000, 2),
    (9, "Kevin Malone", 42, "Bartender", 83000, 8000, 90000, 12000, 31000, 23),
    (10, "Oscar Martinez", 44, "Accountant", 96000, 26000, 275000, 38000, 8000, 21),
    (11, "Kelly Kapoor", 30, "Customer Service Representative", 62000, 9500, 28000, 6500, 17500, 35),
    (12, "Ryan Howard", 27, "Founder", 115000, 6000, 22000, 14000, 52000, 38),
    (13, "Toby Flenderson", 54, "Human Resources Representative", 79000, 24000, 390000, 15000, 27000, 11),
    (14, "Meredith Palmer", 58, "Supplier Relations Representative", 69000, 17000, 310000, 11000, 19000, 7),
    (15, "Jo Bennett", 75, "Retired", 0, 54000, 1250000, 85000, 0, 0),
    (16, "Erin Hannon", 29, "Customer Service Representative", 51000, 12500, 19000, 4500, 7000, 36),
    (17, "Darryl Philbin", 49, "Warehouse Manager", 87000, 23000, 245000, 22000, 34000, 16),
    (18, "David Wallace", 57, "Chief Executive Officer", 310000, 60000, 1100000, 160000, 125000, 8),
    (19, "Holly Flax", 41, "Human Resources Manager", 91000, 22000, 205000, 27000, 11000, 24),
    (20, "Creed Bratton", 71, "Retired", 0, 19000, 180000, 8000, 14000, 0),
    # Synthetic profiles using selected presidential names; financial details and ages are fictional.
    (21, "George Washington", 36, "Surveyor", 92000, 18000, 185000, 41000, 24000, 29),
    (22, "John Adams", 45, "Attorney", 145000, 21000, 310000, 56000, 42000, 20),
    (23, "Thomas Jefferson", 72, "Retired", 0, 48000, 790000, 120000, 9000, 0),
    (24, "James Madison", 39, "University Professor", 113000, 19000, 225000, 38000, 26000, 26),
    (25, "James Monroe", 54, "Construction Contractor", 132000, 23000, 510000, 81000, 17000, 11),
    (26, "James Polk", 34, "Public School Teacher", 68000, 12000, 32000, 8000, 11000, 31),
    (27, "Andrew Jackson", 48, "Small Business Owner", 98000, 32000, 280000, 65000, 29000, 17),
    (28, "Zachary Taylor", 47, "Fire Chief", 98000, 26000, 245000, 35000, 23000, 18),
    (29, "Millard Fillmore", 53, "Physician", 240000, 50000, 620000, 110000, 85000, 12),
    (30, "John Tyler", 70, "Retired", 0, 39000, 720000, 98000, 12000, 0),
]


def main() -> None:
    # IF NOT EXISTS preserves the table, while INSERT OR IGNORE makes reruns
    # safe for already-seeded client IDs.
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS client_profiles (
                client_id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                age INTEGER NOT NULL CHECK (age BETWEEN 20 AND 85),
                job TEXT NOT NULL,
                salary INTEGER NOT NULL CHECK (salary >= 0),
                emergency_fund INTEGER NOT NULL CHECK (emergency_fund >= 0),
                retirement_401k INTEGER NOT NULL CHECK (retirement_401k >= 0),
                investment INTEGER NOT NULL CHECK (investment >= 0),
                total_debt INTEGER NOT NULL CHECK (total_debt >= 0),
                years_until_retirement INTEGER NOT NULL CHECK (years_until_retirement >= 0)
            )
            """
        )
        connection.executemany(
            """
            INSERT OR IGNORE INTO client_profiles (
                client_id, name, age, job, salary, emergency_fund,
                retirement_401k, investment, total_debt, years_until_retirement
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            CLIENTS,
        )

    print(f"Seeded client profiles in {DATABASE_PATH}")


if __name__ == "__main__":
    main()
