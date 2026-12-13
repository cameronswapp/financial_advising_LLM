import sqlite3

from src import create_client_database, view_client_database


def test_database_seed_is_idempotent_and_has_expected_records(tmp_path, monkeypatch, capsys):
    database = tmp_path / "clients.db"
    monkeypatch.setattr(create_client_database, "DATABASE_PATH", database)

    create_client_database.main()
    create_client_database.main()

    with sqlite3.connect(database) as connection:
        rows = connection.execute(
            "SELECT client_id, name, age FROM client_profiles ORDER BY client_id"
        ).fetchall()
    assert len(rows) == len(create_client_database.CLIENTS)
    assert rows[0] == (1, "Michael Scott", 44)
    assert rows[-1] == (30, "John Tyler", 70)
    assert "Seeded client profiles" in capsys.readouterr().out


def test_database_constraints_reject_out_of_bounds_age(tmp_path, monkeypatch):
    database = tmp_path / "clients.db"
    monkeypatch.setattr(create_client_database, "DATABASE_PATH", database)
    create_client_database.main()

    with sqlite3.connect(database) as connection:
        try:
            connection.execute(
                "INSERT INTO client_profiles VALUES (99, 'Invalid', 19, 'Test', 0, 0, 0, 0, 0, 0)"
            )
        except sqlite3.IntegrityError:
            pass
        else:
            raise AssertionError("database accepted an out-of-bounds age")


def test_view_database_prints_header_and_rows(tmp_path, monkeypatch, capsys):
    database = tmp_path / "clients.db"
    monkeypatch.setattr(create_client_database, "DATABASE_PATH", database)
    create_client_database.main()
    monkeypatch.setattr(view_client_database, "DATABASE_PATH", database)

    view_client_database.main()
    output = capsys.readouterr().out
    assert "client_id | name | age" in output
    assert "1 | Michael Scott | 44" in output
    assert "30 | John Tyler | 70" in output
