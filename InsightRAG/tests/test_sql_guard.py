import pytest

from insightrag.sql_guard import UnsafeSQLError, validate_select 


@pytest.mark.parametrize("sql", [
    "SELECT * FROM sales",
    "  with x as (select 1 as a) select a from x;",
    "SELECT REPLACE(store_name, 'a', 'b') FROM stores",
    "SELECT * FROM returns WHERE reason = 'Delete me; drop table'",
    "-- comment\nSELECT 1",
])
def test_allows_read_only(sql):
    assert validate_select(sql)


@pytest.mark.parametrize("sql", [
    "DELETE FROM sales",
    "DROP TABLE sales",
    "SELECT 1; DROP TABLE sales",
    "UPDATE stores SET size_sqft = 0",
    "WITH x AS (DELETE FROM sales RETURNING *) SELECT * FROM x",
    "PRAGMA table_info(sales)",
    "",
])
def test_blocks_writes(sql):
    with pytest.raises(UnsafeSQLError):
        validate_select(sql)


def test_database_is_read_only_even_if_guard_is_bypassed(analyst_factory):
    import sqlalchemy as sa

    kb = analyst_factory().kb
    with kb.engine.connect() as conn:
        conn.exec_driver_sql("PRAGMA query_only = ON")
        with pytest.raises(sa.exc.OperationalError):
            conn.execute(sa.text("DELETE FROM sales"))
        conn.exec_driver_sql("PRAGMA query_only = OFF")
