"""Tests for database schema consistency and upsert behavior.

These tests use a disposable SQLite in-memory database to verify
that the DDL and upsert logic are consistent, without touching the
project's PostgreSQL instance.

SQLite supports ON CONFLICT with a UNIQUE constraint, which is
sufficient to confirm the schema/query alignment.
"""

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError


def _create_fresh_schema(engine):
    """Reproduce the financial_metrics DDL in the test database."""
    with engine.begin() as connection:
        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS financial_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                company VARCHAR(100),
                year VARCHAR(10),
                revenue TEXT,
                net_income TEXT,
                operating_income TEXT,
                cash_flow TEXT,
                total_assets TEXT,
                total_liabilities TEXT,
                risk_factors TEXT,
                growth_drivers TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                CONSTRAINT uq_financial_metrics_company_year
                    UNIQUE (company, year)
            )
        """))


def _upsert(engine, company, year, **fields):
    """Execute the same upsert pattern used by save_metrics.py."""
    # SQLite uses ON CONFLICT ... DO UPDATE with the same syntax
    # as PostgreSQL for named constraints.
    query = """
    INSERT INTO financial_metrics (
        company, year,
        revenue, net_income, operating_income,
        cash_flow, total_assets, total_liabilities,
        risk_factors, growth_drivers
    )
    VALUES (
        :company, :year,
        :revenue, :net_income, :operating_income,
        :cash_flow, :total_assets, :total_liabilities,
        :risk_factors, :growth_drivers
    )
    ON CONFLICT (company, year)
    DO UPDATE SET
        revenue = COALESCE(EXCLUDED.revenue, financial_metrics.revenue),
        net_income = COALESCE(EXCLUDED.net_income, financial_metrics.net_income),
        operating_income = COALESCE(EXCLUDED.operating_income, financial_metrics.operating_income),
        cash_flow = COALESCE(EXCLUDED.cash_flow, financial_metrics.cash_flow),
        total_assets = COALESCE(EXCLUDED.total_assets, financial_metrics.total_assets),
        total_liabilities = COALESCE(EXCLUDED.total_liabilities, financial_metrics.total_liabilities),
        risk_factors = COALESCE(EXCLUDED.risk_factors, financial_metrics.risk_factors),
        growth_drivers = COALESCE(EXCLUDED.growth_drivers, financial_metrics.growth_drivers)
    """

    params = {
        "company": company,
        "year": str(year),
        "revenue": fields.get("revenue"),
        "net_income": fields.get("net_income"),
        "operating_income": fields.get("operating_income"),
        "cash_flow": fields.get("cash_flow"),
        "total_assets": fields.get("total_assets"),
        "total_liabilities": fields.get("total_liabilities"),
        "risk_factors": fields.get("risk_factors"),
        "growth_drivers": fields.get("growth_drivers"),
    }

    with engine.begin() as connection:
        connection.execute(text(query), params)


def _count_rows(engine, company, year):
    """Return the number of rows matching (company, year)."""
    with engine.connect() as connection:
        result = connection.execute(
            text(
                "SELECT COUNT(*) FROM financial_metrics "
                "WHERE company = :company AND year = :year"
            ),
            {"company": company, "year": str(year)},
        )
        return result.scalar()


def _get_row(engine, company, year):
    """Return the single row for (company, year) as a dict."""
    with engine.connect() as connection:
        result = connection.execute(
            text(
                "SELECT * FROM financial_metrics "
                "WHERE company = :company AND year = :year"
            ),
            {"company": company, "year": str(year)},
        )
        row = result.mappings().first()
        return dict(row) if row else None


@pytest.fixture
def db_engine():
    """Create a disposable in-memory SQLite database with the schema."""
    engine = create_engine("sqlite:///:memory:")
    _create_fresh_schema(engine)
    return engine


# def test_fresh_schema_has_unique_constraint(db_engine):
#     """The DDL must create a UNIQUE constraint on (company, year)."""
#     with db_engine.connect() as connection:
#         # SQLite creates autoindex entries for UNIQUE constraints.
#         result = connection.execute(text(
#             "SELECT name FROM sqlite_master "
#             "WHERE type = 'index' AND tbl_name = 'financial_metrics'"
#         ))
#         index_names = [row[0] for row in result if row[0]]

#     # SQLite names the autoindex 'sqlite_autoindex_<table>_<n>' rather
#     # than using the named CONSTRAINT identifier.  Verify that at least
#     # one unique index exists on the table.
#     assert len(index_names) >= 1, (
#         "Expected at least one unique index on financial_metrics, "
#         f"found: {index_names}"
#     )

def test_fresh_schema_has_unique_constraint(db_engine):
    """The DDL must create a UNIQUE constraint on (company, year)."""
    with db_engine.connect() as connection:
        indexes = connection.execute(
            text("PRAGMA index_list('financial_metrics')")
        ).fetchall()

        unique_indexes = [
            row[1] for row in indexes if row[2] == 1
        ]

        assert unique_indexes, "Expected a unique index on financial_metrics"

        matching_index_found = False

        for index_name in unique_indexes:
            columns = connection.execute(
                text(f'PRAGMA index_info("{index_name}")')
            ).fetchall()

            column_names = [row[2] for row in columns]

            if column_names == ["company", "year"]:
                matching_index_found = True
                break

        assert matching_index_found, (
            "Expected a unique index covering exactly "
            "(company, year)"
        )


def test_insert_new_record(db_engine):
    """Inserting a new (company, year) creates exactly one row."""
    _upsert(db_engine, "TestCo", 2024, revenue="1000", net_income="200")

    assert _count_rows(db_engine, "TestCo", 2024) == 1

    row = _get_row(db_engine, "TestCo", 2024)
    assert row["revenue"] == "1000"
    assert row["net_income"] == "200"


def test_upsert_updates_existing_record(db_engine):
    """Re-inserting the same (company, year) updates, not duplicates."""
    _upsert(db_engine, "TestCo", 2024, revenue="1000", net_income="200")
    _upsert(db_engine, "TestCo", 2024, revenue="1500", net_income="300")

    # Must still be exactly one row.
    assert _count_rows(db_engine, "TestCo", 2024) == 1

    row = _get_row(db_engine, "TestCo", 2024)
    assert row["revenue"] == "1500"
    assert row["net_income"] == "300"


def test_upsert_preserves_existing_values_when_new_is_null(db_engine):
    """COALESCE keeps the original value when the new one is NULL."""
    _upsert(
        db_engine, "TestCo", 2024,
        revenue="1000",
        net_income="200",
        total_assets="5000",
    )

    # Second upsert omits net_income and total_assets (NULL).
    _upsert(
        db_engine, "TestCo", 2024,
        revenue="1500",
    )

    assert _count_rows(db_engine, "TestCo", 2024) == 1

    row = _get_row(db_engine, "TestCo", 2024)
    assert row["revenue"] == "1500"       # Updated
    assert row["net_income"] == "200"     # Preserved (COALESCE)
    assert row["total_assets"] == "5000"  # Preserved (COALESCE)


def test_different_company_year_pairs_are_independent(db_engine):
    """Different (company, year) pairs create separate rows."""
    _upsert(db_engine, "Alpha", 2023, revenue="100")
    _upsert(db_engine, "Alpha", 2024, revenue="200")
    _upsert(db_engine, "Beta", 2024, revenue="300")

    assert _count_rows(db_engine, "Alpha", 2023) == 1
    assert _count_rows(db_engine, "Alpha", 2024) == 1
    assert _count_rows(db_engine, "Beta", 2024) == 1

    assert _get_row(db_engine, "Alpha", 2023)["revenue"] == "100"
    assert _get_row(db_engine, "Alpha", 2024)["revenue"] == "200"
    assert _get_row(db_engine, "Beta", 2024)["revenue"] == "300"


def test_duplicate_insert_rejected_by_constraint(db_engine):
    """A raw INSERT (not upsert) of the same (company, year) must fail."""
    with db_engine.begin() as connection:
        connection.execute(text(
            "INSERT INTO financial_metrics (company, year, revenue) "
            "VALUES ('TestCo', '2024', '1000')"
        ))

    with pytest.raises(IntegrityError):
        with db_engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO financial_metrics (company, year, revenue) "
                "VALUES ('TestCo', '2024', '2000')"
            ))
