
"""Integration checks for the real PostgreSQL schema migration."""

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

import database.create_table as schema_module
from database.postgres_sql import get_engine


TEST_DATABASE = "investor_intelligence_test"
CONSTRAINT = "uq_financial_metrics_company_year"


def main():
    # Confirm every operation targets only the isolated test database.
    engine = get_engine(database=TEST_DATABASE)
    original_get_engine = schema_module.get_engine

    try:
        # Make the actual application function use our test database.
        schema_module.get_engine = lambda: engine

        # Simulate an existing table without the unique constraint.
        # This is destructive only to the test database's table.
        with engine.begin() as connection:
            connection.execute(
                text("DROP TABLE IF EXISTS financial_metrics CASCADE")
            )
            connection.execute(text("""
                CREATE TABLE financial_metrics (
                    id SERIAL PRIMARY KEY,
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
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """))

        # Exercise the actual application migration function.
        schema_module.create_tables()
        print("PASS: Actual create_tables() migration executed.")

        # Verify the named UNIQUE constraint and its columns.
        with engine.connect() as connection:
            constraint = connection.execute(text("""
                SELECT
                    c.contype,
                    array_agg(a.attname ORDER BY k.ordinality) AS columns
                FROM pg_constraint AS c
                JOIN unnest(c.conkey) WITH ORDINALITY AS k(attnum, ordinality)
                    ON TRUE
                JOIN pg_attribute AS a
                    ON a.attrelid = c.conrelid
                   AND a.attnum = k.attnum
                WHERE c.conrelid = 'public.financial_metrics'::regclass
                  AND c.conname = :constraint_name
                GROUP BY c.contype
            """), {"constraint_name": CONSTRAINT}).first()

        assert constraint is not None, "Unique constraint was not created."
        assert constraint.contype == "u", "Constraint is not UNIQUE."
        assert list(constraint.columns) == ["company", "year"], (
            f"Unexpected constraint columns: {constraint.columns}"
        )
        print("PASS: UNIQUE constraint covers (company, year).")

        # Confirm duplicate pairs are rejected by PostgreSQL.
        with engine.begin() as connection:
            connection.execute(text("""
                INSERT INTO financial_metrics (company, year, revenue)
                VALUES ('IntegrationTestCo', '2099', '100')
            """))

        try:
            with engine.begin() as connection:
                connection.execute(text("""
                    INSERT INTO financial_metrics (company, year, revenue)
                    VALUES ('IntegrationTestCo', '2099', '200')
                """))
        except IntegrityError:
            print("PASS: Duplicate company/year pair was rejected.")
        else:
            raise AssertionError("Duplicate company/year pair was accepted.")

        # Verify idempotency: a second migration run should succeed.
        schema_module.create_tables()
        print("PASS: Re-running create_tables() succeeds.")

    finally:
        schema_module.get_engine = original_get_engine
        engine.dispose()


if __name__ == "__main__":
    main()