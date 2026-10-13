from sqlalchemy import text

from database.postgres_sql import get_engine, create_database


def create_tables() -> None:
    engine = get_engine()

    create_query = """
    CREATE TABLE IF NOT EXISTS financial_metrics (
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
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        CONSTRAINT uq_financial_metrics_company_year UNIQUE (company, year)
    );
    """

    # For existing databases where the table already exists without the
    # constraint, add it idempotently.  PostgreSQL does not support
    # IF NOT EXISTS for ADD CONSTRAINT, so check the catalog first.
    add_constraint_query = """
    DO $$
    BEGIN
        IF NOT EXISTS (
            SELECT 1
            FROM pg_constraint
            WHERE conrelid = 'financial_metrics'::regclass
              AND conname  = 'uq_financial_metrics_company_year'
        ) THEN
            ALTER TABLE financial_metrics
                ADD CONSTRAINT uq_financial_metrics_company_year
                UNIQUE (company, year);
        END IF;
    END
    $$;
    """

    with engine.begin() as connection:
        connection.execute(text(create_query))
        connection.execute(text(add_constraint_query))

    print("financial_metrics table ready.")


if __name__ == "__main__":
    create_database()
    create_tables()