
from sqlalchemy import text

from database.postgres_sql import get_engine


def normalize_text_list(value) -> str | None:
    """Convert a string or list of strings into database text."""

    if value is None:
        return None

    if isinstance(value, str):
        return value.strip() or None

    if isinstance(value, list):
        items = [
            str(item).strip()
            for item in value
            if item is not None
        ]
        items = [item for item in items if item]

        return "\n".join(items) or None

    return str(value)


def get_metric(metrics: dict, display_name: str, field_name: str):
    """Read a metric using either its display name or field name."""

    value = metrics.get(display_name)

    if value is None:
        value = metrics.get(field_name)

    return value


def save_metrics(
    company: str,
    year: int,
    metrics: dict,
) -> None:
    """Save extracted financial metrics to PostgreSQL."""

    engine = get_engine()

    query = """

    INSERT INTO financial_metrics (
        company,
        year,
        revenue,
        net_income,
        operating_income,
        cash_flow,
        total_assets,
        total_liabilities,
        risk_factors,
        growth_drivers
    )
    VALUES (
        :company,
        :year,
        :revenue,
        :net_income,
        :operating_income,
        :cash_flow,
        :total_assets,
        :total_liabilities,
        :risk_factors,
        :growth_drivers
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
        "year": year,
        "revenue": get_metric(
            metrics, "Revenue", "revenue"
        ),
        "net_income": get_metric(
            metrics, "Net Income", "net_income"
        ),
        "operating_income": get_metric(
            metrics, "Operating Income", "operating_income"
        ),
        "cash_flow": get_metric(
            metrics,
            "Cash Flow from Operating Activities",
            "cash_flow",
        ),
        "total_assets": get_metric(
            metrics, "Total Assets", "total_assets"
        ),
        "total_liabilities": get_metric(
            metrics, "Total Liabilities", "total_liabilities"
        ),
        "risk_factors": normalize_text_list(
            get_metric(
                metrics, "Top Risk Factors", "risk_factors"
            )
        ),
        "growth_drivers": normalize_text_list(
            get_metric(
                metrics, "Top Growth Drivers", "growth_drivers"
            )
        ),
    }

    with engine.begin() as connection:
        connection.execute(text(query), params)

    print(f"Successfully saved metrics for {company} {year}")


if __name__ == "__main__":
    sample_metrics = {
        "Revenue": "$391,035",
        "Net Income": "$93,736",
        "Operating Income": "$123,216",
        "Cash Flow from Operating Activities": "$118,254",
        "Total Assets": "$364,980",
        "Total Liabilities": "$308,030",
        "Top Risk Factors": [
            "Macroeconomic conditions, inflation, interest rates, "
            "and currency fluctuations.",
            "High competition, aggressive pricing, and rapid "
            "technological changes.",
            "Dependence on limited suppliers for certain components.",
            "Foreign exchange rate exposure.",
            "Legal and regulatory challenges, including tax disputes.",
        ],
        "Top Growth Drivers": [
            "Growth in Services revenue.",
            "Higher Mac sales.",
            "Continued iPhone sales performance.",
            "Capital return program.",
        ],
    }

    save_metrics(
        company="Apple",
        year=2024,
        metrics=sample_metrics,
    )
