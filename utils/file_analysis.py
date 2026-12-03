import json
from pathlib import Path

ANALYSIS_CACHE_DIR = Path("data/analysis_cache")
MARKDOWN_DIR = Path("data/markdown")


def parse_company_year(pdf_file: Path) -> tuple[str, str]:
    """Parse company and year from a PDF filename."""
    stem = Path(pdf_file).stem
    parts = stem.split("_")

    if parts and parts[0].isdigit() and len(parts) >= 2:
        year = parts[0]
        company = " ".join(parts[1:]).strip()
    elif len(parts) >= 2 and parts[-1].isdigit():
        year = parts[-1]
        company = " ".join(parts[:-1]).strip()
    elif len(parts) >= 2:
        company = parts[0]
        year = parts[1]
    else:
        company = stem
        year = ""

    return company, year


def _normalize_text_list(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, list):
        items = [str(item).strip() for item in value if item is not None and str(item).strip()]
        return "\n".join(items) or None
    return str(value)


def _read_metric(metrics: dict, display_name: str, field_name: str):
    value = metrics.get(display_name)
    if value is None:
        value = metrics.get(field_name)
    return value


def save_file_analysis(
    filename: str,
    company: str,
    year: str | int | None,
    metrics: dict,
) -> dict:
    """Persist extracted file analysis to data/analysis_cache/<stem>.json."""
    ANALYSIS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(filename).stem
    cache_path = ANALYSIS_CACHE_DIR / f"{stem}.json"

    record = {
        "company": company,
        "year": str(year) if year is not None else "",
        "source_file": Path(filename).name,
        "revenue": _read_metric(metrics, "Revenue", "revenue"),
        "net_income": _read_metric(metrics, "Net Income", "net_income"),
        "operating_income": _read_metric(metrics, "Operating Income", "operating_income"),
        "cash_flow": _read_metric(metrics, "Cash Flow from Operating Activities", "cash_flow"),
        "total_assets": _read_metric(metrics, "Total Assets", "total_assets"),
        "total_liabilities": _read_metric(metrics, "Total Liabilities", "total_liabilities"),
        "risk_factors": _normalize_text_list(_read_metric(metrics, "Top Risk Factors", "risk_factors")),
        "growth_drivers": _normalize_text_list(_read_metric(metrics, "Top Growth Drivers", "growth_drivers")),
    }

    cache_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def load_analysis_for_cloudinary_files(cloudinary_files: list[dict]) -> list[dict]:
    """
    Load analyzed KPIs for each Cloudinary PDF from the file cache or local Markdown.
    Does not query PostgreSQL.
    """
    records: list[dict] = []
    seen_keys: set[tuple[str, str]] = set()

    for file_info in cloudinary_files:
        filename = file_info.get("name", "")
        if not filename:
            continue

        stem = Path(filename).stem
        cache_path = ANALYSIS_CACHE_DIR / f"{stem}.json"

        record: dict | None = None
        if cache_path.is_file():
            try:
                record = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"Failed to read analysis cache {cache_path}: {exc}")

        if record is None:
            company, year = parse_company_year(Path(filename))
            md_path = MARKDOWN_DIR / f"{stem}.md"
            if md_path.is_file():
                try:
                    from rag.kpi_extractor_rag import extract_financial_metrics_from_markdown

                    year_int = int(year) if year.isdigit() else None
                    extracted = extract_financial_metrics_from_markdown(
                        company=company,
                        year=year_int,
                    )
                    if any(v is not None for v in extracted.values()):
                        record = save_file_analysis(
                            filename=filename,
                            company=company,
                            year=year,
                            metrics=extracted,
                        )
                except Exception as exc:
                    print(f"Deterministic markdown analysis failed for {filename}: {exc}")

        if record is not None:
            key = ((record.get("company") or "").strip().lower(), str(record.get("year") or ""))
            if key not in seen_keys:
                seen_keys.add(key)
                records.append(record)

    records.sort(key=lambda r: (r.get("company") or "").lower())
    return records


def get_cached_analysis(company: str, year: int | None = None) -> dict | None:
    """Find cached file analysis matching a company (and optional year)."""
    if not ANALYSIS_CACHE_DIR.is_dir():
        return None

    target_company = company.strip().lower()
    target_year = str(year) if year is not None else None

    for cache_file in sorted(ANALYSIS_CACHE_DIR.glob("*.json")):
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            continue

        c_name = (data.get("company") or "").strip().lower()
        c_year = str(data.get("year") or "")
        company_match = (
            c_name == target_company
            or target_company in c_name
            or c_name in target_company
        )
        if not company_match:
            continue
        if target_year is not None and c_year and c_year != target_year:
            continue
        return data

    return None
