
from pathlib import Path

from pydantic import BaseModel, Field

from ingestion.pdf_to_markdown import PDFToMarkdownConverter
from ingestion.semantic_chunker import chunk_markdown, get_embeddings
from llm.gemini_client import get_structured_completion
from vectorstore.chroma_store import ChromaVectorStore
from rag.kpi_extractor_rag import extract_financial_metrics
from database.save_metrics import save_metrics


class DocumentMetadata(BaseModel):
    """Company name and fiscal year detected from the opening pages of a report."""

    company_name: str | None = Field(
        None,
        description="Official company name (e.g. 'Apple Inc.', 'Tesla', 'Johnson & Johnson').",
    )
    fiscal_year: str | None = Field(
        None,
        description="4-digit fiscal year of the report (e.g. '2024').",
    )


def parse_company_year(pdf_file: Path) -> tuple[str, str]:
    """Parse company and year from a PDF filename.

    Supports names like:
    - 2024_Apple.pdf
    - 2024_Johnson_and_Johnson.pdf
    - Apple_2024.pdf
    """
    stem = pdf_file.stem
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


def detect_company_year_from_markdown(
    markdown_file: str | Path,
    fallback_company: str,
    fallback_year: str,
) -> tuple[str, str]:
    """Detect company name and fiscal year from the opening pages of Markdown."""
    try:
        text = Path(markdown_file).read_text(encoding="utf-8", errors="ignore")
        excerpt = text[:4000].strip()
        if not excerpt:
            return fallback_company, fallback_year

        prompt = (
            "Identify the official company name and the 4-digit fiscal year "
            "from this financial report excerpt.\n\n"
            f"Excerpt:\n{excerpt}"
        )
        metadata = get_structured_completion(
            prompt=prompt,
            response_model=DocumentMetadata,
        )

        company = (metadata.company_name or "").strip() or fallback_company
        detected_year = (metadata.fiscal_year or "").strip()
        year = (
            fallback_year
            if fallback_year.isdigit()
            else (detected_year if detected_year.isdigit() else fallback_year)
        )
        return company, year
    except Exception as exc:
        print(f"Metadata detection fallback to filename ({exc})")
        return fallback_company, fallback_year


def ingest_document(
    pdf_path: str,
    embeddings,
    vector_store,
) -> None:
    """Convert a PDF, create semantic chunks, and store them locally."""

    pdf_file = Path(pdf_path)

    if not pdf_file.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_file}")

    company, year = parse_company_year(pdf_file)

    print(
        f"Ingesting {pdf_file.name} "
        f"as company={company!r}, year={year!r}"
    )

    # Step 1: Convert PDF to Markdown.
    converter = PDFToMarkdownConverter()

    markdown_file = converter.convert_pdf(
        pdf_path=str(pdf_file),
        output_dir="data/markdown",
    )

    # Refine company/year from the converted report content (fallback to filename).
    company, year = detect_company_year_from_markdown(
        markdown_file=markdown_file,
        fallback_company=company,
        fallback_year=year,
    )
    print(f"Resolved metadata: company={company!r}, year={year!r}")

    # Step 2: Split Markdown into semantic chunks using local embeddings.
    chunks = chunk_markdown(
        markdown_file=markdown_file,
        embeddings=embeddings,
    )

    print(f"Generated {len(chunks)} chunks for {pdf_file.name}")

    if not chunks:
        print(f"No chunks generated for {pdf_file.name}. Skipping.")
        return

    # Step 3: Persist chunks and their embeddings in local ChromaDB.
    vector_store.upload_chunks(
        chunks=chunks,
        embeddings=embeddings,
        company=company,
        year=year,
        source_file=pdf_file.name,
    )

    # Step 4: Retrieve the newly ingested content for KPI extraction.
    retriever = vector_store.get_retriever()

    metrics = extract_financial_metrics(
        retriever=retriever,
        company=company,
        year=int(year) if year.isdigit() else None,
    )

    # Step 5: Persist extracted financial metrics to local file analysis cache.
    if metrics:
        from utils.file_analysis import save_file_analysis
        save_file_analysis(
            filename=pdf_file.name,
            company=company,
            year=year,
            metrics=metrics,
        )
        print(f"Saved file analysis for {company} ({year}).")
    else:
        print(f"No financial metrics extracted for {company} ({year}).")


def ingest_directory(input_dir: str) -> None:
    """Ingest all PDF files in a directory using local components."""

    input_path = Path(input_dir)

    if not input_path.is_dir():
        raise FileNotFoundError(
            f"Input directory does not exist: {input_path.resolve()}"
        )

    # Load the local Hugging Face embedding model.
    embeddings = get_embeddings()

    # Initialize persistent local ChromaDB.
    vector_store = ChromaVectorStore()

    pdf_files = sorted(input_path.glob("*.pdf"))

    print(f"Found {len(pdf_files)} PDF(s) in {input_path.resolve()}")

    if not pdf_files:
        print("No PDF files found. Nothing to ingest.")
        return

    for pdf_file in pdf_files:
        try:
            ingest_document(
                pdf_path=str(pdf_file),
                embeddings=embeddings,
                vector_store=vector_store,
            )
        except Exception as exc:
            print(f"Failed to ingest {pdf_file.name}: {exc}")
            raise


if __name__ == "__main__":
    ingest_directory("data/raw_pdfs")
