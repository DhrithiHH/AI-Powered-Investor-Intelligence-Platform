
from pathlib import Path

from ingestion.pdf_to_markdown import PDFToMarkdownConverter
from ingestion.semantic_chunker import chunk_markdown, get_embeddings
from vectorstore.chroma_store import ChromaVectorStore
from rag.kpi_extractor_rag import extract_financial_metrics
from database.save_metrics import save_metrics


def parse_company_year(pdf_file: Path) -> tuple[str, str]:
    """Parse company and year from a PDF filename.

    Supports names like:
    - 2024_Apple.pdf
    - 2024_AnnualReport_Apple.pdf
    """
    stem = pdf_file.stem
    parts = stem.split("_")

    if parts and parts[0].isdigit():
        year = parts[0]
        company = parts[-1]
    elif len(parts) >= 2:
        company = parts[0]
        year = parts[1]
    else:
        company = stem
        year = ""

    return company, year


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

    # Step 5: Persist extracted financial metrics in PostgreSQL.
    if metrics:
        try:
            save_metrics(
                company=company,
                year=int(year) if year.isdigit() else None,
                metrics=metrics,
            )
            print(f"Saved financial metrics for {company} ({year}).")
        except Exception as db_err:
            print(f"Warning: Failed to save metrics to database: {db_err}")
            # If the database write fails, we log it and continue rather than crashing the upload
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
