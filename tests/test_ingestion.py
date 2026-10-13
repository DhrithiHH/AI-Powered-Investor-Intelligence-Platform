
from io import BytesIO
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import app
from routes import ingestion as ingestion_module


client = TestClient(app)


def test_upload_rejects_non_pdf():
    response = client.post(
        "/api/upload",
        files={
            "file": (
                "report.txt",
                BytesIO(b"not a PDF"),
                "text/plain",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only PDF files are supported."


@patch.object(ingestion_module, "ingest_document")
@patch.object(ingestion_module, "ChromaVectorStore")
@patch.object(ingestion_module, "get_embeddings")
def test_upload_pdf_success(
    embeddings_mock,
    vector_store_mock,
    ingest_mock,
    tmp_path,
):
    # Keep test uploads isolated from real project data.
    ingestion_module.UPLOAD_DIR = tmp_path

    embeddings_mock.return_value = object()
    vector_store_mock.return_value = object()

    response = client.post(
        "/api/upload",
        files={
            "file": (
                "2024_Tesla.pdf",
                BytesIO(b"%PDF-1.4 fake test content"),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 200
    assert response.json()["file_name"] == "2024_Tesla.pdf"
    assert response.json()["message"] == (
        "Document uploaded and ingested successfully."
    )

    # Confirm the uploaded file was written to the temporary directory.
    assert (tmp_path / "2024_Tesla.pdf").exists()
    ingest_mock.assert_called_once()


@patch.object(ingestion_module, "ingest_document")
@patch.object(ingestion_module, "ChromaVectorStore")
@patch.object(ingestion_module, "get_embeddings")
def test_upload_returns_500_when_ingestion_fails(
    embeddings_mock,
    vector_store_mock,
    ingest_mock,
    tmp_path,
):
    # Keep test uploads isolated from real project data.
    ingestion_module.UPLOAD_DIR = tmp_path

    embeddings_mock.return_value = object()
    vector_store_mock.return_value = object()
    ingest_mock.side_effect = RuntimeError(
        "Simulated ingestion failure"
    )

    response = client.post(
        "/api/upload",
        files={
            "file": (
                "2024_Tesla.pdf",
                BytesIO(b"%PDF-1.4 fake test content"),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Document ingestion failed due to an internal server error."
    )
    assert "Simulated ingestion failure" not in response.json()["detail"]
    ingest_mock.assert_called_once()


def test_parse_company_year_from_filename():
    from pathlib import Path

    from ingestion.ingest_documents import parse_company_year

    assert parse_company_year(Path("2024_Tesla.pdf")) == (
        "Tesla",
        "2024",
    )

    assert parse_company_year(Path("2024_AnnualReport_Apple.pdf")) == (
        "Apple",
        "2024",
    )

    assert parse_company_year(Path("Microsoft_2024.pdf")) == (
        "Microsoft",
        "2024",
    )

def test_amazon_2024_official_report_financial_metrics():
    from rag.kpi_extractor_rag import (
        extract_financial_metrics_from_markdown,
    )

    metrics = extract_financial_metrics_from_markdown("Amazon", 2024)

    assert metrics["Revenue"] == "637959"
    assert metrics["Net Income"] == "59248"
    assert metrics["Operating Income"] == "68593"
    assert metrics["Cash Flow from Operating Activities"] == "115877"
    assert metrics["Total Assets"] == "624894"
    assert metrics["Total Liabilities"] == "338924"
    
    
    
def test_generic_extractor_does_not_use_wrong_year(tmp_path, monkeypatch):
    from rag import kpi_extractor_rag as extractor

    report = tmp_path / "GenericTest_2024.md"
    report.write_text(
        "# Consolidated Statements of Operations\n\n"
        "| Metric | 2022 | 2023 |\n"
        "|---|---:|---:|\n"
        "| Revenue | 80 | 100 |\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(extractor, "MARKDOWN_DIR", tmp_path)

    metrics = extractor.extract_financial_metrics_from_markdown(
        "GenericTest", 2024
    )

    assert metrics["Revenue"] is None
    
    
def test_generic_extractor_supports_unseen_company(tmp_path, monkeypatch):
    from rag import kpi_extractor_rag as extractor

    report = tmp_path / "GenericTest_2024.md"
    report.write_text(
        "# Consolidated Statements of Operations\n\n"
        "| Metric | 2023 | 2024 |\n"
        "|---|---:|---:|\n"
        "| Revenue | 100 | 200 |\n"
        "| Net Income | 10 | 25 |\n"
        "| Operating Income | 15 | 30 |\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(extractor, "MARKDOWN_DIR", tmp_path)

    metrics = extractor.extract_financial_metrics_from_markdown(
        "GenericTest", 2024
    )

    assert metrics["Revenue"] == "200"
    assert metrics["Net Income"] == "25"
    assert metrics["Operating Income"] == "30"
    assert metrics["Cash Flow from Operating Activities"] is None
    assert metrics["Total Assets"] is None
    assert metrics["Total Liabilities"] is None
    
    


def test_generic_extractor_handles_negative_and_missing_values(
    tmp_path, monkeypatch
):
    import rag.kpi_extractor_rag as extractor

    monkeypatch.setattr(extractor, "MARKDOWN_DIR", tmp_path)

    report = tmp_path / "GenericTest_2024.md"
    report.write_text(
        """
# GenericTest 2024 Annual Report

## Consolidated Statements of Operations

| Metric | 2024 |
|---|---:|
| Revenue | 1,000 |
| Net Income | (125) |
| Operating Income | — |
""",
        encoding="utf-8",
    )

    result = extractor.extract_financial_metrics_from_markdown(
        "GenericTest", 2024
    )

    assert result["Revenue"] == "1000"
    assert result["Net Income"] == "-125"
    assert result["Operating Income"] is None
    assert result["Cash Flow from Operating Activities"] is None
    assert result["Total Assets"] is None
    assert result["Total Liabilities"] is None




def test_generic_extractor_does_not_reuse_year_header_between_tables(
    tmp_path, monkeypatch
):
    import rag.kpi_extractor_rag as extractor

    monkeypatch.setattr(extractor, "MARKDOWN_DIR", tmp_path)

    report = tmp_path / "GenericTest_2024.md"
    report.write_text(
        """
# GenericTest 2024 Annual Report

## Consolidated Statements of Operations

| Metric | 2023 | 2024 |
|---|---:|---:|
| Revenue | 100 | 200 |

| Metric | 2022 | 2023 |
|---|---:|---:|
| Net Income | 10 | 20 |
""",
        encoding="utf-8",
    )

    result = extractor.extract_financial_metrics_from_markdown(
        "GenericTest", 2024
    )

    assert result["Revenue"] == "200"
    assert result["Net Income"] is None



def test_upload_does_not_overwrite_existing_file(tmp_path):
    ingestion_module.UPLOAD_DIR = tmp_path

    existing_file = tmp_path / "2024_Tesla.pdf"
    original_content = b"original report content"
    existing_file.write_bytes(original_content)

    response = client.post(
        "/api/upload",
        files={
            "file": (
                "2024_Tesla.pdf",
                BytesIO(b"%PDF-1.4 replacement content"),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 409
    assert existing_file.read_bytes() == original_content





@patch.object(ingestion_module, "ingest_document")
@patch.object(ingestion_module, "ChromaVectorStore")
@patch.object(ingestion_module, "get_embeddings")
def test_upload_removes_new_file_when_ingestion_fails(
    embeddings_mock,
    vector_store_mock,
    ingest_mock,
    tmp_path,
):
    ingestion_module.UPLOAD_DIR = tmp_path
    embeddings_mock.return_value = object()
    vector_store_mock.return_value = object()
    ingest_mock.side_effect = RuntimeError("Simulated ingestion failure")

    response = client.post(
        "/api/upload",
        files={
            "file": (
                "2024_Tesla.pdf",
                BytesIO(b"%PDF-1.4 fake test content"),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 500
    assert not (tmp_path / "2024_Tesla.pdf").exists()
