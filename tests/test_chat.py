
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app import app
from routes import chat as chat_module


client = TestClient(app)


def make_metrics(company="Tesla", year="2024"):
    return {
        "company": company,
        "year": year,
        "revenue": "$97,690 million",
        "net_income": "$7,153 million",
        "operating_income": "$7,076 million",
        "cash_flow": "$14,923 million",
        "total_assets": "$122,070 million",
        "total_liabilities": "$48,390 million",
        "risk_factors": "Production delays and component constraints",
        "growth_drivers": "Energy generation and storage",
    }


def mock_retrieval():
    document = MagicMock()
    document.page_content = (
        "Tesla 2024 report: production delays and component constraints."
    )

    retriever = MagicMock()
    retriever.invoke.return_value = [document]

    vector_store = MagicMock()
    vector_store.get_retriever.return_value = retriever

    return vector_store


def mock_llm(answer="Tesla revenue was $97,690 million."):
    response = MagicMock()
    response.choices[0].message.content = answer

    client_mock = MagicMock()
    client_mock.chat.completions.create.return_value = response

    return client_mock


@patch.object(chat_module, "get_openrouter_client")
@patch.object(chat_module, "ChromaVectorStore")
@patch.object(chat_module, "get_stored_metrics")
@patch.object(chat_module, "get_engine")
def test_chat_returns_tesla_metrics(
    engine_mock,
    metrics_mock,
    vector_store_mock,
    llm_mock,
):
    engine = MagicMock()
    connection = MagicMock()
    engine.connect.return_value.__enter__.return_value = connection

    # The company lookup performed by the route.
    connection.execute.return_value.fetchall.return_value = [
        ("Apple",),
        ("Microsoft",),
        ("Tesla",),
    ]
    engine_mock.return_value = engine

    metrics_mock.return_value = make_metrics()
    vector_store_mock.return_value = mock_retrieval()
    llm_mock.return_value = mock_llm()

    response = client.post(
        "/api/chat",
        json={
            "question": (
                "What were Tesla's revenue and net income in 2024?"
            ),
            "company": "Tesla",
            "year": 2024,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["company"] == "Tesla"
    assert body["year"] == 2024
    assert body["metrics_found"] is True
    assert body["report_passages_found"] == 1

    metrics_mock.assert_called_once_with("Tesla", 2024)


def test_chat_rejects_empty_question():
    response = client.post(
        "/api/chat",
        json={"question": "   ", "company": "Tesla", "year": 2024},
    )

    # Pydantic accepts whitespace, then the route rejects it.
    assert response.status_code == 400


def test_chat_requires_company_when_not_identifiable():
    response = client.post(
        "/api/chat",
        json={"question": "Summarize the latest financial performance."},
    )

    assert response.status_code == 200
    assert "specify one company" in response.json()["answer"].lower()


def test_identify_company_from_question():
    assert chat_module.identify_company(
        "What was Tesla revenue in 2024?",
        ["Apple", "Microsoft", "Tesla"],
    ) == "Tesla"


def test_identify_company_avoids_ambiguous_questions():
    assert chat_module.identify_company(
        "Compare Tesla and Apple in 2024.",
        ["Apple", "Microsoft", "Tesla"],
    ) is None


def test_identify_year_from_question():
    assert chat_module.identify_year(
        "What was Tesla revenue in 2024?"
    ) == 2024


@patch.object(chat_module, "get_openrouter_client")
@patch.object(chat_module, "ChromaVectorStore")
@patch.object(chat_module, "get_stored_metrics")
@patch.object(chat_module, "get_engine")
def test_chat_returns_graceful_message_when_no_data_exists(
    engine_mock,
    metrics_mock,
    vector_store_mock,
    llm_mock,
):
    engine = MagicMock()
    connection = MagicMock()
    engine.connect.return_value.__enter__.return_value = connection
    connection.execute.return_value.fetchall.return_value = [
        ("Apple",),
        ("Microsoft",),
        ("Tesla",),
    ]
    engine_mock.return_value = engine

    metrics_mock.return_value = None

    retriever = MagicMock()
    retriever.invoke.return_value = []
    vector_store = MagicMock()
    vector_store.get_retriever.return_value = retriever
    vector_store_mock.return_value = vector_store

    response = client.post(
        "/api/chat",
        json={
            "question": "What were Tesla's financial results in 2020?",
            "company": "Tesla",
            "year": 2020,
        },
    )

    assert response.status_code == 200
    assert "no stored metrics" in response.json()["answer"].lower() or (
        "no stored metrics or relevant report passages"
        in response.json()["answer"].lower()
    )
    llm_mock.assert_not_called()


@patch.object(chat_module, "get_openrouter_client")
@patch.object(chat_module, "ChromaVectorStore")
@patch.object(chat_module, "get_stored_metrics")
@patch.object(chat_module, "get_engine")
def test_chat_uses_metrics_when_no_report_passages_exist(
    engine_mock,
    metrics_mock,
    vector_store_mock,
    llm_mock,
):
    engine = MagicMock()
    connection = MagicMock()
    engine.connect.return_value.__enter__.return_value = connection
    connection.execute.return_value.fetchall.return_value = [
        ("Apple",),
        ("Microsoft",),
        ("Tesla",),
    ]
    engine_mock.return_value = engine

    metrics_mock.return_value = make_metrics()

    retriever = MagicMock()
    retriever.invoke.return_value = []
    vector_store = MagicMock()
    vector_store.get_retriever.return_value = retriever
    vector_store_mock.return_value = vector_store

    llm_mock.return_value = mock_llm(
        "Tesla revenue was $97,690 million."
    )

    response = client.post(
        "/api/chat",
        json={
            "question": "What was Tesla's revenue in 2024?",
            "company": "Tesla",
            "year": 2024,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["metrics_found"] is True
    assert body["report_passages_found"] == 0
    llm_mock.return_value.chat.completions.create.assert_called_once()


@patch.object(chat_module, "get_openrouter_client")
@patch.object(chat_module, "ChromaVectorStore")
@patch.object(chat_module, "get_stored_metrics")
@patch.object(chat_module, "get_engine")
def test_chat_handles_openrouter_failure(
    engine_mock,
    metrics_mock,
    vector_store_mock,
    llm_mock,
):
    engine = MagicMock()
    connection = MagicMock()
    engine.connect.return_value.__enter__.return_value = connection
    connection.execute.return_value.fetchall.return_value = [
        ("Apple",),
        ("Microsoft",),
        ("Tesla",),
    ]
    engine_mock.return_value = engine

    metrics_mock.return_value = make_metrics()
    vector_store_mock.return_value = mock_retrieval()

    llm_mock.return_value.chat.completions.create.side_effect = (
        RuntimeError("Simulated OpenRouter failure")
    )

    response = client.post(
        "/api/chat",
        json={
            "question": "What was Tesla's revenue in 2024?",
            "company": "Tesla",
            "year": 2024,
        },
    )

    assert response.status_code == 500
    # assert "Simulated OpenRouter failure" in response.json()["detail"]
    assert response.json()["detail"] == (
        "Chat request failed due to an internal server error."
    )
    assert "Simulated OpenRouter failure" not in response.json()["detail"]