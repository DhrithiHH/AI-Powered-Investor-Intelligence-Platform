
from unittest.mock import MagicMock, patch

from vectorstore.chroma_store import Retriever


def test_retriever_filters_by_company_and_year():
    collection = MagicMock()
    collection.count.return_value = 3

    collection.query.return_value = {
        "documents": [[
            "Tesla 2024 revenue was 97 billion.",
        ]],
        "metadatas": [[{
            "company": "Tesla",
            "year": "2024",
            "source_file": "Tesla_2024.pdf",
        }]],
        "distances": [[0.1]],
    }

    retriever = Retriever(collection)

    with patch(
        "ingestion.semantic_chunker.get_embeddings"
    ) as embeddings_factory:
        embeddings_factory.return_value.embed_query.return_value = [0.1, 0.2]

        results = retriever.invoke(
            query="Tesla revenue",
            company="Tesla",
            year=2024,
            top_k=5,
        )

    assert len(results) == 1
    assert results[0].metadata["company"] == "Tesla"
    assert results[0].metadata["year"] == "2024"

    query_kwargs = collection.query.call_args.kwargs
    assert query_kwargs["where"] == {
        "$and": [
            {"company": "Tesla"},
            {"year": "2024"},
        ]
    }
