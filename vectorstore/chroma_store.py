
import hashlib
import re
from pathlib import Path
from types import SimpleNamespace


class ChromaVectorStore:
    """
    Compatibility wrapper for persistent local ChromaDB.

    Supports repeatable document replacement, metadata filtering,
    duplicate-result removal, and retrieval metadata.
    """

    def __init__(
        self,
        endpoint=None,
        api_key=None,
        index_name="investor_reports",
    ):
        import chromadb

        storage_path = Path("data/chroma_db")
        storage_path.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(storage_path.resolve())
        )

        self.collection = self.client.get_or_create_collection(
            name=index_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upload_chunks(
        self,
        chunks,
        embeddings,
        company: str,
        year: str,
        source_file: str,
    ) -> None:
        """Replace existing chunks for this source file."""

        documents = []
        metadatas = []
        ids = []
        vectors = []

        for index, chunk in enumerate(chunks):
            content = getattr(chunk, "page_content", "").strip()

            if not content:
                continue

            # Stable IDs make repeated ingestion of the same source
            # predictable. Existing source chunks are also removed below.
            identifier = hashlib.sha256(
                f"{source_file}:{index}:{content}".encode("utf-8")
            ).hexdigest()

            ids.append(identifier)
            documents.append(content)
            metadatas.append(
                {
                    "company": company,
                    "year": str(year),
                    "source_file": source_file,
                    "chunk_index": index,
                }
            )

            vectors.append(embeddings.embed_query(content))

        if not documents:
            print(f"No non-empty chunks found for {source_file}.")
            return

        # Remove every older copy of this source before adding its
        # latest chunks. Other companies' documents remain untouched.
        self.collection.delete(
            where={"source_file": source_file}
        )

        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=vectors,
        )

        print(
            f"Replaced chunks for {source_file}: "
            f"{len(documents)} stored."
        )

    def get_retriever(self):
        return Retriever(self.collection)


class Retriever:
    """Retrieve distinct chunks from local ChromaDB."""

    def __init__(self, collection):
        self.collection = collection

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip().casefold()

    def invoke(
        self,
        query: str,
        company: str | None = None,
        year: int | None = None,
        top_k: int = 20,
    ) -> list:
        if not query or not query.strip() or top_k <= 0:
            return []

        from ingestion.semantic_chunker import get_embeddings

        embeddings = get_embeddings()
        query_embedding = embeddings.embed_query(query)

        conditions = []

        if company:
            conditions.append({"company": company})

        if year is not None:
            conditions.append({"year": str(year)})

        if len(conditions) == 1:
            where = conditions[0]
        elif len(conditions) > 1:
            where = {"$and": conditions}
        else:
            where = None

        total_count = self.collection.count()

        if total_count == 0:
            return []

        # Request extra candidates because earlier uploads may have
        # left duplicate chunks with different UUIDs in the collection.
        candidate_count = min(max(top_k * 10, 50), total_count)

        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=candidate_count,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        unique_results = []
        seen = set()

        for content, metadata, distance in zip(
            documents, metadatas, distances
        ):
            if not content or not content.strip():
                continue

            normalized = self._normalize(content)

            if normalized in seen:
                continue

            seen.add(normalized)

            unique_results.append(
                SimpleNamespace(
                    page_content=content,
                    metadata=metadata or {},
                    distance=distance,
                )
            )

            if len(unique_results) >= top_k:
                break

        return unique_results
