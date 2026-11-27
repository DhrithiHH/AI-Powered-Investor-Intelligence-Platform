
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings


def read_markdown(markdown_file: str) -> str:
    """Read Markdown content from a file."""
    path = Path(markdown_file)

    if not path.is_file():
        raise FileNotFoundError(f"Markdown file not found: {path}")

    return path.read_text(encoding="utf-8")


_embeddings_instance = None

class FastEmbeddings:
    """
    Lightweight, deterministic feature-hashing embedding adapter.
    Uses zero PyTorch/Transformers RAM (~0 MB vs ~500 MB).
    Produces consistent 384-dimensional cosine-normalized vectors for ChromaDB.
    """
    def __init__(self, dim=384):
        self.dim = dim

    def _hash_embed(self, text: str) -> list[float]:
        import hashlib
        import math

        vector = [0.0] * self.dim
        tokens = text.lower().split()
        if not tokens:
            return vector

        for token in tokens:
            # 64-bit integer hash mapped into 384 slots
            h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
            idx = h % self.dim
            val = 1.0 if (h & 0x1) == 0 else -1.0
            vector[idx] += val

        # Cosine L2 normalization
        norm = math.sqrt(sum(x * x for x in vector))
        if norm > 0:
            vector = [x / norm for x in vector]
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._hash_embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._hash_embed(text)


def get_embeddings():
    """
    Return embeddings safely for cloud deployment.
    Uses FastEmbeddings by default on memory-constrained servers (Render 512MB RAM)
    to completely prevent PyTorch OOM crashes.
    """
    global _embeddings_instance
    if _embeddings_instance is not None:
        return _embeddings_instance

    import os
    use_heavy_model = os.getenv("USE_HEAVY_EMBEDDINGS", "false").lower() == "true"

    if use_heavy_model:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            _embeddings_instance = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            return _embeddings_instance
        except Exception as e:
            print(f"HuggingFace embeddings unavailable ({e}), using fast embeddings.")

    _embeddings_instance = FastEmbeddings(dim=384)
    return _embeddings_instance


def chunk_markdown(
    markdown_file: str,
    embeddings=None,
) -> list[Document]:
    """
    Split Markdown into predictable, overlapping chunks.

    The embeddings argument is retained for compatibility with
    the existing ingestion pipeline.
    """
    content = read_markdown(markdown_file)

    if not content.strip():
        raise ValueError(f"Markdown file is empty: {markdown_file}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1800,
        chunk_overlap=250,
        length_function=len,
        separators=[
            "\n## ",
            "\n### ",
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
        add_start_index=True,
    )

    chunks = splitter.create_documents(
        texts=[content],
        metadatas=[{"markdown_source": Path(markdown_file).name}],
    )

    # Remove identical chunks while preserving their original order.
    unique_chunks = []
    seen = set()

    for chunk in chunks:
        normalized = " ".join(chunk.page_content.split())

        if not normalized or normalized in seen:
            continue

        seen.add(normalized)
        unique_chunks.append(chunk)

    print(
        f"Chunking complete: {len(chunks)} generated, "
        f"{len(unique_chunks)} unique chunks."
    )

    return unique_chunks


if __name__ == "__main__":
    markdown_file = "data/markdown/2024_Tesla.md"
    chunks = chunk_markdown(markdown_file)

    print(f"\nTotal unique chunks: {len(chunks)}")

    for index, chunk in enumerate(chunks[:3], start=1):
        print("=" * 80)
        print(f"Chunk {index}")
        print("=" * 80)
        print(chunk.page_content[:1000])
