
from pathlib import Path
import re

from ingestion.semantic_chunker import chunk_markdown, get_embeddings
from vectorstore.chroma_store import ChromaVectorStore


MARKDOWN_FILE = Path(
    "data/markdown/2024_Tesla_Risk_Factors.md"
)

# Keep this distinct from the original Tesla PDF source.
SOURCE_LABEL = "2024_Tesla_Risk_Factors.md"


def main() -> None:
    if not MARKDOWN_FILE.is_file():
        raise FileNotFoundError(
            f"Risk Factors Markdown not found: {MARKDOWN_FILE}"
        )

    content = MARKDOWN_FILE.read_text(encoding="utf-8")

    if not re.search(
        r"ITEM\s+1A\.?\s*RISK FACTORS",
        content[:500],
        re.IGNORECASE,
    ):
        raise ValueError("The file does not start with Item 1A.")

    if "Table of Contents" in content:
        raise ValueError(
            "Table of Contents artifacts remain. "
            "Clean the Markdown before ingestion."
        )

    if re.search(
        r"ITEM\s+1B\.?\s*UNRESOLVED STAFF COMMENTS",
        content,
        re.IGNORECASE,
    ):
        raise ValueError(
            "Item 1B was found. Check the extraction boundary."
        )

    print("Loading local embedding model...")
    embeddings = get_embeddings()

    print("Preparing Risk Factors chunks...")
    chunks = chunk_markdown(
        markdown_file=str(MARKDOWN_FILE),
        embeddings=embeddings,
    )

    if not chunks:
        raise ValueError("No chunks were generated.")

    store = ChromaVectorStore()
    collection = store.collection

    # Count records before making any changes.
    total_before = collection.count()

    existing = collection.get(
        where={"source_file": SOURCE_LABEL},
        include=["metadatas"],
    )
    existing_count = len(existing.get("ids", []))

    print(f"ChromaDB records before: {total_before}")
    print(f"Existing Risk Factors records: {existing_count}")
    print(f"New chunks prepared: {len(chunks)}")

    # Replaces only records with this dedicated source label.
    store.upload_chunks(
        chunks=chunks,
        embeddings=embeddings,
        company="Tesla",
        year="2024",
        source_file=SOURCE_LABEL,
    )

    # Verify the new source and collection totals.
    saved = collection.get(
        where={"source_file": SOURCE_LABEL},
        include=["metadatas"],
    )
    saved_count = len(saved.get("ids", []))
    total_after = collection.count()

    print("\n--- Verification ---")
    print(f"Risk Factors records saved: {saved_count}")
    print(f"ChromaDB records after: {total_after}")
    print(
        "Expected total:",
        total_before - existing_count + saved_count,
    )

    if saved_count == 0:
        raise RuntimeError("No Risk Factors records were saved.")

    metadata = saved.get("metadatas", [])
    if not all(
        item.get("company") == "Tesla"
        and item.get("year") == "2024"
        for item in metadata
    ):
        raise RuntimeError("Unexpected metadata found.")

    if total_after != total_before - existing_count + saved_count:
        raise RuntimeError(
            "Collection count changed unexpectedly. Investigate "
            "before proceeding."
        )

    print("\nSUCCESS: Tesla Risk Factors are stored in ChromaDB.")
    print("Existing records for other source files were preserved.")


if __name__ == "__main__":
    main()
