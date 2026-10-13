
import sys

from vectorstore.chroma_store import ChromaVectorStore


COMPANY = "Tesla"
YEAR = 2024


def search_vectorstore(query: str, top: int = 5):
    """Search the local ChromaDB collection using the project retriever."""

    store = ChromaVectorStore()
    retriever = store.get_retriever()

    results = retriever.invoke(
        query=query,
        company=COMPANY,
        year=YEAR,
        top_k=top,
    )

    print(f"\nCompany: {COMPANY}")
    print(f"Year: {YEAR}")
    print(f"Query: {query!r}")
    print(f"Results: {len(results)}\n")

    for idx, document in enumerate(results, start=1):
        print("=" * 80)
        print(f"RESULT {idx}")
        print("=" * 80)
        print("Metadata:", getattr(document, "metadata", {}))
        print(getattr(document, "page_content", "<no content>"))

    if not results:
        print("No matching chunks found in local ChromaDB.")

    return results


def main():
    if len(sys.argv) < 2:
        queries = [
            "Tesla 2024 consolidated income statement revenue net income operating income",
            "Tesla 2024 cash flow statement net cash provided by operating activities",
            "Tesla 2024 balance sheet total assets total liabilities",
            "Tesla 2024 annual report risk factors",
        ]

        for query in queries:
            search_vectorstore(query)
            print("\n")

        return

    search_vectorstore(" ".join(sys.argv[1:]))


if __name__ == "__main__":
    main()
