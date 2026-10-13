
from vectorstore.chroma_store import ChromaVectorStore

COMPANY = "Tesla"
YEAR = "2024"

KEYWORDS = {
    "INCOME STATEMENT": [
        "consolidated statements of operations",
        "consolidated statements of income",
        "total revenues",
        "net income",
        "operating income",
    ],
    "BALANCE SHEET": [
        "consolidated balance sheets",
        "total assets",
        "total liabilities",
    ],
    "CASH FLOW": [
        "consolidated statements of cash flows",
        "net cash provided by operating activities",
    ],
    "RISK FACTORS": [
        "risk factors",
        "risks related to",
    ],
}


def main():
    store = ChromaVectorStore()
    collection = store.collection

    result = collection.get(
        where={
            "$and": [
                {"company": COMPANY},
                {"year": str(YEAR)},
            ]
        },
        include=["documents", "metadatas"],
    )

    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []

    print(f"Tesla {YEAR}: {len(documents)} stored chunks")

    for section, terms in KEYWORDS.items():
        print("\n" + "=" * 80)
        print(section)
        print("=" * 80)

        matches = []

        for index, content in enumerate(documents):
            if not content:
                continue

            normalized = content.casefold()
            found = [
                term for term in terms
                if term in normalized
            ]

            if found:
                metadata = (
                    metadatas[index]
                    if index < len(metadatas)
                    else {}
                )

                matches.append(
                    (index, found, metadata, content)
                )

        print(f"Matching chunks: {len(matches)}")

        for index, found, metadata, content in matches[:8]:
            print(f"\nChunk position: {index}")
            print(f"Matched terms: {found}")
            print(f"Metadata: {metadata}")
            print(content[:2500])
            print("-" * 60)


if __name__ == "__main__":
    main()
