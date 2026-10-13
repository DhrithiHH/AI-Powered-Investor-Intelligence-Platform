
from pathlib import Path
import re
import fitz

SOURCE = Path("data/raw_pdfs/2024_Tesla_complete.pdf")
OUTPUT = Path("data/markdown/2024_Tesla_Risk_Factors.md")

if not SOURCE.exists():
    raise FileNotFoundError(f"Complete PDF not found: {SOURCE}")

doc = fitz.open(SOURCE)
pages = []

for page in doc:
    pages.append(page.get_text("text"))

doc.close()

full_text = "\n".join(pages)

# Locate the actual Item 1A heading, not its table-of-contents entry.
start_pattern = re.compile(
    r"ITEM\s+1A\.?\s*RISK FACTORS",
    re.IGNORECASE,
)

end_pattern = re.compile(
    r"ITEM\s+1B\.?\s*UNRESOLVED STAFF COMMENTS",
    re.IGNORECASE,
)

starts = list(start_pattern.finditer(full_text))
ends = list(end_pattern.finditer(full_text))

# Skip the table of contents by requiring substantial text
# before the next section heading.
section = None

for match in starts:
    end_match = next(
        (end for end in ends if end.start() > match.end()),
        None,
    )

    if end_match is None:
        continue

    candidate = full_text[match.start():end_match.start()].strip()

    if len(candidate) > 3000:
        section = candidate
        break

if section is None:
    raise RuntimeError(
        "Could not confidently extract Item 1A. "
        "Check that this is the complete filing."
    )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(
    "# Tesla 2024 Form 10-K — Item 1A: Risk Factors\n\n"
    f"Source PDF: {SOURCE.as_posix()}\n\n"
    f"{section}\n",
    encoding="utf-8",
)

print(f"Extracted characters: {len(section):,}")
print(f"Saved to: {OUTPUT}")
print("\nPreview:\n")
print(section[:2000])
