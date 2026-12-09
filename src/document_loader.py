# Author: Komlan Wussinu
# Course: COMP 4451 - Large Language Models
# Project: NIST Zero Trust RAG Assistant
# Date: November 16, 2026

from pathlib import Path
import pymupdf


def load_pdf(file_path: str, start_page: int = 1, end_page: int | None = None):
    """Extract text and metadata from a selected PDF page range."""
    path = Path(file_path)
    pages = []

    with pymupdf.open(path) as document:
        last_page = min(end_page or len(document), len(document))

        for page_number in range(start_page, last_page + 1):
            page = document[page_number - 1]
            text = page.get_text("text").strip()

            if not text:
                continue

            pages.append({
                "text": text,
                "metadata": {
                    "source": path.name,
                    "title": path.stem.replace("_", " "),
                    "page": page_number,
                },
            })

    return pages


if __name__ == "__main__":
    pdf_path = "data/nist_documents/NIST_SP_800-207.pdf"

    pages = load_pdf(pdf_path, start_page=10, end_page=21)

    print(f"Successfully loaded {len(pages)} pages.")

    for page in pages:
        print(
            f"Page {page['metadata']['page']}: "
            f"{len(page['text'])} characters"
        )

