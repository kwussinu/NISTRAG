# Author: Komlan Wussinu
# Course: COMP 4451 - Large Language Models
# Project: NIST Zero Trust RAG Assistant
# Date: November 16, 2026

"""Inspect NIST PDF pages to identify relevant sections."""

import pymupdf
from pathlib import Path

documents = [
    "NIST_SP_800-207A.pdf",
    "NIST_SP_1800-35.pdf",
]

for filename in documents:
    path = Path("data/nist_documents") / filename

    print(f"\n{'=' * 65}")
    print(f"DOCUMENT: {filename}")
    print(f"{'=' * 65}")

    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text")
            lines = [
                line.strip()
                for line in text.splitlines()
                if line.strip()
            ]

            preview = " | ".join(lines[:5])

            print(f"PDF page {page_number:2}: {preview[:180]}")


