# Author: Komlan Wussinu
# Course: COMP 4451 - Large Language Models
# Project: NIST Zero Trust RAG Assistant
# Date: November 16, 2026

import re
import tiktoken

from src.document_loader import load_pdf


encoding = tiktoken.get_encoding("cl100k_base")

CHUNK_SIZE = 700
CHUNK_OVERLAP = 75

# Section headings in my selected NIST pages.

SECTIONS = {
    "NIST_SP_800-207.pdf": {
        "1": "Introduction",
        "1.1": "History of Zero Trust Efforts Related to Federal Agencies",
        "2": "Zero Trust Basics",
        "2.1": "Tenets of Zero Trust",
        "2.2": "A Zero Trust View of a Network",
        "3": "Logical Components of Zero Trust Architecture",
    },
    
    "NIST_SP_800-207A.pdf": {
    "Executive Summary": "Executive Summary",
    "Introduction": "Introduction",
    "Background — Zero Trust Principles and Zero Trust Architecture":
        "Background — Zero Trust Principles and Zero Trust Architecture",
    "Relationship to Other NIST Guidance Documents":
        "Relationship to Other NIST Guidance Documents",
    "Scope": "Scope",
    "Target Audience": "Target Audience",
    "Organization of This Document": "Organization of This Document",
    "The Enterprise Cloud-Native Platform and its Components":
        "The Enterprise Cloud-Native Platform and its Components",
    "Enterprise Infrastructure Layer": "Enterprise Infrastructure Layer",
    },

    "NIST_SP_1800-35.pdf": {},
}



def count_tokens(text):
    return len(encoding.encode(text))


def clean_text(text):
    """Remove repeated NIST page headers and footers."""
    lines = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        if line in ("NIST SP 800-207", "ZERO TRUST ARCHITECTURE"):
            continue

        if line.startswith("This publication is available free of charge from:"):
            continue

        lines.append(line)

    return "\n".join(lines)

def split_sections(pages):
    """Group PDF text by page and detected section."""

    sections = []
    current_section = "Introduction"
    previous_source = None

    for page in pages:
        page_number = page["metadata"]["page"]
        source = page["metadata"]["source"]

        if source != previous_source:
            current_section = "Introduction"
            previous_source = source

        known_sections = SECTIONS.get(source, {})
        lines = clean_text(page["text"]).splitlines()
        current_lines = []
        i = 0

        def save_section():
            if current_lines:
                sections.append({
                    "text": "\n".join(current_lines),
                    "section": current_section,
                    "page": page_number,
                    "source": source,
                })

        while i < len(lines):
            line = lines[i].strip()

            # Verified standalone headings in SP 800-207A.
            if (
                source == "NIST_SP_800-207A.pdf"
                and line in known_sections
            ):
                save_section()
                current_lines = []
                current_section = known_sections[line]
                i += 1
                continue

            # Number and title on separate lines in SP 800-207.
            if (
                line in known_sections
                and i + 1 < len(lines)
                and lines[i + 1].strip() == known_sections[line]
            ):
                save_section()
                current_lines = []
                current_section = f"{line} {known_sections[line]}"
                i += 2
                continue

            # Numbered headings in SP 1800-35.
            if source == "NIST_SP_1800-35.pdf":
                match = re.match(
                    r"^(\d+(?:\.\d+)*)\s+(.{5,100})$",
                    line,
                )

                if match:
                    number, title = match.groups()

                    if not title.endswith((".", ",", ";", ":")):
                        save_section()
                        current_lines = []
                        current_section = f"{number} {title}"
                        i += 1
                        continue

            if source == "NIST_SP_800-207.pdf":
                if line == str(page_number - 9):
                    i += 1
                    continue

            current_lines.append(line)
            i += 1

        save_section()

    return sections


def load_and_chunk(pages, chunk_size=700, overlap=75):
    """Create overlapping, section-aware document chunks."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    sections = split_sections(pages)
    all_chunks = []

    for section in sections:
        text = section["text"]
        tokens = encoding.encode(text)

        if not tokens:
            continue

        start = 0

        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))

            # Prefer ending at a sentence boundary.
            if end < len(tokens):
                window = encoding.decode(tokens[start:end])
                matches = list(re.finditer(r"[.!?]\s+", window))

                if matches:
                    last_match = matches[-1]
                    candidate = count_tokens(
                        window[:last_match.end()]
                    )

                    if candidate >= chunk_size // 2:
                        end = start + candidate

            chunk_text = encoding.decode(tokens[start:end]).strip()

            if chunk_text:
                all_chunks.append({
                    "text": chunk_text,
                    "source": section["source"],
                    "page": section["page"],
                    "section": section["section"],
                    "chunk_idx": len(all_chunks),
                    "token_count": count_tokens(chunk_text),
                })

            if end == len(tokens):
                break

            start = end - overlap
    # Merge very short chunks with the preceding chunk when both belong to the same section.
    merged_chunks = []

    for chunk in all_chunks:
        if (
            merged_chunks
            and chunk["token_count"] < 200
            and chunk["section"] == merged_chunks[-1]["section"]
            and chunk["source"] == merged_chunks[-1]["source"]
            and chunk["page"] == merged_chunks[-1]["page"]
        ):
            previous = merged_chunks[-1]
            previous["text"] += "\n\n" + chunk["text"]
            previous["token_count"] = count_tokens(previous["text"])
            previous["page_end"] = chunk["page"]
        else:
            merged_chunks.append(chunk)

     
    # Remove very small fragments that provide little retrieval value.
    # Keep the original page and section metadata for all retained chunks.
    merged_chunks = [
        chunk for chunk in merged_chunks
        if chunk["token_count"] >= 100
    ]

    # Assign sequential IDs after filtering.
    for index, chunk in enumerate(merged_chunks):
        chunk["chunk_idx"] = index

    return merged_chunks


if __name__ == "__main__":
    pages = load_pdf(
        "data/nist_documents/NIST_SP_800-207.pdf",
        start_page=10,
        end_page=21,
    )

    # Exclude the introductory section overview.
    pages = [
        page for page in pages
        if page["metadata"]["page"] != 12
    ]

    chunks = load_and_chunk(
        pages,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
    )

    print(f"Pages processed: {len(pages)}")
    print(f"Chunks created: {len(chunks)}")

    if chunks:
        print("\nFirst chunk:")
        print("Source:", chunks[0]["source"])
        print("Page:", chunks[0]["page"])
        print("Section:", chunks[0]["section"])
        print("Tokens:", chunks[0]["token_count"])
        print("\nText preview:")
        print(chunks[0]["text"][:500])

    print("\nChunk token statistics:")
    sizes = [chunk["token_count"] for chunk in chunks]
    print("Minimum:", min(sizes))
    print("Maximum:", max(sizes))
    print("Average:", round(sum(sizes) / len(sizes), 1))    
