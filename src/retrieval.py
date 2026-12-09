# Author: Komlan Wussinu
# Course: COMP 4451 - Large Language Models
# Project: NIST Zero Trust RAG Assistant
# Date: November 16, 2026


import re
from src.index_documents import create_collection


TOP_K = 3



def retrieve(collection, query, top_k=TOP_K):
    """Retrieve relevant chunks and rerank using section titles."""

    candidate_count = min(collection.count(), max(top_k * 3, 6))

    if candidate_count == 0:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=candidate_count,
        include=["documents", "metadatas", "distances"],
    )

    retrieved_chunks = []
    query_words = set(re.findall(r"\b\w+\b", query.lower()))

    for text, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        section = metadata["section"]

        # Prefer chunks whose section headings match query terms.
        section_words = set(re.findall(r"\b\w+\b", section.lower()))
        matches = len(query_words & section_words)

        # just a small adjustment to the original embedding distance.
        adjusted_distance = distance - (0.03 * matches)

        retrieved_chunks.append({
            "text": text,
            "source": metadata["source"],
            "page": metadata["page"],
            "page_end": metadata.get("page_end", metadata["page"]),
            "section": section,
            "distance": distance,
            "adjusted_distance": adjusted_distance,
        })

    retrieved_chunks.sort(
        key=lambda chunk: chunk["adjusted_distance"]
    )

    return retrieved_chunks[:top_k]



if __name__ == "__main__":
    collection = create_collection()

    print(f"Chunks available: {collection.count()}")

    question = "What are the seven tenets of Zero Trust?"

    print(f"\nQuestion: {question}")

    results = retrieve(collection, question)

    for index, chunk in enumerate(results, start=1):
        print(f"\n--- Result {index} ---")
        print("Source:", chunk["source"])
        print("Page:", chunk["page"])
        print("Section:", chunk["section"])
        print("Distance:", round(chunk["distance"], 4))
        print("Adjusted distance:", round(chunk["adjusted_distance"], 4))
        print("\nText preview:")
        print(chunk["text"][:600])

