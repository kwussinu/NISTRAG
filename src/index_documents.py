# Author: Komlan Wussinu
# Course: COMP 4451 - Large Language Models
# Project: NIST Zero Trust RAG Assistant
# Date: November 16, 2026

import os
import hashlib

import chromadb
from dotenv import load_dotenv
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

from src.chunking import load_pdf, load_and_chunk


CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "nist_zero_trust"
EMBED_MODEL = "openai/text-embedding-3-small"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def create_collection():
    load_dotenv()

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is missing from .env")

    embedding_function = OpenAIEmbeddingFunction(
        api_key=api_key,
        api_base=OPENROUTER_BASE_URL,
        model_name=EMBED_MODEL,
        dimensions=512,
    )

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
    )

    return collection


def index_chunks(collection, chunks):
    ids = []
    documents = []
    metadatas = []

    for chunk in chunks:
        chunk_id = hashlib.sha256(
            (chunk["source"] + chunk["text"]).encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)
        documents.append(chunk["text"])

        metadatas.append({
            "source": chunk["source"],
            "page": chunk["page"],
            "page_end": chunk.get("page_end", chunk["page"]),
            "section": chunk["section"],
            "chunk_idx": chunk["chunk_idx"],
            "token_count": chunk["token_count"],
        })

    existing = collection.get(ids=ids, include=[])
    existing_ids = set(existing["ids"])

    new_indices = [
        i for i, chunk_id in enumerate(ids)
        if chunk_id not in existing_ids
    ]

    if not new_indices:
        print("All chunks are already indexed.")
        return

    collection.add(
        ids=[ids[i] for i in new_indices],
        documents=[documents[i] for i in new_indices],
        metadatas=[metadatas[i] for i in new_indices],
    )

    print(f"Indexed {len(new_indices)} new chunks.")



if __name__ == "__main__":

    # Document 1: Zero Trust Architecture
    pages_207 = load_pdf(
        "data/nist_documents/NIST_SP_800-207.pdf",
        start_page=10,
        end_page=21,
    )

    # Exclude the introductory outline page.
    pages_207 = [
        page for page in pages_207
        if page["metadata"]["page"] != 12
    ]

    # Document 2: Cloud-Native Zero Trust Architecture
    pages_207a = load_pdf(
        "data/nist_documents/NIST_SP_800-207A.pdf",
        start_page=9,
        end_page=14,
    )

    # Document 3: Implementing Zero Trust Architecture
    pages_1800 = load_pdf(
        "data/nist_documents/NIST_SP_1800-35.pdf",
        start_page=16,
        end_page=20,
    )

    # Chunk each publication separately to preserve document boundaries.
    chunks_207 = load_and_chunk(pages_207)
    chunks_207a = load_and_chunk(pages_207a)
    chunks_1800 = load_and_chunk(pages_1800)

    all_chunks = chunks_207 + chunks_207a + chunks_1800

    print(f"SP 800-207: {len(chunks_207)} chunks")
    print(f"SP 800-207A: {len(chunks_207a)} chunks")
    print(f"SP 1800-35: {len(chunks_1800)} chunks")
    print(f"Total prepared chunks: {len(all_chunks)}")

    # Inspect metadata before indexing.
    for chunk in all_chunks:
        print(
            f"{chunk['source']} | "
            f"PDF page {chunk['page']} | "
            f"Section: {chunk['section']} | "
            f"Tokens: {chunk['token_count']}"
        )

    # We index only after metadata has been verified.
    collection = create_collection()
    index_chunks(collection, all_chunks)
    print(f"Total chunks in ChromaDB: {collection.count()}")
        

