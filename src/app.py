# Author: Komlan Wussinu
# Course: COMP 4451 - Large Language Models
# Project: NIST Zero Trust RAG Assistant
# Date: November 16, 2026




import os

import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI
from src.visualization import create_embedding_plot
from src.index_documents import create_collection
from src.rag import answer_question


load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise ValueError("OPENROUTER_API_KEY is missing from .env")

client = OpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
)

collection = create_collection()


def handle_greeting(message):
    """Respond to simple greetings without running RAG."""

    greetings = {
        "hi",
        "hello",
	"What's up",
	"How are you",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "hi there",
        "hello there",
    }

    normalized = message.strip().lower().rstrip("!.,?")

    if normalized in greetings:
        return (
            "Hello! I'm your Zero Trust Security Knowledge Assistant. "
            "I can help you understand Zero Trust architecture, "
            "NIST SP 800-207, and related cybersecurity concepts. "
            "What would you like to know?"
        )

    return None



def chat(message, history):
    """Answer greetings or questions using NIST documents."""

    if not message.strip():
        return "Please enter a question."

    greeting_response = handle_greeting(message)

    if greeting_response:
        return greeting_response

    answer, sources = answer_question(
        message,
        collection,
        client,
        history=history,
    )

    # Retrieved-source formatting code.


    if sources:
        source_lines = []

        for index, source in enumerate(sources, start=1):
            page = source["page"]
            page_end = source["page_end"]

            page_label = (
                f"PDF pages {page}-{page_end}"
                if page != page_end
                else f"PDF page {page}"
            )

            source_lines.append(
    f"- **Source {index}:** {source['source']}, "
    f"{page_label}, "
    f"Section {source['section']}"
)

        answer += (
            "\n\n---\n"
            "### Retrieved NIST Sources\n"
            + "\n".join(source_lines)
        )

    return answer



with gr.Blocks(title="Zero Trust Security Knowledge Assistant") as demo:

    gr.Markdown("# Zero Trust Security Knowledge Assistant")
    gr.Markdown(
        "A NIST-grounded RAG assistant with conversation memory, "
        "safety screening, and interactive document visualization."
    )

    with gr.Tab("Chat Assistant"):
        gr.ChatInterface(
            fn=chat,
            chatbot=gr.Chatbot(height=500),
            examples=[
                "What are the seven tenets of Zero Trust?",
                "How does Zero Trust differ from perimeter-based security?",
                "What is the role of the Policy Enforcement Point?",
                "What is least-privilege access?",
            ],
        )

    with gr.Tab("Embedding Visualization"):
        gr.Markdown(
            "### NIST Document Embeddings — 3D UMAP\n"
            "Each point represents a document chunk. "
        )

        embedding_plot = gr.Plot(value=create_embedding_plot())


if __name__ == "__main__":
    demo.launch()

