# NIST Zero Trust RAG Assistant

# By: Komlan Wussinu

## Project Overview

For this project, I developed a Retrieval-Augmented Generation (RAG) application that answers questions about Zero Trust Architecture using NIST publications as its knowledge base.

The goal was to explore how a large language model can use information retrieved from external documents rather than relying entirely on its pre-trained knowledge. I chose Zero Trust Architecture because it is an important topic in cybersecurity, and NIST provides detailed technical guidance on its principles and implementation.

The application allows users to ask questions in natural language, retrieves relevant passages from the NIST documents, and generates answers with references to the original sources.

## Documents Used

I used selected sections from three NIST publications:

1. **NIST SP 800-207:** Zero Trust Architecture
2. **NIST SP 800-207A:** A Zero Trust Architecture Model for Access Control in Cloud-Native Applications in Multi-Cloud Environments
3. **NIST SP 1800-35:** Implementing a Zero Trust Architecture

Together, the selected material covers 22 PDF pages. After processing, the documents were divided into 27 text chunks.

## Implementation

The project was developed in Python using several libraries covered in class or commonly used in RAG applications.

The first step was extracting text from the PDF documents using PyMuPDF. I then cleaned the extracted text and divided it into smaller chunks while keeping track of the document name, page number, and section heading.

I used `tiktoken` to count tokens and aimed for chunks of approximately 700 tokens, with some overlap. Some chunks are smaller because I wanted to preserve section boundaries rather than combine unrelated material.

Next, I generated embeddings using the `openai/text-embedding-3-small` model through OpenRouter and stored them in a persistent ChromaDB collection.

When a user asks a question, the application searches ChromaDB for the most relevant document chunks. Those chunks are passed to `openai/gpt-4o-mini` through OpenRouter, along with instructions to answer using the retrieved information.

The application also includes basic safety screening and conversation history handling.

## User Interface and Visualization

I used Gradio to create a simple web interface for interacting with the assistant. Users can enter questions and view the generated answers along with the retrieved NIST sources.

I also included a 3D visualization of the document embeddings using UMAP and Plotly. UMAP reduces the embedding vectors to three dimensions so that they can be displayed in a scatter plot.

Each point represents a document chunk. The visualization allows users to rotate the plot and hover over points to view information about the source document, section, page number, and text.

## Running the Project

The project uses `uv` to manage Python dependencies.

**1. Install the dependencies:**

```bash
uv sync
```

**2. Create a `.env` file** in the project directory and add an OpenRouter API key:

```text
OPENROUTER_API_KEY=your_api_key_here
```

**3. Make sure the NIST PDF files are located in** `data/nist_documents/`.

**4. Build the ChromaDB collection:**

```bash
uv run python -m src.index_documents
```

**5. Start the Gradio application:**

```bash
uv run python -m src.app
```

The application can then be accessed through the local URL displayed in the terminal.

## Testing and Observations

I tested the assistant using questions about the main principles of Zero Trust Architecture, how Zero Trust applies to cloud-native environments, and the reference architectures discussed in NIST SP 1800-35.

The assistant generally produced relevant answers and included references to the retrieved NIST passages. I also tested a follow-up question to see whether the application could handle conversational context.

One limitation I noticed was that the assistant did not always provide a complete list of concepts when the answer was spread across several document sections. For example, when asked about the reference architectures in NIST SP 1800-35, it identified several architectures but omitted others.

This showed me that the quality of a RAG response depends not only on the language model but also on which document chunks are retrieved.

The 3D visualization also worked as expected and displayed the indexed document chunks.

## Limitations

The knowledge base contains selected pages rather than the complete NIST publications, so the assistant cannot answer every possible question about Zero Trust Architecture.

Another limitation is that retrieving the most relevant chunks does not guarantee that every relevant passage will be included in the generated answer.

## Conclusion

This project gave me practical experience building a RAG application, from PDF processing and text chunking to embedding generation, vector search, and language model integration.

It also helped me better understand the relationship between document retrieval and answer quality.  RAG can definitely be crucial in making technical reference documents easier to search and understand.
