# Author: Komlan Wussinu
# Course: COMP 4451 - Large Language Models
# Project: NIST Zero Trust RAG Assistant
# Date: November 16, 2026

"""Interactive 3D visualization of NIST document embeddings."""

import html

import numpy as np
import plotly.graph_objects as go
import umap

from src.index_documents import create_collection


def create_embedding_plot():
    """Reduce stored embeddings to 3D and display document chunks."""

    collection = create_collection()

    results = collection.get(
        include=["embeddings", "documents", "metadatas"]
    )

    embeddings = np.asarray(results["embeddings"], dtype=float)
    documents = results["documents"]
    metadatas = results["metadatas"]

    if len(embeddings) < 4:
        raise ValueError(
            "At least four indexed chunks are needed for this visualization."
        )

    # Reduce 512-dimensional embeddings to three dimensions.
    reducer = umap.UMAP(
        n_components=3,
        n_neighbors=min(5, len(embeddings) - 1),
        min_dist=0.1,
        metric="cosine",
        random_state=42,
    )

    coordinates = reducer.fit_transform(embeddings)

    # Assign colors by document section.
    sections = [meta["section"] for meta in metadatas]
    unique_sections = sorted(set(sections))
    section_colors = {
        section: index
        for index, section in enumerate(unique_sections)
    }

    fig = go.Figure()

    for section in unique_sections:
        indices = [
            i for i, value in enumerate(sections)
            if value == section
        ]

        hover_text = []

        for i in indices:
            meta = metadatas[i]
            preview = documents[i][:220].replace("\n", " ")
            preview = html.escape(preview)

            hover_text.append(
                f"<b>{html.escape(meta['source'])}</b><br>"
                f"Section: {html.escape(meta['section'])}<br>"
                f"PDF page: {meta['page']}<br>"
                f"Chunk preview: {preview}..."
            )

        fig.add_trace(
            go.Scatter3d(
                x=coordinates[indices, 0],
                y=coordinates[indices, 1],
                z=coordinates[indices, 2],
                mode="markers",
                name=section,
                marker=dict(
                    size=7,
                    opacity=0.85,
                    color=section_colors[section],
                    colorscale="Viridis",
                    cmin=0,
                    cmax=max(len(unique_sections) - 1, 1),
                ),
                text=hover_text,
                hovertemplate="%{text}<extra></extra>",
            )
        )

    fig.update_layout(
        title="NIST Zero Trust Document Embeddings — 3D UMAP",
        scene=dict(
            xaxis_title="UMAP 1",
            yaxis_title="UMAP 2",
            zaxis_title="UMAP 3",
        ),
        legend_title="Document Section",
        height=650,
        margin=dict(l=0, r=0, b=0, t=60),
    )

    return fig


if __name__ == "__main__":
    figure = create_embedding_plot()
    figure.write_html("embedding_visualization.html")
    print("Created embedding_visualization.html")

