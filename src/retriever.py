"""Retrieval pipeline using PEFT."""

import numpy as np
from typing import List, Tuple


class SimpleVectorStore:
    """Simple in-memory vector store for semantic search."""

    def __init__(self):
        self.documents = []
        self.embeddings = []

    def add_documents(self, documents: List[str], embeddings: np.ndarray):
        self.documents.extend(documents)
        self.embeddings.extend(embeddings)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[str, float]]:
        if not self.embeddings:
            return []
        doc_embeddings = np.array(self.embeddings)
        query = np.array(query_embedding).reshape(1, -1)

        # Cosine similarity
        norms = np.linalg.norm(doc_embeddings, axis=1) * np.linalg.norm(query)
        similarities = (doc_embeddings @ query.T).squeeze() / (norms + 1e-10)

        top_indices = np.argsort(similarities)[-top_k:][::-1]
        results = [(self.documents[i], float(similarities[i])) for i in top_indices]
        return results


class RAGPipeline:
    """Retrieval-Augmented Generation pipeline."""

    def __init__(self, vector_store: SimpleVectorStore):
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 3):
        # Simplified: use random embedding for demo
        query_embedding = np.random.randn(384)
        return self.vector_store.search(query_embedding, top_k)

    def generate(self, query: str, context: List[str]) -> str:
        context_text = "\n".join(context)
        return f"Based on the retrieved context, here is the answer to: {query}"
