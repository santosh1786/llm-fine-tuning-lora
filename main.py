"""Llm Fine Tuning Lora - Main entry point."""

from src.embeddings import DocumentProcessor
from src.retriever import SimpleVectorStore, RAGPipeline
import numpy as np


def main():
    processor = DocumentProcessor(chunk_size=500, chunk_overlap=50)
    print("Document processor initialized")

    store = SimpleVectorStore()
    sample_docs = [
        "Machine learning is a subset of artificial intelligence.",
        "Neural networks are inspired by biological neurons.",
        "Deep learning uses multiple layers of neural networks.",
        "Natural language processing deals with text data.",
        "Computer vision processes and analyzes images.",
    ]
    embeddings = np.random.randn(len(sample_docs), 384)
    store.add_documents(sample_docs, embeddings)

    rag = RAGPipeline(store)
    query = "What is machine learning?"
    results = rag.retrieve(query, top_k=3)
    print(f"\nQuery: {query}")
    print("Retrieved documents:")
    for doc, score in results:
        print(f"  [{score:.3f}] {doc}")


if __name__ == "__main__":
    main()
