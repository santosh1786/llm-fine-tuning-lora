"""Document embedding and vector store utilities."""

import os
from typing import List


class DocumentProcessor:
    """Process documents into chunks for embedding."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def load_documents(self, directory: str) -> List[str]:
        documents = []
        for filename in os.listdir(directory):
            if filename.endswith((".txt", ".md", ".pdf")):
                filepath = os.path.join(directory, filename)
                with open(filepath, "r", encoding="utf-8") as f:
                    documents.append(f.read())
        return documents

    def chunk_text(self, text: str) -> List[str]:
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - self.chunk_overlap
        return chunks

    def process(self, directory: str) -> List[str]:
        documents = self.load_documents(directory)
        all_chunks = []
        for doc in documents:
            all_chunks.extend(self.chunk_text(doc))
        return all_chunks
