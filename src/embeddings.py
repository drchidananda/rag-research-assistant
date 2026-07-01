from typing import List
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from src.config import settings

class DeterministicMockEmbeddings(Embeddings):
    """
    Deterministic offline mock embeddings to allow local testing and running
    without requiring external APIs. Generates hash-based unit vectors.
    """
    def __init__(self, dimensionality: int = 1536):
        self.dimensionality = dimensionality

    def _embed(self, text: str) -> List[float]:
        # Simple LCG pseudo-random generator seeded by string hash for deterministic embeddings
        vector = []
        val = abs(hash(text))
        for _ in range(self.dimensionality):
            val = (val * 1103515245 + 12345) & 0x7fffffff
            vector.append(float(val % 1000) / 1000.0 - 0.5)
        
        # Normalize vector to unit length
        norm = sum(x*x for x in vector) ** 0.5
        if norm > 0:
            vector = [x / norm for x in vector]
        return vector

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)

def get_embeddings():
    if settings.is_mock:
        print("⚠️ Warning: Using DeterministicMockEmbeddings (Offline Mode). Set OPENAI_API_KEY in .env for real embeddings.")
        return DeterministicMockEmbeddings()
    else:
        return OpenAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            openai_api_key=settings.OPENAI_API_KEY
        )
