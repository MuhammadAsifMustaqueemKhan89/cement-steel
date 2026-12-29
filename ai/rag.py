import os
import json
import logging
import faiss
import numpy as np
from typing import List, Dict
from config import Config
from ai.embeddings import DocumentLoader, EmbeddingModel

logger = logging.getLogger("PakBuild.RAG")


class RAGPipeline:
    """
    Retrieval-Augmented Generation pipeline using Sentence Transformers and FAISS.
    Stores and queries local vector embeddings over the business knowledge base.
    """

    def __init__(self, kb_dir: str = None, vector_dir: str = None):
        self.kb_dir = kb_dir or Config.KNOWLEDGE_BASE_DIR
        self.vector_dir = vector_dir or Config.VECTOR_STORE_DIR
        self.index_path = os.path.join(self.vector_dir, "faiss.index")
        self.metadata_path = os.path.join(self.vector_dir, "chunks.json")
        self.index = None
        self.chunks: List[Dict] = []

    def is_index_built(self) -> bool:
        return os.path.exists(self.index_path) and os.path.exists(self.metadata_path)

    def build_index(self) -> int:
        """Reads knowledge base files, embeds chunks, and saves a local FAISS index."""
        os.makedirs(self.vector_dir, exist_ok=True)
        chunks = DocumentLoader.load_knowledge_base(self.kb_dir)
        if not chunks:
            raise ValueError(f"No knowledge base documents found in {self.kb_dir}")

        texts = [c["text"] for c in chunks]
        embeddings = EmbeddingModel.encode(texts)

        dim = embeddings.shape[1]
        # IndexFlatIP on L2-normalized vectors computes exact cosine similarity
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        faiss.write_index(index, self.index_path)
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)

        self.index = index
        self.chunks = chunks
        logger.info(f"Built FAISS index with {len(chunks)} chunks (dim={dim}) at {self.vector_dir}")
        return len(chunks)

    def load_or_build(self):
        """Loads the persisted FAISS index from disk, or builds it if missing."""
        if self.index is not None and self.chunks:
            return
        if self.is_index_built():
            try:
                self.index = faiss.read_index(self.index_path)
                with open(self.metadata_path, "r", encoding="utf-8") as f:
                    self.chunks = json.load(f)
                logger.info(f"Loaded FAISS index with {len(self.chunks)} chunks.")
                return
            except Exception as e:
                logger.warning(f"Failed to load existing FAISS index ({e}); rebuilding...")
        self.build_index()

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 0.20) -> List[Dict]:
        """
        Embeds the customer query and retrieves top-k relevant knowledge base passages.
        """
        if not query or not query.strip():
            return []

        self.load_or_build()
        if self.index is None or not self.chunks:
            return []

        query_vec = EmbeddingModel.encode([query.strip()])
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(query_vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            sim = float(score)
            if sim < min_score:
                continue
            chunk = self.chunks[idx]
            results.append({
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "title": chunk.get("title", ""),
                "text": chunk["text"],
                "score": round(sim, 4)
            })
        return results

    def format_context(self, retrieved_docs: List[Dict]) -> str:
        """Formats retrieved chunks into a grounded context string for LLM prompts."""
        if not retrieved_docs:
            return ""
        parts = []
        for i, doc in enumerate(retrieved_docs, start=1):
            parts.append(
                f"[Source {i}: {doc['source']} | Relevance: {doc['score']:.2f}]\n{doc['text']}"
            )
        return "\n\n".join(parts)

    def get_status(self) -> Dict:
        """Returns diagnostic metadata about the vector store."""
        self.load_or_build()
        sources = {}
        for c in self.chunks:
            src = c["source"]
            sources[src] = sources.get(src, 0) + 1
        return {
            "indexed": self.index is not None,
            "total_chunks": len(self.chunks),
            "embedding_model": Config.EMBEDDING_MODEL_NAME,
            "vector_store_dir": self.vector_dir,
            "sources": sources
        }


# Shared singleton instance
_rag_instance = None


def get_rag_pipeline() -> RAGPipeline:
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = RAGPipeline()
    return _rag_instance
