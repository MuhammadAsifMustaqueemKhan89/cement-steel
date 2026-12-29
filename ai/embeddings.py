import os
import csv
import re
import logging
import numpy as np
from typing import List, Dict
from config import Config

logger = logging.getLogger("PakBuild.Embeddings")


class DocumentLoader:
    """Loads and chunks documents from the knowledge_base directory."""

    @staticmethod
    def chunk_text(text: str, max_chars: int = 500, overlap: int = 80) -> List[str]:
        """Splits a long text block into overlapping chunks on sentence/line boundaries."""
        text = text.strip()
        if not text:
            return []
        if len(text) <= max_chars:
            return [text]

        chunks = []
        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + max_chars, text_len)
            if end < text_len:
                # Try to break cleanly at newline or period
                break_pos = text.rfind("\n", start, end)
                if break_pos <= start + max_chars // 3:
                    break_pos = text.rfind(". ", start, end)
                if break_pos > start + max_chars // 3:
                    end = break_pos + 1
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= text_len:
                break
            start = max(end - overlap, start + 1)
        return chunks

    @classmethod
    def load_csv_products(cls, filepath: str) -> List[Dict]:
        """Converts each CSV product row into a structured semantic chunk."""
        chunks = []
        filename = os.path.basename(filepath)
        with open(filepath, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                text = (
                    f"Product: {row.get('name', '')} | Category: {row.get('category', '')}\n"
                    f"Price: PKR {row.get('price_pkr', '')} per {row.get('unit', '')}\n"
                    f"Specification: {row.get('grade_or_spec', '')}\n"
                    f"Description: {row.get('description', '')}\n"
                    f"Applications: {row.get('applications', '')}\n"
                    f"Storage & Handling: {row.get('storage_and_handling', '')}"
                ).strip()
                chunks.append({
                    "chunk_id": f"{filename}::row_{idx + 1}",
                    "source": filename,
                    "title": row.get("name", f"Product {idx + 1}"),
                    "text": text
                })
        return chunks

    @classmethod
    def load_faq_txt(cls, filepath: str) -> List[Dict]:
        """Splits FAQ file cleanly by Q&A entries."""
        chunks = []
        filename = os.path.basename(filepath)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()

        # Split before each Q<num>:
        sections = re.split(r'(?=\nQ\d+:)', content)
        for idx, sec in enumerate(sections):
            sec = sec.strip()
            if not sec or sec.startswith("PakBuild Supply — Frequently Asked Questions"):
                # Skip title-only header if isolated
                if len(sec) < 80:
                    continue
            first_line = sec.splitlines()[0].strip()
            for sub_idx, sub_chunk in enumerate(cls.chunk_text(sec, max_chars=650, overlap=80)):
                chunks.append({
                    "chunk_id": f"{filename}::q_{idx}_{sub_idx}",
                    "source": filename,
                    "title": first_line[:90],
                    "text": sub_chunk
                })
        return chunks

    @classmethod
    def load_general_txt(cls, filepath: str) -> List[Dict]:
        """Splits policy and business info text files by logical sections."""
        chunks = []
        filename = os.path.basename(filepath)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()

        # Split by double newline paragraphs / sections
        blocks = [b.strip() for b in re.split(r'\n\s*\n', content) if b.strip()]
        merged_blocks = []
        buffer = ""
        for block in blocks:
            if len(buffer) + len(block) + 2 <= 520:
                buffer = f"{buffer}\n\n{block}".strip() if buffer else block
            else:
                if buffer:
                    merged_blocks.append(buffer)
                buffer = block
        if buffer:
            merged_blocks.append(buffer)

        chunk_counter = 0
        for block in merged_blocks:
            first_line = block.splitlines()[0].strip()
            for sub_chunk in cls.chunk_text(block, max_chars=580, overlap=80):
                chunk_counter += 1
                chunks.append({
                    "chunk_id": f"{filename}::sec_{chunk_counter}",
                    "source": filename,
                    "title": first_line[:90],
                    "text": sub_chunk
                })
        return chunks

    @classmethod
    def load_knowledge_base(cls, kb_dir: str = None) -> List[Dict]:
        """Loads and chunks all supported documents from knowledge_base/."""
        kb_dir = kb_dir or Config.KNOWLEDGE_BASE_DIR
        if not os.path.exists(kb_dir):
            logger.warning(f"Knowledge base directory not found: {kb_dir}")
            return []

        all_chunks = []
        for fname in sorted(os.listdir(kb_dir)):
            fpath = os.path.join(kb_dir, fname)
            if not os.path.isfile(fpath):
                continue
            if fname.endswith(".csv"):
                all_chunks.extend(cls.load_csv_products(fpath))
            elif fname == "faq.txt":
                all_chunks.extend(cls.load_faq_txt(fpath))
            elif fname.endswith(".txt"):
                all_chunks.extend(cls.load_general_txt(fpath))

        logger.info(f"Loaded {len(all_chunks)} chunks from knowledge base ({kb_dir}).")
        return all_chunks


class EmbeddingModel:
    """Singleton wrapper around SentenceTransformer for generating normalized embeddings."""

    _model = None
    _model_name = None

    @classmethod
    def get_model(cls, model_name: str = None):
        target_name = model_name or Config.EMBEDDING_MODEL_NAME
        if cls._model is None or cls._model_name != target_name:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading SentenceTransformer model: {target_name}")
            try:
                cls._model = SentenceTransformer(target_name, local_files_only=True)
            except Exception:
                cls._model = SentenceTransformer(target_name)
            cls._model_name = target_name
        return cls._model

    @classmethod
    def encode(cls, texts: List[str], model_name: str = None) -> np.ndarray:
        """Encodes a list of strings into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, 384), dtype="float32")
        model = cls.get_model(model_name)
        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return np.asarray(embeddings, dtype="float32")
