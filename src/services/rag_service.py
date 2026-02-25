"""RAG service for repository-aware retrieval during upgrades."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from openai import OpenAI
except ModuleNotFoundError:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment]

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
except ModuleNotFoundError:  # pragma: no cover
    TfidfVectorizer = None  # type: ignore[assignment]


DEFAULT_ALLOWED_EXTENSIONS = {
    ".py",
    ".md",
    ".txt",
    ".rst",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
}

DEFAULT_IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".ml-upgrader",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
}


class RAGService:
    """Repository-aware retrieval for grounded upgrade prompts."""

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self.storage = Path(self.config.get("rag_storage", ".ml-upgrader/rag"))
        self.storage.mkdir(parents=True, exist_ok=True)

        self.project_root = Path(
            self.config.get("project_root")
            or os.getenv("ML_UPGRADER_PROJECT_ROOT")
            or os.getcwd()
        ).resolve()
        self.allowed_extensions = set(
            self.config.get("allowed_extensions", list(DEFAULT_ALLOWED_EXTENSIONS))
        )
        self.ignored_dirs = set(self.config.get("ignored_dirs", list(DEFAULT_IGNORED_DIRS)))
        self.max_file_size = int(self.config.get("max_file_size_bytes", 350_000))
        self.chunk_size = int(self.config.get("chunk_size_chars", 1400))
        self.chunk_overlap = int(self.config.get("chunk_overlap_chars", 220))
        self.openai_embedding_model = self.config.get("embedding_model", "text-embedding-3-small")

        self.examples_path = self.storage / "examples.json"
        self.chunks_path = self.storage / "chunks.json"
        self.embeddings_path = self.storage / "embeddings.npy"
        self.meta_path = self.storage / "index_meta.json"
        self.vectorizer_path = self.storage / "tfidf_vectorizer.json"

        self.examples = self._load_examples()
        self._chunks: List[Dict] = []
        self._embeddings: Optional[np.ndarray] = None
        self._vectorizer = None
        self._provider = self._select_provider()
        self._openai_client = self._create_openai_client() if self._provider == "openai" else None
        self._index_dirty = True

        self._load_index_from_disk()
        self.ensure_index()

    def ensure_index(self, force: bool = False) -> None:
        """Build index if missing/stale."""
        if force or self._index_dirty or not self._chunks or self._embeddings is None:
            self.index_repository(force=force)

    def index_repository(self, force: bool = False) -> None:
        """Index repository files and learned examples."""
        file_meta = self._collect_file_metadata()
        current_fingerprint = self._hash_text(json.dumps(file_meta, sort_keys=True))

        if not force and self._is_index_fresh(current_fingerprint):
            self._index_dirty = False
            return

        chunks = self._build_repo_chunks(file_meta)
        chunks.extend(self._build_example_chunks())

        if not chunks:
            self._chunks = []
            self._embeddings = np.zeros((0, 0), dtype=np.float32)
            self._save_index([], np.zeros((0, 0), dtype=np.float32), current_fingerprint)
            self._index_dirty = False
            return

        texts = [chunk["content"] for chunk in chunks]
        embeddings = self._embed_texts(texts)

        self._chunks = chunks
        self._embeddings = embeddings
        self._save_index(chunks, embeddings, current_fingerprint)
        self._index_dirty = False

    def retrieve_context(
        self,
        query: str,
        framework: Optional[str] = None,
        top_k: int = 5,
        min_score: float = 0.08,
    ) -> List[Dict]:
        """Retrieve semantically relevant chunks with source metadata."""
        self.ensure_index()
        if not query.strip():
            return []
        if self._embeddings is None or self._embeddings.size == 0 or not self._chunks:
            return []

        query_vec = self._embed_query(query)
        if query_vec is None or query_vec.size == 0:
            return []

        scores = self._cosine_scores(query_vec, self._embeddings)

        candidates: List[Tuple[int, float]] = []
        for idx, score in enumerate(scores):
            chunk = self._chunks[idx]
            if framework and chunk.get("framework") not in (framework, "unknown"):
                continue
            if score >= min_score:
                candidates.append((idx, float(score)))

        if not candidates:
            ranked = np.argsort(scores)[::-1][:top_k]
            candidates = [(int(idx), float(scores[idx])) for idx in ranked]

        deduped: List[Dict] = []
        seen = set()
        for idx, score in sorted(candidates, key=lambda item: item[1], reverse=True):
            chunk = self._chunks[idx]
            source_key = (chunk["source"], chunk["start_line"], chunk["end_line"])
            if source_key in seen:
                continue
            seen.add(source_key)

            deduped.append(
                {
                    "id": chunk["id"],
                    "source": chunk["source"],
                    "kind": chunk["kind"],
                    "framework": chunk["framework"],
                    "content": chunk["content"],
                    "start_line": chunk["start_line"],
                    "end_line": chunk["end_line"],
                    "score": score,
                }
            )
            if len(deduped) >= top_k:
                break

        return deduped

    def retrieve_examples(self, code: str, framework: str, top_k: int = 3) -> List[Dict]:
        """Compatibility wrapper for legacy example retrieval call sites."""
        contexts = self.retrieve_context(code, framework=framework, top_k=top_k, min_score=0.0)
        return [
            {
                "id": item["id"],
                "before": item["content"],
                "after": "",
                "pattern": item["kind"],
                "framework": item["framework"],
                "description": item["source"],
                "similarity": item["score"],
                "source": item["source"],
                "start_line": item["start_line"],
                "end_line": item["end_line"],
            }
            for item in contexts
        ]

    def add_example(
        self,
        before: str,
        after: str,
        pattern: str,
        framework: str,
        description: Optional[str] = None,
    ) -> None:
        """Store a successful migration pair and mark index dirty."""
        digest = self._hash_text(before + "\n" + after)[:12]
        example_id = f"{framework}_{pattern}_{digest}"
        if any(ex["id"] == example_id for ex in self.examples):
            return

        self.examples.append(
            {
                "id": example_id,
                "before": before,
                "after": after,
                "pattern": pattern,
                "framework": framework,
                "description": description or f"{framework}: {pattern}",
            }
        )
        self._save_examples()
        self._index_dirty = True

    def _load_examples(self) -> List[Dict]:
        if self.examples_path.exists():
            try:
                with self.examples_path.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)
                    if isinstance(payload, list):
                        return payload
            except (OSError, ValueError):
                pass
        return []

    def _save_examples(self) -> None:
        with self.examples_path.open("w", encoding="utf-8") as handle:
            json.dump(self.examples, handle, indent=2)

    def _select_provider(self) -> str:
        configured = (self.config.get("embedding_provider") or "auto").lower()
        if configured == "openai":
            return "openai"
        if configured == "tfidf":
            return "tfidf"
        if configured == "hash":
            return "hash"
        if OpenAI is not None and os.getenv("OPENAI_API_KEY"):
            return "openai"
        if TfidfVectorizer is not None:
            return "tfidf"
        return "hash"

    def _create_openai_client(self):
        if OpenAI is None:
            return None
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None
        try:
            return OpenAI(api_key=api_key)
        except Exception:
            return None

    def _is_index_fresh(self, fingerprint: str) -> bool:
        if not self.meta_path.exists() or not self.chunks_path.exists() or not self.embeddings_path.exists():
            return False
        try:
            with self.meta_path.open("r", encoding="utf-8") as handle:
                meta = json.load(handle)
            return (
                meta.get("project_root") == str(self.project_root)
                and meta.get("file_fingerprint") == fingerprint
                and int(meta.get("chunk_size_chars", -1)) == self.chunk_size
                and int(meta.get("chunk_overlap_chars", -1)) == self.chunk_overlap
                and meta.get("provider") == self._provider
            )
        except (OSError, ValueError):
            return False

    def _load_index_from_disk(self) -> None:
        try:
            if self.chunks_path.exists():
                with self.chunks_path.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)
                    if isinstance(payload, list):
                        self._chunks = payload
            if self.embeddings_path.exists():
                self._embeddings = np.load(self.embeddings_path)
            self._load_tfidf_vectorizer()
            self._index_dirty = self._provider == "tfidf" and self._vectorizer is None
        except Exception:
            self._chunks = []
            self._embeddings = None
            self._vectorizer = None
            self._index_dirty = True

    def _save_index(self, chunks: List[Dict], embeddings: np.ndarray, fingerprint: str) -> None:
        with self.chunks_path.open("w", encoding="utf-8") as handle:
            json.dump(chunks, handle, ensure_ascii=True, indent=2)
        np.save(self.embeddings_path, embeddings.astype(np.float32))

        meta = {
            "project_root": str(self.project_root),
            "provider": self._provider,
            "chunk_size_chars": self.chunk_size,
            "chunk_overlap_chars": self.chunk_overlap,
            "file_fingerprint": fingerprint,
            "indexed_at": int(time.time()),
            "embedding_model": self.openai_embedding_model if self._provider == "openai" else self._provider,
        }
        with self.meta_path.open("w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)

        if self._provider == "tfidf":
            self._save_tfidf_vectorizer()

    def _collect_file_metadata(self) -> List[Dict]:
        files: List[Dict] = []
        if not self.project_root.exists():
            return files

        for path in self.project_root.rglob("*"):
            if not path.is_file():
                continue
            if any(part in self.ignored_dirs for part in path.parts):
                continue
            if path.suffix.lower() not in self.allowed_extensions:
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            if stat.st_size == 0 or stat.st_size > self.max_file_size:
                continue
            files.append(
                {
                    "path": str(path),
                    "rel_path": str(path.relative_to(self.project_root)),
                    "size": int(stat.st_size),
                    "mtime_ns": int(stat.st_mtime_ns),
                }
            )
        files.sort(key=lambda item: item["rel_path"])
        return files

    def _build_repo_chunks(self, file_meta: Sequence[Dict]) -> List[Dict]:
        chunks: List[Dict] = []
        for file_info in file_meta:
            text = self._safe_read_text(Path(file_info["path"]))
            if not text or self._looks_binary(text):
                continue
            framework = self._detect_framework(text)
            for idx, (chunk_text, start_line, end_line) in enumerate(self._split_into_chunks(text)):
                chunk_id = self._hash_text(f"{file_info['rel_path']}:{idx}:{chunk_text[:100]}")
                chunks.append(
                    {
                        "id": chunk_id,
                        "source": file_info["rel_path"],
                        "kind": "repo",
                        "framework": framework,
                        "content": chunk_text,
                        "start_line": start_line,
                        "end_line": end_line,
                    }
                )
        return chunks

    def _build_example_chunks(self) -> List[Dict]:
        chunks: List[Dict] = []
        for example in self.examples:
            framework = example.get("framework", "unknown")
            example_id = example.get("id", self._hash_text(json.dumps(example, sort_keys=True))[:12])
            before = (example.get("before") or "").strip()
            after = (example.get("after") or "").strip()
            if before:
                chunks.append(
                    {
                        "id": f"{example_id}:before",
                        "source": f"learned_example/{example_id}",
                        "kind": "example_before",
                        "framework": framework,
                        "content": before,
                        "start_line": 1,
                        "end_line": before.count("\n") + 1,
                    }
                )
            if after:
                chunks.append(
                    {
                        "id": f"{example_id}:after",
                        "source": f"learned_example/{example_id}",
                        "kind": "example_after",
                        "framework": framework,
                        "content": after,
                        "start_line": 1,
                        "end_line": after.count("\n") + 1,
                    }
                )
        return chunks

    def _split_into_chunks(self, text: str) -> List[Tuple[str, int, int]]:
        lines = text.splitlines()
        if not lines:
            return []

        chunks: List[Tuple[str, int, int]] = []
        start = 0
        total = len(lines)
        while start < total:
            current_chars = 0
            end = start
            while end < total:
                extra = len(lines[end]) + 1
                if current_chars + extra > self.chunk_size and end > start:
                    break
                current_chars += extra
                end += 1

            chunk_text = "\n".join(lines[start:end]).strip()
            if chunk_text:
                chunks.append((chunk_text, start + 1, end))

            if end >= total:
                break

            overlap_chars = 0
            rewind = end
            while rewind > start and overlap_chars < self.chunk_overlap:
                rewind -= 1
                overlap_chars += len(lines[rewind]) + 1
            start = max(rewind, start + 1)

        return chunks

    def _embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if self._provider == "openai" and self._openai_client is not None:
            vectors = self._embed_texts_openai(texts)
            if vectors is not None:
                return vectors
            self._provider = "tfidf" if TfidfVectorizer is not None else "hash"

        if self._provider == "tfidf":
            return self._embed_texts_tfidf(texts)

        return self._embed_texts_hash(texts)

    def _embed_query(self, query: str) -> Optional[np.ndarray]:
        if self._provider == "openai" and self._openai_client is not None:
            try:
                response = self._openai_client.embeddings.create(
                    model=self.openai_embedding_model,
                    input=query,
                )
                return np.asarray(response.data[0].embedding, dtype=np.float32)
            except Exception:
                self._provider = "tfidf" if TfidfVectorizer is not None else "hash"

        if self._provider == "tfidf":
            if self._vectorizer is None:
                return None
            vec = self._vectorizer.transform([query]).toarray()
            return np.asarray(vec[0], dtype=np.float32)

        return self._embed_texts_hash([query])[0]

    def _embed_texts_openai(self, texts: Sequence[str]) -> Optional[np.ndarray]:
        if self._openai_client is None:
            return None
        vectors: List[List[float]] = []
        batch_size = 64
        try:
            for i in range(0, len(texts), batch_size):
                batch = list(texts[i : i + batch_size])
                response = self._openai_client.embeddings.create(
                    model=self.openai_embedding_model,
                    input=batch,
                )
                vectors.extend(item.embedding for item in response.data)
            return np.asarray(vectors, dtype=np.float32)
        except Exception:
            return None

    def _embed_texts_tfidf(self, texts: Sequence[str]) -> np.ndarray:
        if TfidfVectorizer is None:
            return self._embed_texts_hash(texts)
        self._vectorizer = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), lowercase=True)
        matrix = self._vectorizer.fit_transform(texts)
        return np.asarray(matrix.toarray(), dtype=np.float32)

    def _embed_texts_hash(self, texts: Sequence[str]) -> np.ndarray:
        dim = 1024
        matrix = np.zeros((len(texts), dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,30}", text.lower())
            if not tokens:
                continue
            for token in tokens:
                digest = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16)
                col = digest % dim
                matrix[row_idx, col] += 1.0
            norm = np.linalg.norm(matrix[row_idx])
            if norm > 0:
                matrix[row_idx] /= norm
        return matrix

    def _save_tfidf_vectorizer(self) -> None:
        if self._vectorizer is None:
            return
        if not hasattr(self._vectorizer, "vocabulary_") or not hasattr(self._vectorizer, "idf_"):
            return
        payload = {
            "vocabulary": self._vectorizer.vocabulary_,
            "idf": self._vectorizer.idf_.tolist(),
        }
        with self.vectorizer_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle)

    def _load_tfidf_vectorizer(self) -> None:
        # Rebuilding TF-IDF is more reliable than restoring internals from disk.
        self._vectorizer = None

    @staticmethod
    def _cosine_scores(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        if matrix.size == 0:
            return np.array([], dtype=np.float32)
        query_norm = np.linalg.norm(query_vec)
        if query_norm == 0:
            return np.zeros(matrix.shape[0], dtype=np.float32)

        matrix_norms = np.linalg.norm(matrix, axis=1)
        denom = (matrix_norms * query_norm) + 1e-8
        return np.dot(matrix, query_vec) / denom

    @staticmethod
    def _hash_text(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    @staticmethod
    def _safe_read_text(path: Path) -> str:
        try:
            return path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            try:
                return path.read_text(encoding="latin-1")
            except OSError:
                return ""
        except OSError:
            return ""

    @staticmethod
    def _looks_binary(text: str) -> bool:
        return "\x00" in text

    @staticmethod
    def _detect_framework(text: str) -> str:
        lowered = text.lower()
        if "tensorflow" in lowered or "import tf" in lowered:
            return "tensorflow"
        if "torch" in lowered or "pytorch" in lowered:
            return "pytorch"
        if "jax" in lowered:
            return "jax"
        if "numpy" in lowered or "import np" in lowered:
            return "numpy"
        return "unknown"
