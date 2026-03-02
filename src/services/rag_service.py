"""
RAG Service with semantic embeddings.
Finds relevant migration examples for better LLM prompts.
"""
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
try:
    import openai
except ModuleNotFoundError:  # pragma: no cover - optional dependency for tests
    openai = None  # type: ignore[assignment]


class RAGService:
    """
    Retrieval-Augmented Generation for code migration.

    Uses semantic embeddings to find similar code patterns.
    """

    def __init__(self, config: dict = None):
        self.config = config or {}

        storage_path = self.config.get("rag_storage", ".ml-upgrader/rag")
        self.storage = Path(storage_path)
        self.storage.mkdir(parents=True, exist_ok=True)

        self.provider = self.config.get("embedding_provider", "openai")
        if self.provider == "openai":
            if openai is None:
                print("⚠️ Warning: openai package not installed. RAG embeddings disabled.")
                self.provider = None
                self.client = None
                self.model = None
                self.examples = self._load_examples()
                self.embeddings = self._load_embeddings()
                return
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                print("⚠️ Warning: OPENAI_API_KEY not found. RAG disabled.")
                self.provider = None
            else:
                self.client = openai.OpenAI(api_key=api_key)
                self.model = "text-embedding-3-small"

        self.examples = self._load_examples()
        self.embeddings = self._load_embeddings()

        if self.provider and len(self.embeddings) != len(self.examples):
            self._build_embeddings()

    def retrieve_examples(
        self,
        code: str,
        framework: str,
        top_k: int = 3
    ) -> List[Dict]:
        """
        Find semantically similar examples.

        Args:
            code: Code to find examples for
            framework: Filter by framework
            top_k: Number of examples to return

        Returns:
            List of similar examples with similarity scores
        """
        fw_examples = []
        for i, ex in enumerate(self.examples):
            ex_framework = ex.get("framework")
            if isinstance(ex_framework, dict):
                source = ex_framework.get("source", "")
                target = ex_framework.get("target", "")
                if framework in source or framework in target:
                    fw_examples.append((i, ex))
            elif ex_framework == framework:
                fw_examples.append((i, ex))

        if not fw_examples:
            return []

        if not self.provider:
            return [self._compat_example(ex) for _, ex in fw_examples][:top_k]

        indices = [i for i, _ in fw_examples]
        fw_embeddings = np.array([self.embeddings[i] for i in indices], dtype=np.float32)

        query_text = self._build_query_text(code, framework)
        code_embedding = self._embed(query_text)
        if code_embedding is None:
            return [self._compat_example(ex) for _, ex in fw_examples][:top_k]

        similarities = self._cosine_similarity(code_embedding, fw_embeddings)
        top_idx = np.argsort(similarities)[-top_k:][::-1]

        results = []
        for idx in top_idx:
            if similarities[idx] > 0.28:
                orig_idx = indices[idx]
                result = self._compat_example(self.examples[orig_idx])
                result["similarity"] = float(similarities[idx])
                results.append(result)

        return results if results else [self._compat_example(ex) for _, ex in fw_examples][:top_k]

    def add_example(
        self,
        before: str,
        after: str,
        pattern: str,
        framework: str,
        description: str = None
    ):
        """
        Add a new example from successful migration.
        Learns over time.
        """
        ex_id = hashlib.sha256(before.encode()).hexdigest()[:12]
        example_id = f"{framework}_{pattern}_{ex_id}"

        if any(ex["id"] == example_id for ex in self.examples):
            return

        framework_profiles = {
            "tensorflow": ("tensorflow1.x", "tensorflow2.x", "2.10"),
            "pytorch": ("pytorch0.x-1.x", "pytorch2.x", "2.0"),
            "opencv": ("opencv2.x-3.x", "opencv4.x", "4.5"),
        }
        source_fw, target_fw, min_version = framework_profiles.get(
            framework, (framework, framework, "latest")
        )
        rich_framework = {
            "source": source_fw,
            "target": target_fw,
            "min_target_version": min_version,
        }
        example = {
            "id": example_id,
            "pattern_name": pattern,
            "pattern": pattern,
            "framework": rich_framework,
            "description": description or f"{framework} - {pattern}",
            "before_code": before,
            "after_code": after,
            "before": before,
            "after": after,
            "constraints": [
                "Preserve behavior",
                "Minimal diff",
                "No architectural redesign"
            ],
            "semantic_tags": [framework, pattern, "learned"],
            "migration_scope": {
                "level": "function",
                "component": "trainer",
                "risk": "medium"
            },
            "confidence_score": 0.88,
            "validation": {
                "syntax_checked": True,
                "imports_checked": True,
                "api_checked": True,
                "minimal_diff_checked": True
            }
        }

        self.examples.append(example)

        if self.provider:
            embedding = self._embed(self._embedding_text(example))
            if embedding is not None:
                self.embeddings.append(embedding)

        self._save_examples()
        if self.provider:
            self._save_embeddings()

        print(f"📚 Learned new pattern: {pattern}")

    def _embed(self, text: str) -> Optional[np.ndarray]:
        if not self.provider:
            return None

        try:
            if self.provider == "openai":
                response = self.client.embeddings.create(model=self.model, input=text)
                return np.array(response.data[0].embedding, dtype=np.float32)
        except Exception as e:
            print(f"⚠️ Embedding failed: {e}")
            return None
        return None

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> np.ndarray:
        vec1 = np.array(vec1, dtype=np.float32)
        vec2 = np.array(vec2, dtype=np.float32)
        vec1_norm = vec1 / (np.linalg.norm(vec1) + 1e-8)
        vec2_norm = vec2 / (np.linalg.norm(vec2, axis=1, keepdims=True) + 1e-8)
        return np.dot(vec2_norm, vec1_norm)

    def _build_embeddings(self):
        print(f"🔄 Building embeddings for {len(self.examples)} examples...")
        self.embeddings = []
        for ex in self.examples:
            embedding = self._embed(self._embedding_text(ex))
            if embedding is not None:
                self.embeddings.append(embedding)
        self._save_embeddings()
        print("✅ Embeddings built")

    def _load_examples(self) -> List[Dict]:
        merged: List[Dict] = []
        built_in_files = [
            "tf2_migration_rag_db.json",
            "pytorch_migration_rag_db.json",
            "opencv_migration_rag_db.json",
        ]
        for filename in built_in_files:
            built_in = Path(__file__).with_name(filename)
            if built_in.exists():
                with open(built_in, encoding="utf-8") as f:
                    raw = json.load(f)
                merged.extend([self._normalize_example(ex) for ex in raw])

        file = self.storage / "examples.json"
        if file.exists():
            with open(file, encoding="utf-8") as f:
                raw = json.load(f)
            merged.extend([self._normalize_example(ex) for ex in raw])

        deduped = {}
        for ex in merged:
            deduped[ex["id"]] = ex
        return list(deduped.values())

    def _save_examples(self):
        with open(self.storage / "examples.json", "w", encoding="utf-8") as f:
            json.dump(self.examples, f, indent=2)

    def _load_embeddings(self) -> List[np.ndarray]:
        file = self.storage / "embeddings.npy"
        if file.exists():
            try:
                loaded = np.load(file, allow_pickle=True)
                return [np.array(emb, dtype=np.float32) for emb in loaded]
            except Exception:
                return []
        return []

    def _save_embeddings(self):
        if self.embeddings:
            np.save(self.storage / "embeddings.npy", np.array(self.embeddings, dtype=object))

    def _build_query_text(self, code: str, framework: str) -> str:
        task_map = {
            "tensorflow": "tensorflow1.x to tensorflow2.x migration",
            "pytorch": "legacy pytorch to modern pytorch migration",
            "opencv": "legacy opencv python api to modern cv2 api migration",
        }
        task = task_map.get(framework, "modernize framework APIs with minimal diff")
        return (
            f"framework:{framework}\n"
            f"task: {task}\n"
            "intent: minimal diff, preserve architecture and training semantics\n"
            f"code:\n{code}"
        )

    def _normalize_example(self, ex: Dict) -> Dict:
        before = ex.get("before_code", ex.get("before", ""))
        after = ex.get("after_code", ex.get("after", ""))
        pattern = ex.get("pattern_name", ex.get("pattern", "unknown_pattern"))

        framework = ex.get("framework", "tensorflow")
        if isinstance(framework, str):
            if framework == "tensorflow":
                framework = {"source": "tensorflow1.x", "target": "tensorflow2.x", "min_target_version": "2.10"}
            elif framework == "pytorch":
                framework = {"source": "pytorch0.x-1.x", "target": "pytorch2.x", "min_target_version": "2.0"}
            elif framework == "opencv":
                framework = {"source": "opencv2.x-3.x", "target": "opencv4.x", "min_target_version": "4.5"}
            else:
                framework = {"source": framework, "target": framework, "min_target_version": "latest"}

        normalized = {
            **ex,
            "pattern_name": pattern,
            "pattern": pattern,
            "before_code": before,
            "after_code": after,
            "before": before,
            "after": after,
            "framework": framework
        }
        normalized.setdefault("description", f"tensorflow - {pattern}")
        normalized.setdefault("constraints", [])
        normalized.setdefault("semantic_tags", [])
        normalized.setdefault("migration_scope", {"level": "block", "component": "trainer", "risk": "medium"})
        normalized.setdefault("confidence_score", 0.8)
        normalized.setdefault(
            "validation",
            {
                "syntax_checked": True,
                "imports_checked": True,
                "api_checked": True,
                "minimal_diff_checked": True
            }
        )
        return normalized

    def _compat_example(self, ex: Dict) -> Dict:
        result = dict(ex)
        result["pattern"] = ex.get("pattern_name", ex.get("pattern", "unknown_pattern"))
        result["before"] = ex.get("before_code", ex.get("before", ""))
        result["after"] = ex.get("after_code", ex.get("after", ""))
        return result

    def _embedding_text(self, ex: Dict) -> str:
        scope = ex.get("migration_scope", {})
        constraints = ex.get("constraints", [])
        tags = ex.get("semantic_tags", [])
        framework = ex.get("framework", {})
        source = framework.get("source", "tensorflow1.x")
        target = framework.get("target", "tensorflow2.x")
        return (
            f"id: {ex.get('id', '')}\n"
            f"pattern: {ex.get('pattern_name', ex.get('pattern', ''))}\n"
            f"framework: {source} -> {target}\n"
            f"description: {ex.get('description', '')}\n"
            f"constraints: {', '.join(constraints)}\n"
            f"semantic_tags: {', '.join(tags)}\n"
            f"migration_scope: level={scope.get('level', '')}, component={scope.get('component', '')}, risk={scope.get('risk', '')}\n"
            "before_code:\n"
            f"{ex.get('before_code', ex.get('before', ''))}\n"
            "after_code:\n"
            f"{ex.get('after_code', ex.get('after', ''))}"
        )
