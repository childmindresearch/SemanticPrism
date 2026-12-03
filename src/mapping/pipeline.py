"""
Stage 5 Pipeline Orchestrator: Corpus Loading, Chunking, Resume Tracking,
Verbatim Chunk Consolidation, and Two-Pass Hardware-Batched Extraction via PrismRunner.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from enum import Enum
import gc
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import threading
import time
import traceback
from typing import Any, Dict, List, Optional, Set, Tuple, Type, Union

# Prevent PyTorch CUDA allocator fragmentation
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import pandas as pd
from pydantic import BaseModel

# Ensure repository root and sibling PrismRunner are importable
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_SIBLING_PRISMRUNNER = REPO_ROOT.parent / "PrismRunner"
if _SIBLING_PRISMRUNNER.exists() and str(_SIBLING_PRISMRUNNER) not in sys.path:
    sys.path.insert(0, str(_SIBLING_PRISMRUNNER))

try:
    from prismrunner import (
        ContextBudget,
        DatasetLoader,
        PrismPipeline,
        clear_device_memory,
    )
except ImportError:
    # Lightweight fallback stubs so zero-GPU CPU unit tests / CI run cleanly when PrismRunner is not installed
    class ContextBudget:  # type: ignore[no-redef]
        def __init__(self, model_context_limit: int, max_new_tokens: int = 512):
            self.max_input_tokens = max(512, model_context_limit - max_new_tokens - 256)

        @classmethod
        def from_tokenizer(cls, tokenizer: Any, context_limit: int, max_new_tokens: int = 512, **_: Any) -> "ContextBudget":
            return cls(context_limit, max_new_tokens=max_new_tokens)

    class DatasetLoader:  # type: ignore[no-redef]
        @staticmethod
        def load(file_path_or_data: Any, text_column: str = "report", id_column: str = "unique_val", limit: Optional[int] = None) -> List[Dict[str, Any]]:
            p = Path(file_path_or_data)
            df = pd.read_parquet(p) if p.suffix in (".parquet", ".pq") else pd.read_csv(p)
            if limit:
                df = df.head(limit)
            return [{"id": str(r.get(id_column, i)), "text": str(r.get(text_column, ""))} for i, (_, r) in enumerate(df.iterrows())]

    class PrismPipeline:  # type: ignore[no-redef]
        def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None, batch_size: Any = "auto", config: Optional[Dict[str, Any]] = None, **_: Any):
            self.config = config or {"model": {"name": model_name}, "inference": {"batch_size": batch_size}}
            self.model = None
            self.tokenizer = None
            self.device = device or "cpu"
            self.context_window = 4096
            self.engine = None

        def init_engine(self, *_: Any, **__: Any) -> Any:
            raise ImportError("PrismRunner is required for live LLM inference (`pip install -r requirements.txt`).")

        def run(self, input_data: Any = None, dry_run: bool = False, **_: Any) -> List[Dict[str, Any]]:
            if dry_run:
                return list(input_data or [])
            raise ImportError("PrismRunner is required for live LLM inference (`pip install -r requirements.txt`).")

    def clear_device_memory(*_: Any, **__: Any) -> None:  # type: ignore[misc]
        pass

try:
    from model_config import MODEL_NAME as _DEFAULT_MODEL_NAME
except Exception:
    _DEFAULT_MODEL_NAME = "Qwen/Qwen3.6-27B"

from src.mapping.aggregator import DataAggregator
from src.mapping.prompts import (
    STAGE5_USER_PROMPT_TEMPLATE,
    _format_type_annotation,
    build_extraction_prompt,
    build_triage_prompt,
    build_unified_extraction_prompt,
)
from src.mapping.schemas import (
    SchemaMeta,
    TriageResult,
    build_unified_envelope_model,
    get_child_schemas,
    get_top_level_schemas,
    load_schemas,
)

try:
    import tiktoken
    _TIKTOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")

    def estimate_tokens(text: str) -> int:
        """Counts exact tokens using tiktoken (cl100k_base)."""
        if not text:
            return 0
        return len(_TIKTOKEN_ENCODER.encode(text))
except ImportError:
    def estimate_tokens(text: str) -> int:
        """Heuristic-based estimation: 1 word ~ 1.3 tokens."""
        if not text:
            return 0
        return int(len(text.split()) * 1.3)


# ============================================================================
# LOGGING & CHECKPOINT UTILITIES
# ============================================================================

logger = logging.getLogger("SemanticPrism5")


def configure_logging(outputs_dir: Union[str, Path] = "outputs") -> Path:
    """Configures file and console logging under outputs/logs/."""
    out_base = Path(outputs_dir)
    log_dir = out_base / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "stage_05_extraction.log"

    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return log_file


def log_checkpoint(phase: str, message: str, print_checkpoints: bool = True) -> None:
    """Prints a formatted timestamped checkpoint message to stdout and logs it."""
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts} | Checkpoint | {phase}] {message}"
    if print_checkpoints:
        print(line, flush=True)
    logger.info(f"[{phase}] {message}")


# ============================================================================
# PHASE 2: CORPUS LOADING & WORD-WINDOW CHUNKING
# ============================================================================

def load_input_documents(
    input_source: Union[str, Path, pd.DataFrame, List[Dict[str, Any]]],
    id_column: str = "unique_val",
    text_column: str = "report",
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Loads input documents from a `.parquet`/`.pq`, `.csv`, `.json`/`.jsonl`,
    pandas DataFrame, list of dicts, or a directory of `.txt` files.
    Returns a standardized list of `{"id": str, "text": str}` dicts.
    """
    documents: List[Dict[str, Any]] = []

    if isinstance(input_source, pd.DataFrame):
        df = input_source
        if limit is not None and limit > 0:
            df = df.head(limit)
        for idx, row in df.iterrows():
            doc_id = str(row[id_column]) if id_column in df.columns and pd.notna(row[id_column]) else f"doc_{idx}"
            text_val = str(row[text_column]) if text_column in df.columns and pd.notna(row[text_column]) else ""
            if text_val.strip():
                documents.append({"id": doc_id, "text": text_val})
        return documents

    if isinstance(input_source, list):
        items = input_source[:limit] if (limit is not None and limit > 0) else input_source
        for idx, item in enumerate(items):
            if isinstance(item, dict):
                doc_id = str(item.get(id_column, f"doc_{idx}"))
                text_val = str(item.get(text_column, ""))
            else:
                doc_id = f"doc_{idx}"
                text_val = str(item)
            if text_val.strip():
                documents.append({"id": doc_id, "text": text_val})
        return documents

    path = Path(input_source)
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")

    if path.is_dir():
        txt_files = sorted(path.glob("*.txt"))
        if limit is not None and limit > 0:
            txt_files = txt_files[:limit]
        for txt_file in txt_files:
            text_val = txt_file.read_text(encoding="utf-8", errors="replace").strip()
            if text_val:
                documents.append({"id": txt_file.stem, "text": text_val})
        return documents

    # Delegate standard file formats (.parquet, .pq, .csv, .json, .jsonl, .txt) to PrismRunner's DatasetLoader
    records = DatasetLoader.load(
        file_path_or_data=path,
        text_column=text_column,
        id_column=id_column,
        limit=limit,
    )
    for idx, rec in enumerate(records):
        if isinstance(rec, dict):
            doc_id = str(rec.get("id", f"doc_{idx}"))
            text_val = str(rec.get("text", ""))
        else:
            doc_id = str(getattr(rec, "id", f"doc_{idx}"))
            text_val = str(getattr(rec, "text", ""))
        if text_val.strip():
            documents.append({"id": doc_id, "text": text_val})

    return documents


def chunk_text(
    text: str,
    chunk_size_words: int = 3000,
    chunk_overlap_words: int = 100,
) -> List[str]:
    """
    Adaptive document chunker:
      - Whole-Document Fast-Path: Any document with `<= chunk_size_words` words (all small and
        medium documents) is returned intact as `[text.strip()]`, preserving all original
        newlines, paragraphs, bullet lists, and section formatting.
      - Sentence-Boundary Windowing + Tail Absorption: For very long documents exceeding
        `chunk_size_words`, splits on sentence boundaries within a bounded lookahead window
        and absorbs tiny trailing remainders so no tiny orphan tail chunks are created.
    """
    if not text or not text.strip():
        return []

    stripped = text.strip()
    words = stripped.split()
    if len(words) <= chunk_size_words:
        return [stripped]

    sentence_endings = (".", "!", "?", '."', '!"', '?"', ".'", "!'", "?'", ".)", "!)")
    max_lookahead = min(80, max(10, chunk_size_words // 10))
    tail_absorption_words = max(chunk_overlap_words, chunk_size_words // 10)

    chunks: List[str] = []
    start = 0
    total_words = len(words)

    while start < total_words:
        base_end = min(start + chunk_size_words, total_words)
        end = base_end

        if end < total_words:
            # If the remaining tail after base_end is small, absorb it into this chunk
            if (total_words - base_end) <= tail_absorption_words:
                end = total_words
            else:
                lookahead_limit = min(total_words, base_end + max_lookahead)
                while end < lookahead_limit and not words[end - 1].endswith(sentence_endings):
                    end += 1
                if end == lookahead_limit and not words[end - 1].endswith(sentence_endings):
                    end = base_end
                if (total_words - end) <= tail_absorption_words:
                    end = total_words

        chunks.append(" ".join(words[start:end]))
        if end >= total_words:
            break
        start = max(start + 1, end - chunk_overlap_words)

    return chunks


# ============================================================================
# PHASE 3B: RESUME TRACKER & VERBATIM CHUNK CONSOLIDATION
# ============================================================================

class SafeJSONEncoder(json.JSONEncoder):
    """JSON encoder that safely serializes Enums, Pydantic models, sets, and paths."""
    def default(self, obj: Any) -> Any:
        if isinstance(obj, Enum):
            return obj.value
        if isinstance(obj, BaseModel):
            return obj.model_dump(mode="json")
        if isinstance(obj, (set, frozenset)):
            return list(obj)
        if isinstance(obj, Path):
            return str(obj)
        return super().default(obj)


def sanitize_filename(name: str) -> str:
    """Sanitizes a string to be safe for filesystem paths and filenames."""
    return re.sub(r"[^a-zA-Z0-9_\-\.]", "_", str(name))


def _compute_schema_hash(schema_meta: SchemaMeta) -> str:
    """
    Computes a process-deterministic `v2:` hash of a schema class's field names and canonical
    type/Enum annotations (independent of dynamic module names or `PYTHONHASHSEED`).
    """
    sig_items = sorted(
        f"{fname}:{_format_type_annotation(finfo.annotation)}"
        for fname, finfo in schema_meta.schema_cls.model_fields.items()
    )
    raw = f"{schema_meta.qualified_name}|" + "|".join(sig_items)
    return "v2:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class ResumeTracker:
    """
    High-throughput, thread-safe extraction progress tracker backed by an in-memory index
    and a single WAL SQLite database (`extraction_state.db`), with seamless read fallback
    to legacy `.completed.json` and `chunks/` files when resuming older runs.
    """

    def __init__(
        self,
        extracts_dir: Path,
        mode: str = "skip",
        state_db_path: Optional[Path] = None,
    ):
        self.extracts_dir = extracts_dir
        self.mode = mode
        self.extracts_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = state_db_path or (self.extracts_dir.parent / "extraction_state.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._closed: bool = False
        self._completed_by_doc: Dict[str, Set[str]] = defaultdict(set)
        self._completed_schema_hashes: Dict[Tuple[str, str], str] = {}
        self._populated_pairs: Set[Tuple[str, str]] = set()
        self._triage_done: Set[Tuple[str, int]] = set()
        self._chunk_done: Set[Tuple[str, str, int]] = set()
        self._legacy_checked_docs: Set[str] = set()

        self._conn = sqlite3.connect(str(self.db_path), timeout=60.0, check_same_thread=False)
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS triage_chunks (
                    doc_id TEXT NOT NULL,
                    chunk_idx INTEGER NOT NULL,
                    relevant_json TEXT NOT NULL,
                    PRIMARY KEY (doc_id, chunk_idx)
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_chunks (
                    doc_id TEXT NOT NULL,
                    qualified_name TEXT NOT NULL,
                    chunk_idx INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (doc_id, qualified_name, chunk_idx)
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS completed_doc_schemas (
                    doc_id TEXT NOT NULL,
                    qualified_name TEXT NOT NULL,
                    is_populated INTEGER NOT NULL DEFAULT 0,
                    schema_hash TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (doc_id, qualified_name)
                );
                """
            )
            existing_cols = {
                str(r[1]) for r in self._conn.execute("PRAGMA table_info(completed_doc_schemas)").fetchall()
            }
            if "schema_hash" not in existing_cols:
                self._conn.execute("ALTER TABLE completed_doc_schemas ADD COLUMN schema_hash TEXT NOT NULL DEFAULT '';")

            if self.mode == "overwrite":
                self._conn.execute("DELETE FROM triage_chunks;")
                self._conn.execute("DELETE FROM schema_chunks;")
                self._conn.execute("DELETE FROM completed_doc_schemas;")
                self._conn.commit()
            else:
                self._conn.commit()
                for d_id, q_name, is_pop, s_hash in self._conn.execute(
                    "SELECT doc_id, qualified_name, is_populated, schema_hash FROM completed_doc_schemas"
                ):
                    s_doc = str(d_id)
                    s_qn = str(q_name)
                    self._completed_by_doc[s_doc].add(s_qn)
                    self._completed_schema_hashes[(s_doc, s_qn)] = str(s_hash or "")
                    if is_pop:
                        self._populated_pairs.add((s_doc, s_qn))
                for d_id, c_idx in self._conn.execute("SELECT doc_id, chunk_idx FROM triage_chunks"):
                    self._triage_done.add((str(d_id), int(c_idx)))
                for d_id, q_name, c_idx in self._conn.execute(
                    "SELECT doc_id, qualified_name, chunk_idx FROM schema_chunks"
                ):
                    self._chunk_done.add((str(d_id), str(q_name), int(c_idx)))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._conn.commit()
                self._conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
                self._conn.close()
            except Exception:
                pass

    def get_doc_dir(self, doc_id: str) -> Path:
        return self.extracts_dir / sanitize_filename(doc_id)

    def get_manifest_path(self, doc_id: str) -> Path:
        return self.get_doc_dir(doc_id) / ".completed.json"

    def get_output_file(self, doc_id: str, schema_meta: SchemaMeta) -> Path:
        safe_doc_id = sanitize_filename(doc_id)
        filename = f"{safe_doc_id}__{schema_meta.module_name}__{schema_meta.name}.json"
        return self.get_doc_dir(doc_id) / filename

    def get_chunk_cache_dir(self, doc_id: str, schema_meta: SchemaMeta) -> Path:
        return self.get_doc_dir(doc_id) / "chunks" / sanitize_filename(schema_meta.qualified_name)

    def get_chunk_file(self, doc_id: str, schema_meta: SchemaMeta, chunk_idx: int) -> Path:
        safe_doc_id = sanitize_filename(doc_id)
        return self.get_chunk_cache_dir(doc_id, schema_meta) / f"{safe_doc_id}_chunk_{chunk_idx}.json"

    def is_chunk_completed(self, doc_id: str, schema_meta: SchemaMeta, chunk_idx: int) -> bool:
        if self.mode == "overwrite":
            return False
        key = (str(doc_id), schema_meta.qualified_name, int(chunk_idx))
        with self._lock:
            if key in self._chunk_done:
                return True
        return self.get_chunk_file(doc_id, schema_meta, chunk_idx).exists()

    def load_chunk_result(self, doc_id: str, schema_meta: SchemaMeta, chunk_idx: int) -> Optional[BaseModel]:
        s_doc = str(doc_id)
        q_name = schema_meta.qualified_name
        c_idx = int(chunk_idx)
        row = None
        with self._lock:
            if (s_doc, q_name, c_idx) in self._chunk_done:
                cur = self._conn.execute(
                    "SELECT payload_json FROM schema_chunks WHERE doc_id = ? AND qualified_name = ? AND chunk_idx = ?",
                    (s_doc, q_name, c_idx),
                )
                row = cur.fetchone()
        if row is not None:
            try:
                data = json.loads(row[0])
                if not data:
                    return None
                return schema_meta.schema_cls.model_validate(data)
            except Exception as e:
                logger.warning(f"Corrupted SQLite chunk cache ({s_doc}, {q_name}, {c_idx}): {e}")
                return None

        # Legacy fallback to per-chunk JSON file if present from an older run
        chunk_file = self.get_chunk_file(doc_id, schema_meta, chunk_idx)
        if not chunk_file.exists():
            return None
        try:
            data = json.loads(chunk_file.read_text(encoding="utf-8"))
            if not data:
                return None
            return schema_meta.schema_cls.model_validate(data)
        except Exception as e:
            logger.warning(f"Corrupted chunk cache {chunk_file}, will re-extract: {e}")
            return None

    def save_chunk_result(
        self,
        doc_id: str,
        schema_meta: SchemaMeta,
        chunk_idx: int,
        instance: Optional[BaseModel],
    ) -> Path:
        return self.save_chunk_results_batch(doc_id, chunk_idx, [(schema_meta, instance)])

    def save_chunk_results_batch(
        self,
        doc_id: str,
        chunk_idx: int,
        items: List[Tuple[SchemaMeta, Optional[BaseModel]]],
    ) -> Path:
        if not items:
            return self.db_path
        s_doc = str(doc_id)
        c_idx = int(chunk_idx)
        rows_to_write: List[Tuple[str, str, int, str]] = []
        for schema_meta, instance in items:
            q_name = schema_meta.qualified_name
            if instance is None or not has_extracted_content(instance):
                payload_str = "null"
            else:
                payload_str = json.dumps(instance.model_dump(mode="json"), cls=SafeJSONEncoder)
            rows_to_write.append((s_doc, q_name, c_idx, payload_str))

        with self._lock:
            if self._closed:
                return self.db_path
            self._conn.executemany(
                "INSERT OR REPLACE INTO schema_chunks (doc_id, qualified_name, chunk_idx, payload_json) VALUES (?, ?, ?, ?)",
                rows_to_write,
            )
            self._conn.commit()
            for _, q_name, _, _ in rows_to_write:
                self._chunk_done.add((s_doc, q_name, c_idx))
        return self.db_path

    def get_triage_chunk_file(self, doc_id: str, chunk_idx: int) -> Path:
        safe_doc_id = sanitize_filename(doc_id)
        return self.get_doc_dir(doc_id) / "chunks" / "_triage" / f"{safe_doc_id}_triage_chunk_{chunk_idx}.json"

    def is_triage_chunk_completed(self, doc_id: str, chunk_idx: int) -> bool:
        if self.mode == "overwrite":
            return False
        key = (str(doc_id), int(chunk_idx))
        with self._lock:
            if key in self._triage_done:
                return True
        return self.get_triage_chunk_file(doc_id, chunk_idx).exists()

    def load_triage_chunk_result(self, doc_id: str, chunk_idx: int) -> Optional[List[str]]:
        s_doc = str(doc_id)
        c_idx = int(chunk_idx)
        row = None
        with self._lock:
            if (s_doc, c_idx) in self._triage_done:
                cur = self._conn.execute(
                    "SELECT relevant_json FROM triage_chunks WHERE doc_id = ? AND chunk_idx = ?",
                    (s_doc, c_idx),
                )
                row = cur.fetchone()
        if row is not None:
            try:
                data = json.loads(row[0])
                if isinstance(data, list):
                    return [str(x).strip() for x in data if str(x).strip()]
                return []
            except Exception:
                return None

        # Legacy fallback to per-chunk triage JSON file
        triage_file = self.get_triage_chunk_file(doc_id, chunk_idx)
        if not triage_file.exists():
            return None
        try:
            data = json.loads(triage_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "relevant_schemas" in data and isinstance(data["relevant_schemas"], list):
                return [str(x).strip() for x in data["relevant_schemas"] if str(x).strip()]
            if isinstance(data, list):
                return [str(x).strip() for x in data if str(x).strip()]
            return []
        except Exception:
            return None

    def save_triage_chunk_result(
        self,
        doc_id: str,
        chunk_idx: int,
        relevant_schemas: List[str],
    ) -> Path:
        s_doc = str(doc_id)
        c_idx = int(chunk_idx)
        payload_str = json.dumps(list(relevant_schemas))
        with self._lock:
            if self._closed:
                return self.db_path
            self._conn.execute(
                "INSERT OR REPLACE INTO triage_chunks (doc_id, chunk_idx, relevant_json) VALUES (?, ?, ?)",
                (s_doc, c_idx, payload_str),
            )
            self._conn.commit()
            self._triage_done.add((s_doc, c_idx))
        return self.db_path

    def _hydrate_legacy_doc_if_needed(self, doc_id: str) -> None:
        s_doc = str(doc_id)
        if s_doc in self._legacy_checked_docs:
            return
        self._legacy_checked_docs.add(s_doc)
        manifest = self.get_manifest_path(doc_id)
        if manifest.exists():
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                legacy_done = set(data.get("completed_schemas", []))
                if legacy_done:
                    self._completed_by_doc[s_doc].update(legacy_done)
            except Exception:
                pass

    def get_completed_schemas(self, doc_id: str) -> Set[str]:
        if self.mode == "overwrite":
            return set()
        s_doc = str(doc_id)
        with self._lock:
            if s_doc not in self._completed_by_doc:
                self._hydrate_legacy_doc_if_needed(doc_id)
            return set(self._completed_by_doc.get(s_doc, set()))

    @staticmethod
    def _is_valid_json_file(path: Path) -> bool:
        if not path.exists():
            return False
        try:
            if path.stat().st_size == 0:
                return False
            json.loads(path.read_text(encoding="utf-8"))
            return True
        except Exception:
            return False

    def is_schema_completed(self, doc_id: str, schema_meta: SchemaMeta) -> bool:
        if self.mode == "overwrite":
            return False
        s_doc = str(doc_id)
        q_name = schema_meta.qualified_name
        cur_hash = _compute_schema_hash(schema_meta)
        with self._lock:
            if q_name in self._completed_by_doc.get(s_doc, ()):
                prev_hash = self._completed_schema_hashes.get((s_doc, q_name), "")
                # Backward-compatible: empty prev_hash or legacy unprefixed salted hashes remain valid
                # (upgraded in-memory to v2), while true `v2:` schema-field changes invalidate cleanly.
                if prev_hash.startswith("v2:") and prev_hash != cur_hash:
                    self._completed_by_doc[s_doc].discard(q_name)
                    self._completed_schema_hashes.pop((s_doc, q_name), None)
                    self._populated_pairs.discard((s_doc, q_name))
                    if not self._closed:
                        self._conn.execute(
                            "DELETE FROM schema_chunks WHERE doc_id = ? AND qualified_name = ?",
                            (s_doc, q_name),
                        )
                        self._conn.commit()
                    stale_chunks = [k for k in self._chunk_done if k[0] == s_doc and k[1] == q_name]
                    for ck in stale_chunks:
                        self._chunk_done.discard(ck)
                    return False
                if prev_hash != cur_hash:
                    self._completed_schema_hashes[(s_doc, q_name)] = cur_hash
                if (s_doc, q_name) in self._populated_pairs:
                    out_file = self.get_output_file(doc_id, schema_meta)
                    if not self._is_valid_json_file(out_file):
                        self._completed_by_doc[s_doc].discard(q_name)
                        self._populated_pairs.discard((s_doc, q_name))
                        return False
                    return True
                return True
            self._hydrate_legacy_doc_if_needed(doc_id)
            if q_name in self._completed_by_doc.get(s_doc, ()):
                return self._is_valid_json_file(self.get_output_file(doc_id, schema_meta))
        return False

    def mark_schema_completed(
        self,
        doc_id: str,
        schema_meta: SchemaMeta,
        is_populated: bool = False,
    ) -> None:
        s_doc = str(doc_id)
        q_name = schema_meta.qualified_name
        pop_int = 1 if is_populated else 0
        s_hash = _compute_schema_hash(schema_meta)
        with self._lock:
            if not self._closed:
                self._conn.execute(
                    "INSERT OR REPLACE INTO completed_doc_schemas (doc_id, qualified_name, is_populated, schema_hash) VALUES (?, ?, ?, ?)",
                    (s_doc, q_name, pop_int, s_hash),
                )
                # Prune finalized intermediate chunk rows so extraction_state.db stays compact and instant on resume
                self._conn.execute(
                    "DELETE FROM schema_chunks WHERE doc_id = ? AND qualified_name = ?",
                    (s_doc, q_name),
                )
                self._conn.commit()
            self._completed_by_doc[s_doc].add(q_name)
            self._completed_schema_hashes[(s_doc, q_name)] = s_hash
            stale_chunks = [k for k in self._chunk_done if k[0] == s_doc and k[1] == q_name]
            for ck in stale_chunks:
                self._chunk_done.discard(ck)
            if is_populated:
                self._populated_pairs.add((s_doc, q_name))
            else:
                self._populated_pairs.discard((s_doc, q_name))

    def save_extraction(
        self,
        doc_id: str,
        schema_meta: SchemaMeta,
        extracted_data: Any,
    ) -> Path:
        out_file = self.get_output_file(doc_id, schema_meta)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        is_pop = bool(extracted_data)
        payload = json.dumps(extracted_data, indent=2, cls=SafeJSONEncoder)
        tmp_file = out_file.parent / f".{out_file.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            tmp_file.write_text(payload, encoding="utf-8")
            os.replace(tmp_file, out_file)
        finally:
            if tmp_file.exists():
                try:
                    tmp_file.unlink()
                except Exception:
                    pass
        self.mark_schema_completed(doc_id, schema_meta, is_populated=is_pop)
        return out_file


def _is_empty_value(val: Any) -> bool:
    """Checks if an extracted field value is null or empty."""
    if val is None:
        return True
    if isinstance(val, (str, list, dict, set, tuple)) and len(val) == 0:
        return True
    if isinstance(val, BaseModel):
        return not has_extracted_content(val)
    return False


def has_extracted_content(instance: BaseModel) -> bool:
    """
    Returns True if the Pydantic model instance has at least one non-null, non-empty field.
    """
    for field_name in type(instance).model_fields:
        val = getattr(instance, field_name, None)
        if isinstance(val, list):
            non_empty_items = [item for item in val if not _is_empty_value(item)]
            if non_empty_items:
                return True
        elif not _is_empty_value(val):
            return True
    return False


def _canonical_key(item: Any) -> str:
    """Generates a deterministic canonical JSON string key for deduplicating list items."""
    if isinstance(item, BaseModel):
        return json.dumps(item.model_dump(mode="json"), sort_keys=True, cls=SafeJSONEncoder)
    if isinstance(item, (dict, list)):
        return json.dumps(item, sort_keys=True, cls=SafeJSONEncoder)
    if isinstance(item, Enum):
        return f"enum:{item.value}"
    if isinstance(item, str):
        return f"str:{' '.join(item.split()).lower()}"
    return f"{type(item).__name__}:{item}"


def _norm_scalar_for_overlap(val: Any) -> Any:
    if isinstance(val, Enum):
        val = val.value
    if isinstance(val, str):
        return " ".join(val.split()).lower()
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return val


def _models_are_overlap_compatible(a: BaseModel, b: BaseModel) -> bool:
    """
    Returns True if `a` and `b` are instances of the same BaseModel class that share at least
    one non-empty scalar anchor attribute and have ZERO conflicting scalar or nested BaseModel
    fields (identifying chunk-overlap partial vs. full extractions of the same entity).
    """
    if type(a) is not type(b):
        return False
    shared_scalar_anchors = 0
    for f_name in type(a).model_fields:
        va = getattr(a, f_name, None)
        vb = getattr(b, f_name, None)
        if _is_empty_value(va) or _is_empty_value(vb):
            continue
        if isinstance(va, list) or isinstance(vb, list) or isinstance(va, dict) or isinstance(vb, dict):
            continue
        if isinstance(va, BaseModel) and isinstance(vb, BaseModel):
            if not _models_are_overlap_compatible(va, vb):
                return False
            shared_scalar_anchors += 1
            continue
        if _norm_scalar_for_overlap(va) != _norm_scalar_for_overlap(vb):
            return False
        shared_scalar_anchors += 1
    return shared_scalar_anchors >= 1


def merge_pydantic_instances(
    instances: List[BaseModel],
    schema_cls: Type[BaseModel],
) -> Optional[BaseModel]:
    """
    Consolidates multiple chunk-level Pydantic model instances into a single document-level
    instance WITHOUT mathematical alteration, averaging, or string modification:
      - `list` fields: concatenates and deduplicates items while preserving exact extraction order.
      - `dict` fields: merges keys in order without mutating values.
      - Nested `BaseModel` fields: recursively consolidates child fields.
      - Scalar fields (`str`, `int`, `float`, `bool`, `Enum`): retains the first non-null
        extracted value verbatim.
    """
    valid_instances = [inst for inst in instances if inst is not None and has_extracted_content(inst)]
    if not valid_instances:
        return None

    if len(valid_instances) == 1:
        return valid_instances[0]

    merged_data: Dict[str, Any] = {}

    for field_name, field_info in schema_cls.model_fields.items():
        field_values = [
            getattr(inst, field_name, None)
            for inst in valid_instances
            if getattr(inst, field_name, None) is not None
        ]

        if not field_values:
            merged_data[field_name] = None
            continue

        first_val = field_values[0]

        # Case 1: List fields -> concatenate & deduplicate preserving order (with overlap subsumption for List[BaseModel])
        if isinstance(first_val, list):
            combined_list: List[Any] = []
            seen_keys: Set[str] = set()
            for val_list in field_values:
                if not isinstance(val_list, list):
                    continue
                for item in val_list:
                    if _is_empty_value(item):
                        continue
                    if isinstance(item, BaseModel):
                        merged_into_existing = False
                        for idx_existing, existing_item in enumerate(combined_list):
                            if isinstance(existing_item, BaseModel) and _models_are_overlap_compatible(existing_item, item):
                                merged_pair = merge_pydantic_instances([existing_item, item], type(existing_item))
                                if merged_pair is not None:
                                    combined_list[idx_existing] = merged_pair
                                    merged_into_existing = True
                                    break
                        if not merged_into_existing:
                            key = _canonical_key(item)
                            if key not in seen_keys:
                                seen_keys.add(key)
                                combined_list.append(item)
                    else:
                        key = _canonical_key(item)
                        if key not in seen_keys:
                            seen_keys.add(key)
                            combined_list.append(item)
            merged_data[field_name] = combined_list

        # Case 2: Dict fields -> merge keys in order
        elif isinstance(first_val, dict):
            combined_dict: Dict[Any, Any] = {}
            for val_dict in field_values:
                if isinstance(val_dict, dict):
                    for k, v in val_dict.items():
                        if k not in combined_dict and not _is_empty_value(v):
                            combined_dict[k] = v
            merged_data[field_name] = combined_dict

        # Case 3: Nested BaseModel -> recursively merge
        elif isinstance(first_val, BaseModel):
            child_cls = type(first_val)
            nested_models = [v for v in field_values if isinstance(v, BaseModel)]
            merged_data[field_name] = merge_pydantic_instances(nested_models, child_cls)

        # Case 4: Scalar (str, int, float, bool, Enum) -> retain first non-null value verbatim
        else:
            chosen_scalar = None
            for v in field_values:
                if not _is_empty_value(v):
                    chosen_scalar = v
                    break
            merged_data[field_name] = chosen_scalar

    try:
        return schema_cls.model_validate(merged_data)
    except Exception:
        return schema_cls(**merged_data)


# ============================================================================
# MAIN STAGE 5 PIPELINE ORCHESTRATOR (POWERED BY PRISMRUNNER)
# ============================================================================

def _get_gpu_vram_summary() -> str:
    """Returns a concise summary of active accelerator memory (free/total VRAM) for diagnostics."""
    try:
        import torch
        if torch.cuda.is_available():
            dev_idx = torch.cuda.current_device()
            dev_name = torch.cuda.get_device_name(dev_idx)
            free_b, total_b = torch.cuda.mem_get_info(dev_idx)
            return f"CUDA GPU '{dev_name}' ({free_b / (1024**3):.1f} GB free / {total_b / (1024**3):.1f} GB total)"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "Apple Silicon (MPS Unified Memory)"
    except Exception:
        pass
    return "CPU Host Memory"


def _purge_failed_model_vram(prism_obj: Any, exc: Optional[BaseException] = None) -> str:
    """
    Completely releases partially loaded model tensors from GPU/CPU memory after a failed
    `from_pretrained` call by clearing exception traceback frames (`traceback.clear_frames`)
    before invoking garbage collection and CUDA/MPS cache flushing.
    """
    if prism_obj is not None:
        prism_obj.engine = None
        prism_obj.model = None
        prism_obj.tokenizer = None
    if exc is not None and getattr(exc, "__traceback__", None) is not None:
        try:
            traceback.clear_frames(exc.__traceback__)
        except Exception:
            pass
    gc.collect()
    gc.collect()
    clear_device_memory()
    return _get_gpu_vram_summary()


def _validate_no_meta_or_disk_offload(prism_obj: Any, model_label: str) -> None:
    """
    Verifies that the loaded model has no parameters on the PyTorch 'meta' (disk-offloaded)
    device, which would otherwise fail during `model.generate()` with
    `RuntimeError: Tensor.item() cannot be called on meta tensors`.
    """
    dev_str = str(getattr(prism_obj, "device", "") or "")
    if dev_str.startswith("meta"):
        raise RuntimeError(
            f"Model '{model_label}' spilled onto the 'meta' (disk offload) device due to insufficient GPU VRAM."
        )
    model = getattr(prism_obj, "model", None)
    if model is not None:
        hf_map = getattr(model, "hf_device_map", None)
        if isinstance(hf_map, dict):
            offloaded_modules = [k for k, v in hf_map.items() if str(v) in ("disk", "meta")]
            if offloaded_modules:
                raise RuntimeError(
                    f"Model '{model_label}' had {len(offloaded_modules)} module(s) offloaded to disk/meta "
                    f"(e.g. {offloaded_modules[:3]}) due to insufficient GPU VRAM."
                )
        for param in model.parameters():
            if getattr(param, "is_meta", False) or (getattr(param, "device", None) is not None and param.device.type == "meta"):
                raise RuntimeError(
                    f"Model '{model_label}' has parameters on the 'meta' device due to insufficient GPU VRAM."
                )


_HAS_CAUSAL_CONV1D: bool = importlib.util.find_spec("causal_conv1d") is not None


def resolve_stage5_batch_size(
    requested_batch_size: Union[int, str],
    model: Any,
    device: Any,
    items: List[Dict[str, Any]],
    sys_prompt_tokens: int = 1024,
    max_new_tokens: int = 1024,
    max_batch_size: int = 24,
) -> int:
    """
    Computes a safe integer `batch_size` from Grouped-Query Attention (GQA) KV-cache geometry,
    SwiGLU MLP prefill workspace, hybrid linear-attention (`Qwen3.5`/`Qwen3.6` Gated DeltaNet)
    float32 recurrent/conv state overhead, and live accelerator headroom when `requested_batch_size == 'auto'`.
    """
    if isinstance(requested_batch_size, int) and requested_batch_size > 0:
        return min(requested_batch_size, max(1, len(items))) if items else requested_batch_size
    if isinstance(requested_batch_size, str) and requested_batch_size.strip().isdigit():
        val = int(requested_batch_size.strip())
        if val > 0:
            return min(val, max(1, len(items))) if items else val

    if not items:
        return 1

    # Scan all items in O(N) via char length (4 chars ~ 1 token) and use p95/max so padded tail batches fit cleanly
    char_tok_lens = sorted(max(32, len(str(it.get("text", ""))) // 4) for it in items)
    q_idx = len(char_tok_lens) - 1 if len(char_tok_lens) <= 32 else min(len(char_tok_lens) - 1, int(0.98 * len(char_tok_lens)))
    tail_text_toks = char_tok_lens[q_idx]
    est_prompt_toks = sys_prompt_tokens + tail_text_toks + 96
    est_total_toks = est_prompt_toks + max(64, max_new_tokens)

    # Extract GQA + hybrid linear-attention geometry from model.config (or nested text_config)
    raw_cfg = getattr(model, "config", None)
    cfg = getattr(raw_cfg, "text_config", None) or raw_cfg
    num_layers = int(getattr(cfg, "num_hidden_layers", 48) or 48)
    layer_types = getattr(cfg, "layer_types", None)
    linear_layers = 0
    if isinstance(layer_types, (list, tuple)) and layer_types:
        linear_layers = sum(1 for lt in layer_types if "linear" in str(lt).lower())
        kv_layers = max(1, len(layer_types) - linear_layers)
    else:
        kv_layers = max(1, num_layers)

    num_heads = int(getattr(cfg, "num_attention_heads", 32) or 32)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", None) or num_heads)
    hidden_size = int(getattr(cfg, "hidden_size", 5120) or 5120)
    head_dim = int(getattr(cfg, "head_dim", None) or max(64, hidden_size // max(1, num_heads)))
    inter_size = getattr(cfg, "intermediate_size", None)
    moe_inter = getattr(cfg, "moe_intermediate_size", None)
    experts_per_tok = getattr(cfg, "num_experts_per_tok", None)
    if isinstance(moe_inter, int) and moe_inter > 0 and isinstance(experts_per_tok, int) and experts_per_tok > 0:
        mlp_width = moe_inter * experts_per_tok
    elif isinstance(inter_size, int) and inter_size > 0:
        mlp_width = inter_size
    else:
        mlp_width = hidden_size * 3
    dtype_bytes = 2  # bf16 / fp16 KV-cache & activations

    kv_bytes_per_tok = 2 * kv_layers * num_kv_heads * head_dim * dtype_bytes
    kv_seq_bytes = est_total_toks * kv_bytes_per_tok

    # Single-layer SwiGLU MLP + QKV/O prefill workspace
    prefill_tok_bytes = (mlp_width * 3 + hidden_size * 4) * dtype_bytes
    fixed_seq_state_bytes = 0
    if linear_layers > 0:
        v_heads = int(getattr(cfg, "linear_num_value_heads", None) or num_heads)
        k_dim = int(getattr(cfg, "linear_key_head_dim", None) or head_dim)
        v_dim = int(getattr(cfg, "linear_value_head_dim", None) or head_dim)
        ssm_dtype = str(getattr(cfg, "mamba_ssm_dtype", "float32")).lower()
        ssm_bytes = 4 if "32" in ssm_dtype else 2
        fixed_seq_state_bytes = int(linear_layers * v_heads * k_dim * v_dim * ssm_bytes * 1.15)
        ref_mult = 6 if _HAS_CAUSAL_CONV1D else 14
        prefill_tok_bytes += v_heads * v_dim * 4 * ref_mult

    prefill_work_bytes = int(est_prompt_toks * prefill_tok_bytes * 1.25)
    per_seq_bytes = max(64 * 1024 * 1024, fixed_seq_state_bytes + kv_seq_bytes + prefill_work_bytes)

    dev_str = str(device or "").lower()
    try:
        import torch
        if ("cuda" in dev_str or (dev_str in ("", "auto") and torch.cuda.is_available())) and torch.cuda.is_available():
            dev_obj = device if isinstance(device, torch.device) else torch.device("cuda")
            free_b, _ = torch.cuda.mem_get_info(dev_obj)
            alloc_b = torch.cuda.memory_allocated(dev_obj)
            res_b = torch.cuda.memory_reserved(dev_obj)
            avail_b = free_b + max(0, res_b - alloc_b)
            usable_b = int(avail_b * 0.72)
            computed = max(1, min(max_batch_size, int(usable_b // per_seq_bytes)))
            return min(computed, len(items))
        if "mps" in dev_str and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            total_b = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            alloc_b = torch.mps.current_allocated_memory() if hasattr(torch.mps, "current_allocated_memory") else 0
            usable_b = max(1, int((total_b * 0.65 - alloc_b) * 0.70))
            computed = max(1, min(12, int(usable_b // per_seq_bytes)))
            return min(computed, len(items))
    except Exception:
        pass

    return min(max(1, min(4, (os.cpu_count() or 2) // 2)), len(items))


class SemanticPrismStage5Pipeline:
    """
    End-to-end Stage 5 Schema-Driven Extraction and Relational/Wide-Table Aggregation
    pipeline powered by PrismRunner.
    """

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL_NAME,
        device: str = "auto",
        torch_dtype: str = "auto",
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        attn_implementation: str = "auto",
        batch_size: Union[int, str] = "auto",
        temperature: float = 0.0,
        repetition_penalty: Optional[float] = 1.0,
        constrain_json: bool = True,
        context_window_cap: Union[int, str] = "auto",
        max_new_tokens: int = 1024,
        triage_max_new_tokens: int = 256,
        chunk_size_words: int = 3000,
        chunk_overlap_words: int = 100,
        enable_triage: bool = True,
        triage_threshold: int = 19,
        max_schemas_per_envelope: int = 6,
        checkpoint_wave_docs: int = 200,
        fallback_on_empty_triage: bool = False,
        schema_path: Union[str, Path] = "outputs/04_synthesis/schemas/master_ontology.py",
        target_class_name: Optional[str] = None,
        extract_mode: str = "unified",
        outputs_dir: Union[str, Path] = "outputs",
        save_llm_payloads: bool = True,
        resume_mode: str = "skip",
        manage_vram: bool = True,
        print_checkpoints: bool = True,
        generate_csv: bool = True,
        generate_sqlite: bool = True,
        generate_parquet: bool = True,
        db_filename: str = "aggregated_data.db",
        multi_table_relational: bool = True,
        consolidated_wide_table: bool = True,
        wide_table_name: str = "consolidated_wide",
        include_source_text: bool = False,
        drop_empty_records: bool = True,
        drop_empty_tables: bool = True,
    ):
        self.model_name = model_name
        self.configured_model_name: str = model_name
        self.fallback_used: bool = False
        self.fallback_reason: Optional[str] = None
        self.fallback_history: List[str] = []
        self.active_quantization: str = (
            "4-bit NF4" if load_in_4bit else ("8-bit" if load_in_8bit else f"native ({torch_dtype})")
        )
        self.device = device
        self.torch_dtype = torch_dtype
        self.load_in_4bit = load_in_4bit
        self.load_in_8bit = load_in_8bit
        self.attn_implementation = attn_implementation
        self.batch_size = batch_size
        self.temperature = temperature
        self.repetition_penalty: Optional[float] = (
            float(repetition_penalty)
            if (repetition_penalty is not None and float(repetition_penalty) > 1.0)
            else None
        )
        self.constrain_json = constrain_json
        self.context_window_cap = context_window_cap
        self.max_new_tokens = max_new_tokens
        self.triage_max_new_tokens = triage_max_new_tokens
        self.chunk_size_words = chunk_size_words
        self.chunk_overlap_words = chunk_overlap_words
        self.enable_triage = enable_triage
        self.triage_threshold = triage_threshold
        self.max_schemas_per_envelope = max(1, int(max_schemas_per_envelope))
        self.checkpoint_wave_docs = max(1, int(checkpoint_wave_docs))
        self.fallback_on_empty_triage = fallback_on_empty_triage
        self.schema_path = Path(schema_path)
        self.target_class_name = target_class_name
        self.extract_mode = extract_mode
        self.outputs_dir = Path(outputs_dir)
        self.save_llm_payloads = save_llm_payloads
        self.resume_mode = resume_mode
        self.manage_vram = manage_vram
        self.print_checkpoints = print_checkpoints

        # Aggregation settings
        self.generate_csv = generate_csv
        self.generate_sqlite = generate_sqlite
        self.generate_parquet = generate_parquet
        self.db_filename = db_filename
        self.multi_table_relational = multi_table_relational
        self.consolidated_wide_table = consolidated_wide_table
        self.wide_table_name = wide_table_name
        self.include_source_text = include_source_text
        self.drop_empty_records = drop_empty_records
        self.drop_empty_tables = drop_empty_tables

        # Standard Stage 5 directory layout under outputs/05_extraction
        self.stage5_dir = self.outputs_dir / "05_extraction"
        self.extracts_dir = self.stage5_dir / "extracts"
        self.tables_dir = self.stage5_dir / "aggregated_tables"
        self.payload_dir = self.outputs_dir / "payload_text" / "stage_05_extraction"

        self.extracts_dir.mkdir(parents=True, exist_ok=True)
        self.tables_dir.mkdir(parents=True, exist_ok=True)
        if self.save_llm_payloads:
            self.payload_dir.mkdir(parents=True, exist_ok=True)

        configure_logging(self.outputs_dir)
        self.tracker = ResumeTracker(self.extracts_dir, mode=self.resume_mode)

        # Initialize PrismRunner pipeline
        self.prism = PrismPipeline(
            model_name=self.model_name,
            device=self.device,
            batch_size=self.batch_size,
            config={
                "model": {
                    "name": self.model_name,
                    "device": self.device,
                    "torch_dtype": self.torch_dtype,
                    "load_in_4bit": self.load_in_4bit,
                    "load_in_8bit": self.load_in_8bit,
                    "attn_implementation": self.attn_implementation,
                },
                "inference": {
                    "batch_size": self.batch_size,
                    "max_new_tokens": self.max_new_tokens,
                    "temperature": self.temperature,
                    "repetition_penalty": self.repetition_penalty,
                    "constrain_json": self.constrain_json,
                },
            },
        )
        if isinstance(self.context_window_cap, int) and self.context_window_cap > 0:
            self.prism.config.setdefault("model", {})["context_window_cap"] = self.context_window_cap

        self._saved_payload_keys: Set[str] = set()
        self._state_lock = threading.Lock()

    def _log(self, phase: str, message: str) -> None:
        log_checkpoint(phase, message, print_checkpoints=self.print_checkpoints)

    def _maybe_save_payload(self, key: str, system_prompt: str, user_prompt: str) -> None:
        """Saves the first rendered prompt per schema/triage pass to `outputs/payload_text/stage_05_extraction/`."""
        if not self.save_llm_payloads or key in self._saved_payload_keys:
            return
        self._saved_payload_keys.add(key)
        safe_key = sanitize_filename(key)
        out_path = self.payload_dir / f"{safe_key}.txt"
        content = (
            f"=== SYSTEM PROMPT ===\n{system_prompt}\n\n"
            f"=== USER PROMPT ===\n{user_prompt}\n"
        )
        out_path.write_text(content, encoding="utf-8")

    def resolve_target_schemas(self) -> List[SchemaMeta]:
        """
        Loads schemas from `self.schema_path` (single `.py` file or directory of `.py` files)
        and filters them according to `self.target_class_name` and `self.extract_mode`.
        """
        all_schemas = load_schemas(
            self.schema_path,
            target_class=self.target_class_name,
            outputs_dir=self.outputs_dir,
        )
        top_level = get_top_level_schemas(all_schemas)
        children = get_child_schemas(all_schemas)

        self._log(
            "Phase 1: Schema Discovery",
            f"Loaded {len(all_schemas)} total BaseModel(s) from '{self.schema_path}' "
            f"({len(top_level)} top-level, {len(children)} child sub-models).",
        )

        if self.target_class_name:
            target_schemas = all_schemas
        elif self.extract_mode in ("unified", "top_level"):
            target_schemas = top_level if top_level else all_schemas
        elif self.extract_mode == "child":
            target_schemas = children
        else:
            target_schemas = all_schemas

        if not target_schemas:
            raise ValueError(
                f"No target schemas selected from '{self.schema_path}' with extract_mode='{self.extract_mode}'."
            )

        schema_names_preview = ", ".join(s.qualified_name for s in target_schemas[:10])
        if len(target_schemas) > 10:
            schema_names_preview += f", ... (+{len(target_schemas) - 10} more)"
        self._log(
            "Phase 1: Schema Discovery",
            f"Selected {len(target_schemas)} target schema(s) for extraction ({self.extract_mode}): [{schema_names_preview}]",
        )
        return target_schemas

    def _save_model_execution_metadata(self) -> None:
        """Saves Stage 5 model provenance & fallback details to `outputs/05_extraction/model_execution_metadata.json`."""
        meta_path = self.stage5_dir / "model_execution_metadata.json"
        meta_payload = {
            "stage": "stage_5_mapping",
            "configured_model": self.configured_model_name,
            "active_model": self.model_name,
            "quantization_or_dtype": self.active_quantization,
            "device": str(getattr(self.prism, "device", self.device)),
            "effective_context_window": getattr(self.prism, "context_window", 32768),
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "fallback_history": self.fallback_history,
            "timestamp": datetime.now().isoformat(),
        }
        try:
            with open(meta_path, "w", encoding="utf-8") as mf:
                json.dump(meta_payload, mf, indent=2)
        except Exception:
            pass

    def _ensure_engine_loaded(self, dry_run: bool = False) -> None:
        """
        Ensures the PrismPipeline engine is loaded onto a valid accelerator device (never 'meta'/disk).
        If the primary model exceeds available GPU VRAM, explicitly purges traceback frames
        to free 100% of partially allocated GPU tensors before executing the fallback chain.
        """
        if dry_run:
            self._save_model_execution_metadata()
            return
        if self.prism.engine is not None:
            return
        if self.manage_vram:
            clear_device_memory()
        vram_info = _get_gpu_vram_summary()
        self._log("Phase 3: Engine Init", f"Loading LLM '{self.model_name}' [{vram_info}]...")

        def _try_load(candidate_model: str, use_4bit: bool) -> None:
            self.prism.config.setdefault("model", {})["name"] = candidate_model
            self.prism.config["model"]["load_in_4bit"] = use_4bit
            self.prism.init_engine(
                model_name=candidate_model,
                batch_size=self.batch_size,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                repetition_penalty=self.repetition_penalty,
            )
            _validate_no_meta_or_disk_offload(self.prism, candidate_model)

        try:
            _try_load(self.model_name, self.load_in_4bit)
        except Exception as load_err:
            primary_err_msg = str(load_err).strip()
            vram_after = _purge_failed_model_vram(self.prism, load_err)
            del load_err
            self.fallback_history.append(
                f"Primary model '{self.configured_model_name}' (4bit={self.load_in_4bit}) failed: {primary_err_msg}"
            )
            self._log(
                "Phase 3: Engine Init",
                f"Warning: Primary model '{self.configured_model_name}' could not fit on device ({primary_err_msg}). "
                f"VRAM after cleanup: {vram_after}",
            )

            loaded = False
            lower_cfg = self.configured_model_name.lower()
            is_moe = "moe" in lower_cfg or "-a3b" in lower_cfg

            if not self.load_in_4bit and not is_moe:
                self._log(
                    "Phase 3: Engine Init",
                    f"Retrying '{self.configured_model_name}' with 4-bit quantization (load_in_4bit=True)...",
                )
                try:
                    _try_load(self.configured_model_name, use_4bit=True)
                    loaded = True
                    self.model_name = self.configured_model_name
                    self.fallback_used = True
                    self.active_quantization = "4-bit NF4 (auto-fallback)"
                    self.fallback_reason = (
                        f"Configured model '{self.configured_model_name}' exceeded GPU VRAM in default precision "
                        f"({primary_err_msg}); automatically loaded in 4-bit NF4 quantization."
                    )
                except Exception as q4_err:
                    q4_msg = str(q4_err).strip()
                    vram_after = _purge_failed_model_vram(self.prism, q4_err)
                    del q4_err
                    self.fallback_history.append(f"4-bit '{self.configured_model_name}' failed: {q4_msg}")
                    self._log("Phase 3: Engine Init", f"4-bit load attempt failed ({q4_msg}). VRAM: {vram_after}")

            if not loaded:
                for fb_model, fb_desc in (
                    ("Qwen/Qwen2.5-14B-Instruct", "14B dense fallback (~29 GB VRAM)"),
                    ("Qwen/Qwen2.5-7B-Instruct", "7B dense fallback (~15 GB VRAM)"),
                    ("Qwen/Qwen2.5-3B-Instruct", "3B lightweight fallback (~6 GB VRAM)"),
                ):
                    if fb_model == self.configured_model_name:
                        continue
                    self._log("Phase 3: Engine Init", f"Attempting fallback model '{fb_model}' ({fb_desc})...")
                    try:
                        _try_load(fb_model, use_4bit=self.load_in_4bit)
                        loaded = True
                        self.model_name = fb_model
                        self.fallback_used = True
                        self.active_quantization = (
                            "4-bit NF4" if self.load_in_4bit else ("8-bit" if self.load_in_8bit else f"native ({self.torch_dtype})")
                        )
                        self.fallback_reason = (
                            f"Configured model '{self.configured_model_name}' failed to load ({primary_err_msg}); "
                            f"automatically fell back to '{fb_model}' ({fb_desc})."
                        )
                        break
                    except Exception as fb_err:
                        fb_msg = str(fb_err).strip()
                        vram_after = _purge_failed_model_vram(self.prism, fb_err)
                        del fb_err
                        self.fallback_history.append(f"Fallback '{fb_model}' failed: {fb_msg}")
                        self._log("Phase 3: Engine Init", f"Fallback '{fb_model}' failed ({fb_msg}). VRAM: {vram_after}")

            if not loaded:
                raise RuntimeError(
                    f"Stage 5 could not load configured model '{self.configured_model_name}' or any fallback model.\n"
                    f"History:\n  - " + "\n  - ".join(self.fallback_history)
                )

            self._log(
                "STAGE 5 MODEL FALLBACK NOTICE",
                f"Configured='{self.configured_model_name}' -> Active='{self.model_name}' [{self.active_quantization}]. "
                f"Reason: {self.fallback_reason}",
            )

        self._save_model_execution_metadata()

    def _safe_chunk_document(self, text: str) -> List[str]:
        """
        Splits document text into overlapping word chunks while enforcing `ContextBudget`
        safety against the model's true context window.
        """
        if isinstance(self.context_window_cap, int) and self.context_window_cap > 0:
            ctx_window = self.context_window_cap
        else:
            raw_ctx = getattr(self.prism, "context_window", 32768) or 32768
            # Before `init_engine()` (e.g. dry-run), PrismPipeline initializes `context_window = 4096`;
            # avoid clamping modern 32K-128K models to 4096 before engine load.
            if getattr(self.prism, "engine", None) is None and raw_ctx <= 4096:
                ctx_window = 32768
            else:
                ctx_window = raw_ctx

        try:
            budget = ContextBudget.from_tokenizer(
                tokenizer=getattr(self.prism, "tokenizer", None),
                context_limit=ctx_window,
                max_new_tokens=self.max_new_tokens,
            )
            # Reserve ~2,400 tokens for multi-schema system prompt instructions
            max_chunk_tokens = max(512, budget.max_input_tokens - 2400)
        except ValueError:
            max_chunk_tokens = max(512, ctx_window // 2)
        # Convert token cap to approximate word cap (1 word ~ 1.35 tokens)
        safe_word_cap = max(50, int(max_chunk_tokens / 1.35))
        effective_words = min(self.chunk_size_words, safe_word_cap)
        effective_overlap = min(self.chunk_overlap_words, max(0, effective_words // 3))
        return chunk_text(text, chunk_size_words=effective_words, chunk_overlap_words=effective_overlap)

    def _run_triage_pass(
        self,
        chunk_records: List[Dict[str, Any]],
        target_schemas: List[SchemaMeta],
        dry_run: bool = False,
    ) -> Dict[Tuple[str, int], List[SchemaMeta]]:
        """
        Executes Pass 3a (Fast Multi-Schema Relevance Triage) across all pending chunks
        in a single hardware-batched PrismRunner pass.
        """
        chunk_to_schemas: Dict[Tuple[str, int], List[SchemaMeta]] = {}
        use_triage = (
            self.enable_triage
            and len(target_schemas) >= self.triage_threshold
            and self.target_class_name is None
            and not (self.extract_mode == "unified" and len(target_schemas) <= self.max_schemas_per_envelope)
        )

        if not use_triage:
            for rec in chunk_records:
                doc_id = rec["doc_id"]
                chunk_idx = rec["chunk_idx"]
                pending_for_doc = rec["pending_schemas"]
                chunk_to_schemas[(doc_id, chunk_idx)] = pending_for_doc
            return chunk_to_schemas

        # Only triage chunks that have at least one uncached schema and no cached triage file
        triage_inputs: List[Dict[str, Any]] = []
        triage_meta_by_id: Dict[str, Dict[str, Any]] = {}
        cached_triage_hits = 0
        for rec in chunk_records:
            rec_id = rec["id"]
            doc_id = rec["doc_id"]
            chunk_idx = rec["chunk_idx"]
            pending_for_doc: List[SchemaMeta] = rec["pending_schemas"]
            uncached = [
                s for s in pending_for_doc
                if not self.tracker.is_chunk_completed(doc_id, s, chunk_idx)
            ]
            if not uncached:
                # All pending schemas for this chunk already have cached chunk JSONs
                chunk_to_schemas[(doc_id, chunk_idx)] = pending_for_doc
            elif self.tracker.is_triage_chunk_completed(doc_id, chunk_idx):
                cached_names = self.tracker.load_triage_chunk_result(doc_id, chunk_idx) or []
                cached_names_lower = {n.strip().lower() for n in cached_names if n.strip()}
                matched = [
                    s for s in pending_for_doc
                    if s.name.lower() in cached_names_lower or s.qualified_name.lower() in cached_names_lower
                ]
                if not matched and self.fallback_on_empty_triage:
                    matched = pending_for_doc
                chunk_to_schemas[(doc_id, chunk_idx)] = matched
                cached_triage_hits += 1
            else:
                triage_inputs.append({"id": rec_id, "text": rec["text"]})
                triage_meta_by_id[rec_id] = rec

        if cached_triage_hits > 0:
            self._log(
                "Phase 3a: Schema Triage",
                f"Resumed {cached_triage_hits} already-triaged chunk(s) from disk cache.",
            )

        if not triage_inputs:
            return chunk_to_schemas

        triage_sys_prompt = build_triage_prompt(target_schemas)
        triage_instruction = (
            "Identify all candidate schemas from the system prompt that have explicit factual "
            "information present in the text excerpt above. Return their exact class names in `relevant_schemas`."
        )

        if triage_inputs:
            self._maybe_save_payload(
                "_SCHEMA_RELEVANCE_TRIAGE",
                triage_sys_prompt,
                f"Document Excerpt:\n{triage_inputs[0]['text']}\n\nInstruction:\n{triage_instruction}",
            )

        total_triage_chunks = len(triage_inputs)
        triage_sys_tokens = estimate_tokens(triage_sys_prompt)
        triage_batch_size = resolve_stage5_batch_size(
            requested_batch_size=self.batch_size,
            model=getattr(self.prism, "model", None),
            device=getattr(self.prism, "device", self.device),
            items=triage_inputs,
            sys_prompt_tokens=triage_sys_tokens,
            max_new_tokens=self.triage_max_new_tokens,
            max_batch_size=32,
        )
        self._log(
            "Phase 3a: Schema Triage",
            f"Running batched relevance triage across {total_triage_chunks} chunk(s) "
            f"against {len(target_schemas)} candidate schemas (batch_size={triage_batch_size})...",
        )

        triage_start_ts = time.time()
        triage_done_count = 0

        def _on_triage_batch_start(batch_idx: int, total_batches: int, batch_records: List[Any]) -> None:
            self._log(
                "Phase 3a: Schema Triage",
                f"Batch {batch_idx + 1}/{total_batches} starting (batch_size={len(batch_records)} chunk(s))...",
            )

        def _on_triage_chunk_done(annotated_chunk: Dict[str, Any]) -> None:
            nonlocal triage_done_count
            rec_id = str(annotated_chunk.get("record_id") or annotated_chunk.get("id") or "")
            rec = triage_meta_by_id.get(rec_id)
            if not rec:
                return
            doc_id = rec["doc_id"]
            chunk_idx = rec["chunk_idx"]
            pending_for_doc: List[SchemaMeta] = rec["pending_schemas"]
            parsed_items = annotated_chunk.get("parsed_items") or annotated_chunk.get("extracted_items") or []
            selected_names_lower: Set[str] = set()
            for item in parsed_items:
                if isinstance(item, dict):
                    names = item.get("relevant_schemas", [])
                elif isinstance(item, TriageResult):
                    names = item.relevant_schemas
                else:
                    names = []
                if isinstance(names, list):
                    for n in names:
                        if isinstance(n, str) and n.strip():
                            selected_names_lower.add(n.strip().lower())
            matched = [
                s for s in pending_for_doc
                if s.name.lower() in selected_names_lower or s.qualified_name.lower() in selected_names_lower
            ]
            if not matched and self.fallback_on_empty_triage:
                matched = pending_for_doc
            self.tracker.save_triage_chunk_result(doc_id, chunk_idx, [s.name for s in matched])
            with self._state_lock:
                triage_done_count += 1
                cur_done = triage_done_count
                chunk_to_schemas[(doc_id, chunk_idx)] = matched
            elapsed = max(0.001, time.time() - triage_start_ts)
            rate = cur_done / elapsed
            remaining = max(0, total_triage_chunks - cur_done)
            eta_s = int(remaining / rate) if rate > 0 else 0
            pct = (100.0 * cur_done) / max(1, total_triage_chunks)
            matched_str = ", ".join(s.name for s in matched) if matched else "none"
            self._log(
                "Phase 3a: Schema Triage",
                f"Chunk {cur_done}/{total_triage_chunks} ({pct:.1f}%) | "
                f"Doc '{doc_id}' chunk #{chunk_idx} -> [{matched_str}] "
                f"| {rate:.2f} ch/s | ETA {eta_s}s",
            )

        triage_results = self.prism.run(
            input_data=triage_inputs,
            id_column="id",
            text_column="text",
            task="extract",
            schema_cls=TriageResult,
            prompt_template=STAGE5_USER_PROMPT_TEMPLATE,
            system_prompt=triage_sys_prompt,
            instruction=triage_instruction,
            max_new_tokens=self.triage_max_new_tokens,
            temperature=self.temperature,
            repetition_penalty=self.repetition_penalty,
            batch_size=triage_batch_size,
            chunk=False,
            as_array=False,
            constrain_json=self.constrain_json,
            dedup=False,
            dry_run=dry_run,
            on_batch_start=_on_triage_batch_start,
            on_chunk_processed=_on_triage_chunk_done,
        )

        if dry_run:
            for rec_id, rec in triage_meta_by_id.items():
                chunk_to_schemas[(rec["doc_id"], rec["chunk_idx"])] = rec["pending_schemas"]
            return chunk_to_schemas

        # Map any remaining returned results not already handled by streaming callback
        results_by_id = {
            str(res.get("record_id") or res.get("id") or ""): res
            for res in triage_results
        }
        total_selected = 0

        for rec_id, rec in triage_meta_by_id.items():
            doc_id = rec["doc_id"]
            chunk_idx = rec["chunk_idx"]
            pending_for_doc: List[SchemaMeta] = rec["pending_schemas"]
            if (doc_id, chunk_idx) not in chunk_to_schemas:
                res = results_by_id.get(rec_id, {})
                extracted_items = res.get("extracted_items") or res.get("parsed_items") or []
                selected_names_lower: Set[str] = set()

                for item in extracted_items:
                    if isinstance(item, dict):
                        names = item.get("relevant_schemas", [])
                    elif isinstance(item, TriageResult):
                        names = item.relevant_schemas
                    else:
                        names = []
                    if isinstance(names, list):
                        for n in names:
                            if isinstance(n, str) and n.strip():
                                selected_names_lower.add(n.strip().lower())

                matched = [
                    s for s in pending_for_doc
                    if s.name.lower() in selected_names_lower
                    or s.qualified_name.lower() in selected_names_lower
                ]

                if not matched and self.fallback_on_empty_triage:
                    matched = pending_for_doc

                chunk_to_schemas[(doc_id, chunk_idx)] = matched
                self.tracker.save_triage_chunk_result(doc_id, chunk_idx, [s.name for s in matched])

            total_selected += len(chunk_to_schemas[(doc_id, chunk_idx)])

        total_possible = len(triage_inputs) * len(target_schemas)
        skipped_calls = max(0, total_possible - total_selected)
        self._log(
            "Phase 3a: Schema Triage",
            f"Triage complete: selected {total_selected}/{total_possible} (chunk, schema) pairs "
            f"(pruned {skipped_calls} irrelevant schema extraction call(s)).",
        )
        return chunk_to_schemas

    def run_extraction(
        self,
        documents: List[Dict[str, Any]],
        target_schemas: List[SchemaMeta],
        dry_run: bool = False,
    ) -> None:
        """
        Executes Two-Pass Hardware-Batched Extraction across all corpus documents and target schemas:
          1. Chunk documents & filter already-completed `(doc_id, schema)` pairs.
          2. Run Pass 3a (Fast Triage) across pending chunks.
          3. Run Pass 3b (Targeted Single-Schema Deep Extraction) batched per schema with
             streaming chunk-level disk caching.
          4. Run Pass 3c (Exact Verbatim Consolidation) via `merge_pydantic_instances` and
             write `<doc_id>__<module>__<Class>.json`.
        """
        # Step 1: Filter already-completed (doc_id, schema) pairs before loading the LLM
        if self.resume_mode == "overwrite":
            for doc in documents:
                doc_dir = self.tracker.get_doc_dir(str(doc["id"]))
                if doc_dir.exists():
                    shutil.rmtree(doc_dir, ignore_errors=True)

        pending_docs: List[Tuple[str, str, List[SchemaMeta]]] = []
        skipped_doc_schemas = 0
        for doc in documents:
            doc_id = str(doc["id"])
            text = str(doc["text"])
            pending = [
                s for s in target_schemas
                if not self.tracker.is_schema_completed(doc_id, s)
            ]
            skipped_doc_schemas += len(target_schemas) - len(pending)
            if not pending:
                continue
            if not text.strip():
                for s in pending:
                    self.tracker.save_extraction(doc_id, s, [])
                continue
            pending_docs.append((doc_id, text, pending))

        if skipped_doc_schemas > 0:
            self._log(
                "Phase 3: Resume Check",
                f"Skipped {skipped_doc_schemas} already-completed (document, schema) pair(s).",
            )

        if not pending_docs:
            self._log("Phase 3: Extraction", "All documents and schemas are already completed.")
            return

        # Load engine BEFORE chunking so `self.prism.context_window` reflects the true model context limit
        self._ensure_engine_loaded(dry_run=dry_run)

        schema_by_qname: Dict[str, SchemaMeta] = {s.qualified_name: s for s in target_schemas}
        max_per_env = max(1, self.max_schemas_per_envelope)
        static_bundles: List[List[SchemaMeta]] = [
            target_schemas[i : i + max_per_env]
            for i in range(0, len(target_schemas), max_per_env)
        ]
        schema_to_static_bundle: Dict[str, int] = {
            s.qualified_name: b_i
            for b_i, bundle in enumerate(static_bundles)
            for s in bundle
        }

        def _compute_adaptive_max_new_tokens(work_list: List[Dict[str, Any]], num_schemas_in_call: int) -> int:
            """
            Sizes `max_new_tokens` for sparse non-null JSON output (where absent fields are omitted
            rather than emitted as `"field": null`), preventing runaway batch stalls.
            """
            if not work_list:
                return self.max_new_tokens
            word_lengths = sorted(len(w["text"].split()) for w in work_list)
            p90_words = word_lengths[min(len(word_lengths) - 1, int(0.9 * len(word_lengths)))]
            if p90_words <= 250:
                estimated = 256 + (96 * num_schemas_in_call)
                return min(self.max_new_tokens, max(384, estimated))
            if num_schemas_in_call > 1:
                return min(max(self.max_new_tokens, 768), max(768, min(1024, 200 * num_schemas_in_call)))
            return min(self.max_new_tokens, 768)

        wave_size = max(1, self.checkpoint_wave_docs)
        doc_waves: List[List[Tuple[str, str, List[SchemaMeta]]]] = [
            pending_docs[w_i : w_i + wave_size]
            for w_i in range(0, len(pending_docs), wave_size)
        ]
        total_waves = len(doc_waves)
        total_consolidated_count = 0
        total_non_empty_count = 0

        for wave_idx, wave_docs in enumerate(doc_waves, start=1):
            if total_waves > 1:
                self._log(
                    "Phase 3: Checkpoint Wave",
                    f"Starting Wave {wave_idx}/{total_waves} ({len(wave_docs)} pending document(s))...",
                )

            doc_pending_schemas: Dict[str, List[SchemaMeta]] = {}
            all_chunk_records: List[Dict[str, Any]] = []
            doc_word_counts: List[int] = []
            whole_doc_count = 0

            for doc_id, text, pending in wave_docs:
                chunks = self._safe_chunk_document(text)
                if not chunks:
                    for s in pending:
                        self.tracker.save_extraction(doc_id, s, [])
                    continue

                doc_words = len(text.split())
                doc_word_counts.append(doc_words)
                if len(chunks) == 1:
                    whole_doc_count += 1

                doc_pending_schemas[doc_id] = pending

                for chunk_idx, ch_text in enumerate(chunks):
                    all_chunk_records.append(
                        {
                            "id": f"{doc_id}::chunk_{chunk_idx}",
                            "text": ch_text,
                            "doc_id": doc_id,
                            "chunk_idx": chunk_idx,
                            "pending_schemas": pending,
                        }
                    )

            if doc_word_counts:
                sorted_wc = sorted(doc_word_counts)
                min_w = sorted_wc[0]
                med_w = sorted_wc[len(sorted_wc) // 2]
                max_w = sorted_wc[-1]
                whole_pct = (100.0 * whole_doc_count) / max(1, len(doc_word_counts))
                wave_prefix = f"[Wave {wave_idx}/{total_waves}] " if total_waves > 1 else ""
                self._log(
                    "Phase 2: Corpus Chunking",
                    f"{wave_prefix}Prepared {len(all_chunk_records)} chunk(s) across {len(doc_word_counts)} pending doc(s) "
                    f"(target_chunk_words={self.chunk_size_words}; words/doc: min={min_w}, median={med_w}, max={max_w}; "
                    f"{whole_doc_count}/{len(doc_word_counts)} [{whole_pct:.1f}%] kept as whole single-chunk docs).",
                )

            if not all_chunk_records:
                continue

            # Pass 3a: Fast Relevance Triage (runs when candidate schemas >= triage_threshold)
            chunk_to_schemas = self._run_triage_pass(
                chunk_records=all_chunk_records,
                target_schemas=target_schemas,
                dry_run=dry_run,
            )

            chunk_text_lookup: Dict[Tuple[str, int], str] = {
                (rec["doc_id"], rec["chunk_idx"]): rec["text"]
                for rec in all_chunk_records
            }

            # Key chunk models by `chunk_idx` so multi-chunk documents ALWAYS merge in strict 0 -> 1 -> 2 order
            extracted_chunk_models: Dict[Tuple[str, str], Dict[int, BaseModel]] = defaultdict(dict)
            schema_work_queues: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            static_bundle_queues: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            remaining_doc_schema_chunks: Dict[Tuple[str, str], int] = defaultdict(int)
            finalized_doc_schemas: Set[Tuple[str, str]] = set()
            consolidated_count = 0
            non_empty_count = 0

            def _finalize_doc_schema_if_ready(doc_id_val: str, s_meta_val: SchemaMeta) -> None:
                nonlocal consolidated_count, non_empty_count, total_consolidated_count, total_non_empty_count
                key = (doc_id_val, s_meta_val.qualified_name)
                with self._state_lock:
                    if key in finalized_doc_schemas:
                        return
                    if remaining_doc_schema_chunks.get(key, 0) > 0:
                        return
                    finalized_doc_schemas.add(key)
                    chunk_map = extracted_chunk_models.pop(key, {})
                    ordered_chunk_instances = [chunk_map[c_i] for c_i in sorted(chunk_map.keys())]
                merged_doc_model = merge_pydantic_instances(ordered_chunk_instances, s_meta_val.schema_cls)
                if merged_doc_model is not None and has_extracted_content(merged_doc_model):
                    serialized = merged_doc_model.model_dump(mode="json")
                    out_f = self.tracker.save_extraction(doc_id_val, s_meta_val, serialized)
                    with self._state_lock:
                        non_empty_count += 1
                        consolidated_count += 1
                        total_non_empty_count += 1
                        total_consolidated_count += 1
                    status_label = "populated"
                else:
                    out_f = self.tracker.save_extraction(doc_id_val, s_meta_val, [])
                    with self._state_lock:
                        consolidated_count += 1
                        total_consolidated_count += 1
                    status_label = "empty"
                self._log(
                    "Phase 3c: Document Saved",
                    f"Consolidated doc '{doc_id_val}' for schema '{s_meta_val.name}' ({status_label}) -> {out_f.name}",
                )

            for (doc_id, chunk_idx), selected_schemas in chunk_to_schemas.items():
                ch_text = chunk_text_lookup[(doc_id, chunk_idx)]
                uncached_for_chunk: List[SchemaMeta] = []
                for s_meta in selected_schemas:
                    if self.tracker.is_chunk_completed(doc_id, s_meta, chunk_idx):
                        cached_inst = self.tracker.load_chunk_result(doc_id, s_meta, chunk_idx)
                        if cached_inst is not None and has_extracted_content(cached_inst):
                            extracted_chunk_models[(doc_id, s_meta.qualified_name)][int(chunk_idx)] = cached_inst
                    else:
                        remaining_doc_schema_chunks[(doc_id, s_meta.qualified_name)] += 1
                        uncached_for_chunk.append(s_meta)

                if not uncached_for_chunk:
                    continue

                if self.extract_mode == "unified" and len(target_schemas) > 1:
                    if len(uncached_for_chunk) == 1:
                        only_s = uncached_for_chunk[0]
                        schema_work_queues[only_s.qualified_name].append(
                            {
                                "id": f"{doc_id}::chunk_{chunk_idx}::{only_s.qualified_name}",
                                "text": ch_text,
                                "doc_id": doc_id,
                                "chunk_idx": int(chunk_idx),
                                "qualified_name": only_s.qualified_name,
                            }
                        )
                    else:
                        by_static_bundle: Dict[int, List[SchemaMeta]] = defaultdict(list)
                        for s_meta in uncached_for_chunk:
                            by_static_bundle[schema_to_static_bundle[s_meta.qualified_name]].append(s_meta)

                        for b_i, active_in_bundle in by_static_bundle.items():
                            static_bundle_queues[b_i].append(
                                {
                                    "id": f"{doc_id}::chunk_{chunk_idx}::static_bundle_{b_i}",
                                    "text": ch_text,
                                    "doc_id": doc_id,
                                    "chunk_idx": int(chunk_idx),
                                    "active_qnames": {s.qualified_name for s in active_in_bundle},
                                }
                            )
                else:
                    for s_meta in uncached_for_chunk:
                        schema_work_queues[s_meta.qualified_name].append(
                            {
                                "id": f"{doc_id}::chunk_{chunk_idx}::{s_meta.qualified_name}",
                                "text": ch_text,
                                "doc_id": doc_id,
                                "chunk_idx": int(chunk_idx),
                                "qualified_name": s_meta.qualified_name,
                            }
                        )

            if not dry_run:
                # Immediately finalize any (doc_id, schema) pairs that require 0 LLM chunk calls
                for doc_id, pending_list in doc_pending_schemas.items():
                    for s_meta in pending_list:
                        if remaining_doc_schema_chunks.get((doc_id, s_meta.qualified_name), 0) == 0:
                            _finalize_doc_schema_if_ready(doc_id, s_meta)

            # Pass 3b (Part 1): Fixed Static Unified Envelope Multi-Schema Extraction
            active_bundle_indices = sorted(k for k, v in static_bundle_queues.items() if v)
            total_unified_bundles = len(active_bundle_indices)
            for run_pos, b_i in enumerate(active_bundle_indices, start=1):
                bundle_work_items = static_bundle_queues[b_i]
                bundle_schemas = static_bundles[b_i]
                envelope_cls, field_to_schema = build_unified_envelope_model(bundle_schemas, bundle_index=b_i + 1)
                sys_prompt = build_unified_extraction_prompt(field_to_schema)
                schema_names_str = ", ".join(f"`{s.name}`" for s in bundle_schemas)
                instruction = (
                    f"Extract ONLY explicitly stated factual fields matching ({schema_names_str}) "
                    f"into a single sparse JSON object. Omit any unmentioned fields or absent domain schemas "
                    f"(return `{{}}` if none apply)."
                )

                effective_max_tokens = _compute_adaptive_max_new_tokens(bundle_work_items, len(bundle_schemas))
                bundle_sys_tokens = estimate_tokens(sys_prompt)
                bundle_batch_size = resolve_stage5_batch_size(
                    requested_batch_size=self.batch_size,
                    model=getattr(self.prism, "model", None),
                    device=getattr(self.prism, "device", self.device),
                    items=bundle_work_items,
                    sys_prompt_tokens=bundle_sys_tokens,
                    max_new_tokens=effective_max_tokens,
                    max_batch_size=24,
                )

                self._maybe_save_payload(
                    f"unified_envelope_bundle_{b_i + 1}",
                    sys_prompt,
                    f'Document Excerpt:\n"""\n{bundle_work_items[0]["text"]}\n"""\n\n{instruction}',
                )

                total_bundle_chunks = len(bundle_work_items)
                bundle_label = "+".join(s.name for s in bundle_schemas)
                self._log(
                    "Phase 3b: Unified Extraction",
                    f"[Static Bundle {run_pos}/{total_unified_bundles}] Extracting {len(bundle_schemas)} schemas "
                    f"({bundle_label}) across {total_bundle_chunks} chunk(s) "
                    f"(batch_size={bundle_batch_size}, max_new_tokens={effective_max_tokens})...",
                )

                work_meta_by_id = {w["id"]: w for w in bundle_work_items}
                prism_inputs = [{"id": w["id"], "text": w["text"]} for w in bundle_work_items]
                bundle_start_ts = time.time()
                bundle_done_chunks = 0
                handled_bundle_ids: Set[str] = set()

                def _on_unified_batch_start(
                    batch_idx: int,
                    total_batches: int,
                    batch_records: List[Any],
                    _pos: int = run_pos,
                    _label: str = bundle_label,
                ) -> None:
                    self._log(
                        "Phase 3b: Unified Extraction",
                        f"[Static Bundle {_pos}/{total_unified_bundles} '{_label}'] "
                        f"Batch {batch_idx + 1}/{total_batches} starting (batch_size={len(batch_records)} chunk(s))...",
                    )

                def _on_unified_chunk_done(
                    annotated_chunk: Dict[str, Any],
                    _pos: int = run_pos,
                    _total_chunks: int = total_bundle_chunks,
                    _field_map: Dict[str, SchemaMeta] = field_to_schema,
                    _lookup: Dict[str, Dict[str, Any]] = work_meta_by_id,
                    _seen_ids: Set[str] = handled_bundle_ids,
                    _env_cls: Type[BaseModel] = envelope_cls,
                ) -> None:
                    nonlocal bundle_done_chunks
                    rec_id = str(annotated_chunk.get("record_id") or annotated_chunk.get("id") or "")
                    w_info = _lookup.get(rec_id, {})
                    c_doc_id = w_info.get("doc_id")
                    c_idx = w_info.get("chunk_idx")
                    active_qnames: Set[str] = w_info.get("active_qnames", set())
                    if c_doc_id is None or c_idx is None:
                        return
                    with self._state_lock:
                        if rec_id in _seen_ids:
                            return
                        _seen_ids.add(rec_id)

                    parsed_items = annotated_chunk.get("parsed_items") or annotated_chunk.get("extracted_items") or []
                    valid_envelopes: List[BaseModel] = []
                    for m in parsed_items:
                        if isinstance(m, BaseModel):
                            valid_envelopes.append(m)
                        elif isinstance(m, dict) and m:
                            try:
                                valid_envelopes.append(_env_cls.model_validate(m))
                            except Exception:
                                pass

                    populated_schema_names: List[str] = []
                    ready_to_finalize: List[SchemaMeta] = []
                    batch_save_items: List[Tuple[SchemaMeta, Optional[BaseModel]]] = []

                    for f_name, s_meta in _field_map.items():
                        if s_meta.qualified_name not in active_qnames:
                            continue
                        sub_instances: List[BaseModel] = []
                        for env_m in valid_envelopes:
                            sub_val = getattr(env_m, f_name, None)
                            if isinstance(sub_val, BaseModel) and has_extracted_content(sub_val):
                                sub_instances.append(sub_val)
                        merged_sub_inst = (
                            merge_pydantic_instances(sub_instances, s_meta.schema_cls)
                            if sub_instances
                            else None
                        )
                        batch_save_items.append((s_meta, merged_sub_inst))

                    self.tracker.save_chunk_results_batch(c_doc_id, int(c_idx), batch_save_items)

                    with self._state_lock:
                        for s_meta, merged_sub_inst in batch_save_items:
                            key = (c_doc_id, s_meta.qualified_name)
                            if merged_sub_inst is not None:
                                extracted_chunk_models[key][int(c_idx)] = merged_sub_inst
                                populated_schema_names.append(s_meta.name)
                            remaining_doc_schema_chunks[key] = max(0, remaining_doc_schema_chunks.get(key, 1) - 1)
                            if remaining_doc_schema_chunks[key] == 0 and not dry_run:
                                ready_to_finalize.append(s_meta)
                        bundle_done_chunks += 1
                        cur_done = bundle_done_chunks

                    elapsed = max(0.001, time.time() - bundle_start_ts)
                    rate = cur_done / elapsed
                    rem = max(0, _total_chunks - cur_done)
                    eta_s = int(rem / rate) if rate > 0 else 0
                    pct = (100.0 * cur_done) / max(1, _total_chunks)
                    pop_summary = (
                        f"populated: {', '.join(populated_schema_names)}"
                        if populated_schema_names
                        else f"0/{len(active_qnames)} populated"
                    )
                    self._log(
                        "Phase 3b: Unified Extraction",
                        f"[Static Bundle {_pos}/{total_unified_bundles} | "
                        f"Chunk {cur_done}/{_total_chunks} ({pct:.1f}%) | "
                        f"{rate:.2f} ch/s | ETA {eta_s}s] "
                        f"Doc '{c_doc_id}' chunk #{c_idx} ({pop_summary})",
                    )

                    for s_meta in ready_to_finalize:
                        _finalize_doc_schema_if_ready(c_doc_id, s_meta)

                bundle_ret = self.prism.run(
                    input_data=prism_inputs,
                    id_column="id",
                    text_column="text",
                    task="extract",
                    schema_cls=envelope_cls,
                    prompt_template=STAGE5_USER_PROMPT_TEMPLATE,
                    system_prompt=sys_prompt,
                    instruction=instruction,
                    max_new_tokens=effective_max_tokens,
                    temperature=self.temperature,
                    repetition_penalty=self.repetition_penalty,
                    batch_size=bundle_batch_size,
                    chunk=False,
                    as_array=False,
                    constrain_json=self.constrain_json,
                    dedup=False,
                    dry_run=dry_run,
                    on_batch_start=_on_unified_batch_start,
                    on_chunk_processed=_on_unified_chunk_done,
                )
                if not dry_run and bundle_ret:
                    for r_item in bundle_ret:
                        if isinstance(r_item, dict):
                            _on_unified_chunk_done(r_item)

            # Pass 3b (Part 2): Targeted Single-Schema Deep Extraction
            total_schemas_with_work = len(schema_work_queues)
            for s_idx, (qname, work_items) in enumerate(schema_work_queues.items(), start=1):
                s_meta = schema_by_qname[qname]
                sys_prompt = build_extraction_prompt(s_meta.schema_cls)
                instruction = (
                    f"Extract ONLY explicitly stated factual fields matching `{s_meta.name}` "
                    f"into a single sparse JSON object. Omit any unmentioned or null fields (return `{{}}` if none apply)."
                )

                effective_max_tokens = _compute_adaptive_max_new_tokens(work_items, 1)
                single_sys_tokens = estimate_tokens(sys_prompt)
                single_batch_size = resolve_stage5_batch_size(
                    requested_batch_size=self.batch_size,
                    model=getattr(self.prism, "model", None),
                    device=getattr(self.prism, "device", self.device),
                    items=work_items,
                    sys_prompt_tokens=single_sys_tokens,
                    max_new_tokens=effective_max_tokens,
                    max_batch_size=28,
                )

                if work_items:
                    self._maybe_save_payload(
                        s_meta.name,
                        sys_prompt,
                        f'Document Excerpt:\n"""\n{work_items[0]["text"]}\n"""\n\n{instruction}',
                    )

                total_schema_chunks = len(work_items)
                self._log(
                    "Phase 3b: Deep Extraction",
                    f"[{s_idx}/{total_schemas_with_work}] Extracting schema '{s_meta.qualified_name}' "
                    f"across {total_schema_chunks} relevant chunk(s) "
                    f"(batch_size={single_batch_size}, max_new_tokens={effective_max_tokens})...",
                )

                work_meta_by_id = {w["id"]: w for w in work_items}
                prism_inputs = [{"id": w["id"], "text": w["text"]} for w in work_items]
                schema_start_ts = time.time()
                schema_done_chunks = 0
                handled_single_ids: Set[str] = set()

                def _on_extract_batch_start(
                    batch_idx: int,
                    total_batches: int,
                    batch_records: List[Any],
                    _s_idx: int = s_idx,
                    _meta: SchemaMeta = s_meta,
                ) -> None:
                    self._log(
                        "Phase 3b: Deep Extraction",
                        f"[{_s_idx}/{total_schemas_with_work} '{_meta.name}'] "
                        f"Batch {batch_idx + 1}/{total_batches} starting (batch_size={len(batch_records)} chunk(s))...",
                    )

                def _on_chunk_done(
                    annotated_chunk: Dict[str, Any],
                    _s_idx: int = s_idx,
                    _total_chunks: int = total_schema_chunks,
                    _meta: SchemaMeta = s_meta,
                    _lookup: Dict[str, Dict[str, Any]] = work_meta_by_id,
                    _seen_ids: Set[str] = handled_single_ids,
                ) -> None:
                    nonlocal schema_done_chunks
                    rec_id = str(annotated_chunk.get("record_id") or annotated_chunk.get("id") or "")
                    w_info = _lookup.get(rec_id, {})
                    c_doc_id = w_info.get("doc_id")
                    c_idx = w_info.get("chunk_idx")
                    if c_doc_id is None or c_idx is None:
                        return
                    with self._state_lock:
                        if rec_id in _seen_ids:
                            return
                        _seen_ids.add(rec_id)

                    parsed_items = annotated_chunk.get("parsed_items") or annotated_chunk.get("extracted_items") or []
                    valid_models: List[BaseModel] = []
                    for m in parsed_items:
                        if isinstance(m, BaseModel) and has_extracted_content(m):
                            valid_models.append(m)
                        elif isinstance(m, dict) and m:
                            try:
                                coerced = _meta.schema_cls.model_validate(m)
                                if has_extracted_content(coerced):
                                    valid_models.append(coerced)
                            except Exception:
                                pass
                    merged_chunk_inst = (
                        merge_pydantic_instances(valid_models, _meta.schema_cls)
                        if valid_models
                        else None
                    )
                    self.tracker.save_chunk_result(c_doc_id, _meta, int(c_idx), merged_chunk_inst)

                    key = (c_doc_id, _meta.qualified_name)
                    should_finalize = False
                    with self._state_lock:
                        if merged_chunk_inst is not None:
                            extracted_chunk_models[key][int(c_idx)] = merged_chunk_inst
                        remaining_doc_schema_chunks[key] = max(0, remaining_doc_schema_chunks.get(key, 1) - 1)
                        if remaining_doc_schema_chunks[key] == 0 and not dry_run:
                            should_finalize = True
                        schema_done_chunks += 1
                        cur_done = schema_done_chunks

                    elapsed = max(0.001, time.time() - schema_start_ts)
                    rate = cur_done / elapsed
                    rem = max(0, _total_chunks - cur_done)
                    eta_s = int(rem / rate) if rate > 0 else 0
                    pct = (100.0 * cur_done) / max(1, _total_chunks)
                    state_str = "populated" if merged_chunk_inst is not None else "empty"
                    self._log(
                        "Phase 3b: Deep Extraction",
                        f"[{_s_idx}/{total_schemas_with_work} '{_meta.name}' | "
                        f"Chunk {cur_done}/{_total_chunks} ({pct:.1f}%) | "
                        f"{rate:.2f} ch/s | ETA {eta_s}s] "
                        f"Doc '{c_doc_id}' chunk #{c_idx} ({state_str})",
                    )

                    if should_finalize:
                        _finalize_doc_schema_if_ready(c_doc_id, _meta)

                single_ret = self.prism.run(
                    input_data=prism_inputs,
                    id_column="id",
                    text_column="text",
                    task="extract",
                    schema_cls=s_meta.schema_cls,
                    prompt_template=STAGE5_USER_PROMPT_TEMPLATE,
                    system_prompt=sys_prompt,
                    instruction=instruction,
                    max_new_tokens=effective_max_tokens,
                    temperature=self.temperature,
                    repetition_penalty=self.repetition_penalty,
                    batch_size=single_batch_size,
                    chunk=False,
                    as_array=False,
                    constrain_json=self.constrain_json,
                    dedup=False,
                    dry_run=dry_run,
                    on_batch_start=_on_extract_batch_start,
                    on_chunk_processed=_on_chunk_done,
                )
                if not dry_run and single_ret:
                    for r_item in single_ret:
                        if isinstance(r_item, dict):
                            _on_chunk_done(r_item)

            if dry_run:
                continue

            # Pass 3c: Finalize any completed (doc_id, SchemaMeta) pairs not yet written
            for doc_id, pending_list in doc_pending_schemas.items():
                for s_meta in pending_list:
                    if remaining_doc_schema_chunks.get((doc_id, s_meta.qualified_name), 0) == 0:
                        _finalize_doc_schema_if_ready(doc_id, s_meta)

        if dry_run:
            self._log("Phase 3: Dry Run", "Dry run complete; skipping consolidation and file writes.")
            return

        self._log(
            "Phase 3c: Consolidation",
            f"Consolidated {total_consolidated_count} (document, schema) output(s) "
            f"({total_non_empty_count} populated with verbatim data).",
        )

    def run(
        self,
        input_source: Union[str, Path, pd.DataFrame, List[Dict[str, Any]]] = "inputs/testdocs.parquet",
        id_column: str = "unique_val",
        text_column: str = "report",
        limit: Optional[int] = None,
        skip_extraction: bool = False,
        skip_aggregation: bool = False,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """
        Runs the complete Stage 5 pipeline:
          - Phase 1: Schema DAG Discovery
          - Phase 2: Corpus Document Loading
          - Phase 3: Batched Triage, Extraction & Verbatim Consolidation
          - Phase 4: Relational & Consolidated Wide-Table Aggregation
        """
        try:
            source_texts: Dict[str, str] = {}
            try:
                documents = load_input_documents(
                    input_source=input_source,
                    id_column=id_column,
                    text_column=text_column,
                    limit=limit,
                )
                source_texts = {str(d["id"]): str(d["text"]) for d in documents}
                self._log("Phase 2: Corpus Loader", f"Loaded {len(documents)} document(s) from '{input_source}'.")
            except Exception as e:
                if not skip_extraction:
                    raise
                logger.warning(f"Could not load source documents for aggregation ({e}); proceeding without source_text.")
                documents = []

            target_schemas: List[SchemaMeta] = []
            try:
                target_schemas = self.resolve_target_schemas()
            except (FileNotFoundError, ValueError) as e:
                if dry_run or skip_extraction:
                    self._log(
                        "Phase 1: Schema Discovery",
                        f"Schema path '{self.schema_path}' not loaded ({e}); continuing with available runtime metadata.",
                    )
                    target_schemas = []
                else:
                    raise

            if not skip_extraction and target_schemas:
                try:
                    self.run_extraction(
                        documents=documents,
                        target_schemas=target_schemas,
                        dry_run=dry_run,
                    )
                finally:
                    if self.manage_vram and (
                        getattr(self.prism, "engine", None) is not None
                        or getattr(self.prism, "model", None) is not None
                    ):
                        self.prism.engine = None
                        self.prism.model = None
                        self.prism.tokenizer = None
                        clear_device_memory()
                        self._log("VRAM Management", "Unloaded LLM and cleared device memory.")

            agg_summary: Dict[str, Any] = {}
            if not skip_aggregation and not dry_run:
                allowed_docs: Optional[Set[str]] = (
                    {sanitize_filename(str(d["id"])) for d in documents} | {str(d["id"]) for d in documents}
                    if documents
                    else None
                )
                cohort_doc_ids: Optional[List[str]] = (
                    [str(d["id"]) for d in documents]
                    if documents
                    else None
                )
                allowed_sch: Optional[Set[Tuple[str, str]]] = (
                    {(s.module_name, s.name) for s in target_schemas}
                    if target_schemas
                    else None
                )
                aggregator = DataAggregator(
                    extracts_dir=self.extracts_dir,
                    tables_dir=self.tables_dir,
                    generate_csv=self.generate_csv,
                    generate_sqlite=self.generate_sqlite,
                    generate_parquet=self.generate_parquet,
                    db_filename=self.db_filename,
                    multi_table_relational=self.multi_table_relational,
                    consolidated_wide_table=self.consolidated_wide_table,
                    wide_table_name=self.wide_table_name,
                    include_source_text=self.include_source_text,
                    drop_empty_records=self.drop_empty_records,
                    drop_empty_tables=self.drop_empty_tables,
                    print_checkpoints=self.print_checkpoints,
                    allowed_doc_ids=allowed_docs,
                    allowed_schemas=allowed_sch,
                    schemas=target_schemas or None,
                    cohort_doc_ids=cohort_doc_ids,
                    state_db_path=self.tracker.db_path,
                )
                agg_summary = aggregator.run(source_texts=source_texts)

            self._log("Stage 5 Complete", f"Outputs saved under '{self.stage5_dir}'.")
            return agg_summary
        finally:
            self.tracker.close()
