"""
Stage 5 Phase 1: Dynamic Schema Discovery, DAG Classification & Triage Models.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
import hashlib
import importlib.util
import inspect
import logging
from pathlib import Path
import re
import sys
from typing import (
    Annotated,
    Any,
    Callable,
    ClassVar,
    Dict,
    Final,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
    Union,
    get_args,
    get_origin,
)
from uuid import UUID

from pydantic import BaseModel, Field, create_model
from pydantic._internal._decorators import Decorator, ModelValidatorDecoratorInfo

logger = logging.getLogger("SemanticPrism5")

# Consolidated ontology filenames automatically skipped in directory mode when individual community .py files exist
CONSOLIDATED_ONTOLOGY_FILENAMES: Set[str] = {
    "master_ontology.py",
    "comprehensive_ontology.py",
}


def _log_discovery(message: str, print_checkpoints: bool = True) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    if print_checkpoints:
        print(f"[{ts} | Checkpoint | Schema Discovery] {message}", flush=True)
    logger.info(f"[Schema Discovery] {message}")


@dataclass
class SchemaMeta:
    """Metadata and classification for a dynamically loaded Pydantic BaseModel schema."""

    name: str
    schema_cls: Type[BaseModel]
    source_file: Path
    module_name: str
    is_top_level: bool
    is_child: bool
    referenced_models: Set[str]

    @property
    def qualified_name(self) -> str:
        """Unique identifier combining module name and class name."""
        return f"{self.module_name}.{self.name}"


class TriageResult(BaseModel):
    """Structured output for fast multi-schema relevance triage on a text chunk."""

    relevant_schemas: List[str] = Field(
        default_factory=list,
        description="List of exact schema class names that have explicit factual evidence present in the text excerpt.",
    )


def extract_referenced_models(annotation: Any) -> Set[Type[BaseModel]]:
    """
    Recursively inspects a type annotation to find all Pydantic BaseModel subclasses
    referenced directly or inside generic containers (Optional, Union, List, Set, Tuple, Dict).
    """
    found: Set[Type[BaseModel]] = set()
    if annotation is None:
        return found

    if inspect.isclass(annotation) and issubclass(annotation, BaseModel) and annotation is not BaseModel:
        found.add(annotation)
        return found

    origin = get_origin(annotation)
    if origin is not None:
        for arg in get_args(annotation):
            found.update(extract_referenced_models(arg))

    return found


_NULL_LIKE_ENUM_STRINGS: Set[str] = {
    "", "null", "none", "n/a", "n_a", "na", "nil", "unspecified", "not_applicable", "not_mentioned",
}


def _norm_enum_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")


def _coerce_single_enum_value(raw_val: Any, enum_cls: Type[Enum]) -> Any:
    """
    Normalizes a raw LLM output value against `enum_cls`:
      1. Exact match on `.value` or `.name`.
      2. Case-insensitive / punctuation-normalized slug match on `.value` or `.name`.
      3. Unambiguous substring / token containment match against a single non-OTHER member.
      4. Safe fallback to the Enum's `OTHER` member (`'Other'`) if present, or `None` if null-like.
    """
    if raw_val is None or isinstance(raw_val, enum_cls):
        return raw_val

    s = str(raw_val).strip()
    if not s:
        return None
    s_lower = s.lower()
    s_slug = _norm_enum_slug(s)

    members = list(enum_cls)
    if not members:
        return raw_val

    # 1. Exact value or name match
    for m in members:
        if s == str(m.value) or s == m.name:
            return m.value

    # 2. Case-insensitive or normalized slug match
    for m in members:
        m_val_str = str(m.value).strip()
        if s_lower == m_val_str.lower() or s_lower == m.name.lower():
            return m.value
        if s_slug and (s_slug == _norm_enum_slug(m_val_str) or s_slug == _norm_enum_slug(m.name)):
            return m.value

    if s_lower in _NULL_LIKE_ENUM_STRINGS or s_slug in _NULL_LIKE_ENUM_STRINGS:
        return None

    # 3. Unambiguous substring/token containment against non-OTHER members
    other_member: Optional[Enum] = None
    containment_matches: List[Enum] = []
    for m in members:
        m_val_str = str(m.value).strip()
        if m.name.strip().upper() == "OTHER" or m_val_str.lower() == "other":
            other_member = m
            continue
        m_slug = _norm_enum_slug(m_val_str)
        if len(m_slug) >= 3 and len(s_slug) >= 3:
            if m_slug in s_slug or s_slug in m_slug:
                containment_matches.append(m)

    if len(containment_matches) == 1:
        return containment_matches[0].value

    # 4. Safe fallback to OTHER member when a non-empty categorical value was extracted
    if other_member is not None:
        return other_member.value
    return None


def _coerce_single_bool_value(raw_val: Any) -> Any:
    """Coerces string boolean indicators ('yes', 'present', 'no', 'absent', 'n/a') for bool fields."""
    if raw_val is None or isinstance(raw_val, bool):
        return raw_val
    if isinstance(raw_val, (int, float)):
        if raw_val == 1:
            return True
        if raw_val == 0:
            return False
    s_slug = _norm_enum_slug(str(raw_val))
    if s_slug in {"true", "yes", "y", "present", "positive", "confirmed", "active", "1"}:
        return True
    if s_slug in {"false", "no", "n", "absent", "negative", "none_reported", "inactive", "0"}:
        return False
    if s_slug in _NULL_LIKE_ENUM_STRINGS or s_slug in {"unknown", "unclear", "indeterminate"}:
        return None
    return raw_val


def _coerce_single_numeric_value(raw_val: Any, target_type: Type[Any]) -> Any:
    """Coerces clean numeric strings (e.g. '42', '1,200', '36.8') to int/float and maps null-like strings to None."""
    if raw_val is None or isinstance(raw_val, bool):
        return None if isinstance(raw_val, bool) else raw_val
    if target_type is int and isinstance(raw_val, int):
        return raw_val
    if target_type is float and isinstance(raw_val, (int, float)):
        return float(raw_val)
    if target_type is int and isinstance(raw_val, float):
        return int(raw_val) if raw_val.is_integer() else raw_val
    if isinstance(raw_val, str):
        s = raw_val.strip()
        if not s or _norm_enum_slug(s) in _NULL_LIKE_ENUM_STRINGS or _norm_enum_slug(s) in {"unknown", "unclear"}:
            return None
        cleaned = s.replace(",", "")
        try:
            if target_type is int:
                f_val = float(cleaned)
                if f_val.is_integer():
                    return int(f_val)
            elif target_type is float:
                return float(cleaned)
        except Exception:
            return raw_val
    return raw_val


def _coerce_value_for_annotation(raw_val: Any, annotation: Any) -> Any:
    """
    Recursively coerces raw dict/list/scalar LLM values to match target schema cardinality and types:
      - Wraps singleton values into `[val]` when target annotation is `List[T]` and strips null/empty elements.
      - Unwraps `[val]` into scalar/1:1 sub-model when target annotation is non-list `T`.
      - Normalizes `Enum`, `bool`, `int`, `float`, null-like strings, and nested `BaseModel` values.
    """
    if raw_val is None or annotation is None or annotation is Any:
        return raw_val

    origin = get_origin(annotation)
    if origin is Annotated:
        ann_args = get_args(annotation)
        if ann_args:
            return _coerce_value_for_annotation(raw_val, ann_args[0])
        return raw_val

    if origin is Union:
        non_none_args = [a for a in get_args(annotation) if a is not type(None)]
        if len(non_none_args) == 1:
            return _coerce_value_for_annotation(raw_val, non_none_args[0])
        for arg in non_none_args:
            if inspect.isclass(arg) and issubclass(arg, Enum):
                coerced = _coerce_single_enum_value(raw_val, arg)
                if coerced is not None:
                    return coerced
        return raw_val

    # Target is a List / Set / Tuple container
    if origin in (list, List, set, Set, tuple, Tuple, Sequence, Iterable):
        args = get_args(annotation)
        inner_ann = args[0] if args else Any
        raw_items = list(raw_val) if isinstance(raw_val, (list, tuple, set)) else [raw_val]
        coerced_list: List[Any] = []
        seen_scalar_keys: Set[str] = set()
        for item in raw_items:
            if item is None or item == "" or item == {} or item == []:
                continue
            if isinstance(item, str) and _norm_enum_slug(item) in _NULL_LIKE_ENUM_STRINGS:
                continue
            c_item = _coerce_value_for_annotation(item, inner_ann)
            if c_item is None or c_item == "" or c_item == {} or c_item == []:
                continue
            if isinstance(c_item, (str, int, float, bool, Enum)):
                dedup_k = (
                    f"str:{' '.join(c_item.split()).lower()}"
                    if isinstance(c_item, str)
                    else f"{type(c_item).__name__}:{c_item}"
                )
                if dedup_k in seen_scalar_keys:
                    continue
                seen_scalar_keys.add(dedup_k)
            coerced_list.append(c_item)
        return coerced_list if coerced_list else None

    # Target is a single-item type (scalar, Enum, or 1:1 nested BaseModel), NOT a list
    if isinstance(raw_val, (list, tuple, set)):
        seq_items = [
            x for x in raw_val
            if x is not None and x != "" and x != {} and x != []
            and not (isinstance(x, str) and _norm_enum_slug(x) in _NULL_LIKE_ENUM_STRINGS)
        ]
        if not seq_items:
            return None
        if inspect.isclass(annotation) and issubclass(annotation, BaseModel):
            return _validate_single_subschema_safely(seq_items, annotation)
        if annotation is str:
            str_parts: List[str] = []
            seen_lower: Set[str] = set()
            for x in seq_items:
                sx = str(x).strip()
                if sx and _norm_enum_slug(sx) not in _NULL_LIKE_ENUM_STRINGS:
                    k_low = " ".join(sx.split()).lower()
                    if k_low not in seen_lower:
                        seen_lower.add(k_low)
                        str_parts.append(sx)
            if not str_parts:
                return None
            return str_parts[0] if len(str_parts) == 1 else "; ".join(str_parts)
        return _coerce_value_for_annotation(seq_items[0], annotation)

    if isinstance(raw_val, str):
        stripped = raw_val.strip()
        if not stripped or _norm_enum_slug(stripped) in _NULL_LIKE_ENUM_STRINGS:
            return None

    if annotation is bool:
        return _coerce_single_bool_value(raw_val)

    if annotation in (int, float):
        return _coerce_single_numeric_value(raw_val, annotation)

    if inspect.isclass(annotation) and issubclass(annotation, Enum):
        return _coerce_single_enum_value(raw_val, annotation)

    if inspect.isclass(annotation) and issubclass(annotation, BaseModel):
        return _validate_single_subschema_safely(raw_val, annotation)

    return raw_val


def _sp5_coerce_enum_fields_impl(cls: Type[BaseModel], data: Any) -> Any:
    """Before-mode model validator implementation attached to dynamically loaded Stage 5 schemas."""
    if not isinstance(data, dict) or not hasattr(cls, "model_fields"):
        return data
    out = dict(data)
    for field_name, field_info in cls.model_fields.items():
        if field_name in out:
            out[field_name] = _coerce_value_for_annotation(out[field_name], field_info.annotation)
    return out


def resolve_schema_path_with_fallbacks(
    schema_path: Union[str, Path],
    outputs_dir: Union[str, Path] = "outputs",
) -> Path:
    """
    Resolves `schema_path` with smart fallback checks across:
      - `outputs/04_synthesis/schemas/community/`
      - `outputs/04_synthesis/schemas/`
      - Repository root
    If a consolidated single file (`master_ontology.py` or `comprehensive_ontology.py`) is
    requested but does not exist yet while individual community `.py` schemas exist in
    `outputs/04_synthesis/schemas/community/`, it automatically falls back to the `community/` directory.
    """
    p = Path(schema_path)
    if p.exists():
        return p

    repo_root = Path(__file__).resolve().parent.parent.parent
    out_base = Path(outputs_dir)
    alt_candidates: List[Path] = [
        repo_root / p,
        out_base / "04_synthesis" / "schemas" / p.name,
        out_base / "04_synthesis" / "schemas" / "community" / p.name,
        repo_root / p.name,
    ]
    if p.suffix == ".py":
        alt_candidates.extend(
            [
                p.parent / "community" / p.name,
                p.parent.parent / p.name if p.parent.name == "community" else p.parent / p.name,
            ]
        )
        # Fallback to community directory if consolidated ontology file wasn't generated
        if p.name in CONSOLIDATED_ONTOLOGY_FILENAMES:
            alt_candidates.extend(
                [
                    out_base / "04_synthesis" / "schemas" / "community",
                    repo_root / "outputs" / "04_synthesis" / "schemas" / "community",
                ]
            )

    for cand in alt_candidates:
        if cand.exists():
            _log_discovery(f"Resolved '{schema_path}' -> '{cand}' via fallback lookup.")
            return cand

    raise FileNotFoundError(
        f"Schema path does not exist: '{schema_path}'. "
        f"Run Stage 4 first (`python3 stages/run_stage_4_synthesis.py`) to generate "
        f"'outputs/04_synthesis/schemas/master_ontology.py', or set `STAGE5_SCHEMA_PATH` "
        f"in `model_config.py` (or pass `--schema-path <path>`) to an existing .py schema file or directory."
    )


def resolve_schema_files(
    schema_path: Union[str, Path],
    outputs_dir: Union[str, Path] = "outputs",
) -> List[Path]:
    """
    Resolves `schema_path` into a list of `.py` files:
      - Option 1 (Single `.py` file): returns `[file_path]`.
      - Option 2 (Directory of `.py` files): returns sorted `.py` files in the directory
        (excluding `__init__.py` and private `_*.py` files). If individual community `.py`
        files exist alongside `master_ontology.py` or `comprehensive_ontology.py`, the
        consolidated files are automatically skipped to prevent duplicate extraction.
    """
    p = resolve_schema_path_with_fallbacks(schema_path, outputs_dir=outputs_dir)

    if p.is_file():
        if p.suffix != ".py":
            raise ValueError(f"Expected a .py file, got: {p}")
        return [p]

    if p.is_dir():
        py_files = sorted(
            f for f in p.glob("*.py")
            if f.is_file() and not f.name.startswith("_")
        )
        if not py_files:
            comm_dir = p / "community"
            if comm_dir.is_dir():
                py_files = sorted(
                    f for f in comm_dir.glob("*.py")
                    if f.is_file() and not f.name.startswith("_")
                )
        if not py_files:
            raise ValueError(f"No valid .py schema files found in directory: {p}")

        # Smart directory exclusion guard: if non-consolidated .py files exist in this directory,
        # exclude master_ontology.py and comprehensive_ontology.py to avoid redundant extraction.
        non_consolidated = [
            f for f in py_files if f.name not in CONSOLIDATED_ONTOLOGY_FILENAMES
        ]
        if non_consolidated and len(non_consolidated) < len(py_files):
            skipped = [f.name for f in py_files if f.name in CONSOLIDATED_ONTOLOGY_FILENAMES]
            _log_discovery(
                f"Directory mode detected {len(non_consolidated)} individual schema file(s); "
                f"skipping consolidated ontology file(s): {skipped}"
            )
            return non_consolidated

        return py_files

    raise ValueError(f"Invalid schema path: {p}")


def load_schemas_from_file(py_file: Path) -> List[SchemaMeta]:
    """
    Dynamically imports a Python module and inspects all Pydantic BaseModel subclasses,
    classifying each as `is_top_level` (root entity) or `is_child` (referenced inside another BaseModel).
    """
    module_name = py_file.stem
    path_digest = hashlib.sha256(str(py_file.resolve()).encode("utf-8")).hexdigest()[:12]
    unique_mod_key = f"_sp5_schema_mod_{module_name}_{path_digest}"
    spec = importlib.util.spec_from_file_location(unique_mod_key, py_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {py_file}")

    module = importlib.util.module_from_spec(spec)
    # Pre-seed standard typing, pydantic, enum, and stdlib types into module namespace so
    # LLM-synthesized schemas that omit an import (e.g. `Dict` or `Union`) still execute cleanly.
    _default_schema_globals: Dict[str, Any] = {
        "BaseModel": BaseModel,
        "Field": Field,
        "Enum": Enum,
        "Optional": Optional,
        "List": List,
        "Dict": Dict,
        "Set": Set,
        "Tuple": Tuple,
        "Union": Union,
        "Any": Any,
        "Literal": Literal,
        "Callable": Callable,
        "Sequence": Sequence,
        "Mapping": Mapping,
        "Iterable": Iterable,
        "Type": Type,
        "ClassVar": ClassVar,
        "Final": Final,
        "Annotated": Annotated,
        "date": date,
        "datetime": datetime,
        "time": time,
        "timedelta": timedelta,
        "UUID": UUID,
        "Decimal": Decimal,
        "Path": Path,
    }
    for _k, _v in _default_schema_globals.items():
        module.__dict__.setdefault(_k, _v)

    sys.modules[unique_mod_key] = module
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        logger.error(f"Error executing schema module {py_file}: {e}")
        raise

    defined_models: Dict[str, Type[BaseModel]] = {}
    module_namespace: Dict[str, Any] = dict(vars(module))
    for name, obj in inspect.getmembers(module, inspect.isclass):
        if issubclass(obj, BaseModel) and obj is not BaseModel:
            if getattr(obj, "__module__", None) == unique_mod_key:
                defined_models[name] = obj

    if not defined_models:
        logger.warning(f"No Pydantic BaseModel subclasses found in {py_file}")
        return []

    # Attach resilient Enum pre-validator, ensure all fields accept None with default=None
    # (preventing ValidationError on required '...' fields or false-positive default=False fields),
    # and rebuild models across two passes so forward references resolve cleanly.
    for cls in defined_models.values():
        try:
            for _f_name, _f_info in cls.model_fields.items():
                _ann = _f_info.annotation
                if _ann is not None and _ann is not Any:
                    _origin = get_origin(_ann)
                    if not (_origin is Union and type(None) in get_args(_ann)):
                        _f_info.annotation = Optional[_ann]
                if _f_info.default_factory is None and (
                    _f_info.is_required() or _f_info.default is False or _f_info.default == ""
                ):
                    _f_info.default = None
        except Exception:
            pass
        try:
            setattr(cls, "_sp5_coerce_enum_fields", classmethod(_sp5_coerce_enum_fields_impl))
            cls.__pydantic_decorators__.model_validators["_sp5_coerce_enum_fields"] = Decorator.build(
                cls,
                cls_var_name="_sp5_coerce_enum_fields",
                shim=None,
                info=ModelValidatorDecoratorInfo(mode="before"),
            )
        except Exception:
            pass

    for _ in range(2):
        for cls in defined_models.values():
            try:
                cls.model_rebuild(_types_namespace=module_namespace, force=True)
            except Exception:
                pass

    # Analyze field references to build parent -> child dependency graph
    referenced_by_others: Set[str] = set()
    model_references: Dict[str, Set[str]] = {}

    for name, cls in defined_models.items():
        refs: Set[str] = set()
        for field_name, field_info in cls.model_fields.items():
            ref_classes = extract_referenced_models(field_info.annotation)
            for ref_cls in ref_classes:
                if ref_cls.__name__ in defined_models and ref_cls.__name__ != name:
                    refs.add(ref_cls.__name__)
                    referenced_by_others.add(ref_cls.__name__)
        model_references[name] = refs

    schemas: List[SchemaMeta] = []
    for name, cls in defined_models.items():
        is_child = name in referenced_by_others
        is_top_level = not is_child
        schemas.append(
            SchemaMeta(
                name=name,
                schema_cls=cls,
                source_file=py_file,
                module_name=module_name,
                is_top_level=is_top_level,
                is_child=is_child,
                referenced_models=model_references[name],
            )
        )

    return schemas


def load_schemas(
    schema_path: Union[str, Path],
    target_class: Optional[str] = None,
    outputs_dir: Union[str, Path] = "outputs",
) -> List[SchemaMeta]:
    """
    Loads all schemas from a single `.py` file or directory of `.py` files.
    Optionally filters by a specific `target_class` name.
    """
    py_files = resolve_schema_files(schema_path, outputs_dir=outputs_dir)
    all_schemas: List[SchemaMeta] = []

    for py_file in py_files:
        try:
            file_schemas = load_schemas_from_file(py_file)
            all_schemas.extend(file_schemas)
        except Exception as e:
            logger.error(f"Failed to load schemas from {py_file}: {e}")

    # Fallback: if a single consolidated ontology file failed to load (0 schemas) and sibling community/ exists, load community/*.py
    if not all_schemas and len(py_files) == 1 and py_files[0].name in CONSOLIDATED_ONTOLOGY_FILENAMES:
        comm_dir = py_files[0].parent / "community"
        if comm_dir.is_dir():
            comm_files = sorted(
                f for f in comm_dir.glob("*.py")
                if f.is_file() and not f.name.startswith("_") and f.name not in CONSOLIDATED_ONTOLOGY_FILENAMES
            )
            if comm_files:
                _log_discovery(
                    f"Consolidated file '{py_files[0].name}' yielded 0 schemas; falling back to {len(comm_files)} schema module(s) in '{comm_dir}'."
                )
                for cf in comm_files:
                    try:
                        all_schemas.extend(load_schemas_from_file(cf))
                    except Exception as e:
                        logger.error(f"Failed to load fallback schema from {cf}: {e}")

    if target_class:
        filtered = [s for s in all_schemas if s.name == target_class]
        if not filtered:
            available = ", ".join(s.name for s in all_schemas)
            raise ValueError(
                f"Target class '{target_class}' not found in {schema_path}. "
                f"Available classes: [{available}]"
            )
        return filtered

    return all_schemas


def get_top_level_schemas(schemas: List[SchemaMeta]) -> List[SchemaMeta]:
    """Returns only top-level (root) schemas that are not nested exclusively inside other schemas."""
    return [s for s in schemas if s.is_top_level]


def get_child_schemas(schemas: List[SchemaMeta]) -> List[SchemaMeta]:
    """Returns only child (sub-component) schemas referenced by other schemas."""
    return [s for s in schemas if s.is_child]


def _validate_single_subschema_safely(
    raw_sub: Any,
    schema_cls: Type[BaseModel],
) -> Optional[BaseModel]:
    """
    Validates a raw sub-object against `schema_cls` resiliently:
      - If `raw_sub` is already an instance of `schema_cls`, returns it.
      - If `raw_sub` is a list of dicts, validates each item and returns the first valid dict/instance
        (or merges non-null fields across list items).
      - If validation of a dict fails due to an invalid individual field, strips only the invalid
        field(s) so valid sibling fields in that schema are preserved.
    """
    if raw_sub is None:
        return None
    if isinstance(raw_sub, schema_cls):
        return raw_sub
    if isinstance(raw_sub, list):
        merged_dict: Dict[str, Any] = {}
        for item in raw_sub:
            if isinstance(item, dict):
                for k, v in item.items():
                    if v is not None and v != [] and v != {} and v != "":
                        if k not in merged_dict or merged_dict[k] in (None, [], {}, ""):
                            merged_dict[k] = v
                        elif isinstance(merged_dict[k], list) and isinstance(v, list):
                            merged_dict[k] = merged_dict[k] + v
        raw_sub = merged_dict if merged_dict else None
    if not isinstance(raw_sub, dict) or not raw_sub:
        return None

    try:
        return schema_cls.model_validate(raw_sub)
    except Exception:
        # Field-by-field fallback so a single malformed field doesn't discard valid sibling fields
        clean_sub: Dict[str, Any] = {}
        for k, v in raw_sub.items():
            if k not in schema_cls.model_fields:
                continue
            try:
                test_inst = schema_cls.model_validate({**clean_sub, k: v})
                clean_sub[k] = getattr(test_inst, k)
            except Exception:
                continue
        if clean_sub:
            try:
                return schema_cls.model_validate(clean_sub)
            except Exception:
                return None
        return None


def build_unified_envelope_model(
    target_schemas: List[SchemaMeta],
    bundle_index: int = 0,
) -> Tuple[Type[BaseModel], Dict[str, SchemaMeta]]:
    """
    Dynamically constructs a unified Pydantic BaseModel (`UnifiedExtractionEnvelope`) that wraps
    multiple target schemas as optional top-level fields (`Optional[SchemaCls] = None`).
    Returns `(envelope_cls, field_key_to_schema_meta)`.
    """
    field_map: Dict[str, SchemaMeta] = {}
    used_keys: Set[str] = set()
    field_definitions: Dict[str, Any] = {}

    for meta in target_schemas:
        key = meta.name
        if key in used_keys:
            key = f"{meta.module_name}__{meta.name}"
        used_keys.add(key)
        field_map[key] = meta
        doc = (meta.schema_cls.__doc__ or "").strip()
        first_line = doc.splitlines()[0].strip() if doc else f"Extracted `{meta.name}` data if present in text, else null."
        field_definitions[key] = (
            Optional[meta.schema_cls],
            Field(default=None, description=first_line),
        )

    slug_to_key: Dict[str, str] = {}
    for key, meta in field_map.items():
        slug_to_key[_norm_enum_slug(key)] = key
        slug_to_key[_norm_enum_slug(meta.name)] = key
        slug_to_key[_norm_enum_slug(meta.qualified_name)] = key

    def _coerce_envelope_before(cls: Type[BaseModel], data: Any) -> Any:
        if not isinstance(data, dict) or not data:
            return {}
        normalized: Dict[str, Any] = {}
        unmatched_top_keys: Dict[str, Any] = {}

        for raw_k, raw_v in data.items():
            if raw_k in field_map:
                target_k = raw_k
            else:
                target_k = slug_to_key.get(_norm_enum_slug(raw_k))
            if target_k is not None:
                meta = field_map[target_k]
                validated_sub = _validate_single_subschema_safely(raw_v, meta.schema_cls)
                if validated_sub is not None:
                    normalized[target_k] = validated_sub
            else:
                unmatched_top_keys[raw_k] = raw_v

        # Fallback: if the LLM emitted fields directly at top level without the envelope key wrapper,
        # route matching top-level fields into any schema that claims them.
        if unmatched_top_keys and not normalized:
            for target_k, meta in field_map.items():
                schema_fields = set(meta.schema_cls.model_fields.keys())
                overlap = {k: v for k, v in unmatched_top_keys.items() if k in schema_fields}
                if overlap:
                    validated_sub = _validate_single_subschema_safely(overlap, meta.schema_cls)
                    if validated_sub is not None:
                        normalized[target_k] = validated_sub

        return normalized

    envelope_name = (
        "UnifiedExtractionEnvelope"
        if bundle_index <= 0
        else f"UnifiedExtractionEnvelope_{bundle_index}"
    )
    envelope_cls: Type[BaseModel] = create_model(
        envelope_name,
        **field_definitions,
    )
    try:
        setattr(envelope_cls, "_sp5_coerce_envelope", classmethod(_coerce_envelope_before))
        envelope_cls.__pydantic_decorators__.model_validators["_sp5_coerce_envelope"] = Decorator.build(
            envelope_cls,
            cls_var_name="_sp5_coerce_envelope",
            shim=None,
            info=ModelValidatorDecoratorInfo(mode="before"),
        )
        envelope_cls.model_rebuild(force=True)
    except Exception as e:
        logger.warning(f"Could not attach envelope pre-validator on {envelope_name}: {e}")

    return envelope_cls, field_map

