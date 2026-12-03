"""
Stage 5 Phase 4: Schema-Driven Relational & Analytical Wide-Table Aggregation (CSV, Parquet, SQLite).

Transforms validated per-document Pydantic schema extractions into:
  1. A central `documents` cohort spine table (1 row per input document, exact `source_id`).
  2. Normalized multi-level relational tables (`<Schema>`, `<Schema>__<list>`, `<Schema>__<list>__<sublist>`)
     with enforced SQLite `PRIMARY KEY` and `FOREIGN KEY` constraints, zero raw JSON list blobs,
     clean field-named scalar list columns, and pre-built `v_<Schema>` summary SQLite views.
  3. A full-cohort, type-invariant `consolidated_wide` table (`.csv`, `.parquet`, and SQLite) featuring
     semicolon-joined text, `__count`, numeric (`__min`/`__max`/`__mean`) & boolean (`__any`) rollups,
     and tri-state (`1` / `0` / `NULL`) multi-hot indicator columns for bounded `List[Enum]` fields.
  4. Self-documenting `data_dictionary.csv` plus SQLite `schema_catalog` and `column_dictionary` tables.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, time
from decimal import Decimal
from enum import Enum
import inspect
import json
import logging
from pathlib import Path
import re
import sqlite3
from typing import (
    Annotated,
    Any,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
    Union,
    get_args,
    get_origin,
)

import pandas as pd
from pydantic import BaseModel

logger = logging.getLogger("SemanticPrism5")


def _sanitize_identifier(name: str) -> str:
    """Sanitizes a string to be safe for filesystem paths, filenames, and SQLite identifiers."""
    return re.sub(r"[^a-zA-Z0-9_\-\.]", "_", str(name))


def _slugify_enum_option(val: Any) -> str:
    """Converts an Enum member value into a clean snake_case column suffix."""
    slug = re.sub(r"[^a-z0-9]+", "_", str(val).strip().lower()).strip("_")
    return slug or "value"


def _clean_doc_summary(doc: Optional[str]) -> str:
    """Extracts a concise single-line description from a class docstring or Field description."""
    if not doc:
        return ""
    lines = [ln.strip() for ln in str(doc).strip().splitlines() if ln.strip()]
    return " ".join(lines)


def _log_agg_checkpoint(phase: str, message: str, print_checkpoints: bool = True) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    if print_checkpoints:
        print(f"[{ts} | Checkpoint | {phase}] {message}", flush=True)
    logger.info(f"[{phase}] {message}")


def is_scalar(val: Any) -> bool:
    """Returns True if the value is a primitive scalar (or None)."""
    return val is None or isinstance(val, (str, int, float, bool, Enum))


def infer_sqlite_type(values: List[Any]) -> str:
    """Infers the appropriate SQLite column affinity (INTEGER, REAL, TEXT) from sample values."""
    non_null = [v for v in values if v is not None and not (isinstance(v, float) and pd.isna(v))]
    if not non_null:
        return "TEXT"
    if all(isinstance(v, bool) for v in non_null):
        return "INTEGER"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
        return "INTEGER"
    if all(isinstance(v, (int, float, Decimal)) and not isinstance(v, bool) for v in non_null):
        return "REAL"
    return "TEXT"


def infer_parquet_dtype(values: List[Any], sql_type: Optional[str] = None, is_bool: bool = False) -> str:
    """Infers the nullable pandas/Arrow extension dtype ('boolean', 'Int64', 'Float64', 'string')."""
    if is_bool:
        return "boolean"
    non_null = [v for v in values if v is not None and not (isinstance(v, float) and pd.isna(v))]
    if non_null:
        if all(isinstance(v, bool) for v in non_null):
            return "boolean"
        if all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
            return "Int64"
        if all(isinstance(v, (int, float, Decimal)) and not isinstance(v, bool) for v in non_null):
            return "Float64"
        return "string"
    if sql_type == "INTEGER":
        return "Int64"
    if sql_type == "REAL":
        return "Float64"
    return "string"


def flatten_dict(
    data: Dict[str, Any],
    parent_key: str = "",
    sep: str = "__",
) -> Dict[str, Any]:
    """
    Flattens nested 1:1 dictionaries into `parent__child` keys while keeping lists intact
    so they can be routed to normalized child tables or type-safe rollups.
    """
    items: List[Tuple[str, Any]] = []
    for k, v in data.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict) and v:
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        elif isinstance(v, dict) and not v:
            items.append((new_key, None))
        else:
            items.append((new_key, v))
    return dict(items)


def _is_empty_val(val: Any) -> bool:
    return val is None or val == "" or val == [] or val == {}


def _scalar_to_clean_python(val: Any) -> Any:
    if isinstance(val, Enum):
        return val.value
    if isinstance(val, Decimal):
        return float(val)
    if isinstance(val, (date, datetime, time)):
        return val.isoformat()
    return val


def _dedup_strings_preserve_order(values: Iterable[Any]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for v in values:
        if _is_empty_val(v):
            continue
        sv = str(_scalar_to_clean_python(v)).strip()
        if not sv:
            continue
        key = " ".join(sv.split()).lower()
        if key not in seen:
            seen.add(key)
            out.append(sv)
    return out


# ============================================================================
# SCHEMA FIELD & TABLE METADATA SPECIFICATIONS
# ============================================================================

@dataclass
class FieldSpec:
    """Canonical structural and semantic metadata for a single Pydantic field."""

    name: str
    kind: str  # "scalar" | "nested_1to1" | "list_scalar" | "list_model" | "dict"
    sql_type: str = "TEXT"
    parquet_dtype: str = "string"
    is_bool: bool = False
    is_numeric: bool = False
    enum_values: List[str] = field(default_factory=list)
    nested_model: Optional[Type[BaseModel]] = None
    description: str = ""


@dataclass
class ColumnMeta:
    """Column-level schema and dictionary specification."""

    name: str
    sql_type: str
    parquet_dtype: str
    cardinality: str
    is_bool: bool = False
    allowed_enum_values: List[str] = field(default_factory=list)
    description: str = ""


@dataclass
class TableSpec:
    """Relational table DDL, lineage, and column specifications."""

    name: str
    role: str  # "cohort_spine" | "entity_1_to_1" | "child_1_to_many" | "grandchild_1_to_many" | "wide_analytical"
    source_schema: str = ""
    parent_table: str = ""
    primary_key: List[str] = field(default_factory=list)
    foreign_key_cols: List[str] = field(default_factory=list)
    foreign_ref_table: str = ""
    foreign_ref_cols: List[str] = field(default_factory=list)
    indexed_cols: List[str] = field(default_factory=list)
    description: str = ""
    columns: Dict[str, ColumnMeta] = field(default_factory=dict)

    def register_column(self, col: ColumnMeta) -> None:
        if col.name not in self.columns:
            self.columns[col.name] = col


def _unwrap_optional_annotation(annotation: Any) -> Any:
    if annotation is None:
        return Any
    origin = get_origin(annotation)
    if origin is Annotated:
        args = get_args(annotation)
        return _unwrap_optional_annotation(args[0]) if args else Any
    if origin is Union:
        non_none = [a for a in get_args(annotation) if a is not type(None)]
        if len(non_none) == 1:
            return _unwrap_optional_annotation(non_none[0])
        # Prefer Enum or BaseModel or numeric when Union has multiple non-None options
        for cand in non_none:
            if inspect.isclass(cand) and (issubclass(cand, Enum) or issubclass(cand, BaseModel)):
                return cand
        return non_none[0] if non_none else Any
    return annotation


def _classify_scalar_type(ann: Any) -> Tuple[str, str, bool, bool, List[str]]:
    """Returns `(sql_type, parquet_dtype, is_bool, is_numeric, enum_values)` for a scalar annotation."""
    ann = _unwrap_optional_annotation(ann)
    if ann is bool:
        return "INTEGER", "boolean", True, False, []
    if ann is int:
        return "INTEGER", "Int64", False, True, []
    if ann in (float, Decimal):
        return "REAL", "Float64", False, True, []
    if inspect.isclass(ann) and issubclass(ann, Enum):
        vals = [str(m.value) for m in ann]
        return "TEXT", "string", False, False, vals
    origin = get_origin(ann)
    if origin is Literal:
        lit_vals = [str(v) for v in get_args(ann) if v is not None]
        return "TEXT", "string", False, False, lit_vals
    return "TEXT", "string", False, False, []


def inspect_model_fields(
    schema_cls: Type[BaseModel],
    visited: Optional[Set[Type[BaseModel]]] = None,
) -> List[FieldSpec]:
    """Inspects a Pydantic BaseModel in exact field declaration order."""
    if visited is None:
        visited = set()
    visited = visited | {schema_cls}
    specs: List[FieldSpec] = []

    for fname, finfo in schema_cls.model_fields.items():
        desc = _clean_doc_summary(finfo.description)
        ann = _unwrap_optional_annotation(finfo.annotation)
        origin = get_origin(ann)

        if origin in (dict, Dict):
            specs.append(
                FieldSpec(
                    name=fname,
                    kind="dict",
                    sql_type="TEXT",
                    parquet_dtype="string",
                    description=desc,
                )
            )
            continue

        if origin in (list, List, set, Set, tuple, Tuple, Sequence, Iterable):
            args = get_args(ann)
            inner = _unwrap_optional_annotation(args[0]) if args else Any
            if inspect.isclass(inner) and issubclass(inner, BaseModel) and inner not in visited:
                specs.append(
                    FieldSpec(
                        name=fname,
                        kind="list_model",
                        nested_model=inner,
                        description=desc or _clean_doc_summary(inner.__doc__),
                    )
                )
            else:
                sql_t, pq_t, is_b, is_num, enum_vals = _classify_scalar_type(inner)
                specs.append(
                    FieldSpec(
                        name=fname,
                        kind="list_scalar",
                        sql_type=sql_t,
                        parquet_dtype=pq_t,
                        is_bool=is_b,
                        is_numeric=is_num,
                        enum_values=enum_vals,
                        description=desc,
                    )
                )
            continue

        if inspect.isclass(ann) and issubclass(ann, BaseModel) and ann not in visited:
            specs.append(
                FieldSpec(
                    name=fname,
                    kind="nested_1to1",
                    nested_model=ann,
                    description=desc or _clean_doc_summary(ann.__doc__),
                )
            )
            continue

        sql_t, pq_t, is_b, is_num, enum_vals = _classify_scalar_type(ann)
        specs.append(
            FieldSpec(
                name=fname,
                kind="scalar",
                sql_type=sql_t,
                parquet_dtype=pq_t,
                is_bool=is_b,
                is_numeric=is_num,
                enum_values=enum_vals,
                description=desc,
            )
        )

    return specs


def _flatten_model_scalar_and_list_specs(
    schema_cls: Type[BaseModel],
    prefix: str = "",
    visited: Optional[Set[Type[BaseModel]]] = None,
) -> Tuple[List[FieldSpec], List[FieldSpec]]:
    """
    Flattens 1:1 nested `BaseModel` fields into `<prefix>__<field>` scalar specs while
    collecting `1:N` list specs (`list_scalar` and `list_model`) in exact declaration order.
    """
    if visited is None:
        visited = set()
    scalar_specs: List[FieldSpec] = []
    list_specs: List[FieldSpec] = []

    for fspec in inspect_model_fields(schema_cls, visited=visited):
        full_name = f"{prefix}__{fspec.name}" if prefix else fspec.name
        if fspec.kind == "nested_1to1" and fspec.nested_model is not None:
            sub_scalars, sub_lists = _flatten_model_scalar_and_list_specs(
                fspec.nested_model,
                prefix=full_name,
                visited=visited | {schema_cls},
            )
            scalar_specs.extend(sub_scalars)
            list_specs.extend(sub_lists)
        elif fspec.kind in ("list_scalar", "list_model"):
            list_specs.append(
                FieldSpec(
                    name=full_name,
                    kind=fspec.kind,
                    sql_type=fspec.sql_type,
                    parquet_dtype=fspec.parquet_dtype,
                    is_bool=fspec.is_bool,
                    is_numeric=fspec.is_numeric,
                    enum_values=list(fspec.enum_values),
                    nested_model=fspec.nested_model,
                    description=fspec.description,
                )
            )
        else:
            scalar_specs.append(
                FieldSpec(
                    name=full_name,
                    kind=fspec.kind,
                    sql_type=fspec.sql_type,
                    parquet_dtype=fspec.parquet_dtype,
                    is_bool=fspec.is_bool,
                    is_numeric=fspec.is_numeric,
                    enum_values=list(fspec.enum_values),
                    description=fspec.description,
                )
            )

    return scalar_specs, list_specs


# ============================================================================
# NORMALIZED MULTI-LEVEL RELATIONAL EXTRACTION
# ============================================================================

def _extract_entity_level_recursive(
    *,
    payload: Dict[str, Any],
    table_name: str,
    source_schema_label: str,
    role: str,
    parent_table: str,
    key_pairs: List[Tuple[str, Any]],
    fk_cols: List[str],
    fk_ref_table: str,
    fk_ref_cols: List[str],
    schema_cls: Optional[Type[BaseModel]],
    multi_table: bool,
    drop_empty_records: bool,
    tables_out: Dict[str, List[Dict[str, Any]]],
    specs_out: Dict[str, TableSpec],
    table_description: str = "",
) -> bool:
    """
    Recursively normalizes a single entity dictionary (`payload`) into `tables_out[table_name]`
    and any `1:N` / `1:N:M` child tables without emitting raw JSON list blobs.
    Returns True if a row was emitted into `table_name`.
    """
    flat = flatten_dict(payload)
    if drop_empty_records:
        has_any = any(not _is_empty_val(v) for v in flat.values())
        if not has_any:
            return False

    pk_cols = [k for k, _ in key_pairs]
    if table_name not in specs_out:
        tspec = TableSpec(
            name=table_name,
            role=role,
            source_schema=source_schema_label,
            parent_table=parent_table,
            primary_key=pk_cols,
            foreign_key_cols=fk_cols,
            foreign_ref_table=fk_ref_table,
            foreign_ref_cols=fk_ref_cols,
            indexed_cols=["source_id"] if "source_id" in pk_cols else [],
            description=table_description or (
                _clean_doc_summary(schema_cls.__doc__) if schema_cls is not None else ""
            ),
        )
        for k_col, k_val in key_pairs:
            is_idx_col = k_col != "source_id"
            tspec.register_column(
                ColumnMeta(
                    name=k_col,
                    sql_type="INTEGER" if is_idx_col else "TEXT",
                    parquet_dtype="Int64" if is_idx_col else "string",
                    cardinality="primary_key" if k_col in pk_cols else "foreign_key",
                    description=(
                        "Exact original document identifier linking to `documents.source_id`."
                        if k_col == "source_id"
                        else f"0-based positional index (`{k_col}`) preserving document extraction order."
                    ),
                )
            )
        specs_out[table_name] = tspec
    else:
        tspec = specs_out[table_name]

    row: Dict[str, Any] = {k: v for k, v in key_pairs}

    if schema_cls is not None:
        scalar_specs, list_specs = _flatten_model_scalar_and_list_specs(schema_cls)
        known_keys: Set[str] = set()

        for s_spec in scalar_specs:
            known_keys.add(s_spec.name)
            raw_v = flat.get(s_spec.name)
            if s_spec.kind == "dict":
                clean_v = json.dumps(raw_v, ensure_ascii=False) if isinstance(raw_v, dict) and raw_v else None
            elif isinstance(raw_v, (list, dict)):
                clean_v = json.dumps(raw_v, ensure_ascii=False) if raw_v else None
            else:
                clean_v = _scalar_to_clean_python(raw_v) if not _is_empty_val(raw_v) else None
            row[s_spec.name] = clean_v

            card = (
                "boolean"
                if s_spec.is_bool
                else ("enum" if s_spec.enum_values else ("nested_1_to_1" if "__" in s_spec.name else "scalar"))
            )
            tspec.register_column(
                ColumnMeta(
                    name=s_spec.name,
                    sql_type=s_spec.sql_type,
                    parquet_dtype=s_spec.parquet_dtype,
                    cardinality=card,
                    is_bool=s_spec.is_bool,
                    allowed_enum_values=list(s_spec.enum_values),
                    description=s_spec.description,
                )
            )

        for l_spec in list_specs:
            known_keys.add(l_spec.name)
            raw_list = flat.get(l_spec.name)
            items_list = raw_list if isinstance(raw_list, list) else ([] if _is_empty_val(raw_list) else [raw_list])
            valid_items = [it for it in items_list if not _is_empty_val(it)]

            if not multi_table:
                row[l_spec.name] = json.dumps(valid_items, ensure_ascii=False) if valid_items else None
                tspec.register_column(
                    ColumnMeta(
                        name=l_spec.name,
                        sql_type="TEXT",
                        parquet_dtype="string",
                        cardinality="list_json",
                        description=l_spec.description,
                    )
                )
                continue

            count_col = f"{l_spec.name}__count"
            tspec.register_column(
                ColumnMeta(
                    name=count_col,
                    sql_type="INTEGER",
                    parquet_dtype="Int64",
                    cardinality="list_count",
                    description=f"Number of extracted items in child table `{table_name}__{l_spec.name}`.",
                )
            )

            child_table_name = f"{table_name}__{l_spec.name}"
            child_role = "child_1_to_many" if role == "entity_1_to_1" else "grandchild_1_to_many"
            leaf_col_name = l_spec.name.split("__")[-1]

            # Build child key columns referencing this row's primary key
            if len(key_pairs) == 1:
                # Parent PK is (source_id) -> Child PK is (source_id, item_index)
                base_child_keys = [(key_pairs[0][0], key_pairs[0][1])]
                child_fk_cols = [key_pairs[0][0]]
                child_fk_ref_cols = [key_pairs[0][0]]
                idx_col_name = "item_index"
            elif len(key_pairs) == 2 and key_pairs[-1][0] == "item_index":
                # Parent PK is (source_id, item_index) -> Grandchild PK is (source_id, parent_item_index, item_index)
                base_child_keys = [
                    (key_pairs[0][0], key_pairs[0][1]),
                    ("parent_item_index", key_pairs[1][1]),
                ]
                child_fk_cols = [key_pairs[0][0], "parent_item_index"]
                child_fk_ref_cols = [key_pairs[0][0], "item_index"]
                idx_col_name = "item_index"
            else:
                depth_num = len(key_pairs) - 1
                renamed_ancestors = [
                    (k if k != "item_index" else f"ancestor_{depth_num}_index", v)
                    for k, v in key_pairs
                ]
                base_child_keys = renamed_ancestors
                child_fk_cols = [k for k, _ in renamed_ancestors]
                child_fk_ref_cols = [k for k, _ in key_pairs]
                idx_col_name = "item_index"

            emitted_child_count = 0
            if l_spec.kind == "list_model" and l_spec.nested_model is not None:
                # Ensure child TableSpec exists even before rows are added so schema metadata stays complete
                for raw_idx, elem in enumerate(valid_items):
                    if not isinstance(elem, dict):
                        elem = {"value": elem}
                    c_keys = base_child_keys + [(idx_col_name, emitted_child_count)]
                    did_emit = _extract_entity_level_recursive(
                        payload=elem,
                        table_name=child_table_name,
                        source_schema_label=f"{source_schema_label}.{l_spec.nested_model.__name__}",
                        role=child_role,
                        parent_table=table_name,
                        key_pairs=c_keys,
                        fk_cols=child_fk_cols,
                        fk_ref_table=table_name,
                        fk_ref_cols=child_fk_ref_cols,
                        schema_cls=l_spec.nested_model,
                        multi_table=multi_table,
                        drop_empty_records=drop_empty_records,
                        tables_out=tables_out,
                        specs_out=specs_out,
                        table_description=l_spec.description or _clean_doc_summary(l_spec.nested_model.__doc__),
                    )
                    if did_emit:
                        emitted_child_count += 1
            else:
                if valid_items and child_table_name not in specs_out:
                    c_pk = [k for k, _ in base_child_keys] + [idx_col_name]
                    c_spec = TableSpec(
                        name=child_table_name,
                        role=child_role,
                        source_schema=source_schema_label,
                        parent_table=table_name,
                        primary_key=c_pk,
                        foreign_key_cols=child_fk_cols,
                        foreign_ref_table=table_name,
                        foreign_ref_cols=child_fk_ref_cols,
                        indexed_cols=["source_id", leaf_col_name],
                        description=l_spec.description or f"Normalized 1:N items for `{table_name}.{l_spec.name}`.",
                    )
                    for bk_col, _ in base_child_keys:
                        c_spec.register_column(
                            ColumnMeta(
                                name=bk_col,
                                sql_type="INTEGER" if bk_col != "source_id" else "TEXT",
                                parquet_dtype="Int64" if bk_col != "source_id" else "string",
                                cardinality="primary_key",
                                description=(
                                    "Exact original document identifier."
                                    if bk_col == "source_id"
                                    else f"Parent row index in `{table_name}`."
                                ),
                            )
                        )
                    c_spec.register_column(
                        ColumnMeta(
                            name=idx_col_name,
                            sql_type="INTEGER",
                            parquet_dtype="Int64",
                            cardinality="primary_key",
                            description="0-based item position in document extraction order.",
                        )
                    )
                    c_spec.register_column(
                        ColumnMeta(
                            name=leaf_col_name,
                            sql_type=l_spec.sql_type,
                            parquet_dtype=l_spec.parquet_dtype,
                            cardinality="enum" if l_spec.enum_values else ("boolean" if l_spec.is_bool else "scalar"),
                            is_bool=l_spec.is_bool,
                            allowed_enum_values=list(l_spec.enum_values),
                            description=l_spec.description or f"Extracted `{leaf_col_name}` item value.",
                        )
                    )
                    specs_out[child_table_name] = c_spec

                for elem in valid_items:
                    if isinstance(elem, dict):
                        # Unexpected dict in scalar list -> route as dynamic child object
                        c_keys = base_child_keys + [(idx_col_name, emitted_child_count)]
                        if _extract_entity_level_recursive(
                            payload=elem,
                            table_name=child_table_name,
                            source_schema_label=source_schema_label,
                            role=child_role,
                            parent_table=table_name,
                            key_pairs=c_keys,
                            fk_cols=child_fk_cols,
                            fk_ref_table=table_name,
                            fk_ref_cols=child_fk_ref_cols,
                            schema_cls=None,
                            multi_table=multi_table,
                            drop_empty_records=drop_empty_records,
                            tables_out=tables_out,
                            specs_out=specs_out,
                            table_description=l_spec.description,
                        ):
                            emitted_child_count += 1
                    else:
                        c_row = {k: v for k, v in base_child_keys}
                        c_row[idx_col_name] = emitted_child_count
                        c_row[leaf_col_name] = _scalar_to_clean_python(elem)
                        tables_out[child_table_name].append(c_row)
                        emitted_child_count += 1

            row[count_col] = emitted_child_count

        # Preserve any extra unexpected keys present in `flat` that weren't in `schema_cls`
        for extra_k, extra_v in flat.items():
            if extra_k in known_keys or any(extra_k.startswith(lk + "__") for lk in known_keys):
                continue
            if _is_empty_val(extra_v):
                continue
            if isinstance(extra_v, (list, dict)):
                row[extra_k] = json.dumps(extra_v, ensure_ascii=False)
                tspec.register_column(
                    ColumnMeta(name=extra_k, sql_type="TEXT", parquet_dtype="string", cardinality="scalar")
                )
            else:
                clean_ev = _scalar_to_clean_python(extra_v)
                row[extra_k] = clean_ev
                sql_t = infer_sqlite_type([clean_ev])
                pq_t = infer_parquet_dtype([clean_ev], sql_t, isinstance(clean_ev, bool))
                tspec.register_column(
                    ColumnMeta(
                        name=extra_k,
                        sql_type=sql_t,
                        parquet_dtype=pq_t,
                        cardinality="boolean" if isinstance(clean_ev, bool) else "scalar",
                        is_bool=isinstance(clean_ev, bool),
                    )
                )

    else:
        # Schema-free fallback mode (still recursively normalizes 1:N & 1:N:M lists without JSON blobs!)
        for key, val in flat.items():
            if isinstance(val, list):
                valid_items = [it for it in val if not _is_empty_val(it)]
                if not multi_table:
                    row[key] = json.dumps(valid_items, ensure_ascii=False) if valid_items else None
                    tspec.register_column(
                        ColumnMeta(name=key, sql_type="TEXT", parquet_dtype="string", cardinality="list_json")
                    )
                    continue

                count_col = f"{key}__count"
                tspec.register_column(
                    ColumnMeta(
                        name=count_col,
                        sql_type="INTEGER",
                        parquet_dtype="Int64",
                        cardinality="list_count",
                        description=f"Number of extracted items in `{table_name}__{key}`.",
                    )
                )

                child_table_name = f"{table_name}__{key}"
                child_role = "child_1_to_many" if role == "entity_1_to_1" else "grandchild_1_to_many"
                leaf_col_name = key.split("__")[-1]

                if len(key_pairs) == 1:
                    base_child_keys = [(key_pairs[0][0], key_pairs[0][1])]
                    child_fk_cols = [key_pairs[0][0]]
                    child_fk_ref_cols = [key_pairs[0][0]]
                elif len(key_pairs) == 2 and key_pairs[-1][0] == "item_index":
                    base_child_keys = [(key_pairs[0][0], key_pairs[0][1]), ("parent_item_index", key_pairs[1][1])]
                    child_fk_cols = [key_pairs[0][0], "parent_item_index"]
                    child_fk_ref_cols = [key_pairs[0][0], "item_index"]
                else:
                    depth_num = len(key_pairs) - 1
                    base_child_keys = [
                        (k if k != "item_index" else f"ancestor_{depth_num}_index", v)
                        for k, v in key_pairs
                    ]
                    child_fk_cols = [k for k, _ in base_child_keys]
                    child_fk_ref_cols = [k for k, _ in key_pairs]

                emitted_child_count = 0
                dict_items = [it for it in valid_items if isinstance(it, dict)]
                if dict_items:
                    for elem in valid_items:
                        elem_dict = elem if isinstance(elem, dict) else {leaf_col_name: elem}
                        c_keys = base_child_keys + [("item_index", emitted_child_count)]
                        if _extract_entity_level_recursive(
                            payload=elem_dict,
                            table_name=child_table_name,
                            source_schema_label=source_schema_label,
                            role=child_role,
                            parent_table=table_name,
                            key_pairs=c_keys,
                            fk_cols=child_fk_cols,
                            fk_ref_table=table_name,
                            fk_ref_cols=child_fk_ref_cols,
                            schema_cls=None,
                            multi_table=multi_table,
                            drop_empty_records=drop_empty_records,
                            tables_out=tables_out,
                            specs_out=specs_out,
                        ):
                            emitted_child_count += 1
                elif valid_items:
                    clean_scalars = [_scalar_to_clean_python(it) for it in valid_items]
                    sql_t = infer_sqlite_type(clean_scalars)
                    is_b = all(isinstance(x, bool) for x in clean_scalars)
                    pq_t = infer_parquet_dtype(clean_scalars, sql_t, is_b)
                    if child_table_name not in specs_out:
                        c_pk = [k for k, _ in base_child_keys] + ["item_index"]
                        c_spec = TableSpec(
                            name=child_table_name,
                            role=child_role,
                            source_schema=source_schema_label,
                            parent_table=table_name,
                            primary_key=c_pk,
                            foreign_key_cols=child_fk_cols,
                            foreign_ref_table=table_name,
                            foreign_ref_cols=child_fk_ref_cols,
                            indexed_cols=["source_id", leaf_col_name],
                            description=f"Normalized 1:N items for `{table_name}.{key}`.",
                        )
                        for bk_col, _ in base_child_keys:
                            c_spec.register_column(
                                ColumnMeta(
                                    name=bk_col,
                                    sql_type="INTEGER" if bk_col != "source_id" else "TEXT",
                                    parquet_dtype="Int64" if bk_col != "source_id" else "string",
                                    cardinality="primary_key",
                                )
                            )
                        c_spec.register_column(
                            ColumnMeta(name="item_index", sql_type="INTEGER", parquet_dtype="Int64", cardinality="primary_key")
                        )
                        c_spec.register_column(
                            ColumnMeta(
                                name=leaf_col_name,
                                sql_type=sql_t,
                                parquet_dtype=pq_t,
                                cardinality="boolean" if is_b else "scalar",
                                is_bool=is_b,
                            )
                        )
                        specs_out[child_table_name] = c_spec

                    for c_val in clean_scalars:
                        c_row = {k: v for k, v in base_child_keys}
                        c_row["item_index"] = emitted_child_count
                        c_row[leaf_col_name] = c_val
                        tables_out[child_table_name].append(c_row)
                        emitted_child_count += 1

                row[count_col] = emitted_child_count
            else:
                clean_v = _scalar_to_clean_python(val) if not _is_empty_val(val) else None
                row[key] = clean_v
                sql_t = infer_sqlite_type([clean_v] if clean_v is not None else [])
                is_b = isinstance(clean_v, bool)
                pq_t = infer_parquet_dtype([clean_v] if clean_v is not None else [], sql_t, is_b)
                tspec.register_column(
                    ColumnMeta(
                        name=key,
                        sql_type=sql_t,
                        parquet_dtype=pq_t,
                        cardinality="boolean" if is_b else "scalar",
                        is_bool=is_b,
                    )
                )

    tables_out[table_name].append(row)
    return True


def extract_relational_tables(
    records: List[Dict[str, Any]],
    root_table_name: str,
    multi_table: bool = True,
    drop_empty_records: bool = True,
    schema_cls: Optional[Type[BaseModel]] = None,
    source_schema_label: Optional[str] = None,
    specs_out: Optional[Dict[str, TableSpec]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Transforms extracted JSON records for a schema into normalized multi-level relational tables:
      - Parent table `<root_table_name>` keyed by `source_id` (plus `item_index` only if multi-record per doc)
      - Child tables `<root_table_name>__<list_field>` and grandchild tables `<root_table_name>__<list>__<sublist>`
        linked via composite keys with field-named scalar columns and `<list_field>__count` summaries on parents.
    """
    tables: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    local_specs: Dict[str, TableSpec] = specs_out if specs_out is not None else {}
    has_multi_records_per_doc = any(int(r.get("_item_index", 0) or 0) > 0 for r in records)
    schema_label = source_schema_label or root_table_name

    for rec in records:
        source_id = str(rec.get("_source_id", "unknown"))
        rec_idx = int(rec.get("_item_index", 0) or 0)
        payload = {k: v for k, v in rec.items() if not k.startswith("_")}

        key_pairs: List[Tuple[str, Any]] = [("source_id", source_id)]
        if has_multi_records_per_doc:
            key_pairs.append(("item_index", rec_idx))

        _extract_entity_level_recursive(
            payload=payload,
            table_name=root_table_name,
            source_schema_label=schema_label,
            role="entity_1_to_1",
            parent_table="documents",
            key_pairs=key_pairs,
            fk_cols=["source_id"],
            fk_ref_table="documents",
            fk_ref_cols=["source_id"],
            schema_cls=schema_cls,
            multi_table=multi_table,
            drop_empty_records=drop_empty_records,
            tables_out=tables,
            specs_out=local_specs,
        )

    # Standardize column order across all rows of each generated table so missing keys are explicit None
    standardized_tables: Dict[str, List[Dict[str, Any]]] = {}
    for t_name, t_rows in tables.items():
        if not t_rows:
            standardized_tables[t_name] = []
            continue
        if t_name in local_specs:
            ordered_cols = list(local_specs[t_name].columns.keys())
            # Refresh schema-free column type inference across all rows
            if schema_cls is None:
                for col_name, cmeta in local_specs[t_name].columns.items():
                    if cmeta.cardinality in ("primary_key", "foreign_key", "list_count"):
                        continue
                    col_vals = [r.get(col_name) for r in t_rows if r.get(col_name) is not None]
                    if col_vals:
                        cmeta.sql_type = infer_sqlite_type(col_vals)
                        cmeta.is_bool = all(isinstance(x, bool) for x in col_vals)
                        cmeta.parquet_dtype = infer_parquet_dtype(col_vals, cmeta.sql_type, cmeta.is_bool)
        else:
            ordered_cols = []
            for r in t_rows:
                for k in r.keys():
                    if k not in ordered_cols:
                        ordered_cols.append(k)
        standardized_tables[t_name] = [{col: r.get(col, None) for col in ordered_cols} for r in t_rows]

    return standardized_tables


# ============================================================================
# CONSOLIDATED FULL-COHORT WIDE TABLE ENGINE
# ============================================================================

def _compute_numeric_stats(values: Iterable[Any]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    nums: List[float] = []
    for v in values:
        if v is None or isinstance(v, bool):
            continue
        if isinstance(v, (int, float, Decimal)):
            nums.append(float(v))
    if not nums:
        return None, None, None
    return min(nums), max(nums), round(sum(nums) / len(nums), 6)


def _compute_bool_any(values: Iterable[Any]) -> Optional[bool]:
    bools = [v for v in values if isinstance(v, bool)]
    if not bools:
        return None
    return any(bools)


def build_consolidated_wide_table(
    grouped_records: Dict[Tuple[str, str], List[Dict[str, Any]]],
    source_texts: Optional[Dict[str, str]] = None,
    include_source_text: bool = False,
    drop_empty_records: bool = True,
    schemas: Optional[List[Any]] = None,
    cohort_doc_ids: Optional[Sequence[str]] = None,
    expand_list_enums: bool = True,
    wide_spec_out: Optional[TableSpec] = None,
) -> List[Dict[str, Any]]:
    """
    Consolidates extracted schemas across the cohort into a single type-invariant wide table
    with 1 row per cohort document (`source_id`):
      - Preserves full input cohort when `cohort_doc_ids` or `source_texts` is provided
        (setting `has_extracted_data = False` and `NULL` feature columns for unmentioned docs).
      - Scalar & 1:1 nested fields -> native nullable scalar columns in exact schema order.
      - `List[str]` -> semicolon-joined text + `__count`.
      - `List[Enum]` -> semicolon-joined text + `__count` + tri-state (`1` / `0` / `NULL`) `__has_<slug>` indicators.
      - `List[int | float]` -> semicolon-joined text + `__count` + `__min`, `__max`, `__mean`.
      - `List[bool]` -> `__count` + `__any`.
      - `List[ChildModel]` -> `__count` + strictly typed child rollups (never mixing scalar & JSON strings).
    """
    wspec = wide_spec_out or TableSpec(
        name="consolidated_wide",
        role="wide_analytical",
        parent_table="documents",
        primary_key=["source_id"],
        foreign_key_cols=["source_id"],
        foreign_ref_table="documents",
        foreign_ref_cols=["source_id"],
        indexed_cols=["source_id"],
        description="One-row-per-document analytical table across all cohort documents and extracted domain schemas.",
    )

    def reg(
        name: str,
        sql_type: str,
        pq_dtype: str,
        cardinality: str,
        desc: str = "",
        is_bool: bool = False,
        enum_vals: Optional[List[str]] = None,
    ) -> None:
        wspec.register_column(
            ColumnMeta(
                name=name,
                sql_type=sql_type,
                parquet_dtype=pq_dtype,
                cardinality=cardinality,
                is_bool=is_bool,
                allowed_enum_values=list(enum_vals or []),
                description=desc,
            )
        )

    reg("source_id", "TEXT", "string", "primary_key", "Exact original document identifier.")
    if include_source_text and source_texts is not None:
        reg("source_text", "TEXT", "string", "scalar", "Verbatim input document prose (opt-in).")
    reg(
        "has_extracted_data",
        "INTEGER",
        "boolean",
        "boolean",
        "True (1) if at least one schema had extracted evidence for this document; False (0) if none.",
        is_bool=True,
    )
    reg(
        "populated_schema_count",
        "INTEGER",
        "Int64",
        "scalar",
        "Number of top-level domain schemas populated for this document.",
    )

    # Determine full ordered cohort of document IDs
    explicit_cohort_supplied = bool(cohort_doc_ids) or bool(source_texts)
    ordered_doc_ids: List[str] = []
    seen_docs: Set[str] = set()

    for cand_seq in (
        cohort_doc_ids or [],
        list(source_texts.keys()) if source_texts else [],
    ):
        for d_id in cand_seq:
            sd = str(d_id)
            if sd not in seen_docs:
                seen_docs.add(sd)
                ordered_doc_ids.append(sd)

    for records in grouped_records.values():
        for rec in records:
            sd = str(rec.get("_source_id", "unknown"))
            if sd not in seen_docs:
                seen_docs.add(sd)
                ordered_doc_ids.append(sd)

    if not explicit_cohort_supplied:
        ordered_doc_ids.sort()

    doc_rows: Dict[str, Dict[str, Any]] = {}
    doc_populated_schemas: Dict[str, Set[str]] = defaultdict(set)
    for d_id in ordered_doc_ids:
        base_r: Dict[str, Any] = {"source_id": d_id}
        if include_source_text and source_texts is not None:
            base_r["source_text"] = source_texts.get(d_id)
        doc_rows[d_id] = base_r

    # Map schemas by `(module_name, name)` so unpopulated schemas also register their columns in schema order
    schema_cls_map: Dict[Tuple[str, str], Type[BaseModel]] = {}
    ordered_schema_keys: List[Tuple[str, str]] = []
    seen_schema_keys: Set[Tuple[str, str]] = set()

    if schemas:
        for sm in schemas:
            s_key = (str(sm.module_name), str(sm.name))
            schema_cls_map[s_key] = sm.schema_cls
            if s_key not in seen_schema_keys:
                seen_schema_keys.add(s_key)
                ordered_schema_keys.append(s_key)

    for s_key in sorted(grouped_records.keys()):
        if s_key not in seen_schema_keys:
            seen_schema_keys.add(s_key)
            ordered_schema_keys.append(s_key)

    schema_name_counts: Dict[str, int] = defaultdict(int)
    for _, sch_name in ordered_schema_keys:
        schema_name_counts[sch_name] += 1

    for module_name, schema_name in ordered_schema_keys:
        s_key = (module_name, schema_name)
        records = grouped_records.get(s_key, [])
        s_cls = schema_cls_map.get(s_key)
        schema_prefix = (
            f"{module_name}__{schema_name}"
            if schema_name_counts[schema_name] > 1
            else schema_name
        )

        by_doc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rec in records:
            doc_id = str(rec.get("_source_id", "unknown"))
            payload = {k: v for k, v in rec.items() if not k.startswith("_")}
            flat = flatten_dict(payload)
            has_data = any(not _is_empty_val(v) for v in flat.values())
            if drop_empty_records and not has_data:
                continue
            by_doc[doc_id].append(flat)
            if has_data:
                doc_populated_schemas[doc_id].add(schema_prefix)

        if s_cls is not None:
            scalar_specs, list_specs = _flatten_model_scalar_and_list_specs(s_cls)

            # Register all columns in exact schema declaration order upfront
            for s_spec in scalar_specs:
                col_name = f"{schema_prefix}__{s_spec.name}"
                card = "boolean" if s_spec.is_bool else ("enum" if s_spec.enum_values else "scalar")
                reg(
                    col_name,
                    s_spec.sql_type,
                    s_spec.parquet_dtype,
                    card,
                    desc=s_spec.description or f"`{schema_name}.{s_spec.name}`.",
                    is_bool=s_spec.is_bool,
                    enum_vals=s_spec.enum_values,
                )

            child_subspecs_cache: Dict[str, Tuple[List[FieldSpec], List[FieldSpec]]] = {}
            for l_spec in list_specs:
                col_base = f"{schema_prefix}__{l_spec.name}"
                count_col = f"{col_base}__count"
                if l_spec.kind == "list_scalar":
                    if not l_spec.is_bool:
                        reg(
                            col_base,
                            "TEXT",
                            "string",
                            "list_joined",
                            desc=l_spec.description or f"Semicolon-delimited `{schema_name}.{l_spec.name}` values.",
                            enum_vals=l_spec.enum_values,
                        )
                    reg(count_col, "INTEGER", "Int64", "list_count", f"Count of extracted `{schema_name}.{l_spec.name}` items.")
                    if l_spec.is_bool:
                        reg(
                            f"{col_base}__any",
                            "INTEGER",
                            "boolean",
                            "list_bool_agg",
                            f"True if any item in `{schema_name}.{l_spec.name}` is True.",
                            is_bool=True,
                        )
                    elif l_spec.is_numeric:
                        reg(f"{col_base}__min", "REAL", "Float64", "list_numeric_agg", f"Minimum of `{schema_name}.{l_spec.name}`.")
                        reg(f"{col_base}__max", "REAL", "Float64", "list_numeric_agg", f"Maximum of `{schema_name}.{l_spec.name}`.")
                        reg(f"{col_base}__mean", "REAL", "Float64", "list_numeric_agg", f"Mean of `{schema_name}.{l_spec.name}`.")
                    elif expand_list_enums and l_spec.enum_values:
                        for ev in l_spec.enum_values:
                            slug = _slugify_enum_option(ev)
                            reg(
                                f"{col_base}__has_{slug}",
                                "INTEGER",
                                "Int64",
                                "list_enum_indicator",
                                f"1 if '{ev}' present in `{schema_name}.{l_spec.name}`, 0 if populated without '{ev}', NULL if unmentioned.",
                            )
                elif l_spec.kind == "list_model" and l_spec.nested_model is not None:
                    reg(
                        count_col,
                        "INTEGER",
                        "Int64",
                        "list_count",
                        f"Number of extracted `{l_spec.nested_model.__name__}` items in `{schema_name}.{l_spec.name}`.",
                    )
                    c_scalars, c_lists = _flatten_model_scalar_and_list_specs(
                        l_spec.nested_model, visited={s_cls}
                    )
                    child_subspecs_cache[l_spec.name] = (c_scalars, c_lists)
                    for cs in c_scalars:
                        sub_base = f"{col_base}__{cs.name}"
                        if cs.is_bool:
                            reg(
                                f"{sub_base}__any",
                                "INTEGER",
                                "boolean",
                                "list_bool_agg",
                                f"True if any `{l_spec.nested_model.__name__}.{cs.name}` is True ({cs.description}).".rstrip(" ()."),
                                is_bool=True,
                            )
                        elif cs.is_numeric:
                            reg(f"{sub_base}__min", "REAL", "Float64", "list_numeric_agg", f"Minimum `{l_spec.nested_model.__name__}.{cs.name}`.")
                            reg(f"{sub_base}__max", "REAL", "Float64", "list_numeric_agg", f"Maximum `{l_spec.nested_model.__name__}.{cs.name}`.")
                            reg(f"{sub_base}__mean", "REAL", "Float64", "list_numeric_agg", f"Mean `{l_spec.nested_model.__name__}.{cs.name}`.")
                        else:
                            reg(
                                sub_base,
                                "TEXT",
                                "string",
                                "list_joined",
                                cs.description or f"Semicolon-delimited `{l_spec.nested_model.__name__}.{cs.name}` values.",
                                enum_vals=cs.enum_values,
                            )
                            if expand_list_enums and cs.enum_values:
                                for ev in cs.enum_values:
                                    slug = _slugify_enum_option(ev)
                                    reg(
                                        f"{sub_base}__has_{slug}",
                                        "INTEGER",
                                        "Int64",
                                        "list_enum_indicator",
                                        f"1 if '{ev}' present in `{l_spec.nested_model.__name__}.{cs.name}`, 0 if populated without '{ev}', NULL if unmentioned.",
                                    )
                    for cl in c_lists:
                        sub_l_base = f"{col_base}__{cl.name}"
                        reg(
                            f"{sub_l_base}__count",
                            "INTEGER",
                            "Int64",
                            "list_count",
                            f"Total nested `{cl.name}` items across `{schema_name}.{l_spec.name}`.",
                        )
                        if cl.kind == "list_scalar" and not cl.is_bool:
                            reg(
                                sub_l_base,
                                "TEXT",
                                "string",
                                "list_joined",
                                cl.description or f"Semicolon-delimited nested `{cl.name}` values.",
                            )

            # Populate row values for every document in cohort
            for d_id, row in doc_rows.items():
                flat_items = by_doc.get(d_id, [])
                if not flat_items:
                    # Document had no extracted data for this schema -> counts default to 0, value/indicator cols stay None
                    for l_spec in list_specs:
                        col_base = f"{schema_prefix}__{l_spec.name}"
                        row[f"{col_base}__count"] = 0
                        if l_spec.kind == "list_model" and l_spec.name in child_subspecs_cache:
                            _, c_lists = child_subspecs_cache[l_spec.name]
                            for cl in c_lists:
                                row[f"{col_base}__{cl.name}__count"] = 0
                    continue

                for s_spec in scalar_specs:
                    col_name = f"{schema_prefix}__{s_spec.name}"
                    vals = [
                        it.get(s_spec.name)
                        for it in flat_items
                        if not _is_empty_val(it.get(s_spec.name))
                    ]
                    if not vals:
                        row[col_name] = None
                    elif s_spec.kind == "dict":
                        row[col_name] = json.dumps(vals[0], ensure_ascii=False)
                    elif s_spec.is_bool or s_spec.is_numeric:
                        row[col_name] = _scalar_to_clean_python(vals[0])
                    else:
                        uniq_s = _dedup_strings_preserve_order(vals)
                        row[col_name] = "; ".join(uniq_s) if uniq_s else None

                for l_spec in list_specs:
                    col_base = f"{schema_prefix}__{l_spec.name}"
                    combined: List[Any] = []
                    for it in flat_items:
                        rv = it.get(l_spec.name)
                        if isinstance(rv, list):
                            combined.extend([x for x in rv if not _is_empty_val(x)])
                        elif not _is_empty_val(rv):
                            combined.append(rv)

                    row[f"{col_base}__count"] = len(combined)
                    if not combined:
                        if l_spec.kind == "list_model" and l_spec.name in child_subspecs_cache:
                            _, c_lists = child_subspecs_cache[l_spec.name]
                            for cl in c_lists:
                                row[f"{col_base}__{cl.name}__count"] = 0
                        continue

                    if l_spec.kind == "list_scalar":
                        if l_spec.is_bool:
                            row[f"{col_base}__any"] = _compute_bool_any(combined)
                        elif l_spec.is_numeric:
                            uniq_s = [str(_scalar_to_clean_python(x)) for x in combined if not isinstance(x, bool)]
                            row[col_base] = "; ".join(uniq_s) if uniq_s else None
                            mn, mx, avg = _compute_numeric_stats(combined)
                            row[f"{col_base}__min"] = mn
                            row[f"{col_base}__max"] = mx
                            row[f"{col_base}__mean"] = avg
                        else:
                            uniq_s = _dedup_strings_preserve_order(combined)
                            row[col_base] = "; ".join(uniq_s) if uniq_s else None
                            if expand_list_enums and l_spec.enum_values:
                                present_slugs = {_slugify_enum_option(x) for x in uniq_s}
                                for ev in l_spec.enum_values:
                                    slug = _slugify_enum_option(ev)
                                    row[f"{col_base}__has_{slug}"] = 1 if slug in present_slugs else 0

                    elif l_spec.kind == "list_model" and l_spec.name in child_subspecs_cache:
                        c_scalars, c_lists = child_subspecs_cache[l_spec.name]
                        flat_children = [flatten_dict(e) for e in combined if isinstance(e, dict)]
                        for cs in c_scalars:
                            sub_base = f"{col_base}__{cs.name}"
                            sub_vals = [
                                fc.get(cs.name)
                                for fc in flat_children
                                if not _is_empty_val(fc.get(cs.name))
                            ]
                            if not sub_vals:
                                continue
                            if cs.is_bool:
                                row[f"{sub_base}__any"] = _compute_bool_any(sub_vals)
                            elif cs.is_numeric:
                                mn, mx, avg = _compute_numeric_stats(sub_vals)
                                row[f"{sub_base}__min"] = mn
                                row[f"{sub_base}__max"] = mx
                                row[f"{sub_base}__mean"] = avg
                            else:
                                uniq_s = _dedup_strings_preserve_order(sub_vals)
                                row[sub_base] = "; ".join(uniq_s) if uniq_s else None
                                if expand_list_enums and cs.enum_values:
                                    present_slugs = {_slugify_enum_option(x) for x in uniq_s}
                                    for ev in cs.enum_values:
                                        slug = _slugify_enum_option(ev)
                                        row[f"{sub_base}__has_{slug}"] = 1 if slug in present_slugs else 0

                        for cl in c_lists:
                            sub_l_base = f"{col_base}__{cl.name}"
                            nested_elems: List[Any] = []
                            for fc in flat_children:
                                nl = fc.get(cl.name)
                                if isinstance(nl, list):
                                    nested_elems.extend([x for x in nl if not _is_empty_val(x)])
                                elif not _is_empty_val(nl):
                                    nested_elems.append(nl)
                            row[f"{sub_l_base}__count"] = len(nested_elems)
                            if cl.kind == "list_scalar" and not cl.is_bool and nested_elems:
                                uniq_ns = _dedup_strings_preserve_order(nested_elems)
                                row[sub_l_base] = "; ".join(uniq_ns) if uniq_ns else None

        else:
            # Schema-free fallback wide projection with strict type invariance across all documents
            all_keys: List[str] = []
            key_samples: Dict[str, List[Any]] = defaultdict(list)
            for flat_items in by_doc.values():
                for it in flat_items:
                    for k, v in it.items():
                        if k not in all_keys:
                            all_keys.append(k)
                        if not _is_empty_val(v):
                            key_samples[k].append(v)

            for key in all_keys:
                col_base = f"{schema_prefix}__{key}"
                samples = key_samples.get(key, [])
                is_list_key = any(isinstance(v, list) for v in samples)

                if is_list_key:
                    all_elems: List[Any] = []
                    for s_val in samples:
                        if isinstance(s_val, list):
                            all_elems.extend([x for x in s_val if not _is_empty_val(x)])
                        else:
                            all_elems.append(s_val)

                    has_dicts = any(isinstance(e, dict) for e in all_elems)
                    is_all_bool = bool(all_elems) and all(isinstance(e, bool) for e in all_elems)
                    is_all_num = bool(all_elems) and all(
                        isinstance(e, (int, float, Decimal)) and not isinstance(e, bool) for e in all_elems
                    )

                    if not has_dicts and not is_all_bool:
                        reg(col_base, "TEXT", "string", "list_joined")
                    reg(f"{col_base}__count", "INTEGER", "Int64", "list_count")
                    if is_all_bool:
                        reg(f"{col_base}__any", "INTEGER", "boolean", "list_bool_agg", is_bool=True)
                    elif is_all_num:
                        reg(f"{col_base}__min", "REAL", "Float64", "list_numeric_agg")
                        reg(f"{col_base}__max", "REAL", "Float64", "list_numeric_agg")
                        reg(f"{col_base}__mean", "REAL", "Float64", "list_numeric_agg")

                    sub_key_types: Dict[str, str] = {}
                    if has_dicts:
                        sub_samples: Dict[str, List[Any]] = defaultdict(list)
                        for e in all_elems:
                            if isinstance(e, dict):
                                for sk, sv in flatten_dict(e).items():
                                    if not _is_empty_val(sv):
                                        sub_samples[sk].append(sv)
                        for sk, svals in sub_samples.items():
                            if any(isinstance(x, list) for x in svals):
                                sub_key_types[sk] = "list"
                                reg(f"{col_base}__{sk}__count", "INTEGER", "Int64", "list_count")
                                reg(f"{col_base}__{sk}", "TEXT", "string", "list_joined")
                            elif all(isinstance(x, bool) for x in svals):
                                sub_key_types[sk] = "bool"
                                reg(f"{col_base}__{sk}__any", "INTEGER", "boolean", "list_bool_agg", is_bool=True)
                            elif all(isinstance(x, (int, float, Decimal)) and not isinstance(x, bool) for x in svals):
                                sub_key_types[sk] = "num"
                                reg(f"{col_base}__{sk}__min", "REAL", "Float64", "list_numeric_agg")
                                reg(f"{col_base}__{sk}__max", "REAL", "Float64", "list_numeric_agg")
                                reg(f"{col_base}__{sk}__mean", "REAL", "Float64", "list_numeric_agg")
                            else:
                                sub_key_types[sk] = "str"
                                reg(f"{col_base}__{sk}", "TEXT", "string", "list_joined")

                    for d_id, row in doc_rows.items():
                        flat_items = by_doc.get(d_id, [])
                        combined: List[Any] = []
                        for it in flat_items:
                            rv = it.get(key)
                            if isinstance(rv, list):
                                combined.extend([x for x in rv if not _is_empty_val(x)])
                            elif not _is_empty_val(rv):
                                combined.append(rv)
                        row[f"{col_base}__count"] = len(combined)
                        if not combined:
                            for sk, stype in sub_key_types.items():
                                if stype == "list":
                                    row[f"{col_base}__{sk}__count"] = 0
                            continue
                        if not has_dicts:
                            if is_all_bool:
                                row[f"{col_base}__any"] = _compute_bool_any(combined)
                            elif is_all_num:
                                row[col_base] = "; ".join(str(_scalar_to_clean_python(x)) for x in combined)
                                mn, mx, avg = _compute_numeric_stats(combined)
                                row[f"{col_base}__min"] = mn
                                row[f"{col_base}__max"] = mx
                                row[f"{col_base}__mean"] = avg
                            else:
                                uniq_s = _dedup_strings_preserve_order(combined)
                                row[col_base] = "; ".join(uniq_s) if uniq_s else None
                        else:
                            flat_children = [flatten_dict(e) for e in combined if isinstance(e, dict)]
                            for sk, stype in sub_key_types.items():
                                svals = [fc.get(sk) for fc in flat_children if not _is_empty_val(fc.get(sk))]
                                if stype == "list":
                                    nelems: List[Any] = []
                                    for x in svals:
                                        if isinstance(x, list):
                                            nelems.extend([y for y in x if not _is_empty_val(y)])
                                        else:
                                            nelems.append(x)
                                    row[f"{col_base}__{sk}__count"] = len(nelems)
                                    uniq_ns = _dedup_strings_preserve_order(nelems)
                                    row[f"{col_base}__{sk}"] = "; ".join(uniq_ns) if uniq_ns else None
                                elif stype == "bool":
                                    row[f"{col_base}__{sk}__any"] = _compute_bool_any(svals)
                                elif stype == "num":
                                    mn, mx, avg = _compute_numeric_stats(svals)
                                    row[f"{col_base}__{sk}__min"] = mn
                                    row[f"{col_base}__{sk}__max"] = mx
                                    row[f"{col_base}__{sk}__mean"] = avg
                                else:
                                    uniq_s = _dedup_strings_preserve_order(svals)
                                    row[f"{col_base}__{sk}"] = "; ".join(uniq_s) if uniq_s else None
                else:
                    clean_samples = [_scalar_to_clean_python(x) for x in samples]
                    sql_t = infer_sqlite_type(clean_samples)
                    is_b = bool(clean_samples) and all(isinstance(x, bool) for x in clean_samples)
                    pq_t = infer_parquet_dtype(clean_samples, sql_t, is_b)
                    reg(col_base, sql_t, pq_t, "boolean" if is_b else "scalar", is_bool=is_b)
                    for d_id, row in doc_rows.items():
                        flat_items = by_doc.get(d_id, [])
                        vals = [
                            _scalar_to_clean_python(it.get(key))
                            for it in flat_items
                            if not _is_empty_val(it.get(key))
                        ]
                        if not vals:
                            row[col_base] = None
                        elif is_b or sql_t in ("INTEGER", "REAL"):
                            row[col_base] = vals[0]
                        else:
                            uniq_s = _dedup_strings_preserve_order(vals)
                            row[col_base] = "; ".join(uniq_s) if uniq_s else None

    all_columns = list(wspec.columns.keys())
    final_rows: List[Dict[str, Any]] = []

    for doc_id in ordered_doc_ids:
        raw_row = doc_rows[doc_id]
        pop_count = len(doc_populated_schemas.get(doc_id, set()))
        raw_row["has_extracted_data"] = pop_count > 0
        raw_row["populated_schema_count"] = pop_count

        # Only drop empty documents when NO explicit cohort (`cohort_doc_ids` / `source_texts`) was supplied
        if drop_empty_records and not explicit_cohort_supplied and pop_count == 0:
            continue

        standardized = {col: raw_row.get(col, None) for col in all_columns}
        final_rows.append(standardized)

    return final_rows


# ============================================================================
# TYPED DATAFRAME & PARQUET CONVERSION
# ============================================================================

def _build_typed_dataframe(rows: List[Dict[str, Any]], table_spec: Optional[TableSpec] = None) -> pd.DataFrame:
    """
    Constructs a pandas DataFrame using nullable Arrow-compatible extension dtypes
    (`boolean`, `Int64`, `Float64`, `string`) so nullable booleans and integers are
    NEVER degraded into strings (`'True'`/`'False'`) or floats in Parquet/CSV exports.
    """
    if not rows:
        if table_spec is not None:
            return pd.DataFrame(columns=list(table_spec.columns.keys()))
        return pd.DataFrame()

    if table_spec is not None:
        columns = list(table_spec.columns.keys())
    else:
        columns = []
        for r in rows:
            for k in r.keys():
                if k not in columns:
                    columns.append(k)

    series_dict: Dict[str, pd.Series] = {}
    for col in columns:
        raw_vals = [r.get(col, None) for r in rows]
        cmeta = table_spec.columns.get(col) if table_spec is not None else None
        pq_dtype = (
            cmeta.parquet_dtype
            if cmeta is not None
            else infer_parquet_dtype(raw_vals, infer_sqlite_type(raw_vals))
        )

        if pq_dtype == "boolean":
            clean_bools = [
                (bool(v) if isinstance(v, (bool, int)) else pd.NA) if v is not None else pd.NA
                for v in raw_vals
            ]
            series_dict[col] = pd.Series(pd.array(clean_bools, dtype="boolean"), name=col)
        elif pq_dtype == "Int64":
            clean_ints: List[Any] = []
            fallback_to_float = False
            for v in raw_vals:
                if v is None or (isinstance(v, float) and pd.isna(v)):
                    clean_ints.append(pd.NA)
                elif isinstance(v, bool):
                    clean_ints.append(int(v))
                elif isinstance(v, int):
                    clean_ints.append(v)
                elif isinstance(v, float) and v.is_integer():
                    clean_ints.append(int(v))
                else:
                    fallback_to_float = True
                    break
            if not fallback_to_float:
                series_dict[col] = pd.Series(pd.array(clean_ints, dtype="Int64"), name=col)
            else:
                pq_dtype = "Float64"

        if pq_dtype == "Float64":
            clean_floats: List[Any] = []
            for v in raw_vals:
                if v is None or (isinstance(v, float) and pd.isna(v)):
                    clean_floats.append(pd.NA)
                elif isinstance(v, (int, float, Decimal)) and not isinstance(v, bool):
                    clean_floats.append(float(v))
                else:
                    clean_floats.append(pd.NA)
            series_dict[col] = pd.Series(pd.array(clean_floats, dtype="Float64"), name=col)
        elif pq_dtype == "string":
            clean_strs: List[Any] = []
            for v in raw_vals:
                if v is None or (isinstance(v, float) and pd.isna(v)):
                    clean_strs.append(pd.NA)
                elif isinstance(v, (list, dict)):
                    clean_strs.append(json.dumps(v, ensure_ascii=False))
                else:
                    clean_strs.append(str(_scalar_to_clean_python(v)))
            series_dict[col] = pd.Series(pd.array(clean_strs, dtype="string"), name=col)

    return pd.DataFrame(series_dict)


# ============================================================================
# DATA AGGREGATOR ORCHESTRATOR
# ============================================================================

class DataAggregator:
    """
    Reads per-document JSON extraction files from `outputs/05_extraction/extracts/` and writes:
      1. Root analytical & dictionary artifacts in `tables_dir`:
         - `aggregated_data.db` (SQLite with PK/FK constraints, `documents`, `schema_catalog`,
           `column_dictionary`, normalized parent/child/grandchild tables, `v_<Schema>` views,
           and `consolidated_wide`)
         - `consolidated_wide.csv` & `consolidated_wide.parquet`
         - `data_dictionary.csv`
      2. Normalized per-schema relational tables in clean subfolders:
         - `tables_dir/relational_csv/*.csv`
         - `tables_dir/relational_parquet/*.parquet`
    """

    def __init__(
        self,
        extracts_dir: Union[str, Path],
        tables_dir: Union[str, Path],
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
        print_checkpoints: bool = True,
        allowed_doc_ids: Optional[Set[str]] = None,
        allowed_schemas: Optional[Set[Tuple[str, str]]] = None,
        schemas: Optional[List[Any]] = None,
        cohort_doc_ids: Optional[Sequence[str]] = None,
        state_db_path: Optional[Union[str, Path]] = None,
        expand_list_enums: bool = True,
    ):
        self.extracts_dir = Path(extracts_dir)
        self.tables_dir = Path(tables_dir)
        self.relational_csv_dir = self.tables_dir / "relational_csv"
        self.relational_parquet_dir = self.tables_dir / "relational_parquet"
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
        self.print_checkpoints = print_checkpoints
        self._raw_allowed_doc_ids: Optional[Set[str]] = (
            {str(d) for d in allowed_doc_ids} if allowed_doc_ids is not None else None
        )
        self.allowed_doc_ids = (
            {str(d) for d in allowed_doc_ids} | {_sanitize_identifier(str(d)) for d in allowed_doc_ids}
            if allowed_doc_ids is not None
            else None
        )
        self.allowed_schemas = set(allowed_schemas) if allowed_schemas is not None else None
        self.schemas = list(schemas) if schemas is not None else None
        self.cohort_doc_ids = [str(d) for d in cohort_doc_ids] if cohort_doc_ids is not None else None
        self.state_db_path = (
            Path(state_db_path)
            if state_db_path is not None
            else (self.extracts_dir.parent / "extraction_state.db")
        )
        self.expand_list_enums = expand_list_enums

    def _build_canonical_doc_id_map(self, source_texts: Optional[Dict[str, str]] = None) -> Tuple[Dict[str, str], List[str]]:
        """
        Builds a lossless `safe_doc_id -> original_doc_id` map and ordered cohort list from
        `cohort_doc_ids`, `source_texts`, `extraction_state.db`, and `allowed_doc_ids`.
        """
        safe_to_orig: Dict[str, str] = {}
        ordered_cohort: List[str] = []
        seen_orig: Set[str] = set()

        def register_orig(orig_id: str, add_to_cohort: bool = False) -> None:
            s_orig = str(orig_id)
            safe_k = _sanitize_identifier(s_orig)
            # Prefer unsanitized original string if both sanitized and unsanitized are passed
            if safe_k not in safe_to_orig or safe_to_orig[safe_k] == safe_k:
                safe_to_orig[safe_k] = s_orig
            if add_to_cohort and s_orig not in seen_orig:
                if self.allowed_doc_ids is None or s_orig in self.allowed_doc_ids or safe_k in self.allowed_doc_ids:
                    seen_orig.add(s_orig)
                    ordered_cohort.append(s_orig)

        if self.cohort_doc_ids:
            for d in self.cohort_doc_ids:
                register_orig(d, add_to_cohort=True)

        if source_texts:
            for d in source_texts.keys():
                register_orig(d, add_to_cohort=True)

        if self.state_db_path and self.state_db_path.exists():
            try:
                with sqlite3.connect(f"file:{self.state_db_path}?mode=ro", uri=True, timeout=5.0) as conn:
                    for (d_id,) in conn.execute("SELECT DISTINCT doc_id FROM completed_doc_schemas"):
                        if d_id is not None:
                            # Add from state DB to cohort if no explicit cohort_doc_ids/source_texts were supplied
                            register_orig(
                                str(d_id),
                                add_to_cohort=(not self.cohort_doc_ids and not source_texts),
                            )
            except Exception:
                pass

        if self._raw_allowed_doc_ids:
            # Prefer non-sanitized entries before sanitized duplicates
            non_sanitized_first = sorted(
                self._raw_allowed_doc_ids,
                key=lambda x: (0 if _sanitize_identifier(x) != x else 1, x),
            )
            for d in non_sanitized_first:
                if _sanitize_identifier(d) not in safe_to_orig:
                    register_orig(d, add_to_cohort=False)

        return safe_to_orig, ordered_cohort

    @staticmethod
    def parse_extraction_filename(file_path: Path, extracts_root: Optional[Path] = None) -> Tuple[str, str, str]:
        """
        Losslessly parses `<safe_doc_id>__<module_name>__<class_name>.json` by anchoring on the
        parent folder `<safe_doc_id>` when present, preventing `doc_id`s containing `__` or
        trailing underscores from corrupting `module_name` or `doc_id`.
        """
        stem = file_path.stem
        parent = file_path.parent
        if extracts_root is None or parent != extracts_root:
            parent_prefix = f"{parent.name}__"
            if stem.startswith(parent_prefix):
                remainder = stem[len(parent_prefix):]
                if "__" in remainder:
                    module_name, schema_name = remainder.rsplit("__", 1)
                    return parent.name, module_name, schema_name

        parts = stem.split("__")
        if len(parts) >= 3:
            doc_id = "__".join(parts[:-2])
            module_name = parts[-2]
            schema_name = parts[-1]
            return doc_id, module_name, schema_name
        return "unknown", "default", stem

    def collect_extractions(
        self,
        safe_to_orig: Optional[Dict[str, str]] = None,
    ) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
        """Scans `extracts_dir` for document-level `.json` extraction files and restores exact `source_id`s."""
        grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

        if not self.extracts_dir.exists():
            logger.warning(f"Extracts directory does not exist: {self.extracts_dir}")
            return grouped

        json_files = sorted(
            f for f in self.extracts_dir.rglob("*.json")
            if not f.name.startswith(".") and "chunks" not in f.parts
        )

        for jf in json_files:
            raw_doc_id, module_name, schema_name = self.parse_extraction_filename(jf, extracts_root=self.extracts_dir)
            canonical_doc_id = (
                safe_to_orig.get(raw_doc_id, safe_to_orig.get(jf.parent.name, raw_doc_id))
                if safe_to_orig
                else raw_doc_id
            )
            if self.allowed_doc_ids is not None:
                if (
                    canonical_doc_id not in self.allowed_doc_ids
                    and raw_doc_id not in self.allowed_doc_ids
                    and jf.parent.name not in self.allowed_doc_ids
                ):
                    continue
            if self.allowed_schemas is not None:
                if (module_name, schema_name) not in self.allowed_schemas:
                    continue
            try:
                content = json.loads(jf.read_text(encoding="utf-8"))
            except Exception as e:
                logger.error(f"Failed to read JSON file {jf}: {e}")
                continue

            if not content:
                continue

            items = content if isinstance(content, list) else [content]
            for idx, item in enumerate(items):
                if isinstance(item, dict) and item:
                    record: Dict[str, Any] = {
                        "_source_id": canonical_doc_id,
                        "_source_file": jf.name,
                        "_item_index": idx,
                    }
                    record.update(item)
                    grouped[(module_name, schema_name)].append(record)

        return grouped

    def _build_documents_spine_table(
        self,
        cohort_ids: List[str],
        grouped: Dict[Tuple[str, str], List[Dict[str, Any]]],
        source_texts: Optional[Dict[str, str]],
        table_specs: Dict[str, TableSpec],
    ) -> List[Dict[str, Any]]:
        """Constructs the master `documents` cohort spine table (1 row per cohort document)."""
        seen: Set[str] = set()
        all_doc_ids: List[str] = []
        for d in cohort_ids:
            if d not in seen:
                seen.add(d)
                all_doc_ids.append(d)
        for recs in grouped.values():
            for r in recs:
                sd = str(r.get("_source_id", "unknown"))
                if sd not in seen:
                    seen.add(sd)
                    all_doc_ids.append(sd)

        if not all_doc_ids:
            return []

        doc_to_schemas: Dict[str, List[str]] = defaultdict(list)
        schema_name_counts: Dict[str, int] = defaultdict(int)
        for _, s_name in grouped.keys():
            schema_name_counts[s_name] += 1

        for (mod_name, s_name), recs in sorted(grouped.items()):
            label = f"{mod_name}.{s_name}" if schema_name_counts[s_name] > 1 else s_name
            populated_docs_for_schema: Set[str] = set()
            for r in recs:
                payload = {k: v for k, v in r.items() if not k.startswith("_")}
                if any(not _is_empty_val(v) for v in flatten_dict(payload).values()):
                    populated_docs_for_schema.add(str(r.get("_source_id", "unknown")))
            for d_id in populated_docs_for_schema:
                doc_to_schemas[d_id].append(label)

        dspec = TableSpec(
            name="documents",
            role="cohort_spine",
            primary_key=["source_id"],
            indexed_cols=["source_id"],
            description="Master cohort document registry (1 row per input document, including documents with zero extracted findings).",
        )
        dspec.register_column(
            ColumnMeta("source_id", "TEXT", "string", "primary_key", description="Exact original input document ID.")
        )
        dspec.register_column(
            ColumnMeta(
                "has_extracted_data",
                "INTEGER",
                "boolean",
                "boolean",
                is_bool=True,
                description="True (1) if at least one domain schema was populated; False (0) if unmentioned/empty.",
            )
        )
        dspec.register_column(
            ColumnMeta(
                "populated_schema_count",
                "INTEGER",
                "Int64",
                "scalar",
                description="Count of populated top-level domain schemas for this document.",
            )
        )
        dspec.register_column(
            ColumnMeta(
                "populated_schemas",
                "TEXT",
                "string",
                "list_joined",
                description="Semicolon-delimited list of populated domain schema names.",
            )
        )
        if source_texts:
            dspec.register_column(
                ColumnMeta(
                    "word_count",
                    "INTEGER",
                    "Int64",
                    "scalar",
                    description="Prose-free source document word count.",
                )
            )
        table_specs["documents"] = dspec

        rows: List[Dict[str, Any]] = []
        for d_id in all_doc_ids:
            pop_list = doc_to_schemas.get(d_id, [])
            r: Dict[str, Any] = {
                "source_id": d_id,
                "has_extracted_data": len(pop_list) > 0,
                "populated_schema_count": len(pop_list),
                "populated_schemas": "; ".join(pop_list) if pop_list else None,
            }
            if source_texts:
                txt = source_texts.get(d_id)
                r["word_count"] = len(txt.split()) if isinstance(txt, str) and txt.strip() else None
            rows.append(r)

        return rows

    def _build_metadata_tables(
        self,
        data_tables: Dict[str, List[Dict[str, Any]]],
        table_specs: Dict[str, TableSpec],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Builds `schema_catalog` and `column_dictionary` rows across all exported data tables."""
        catalog_rows: List[Dict[str, Any]] = []
        dict_rows: List[Dict[str, Any]] = []

        for t_name, t_rows in data_tables.items():
            tspec = table_specs.get(t_name)
            row_count = len(t_rows)
            role = tspec.role if tspec else "relational"
            parent_tbl = tspec.parent_table if tspec else ""
            pk_str = "; ".join(tspec.primary_key) if tspec and tspec.primary_key else "source_id"
            fk_str = (
                f"({', '.join(tspec.foreign_key_cols)}) -> {tspec.foreign_ref_table}({', '.join(tspec.foreign_ref_cols)})"
                if tspec and tspec.foreign_key_cols and tspec.foreign_ref_table
                else ""
            )
            t_desc = tspec.description if tspec else ""
            src_schema = tspec.source_schema if tspec else ""

            cols = (
                list(tspec.columns.keys())
                if tspec and tspec.columns
                else (list(t_rows[0].keys()) if t_rows else [])
            )

            catalog_rows.append(
                {
                    "table_name": t_name,
                    "table_role": role,
                    "source_schema": src_schema,
                    "parent_table": parent_tbl,
                    "primary_key": pk_str,
                    "foreign_key": fk_str,
                    "row_count": row_count,
                    "column_count": len(cols),
                    "description": t_desc,
                }
            )

            for col_name in cols:
                cmeta = tspec.columns.get(col_name) if tspec else None
                non_null = sum(
                    1
                    for r in t_rows
                    if r.get(col_name) is not None and not (isinstance(r.get(col_name), float) and pd.isna(r.get(col_name)))
                )
                fill_pct = round((100.0 * non_null) / row_count, 1) if row_count > 0 else 0.0
                sql_t = cmeta.sql_type if cmeta else infer_sqlite_type([r.get(col_name) for r in t_rows])
                pq_t = cmeta.parquet_dtype if cmeta else infer_parquet_dtype([r.get(col_name) for r in t_rows], sql_t)
                card = cmeta.cardinality if cmeta else "scalar"
                enum_str = "; ".join(cmeta.allowed_enum_values) if cmeta and cmeta.allowed_enum_values else ""
                c_desc = cmeta.description if cmeta else ""

                dict_rows.append(
                    {
                        "table_name": t_name,
                        "table_role": role,
                        "parent_table": parent_tbl,
                        "join_keys": fk_str or pk_str,
                        "column_name": col_name,
                        "sql_type": sql_t,
                        "parquet_type": pq_t,
                        "cardinality": card,
                        "allowed_enum_values": enum_str,
                        "table_row_count": row_count,
                        "non_null_count": non_null,
                        "fill_rate_pct": fill_pct,
                        "description": c_desc,
                    }
                )

        return catalog_rows, dict_rows

    def run(self, source_texts: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Executes schema-driven relational and wide-table aggregation, returning summary statistics."""
        _log_agg_checkpoint(
            "Phase 4: Aggregation",
            f"Scanning extraction outputs in '{self.extracts_dir}'...",
            self.print_checkpoints,
        )
        safe_to_orig, cohort_ids = self._build_canonical_doc_id_map(source_texts=source_texts)
        grouped = self.collect_extractions(safe_to_orig=safe_to_orig)

        if not grouped and not cohort_ids and not source_texts:
            _log_agg_checkpoint(
                "Phase 4: Aggregation",
                "No non-empty records found to aggregate.",
                self.print_checkpoints,
            )
            return {"tables_created": 0, "table_names": [], "wide_rows": 0, "wide_columns": 0}

        self.tables_dir.mkdir(parents=True, exist_ok=True)
        table_specs: Dict[str, TableSpec] = {}
        relational_tables: Dict[str, List[Dict[str, Any]]] = {}

        # 1. Build master `documents` cohort spine table
        doc_spine_rows = self._build_documents_spine_table(
            cohort_ids=cohort_ids,
            grouped=grouped,
            source_texts=source_texts,
            table_specs=table_specs,
        )
        if doc_spine_rows:
            relational_tables["documents"] = doc_spine_rows

        # 2. Build normalized parent, child, and grandchild relational tables
        schema_cls_lookup: Dict[Tuple[str, str], Type[BaseModel]] = {}
        ordered_schema_keys: List[Tuple[str, str]] = []
        seen_skeys: Set[Tuple[str, str]] = set()
        if self.schemas:
            for sm in self.schemas:
                sk = (str(sm.module_name), str(sm.name))
                schema_cls_lookup[sk] = sm.schema_cls
                if sk not in seen_skeys:
                    seen_skeys.add(sk)
                    ordered_schema_keys.append(sk)
        for sk in sorted(grouped.keys()):
            if sk not in seen_skeys:
                seen_skeys.add(sk)
                ordered_schema_keys.append(sk)

        schema_name_counts: Dict[str, int] = defaultdict(int)
        for _, sch_name in ordered_schema_keys:
            schema_name_counts[sch_name] += 1

        for module_name, schema_name in ordered_schema_keys:
            records = grouped.get((module_name, schema_name), [])
            if not records and self.drop_empty_tables:
                continue

            root_table_name = (
                f"{module_name}__{schema_name}"
                if schema_name_counts[schema_name] > 1
                else schema_name
            )
            s_cls = schema_cls_lookup.get((module_name, schema_name))
            extracted_tables = extract_relational_tables(
                records=records,
                root_table_name=root_table_name,
                multi_table=self.multi_table_relational,
                drop_empty_records=self.drop_empty_records,
                schema_cls=s_cls,
                source_schema_label=f"{module_name}.{schema_name}",
                specs_out=table_specs,
            )

            for t_name, t_rows in extracted_tables.items():
                if self.drop_empty_tables and not t_rows:
                    continue
                if t_name in relational_tables:
                    relational_tables[t_name].extend(t_rows)
                else:
                    relational_tables[t_name] = t_rows

        # 3. Build full-cohort `consolidated_wide` analytical table
        wide_rows: List[Dict[str, Any]] = []
        if self.consolidated_wide_table and (grouped or cohort_ids or source_texts):
            wide_spec = TableSpec(
                name=self.wide_table_name,
                role="wide_analytical",
                parent_table="documents",
                primary_key=["source_id"],
                foreign_key_cols=["source_id"],
                foreign_ref_table="documents",
                foreign_ref_cols=["source_id"],
                indexed_cols=["source_id"],
                description="One-row-per-document analytical table across all cohort documents and extracted domain schemas.",
            )
            wide_rows = build_consolidated_wide_table(
                grouped_records=grouped,
                source_texts=source_texts,
                include_source_text=self.include_source_text,
                drop_empty_records=self.drop_empty_records,
                schemas=self.schemas,
                cohort_doc_ids=cohort_ids or None,
                expand_list_enums=self.expand_list_enums,
                wide_spec_out=wide_spec,
            )
            if wide_rows or not self.drop_empty_tables:
                table_specs[self.wide_table_name] = wide_spec
                _log_agg_checkpoint(
                    "Phase 4: Aggregation",
                    f"Built consolidated wide table '{self.wide_table_name}' with {len(wide_rows)} document row(s) "
                    f"and {len(wide_rows[0]) if wide_rows else 0} column(s).",
                    self.print_checkpoints,
                )

        all_data_tables: Dict[str, List[Dict[str, Any]]] = dict(relational_tables)
        if wide_rows or (self.consolidated_wide_table and not self.drop_empty_tables):
            all_data_tables[self.wide_table_name] = wide_rows

        if not all_data_tables:
            _log_agg_checkpoint(
                "Phase 4: Aggregation",
                "No non-empty records found to aggregate.",
                self.print_checkpoints,
            )
            return {"tables_created": 0, "table_names": [], "wide_rows": 0, "wide_columns": 0}

        # 4. Build self-documenting `schema_catalog` & `column_dictionary`
        catalog_rows, dict_rows = self._build_metadata_tables(all_data_tables, table_specs)

        if self.generate_csv:
            self._export_csvs(
                relational_tables=relational_tables,
                wide_rows=wide_rows,
                dict_rows=dict_rows,
                table_specs=table_specs,
            )

        if self.generate_parquet:
            self._export_parquets(
                relational_tables=relational_tables,
                wide_rows=wide_rows,
                table_specs=table_specs,
            )

        views_created: List[str] = []
        if self.generate_sqlite:
            views_created = self._export_sqlite(
                all_data_tables=all_data_tables,
                catalog_rows=catalog_rows,
                dict_rows=dict_rows,
                table_specs=table_specs,
            )

        return {
            "tables_created": len(all_data_tables),
            "table_names": list(all_data_tables.keys()),
            "relational_tables_count": len(relational_tables),
            "views_created": views_created,
            "data_dictionary_rows": len(dict_rows),
            "wide_rows": len(wide_rows),
            "wide_columns": len(wide_rows[0]) if wide_rows else 0,
        }

    def _export_csvs(
        self,
        relational_tables: Dict[str, List[Dict[str, Any]]],
        wide_rows: List[Dict[str, Any]],
        dict_rows: List[Dict[str, Any]],
        table_specs: Dict[str, TableSpec],
    ) -> None:
        """
        Writes `consolidated_wide.csv` and `data_dictionary.csv` at the root of `tables_dir`,
        and writes normalized relational CSVs cleanly inside `tables_dir/relational_csv/`.
        """
        wide_csv_name = f"{_sanitize_identifier(self.wide_table_name)}.csv"
        allowed_root_csvs: Set[str] = set()
        if wide_rows:
            allowed_root_csvs.add(wide_csv_name)
        if dict_rows:
            allowed_root_csvs.add("data_dictionary.csv")

        # Clean up any stale root CSVs from older runs
        for stale_root_csv in self.tables_dir.glob("*.csv"):
            if stale_root_csv.name not in allowed_root_csvs:
                try:
                    stale_root_csv.unlink()
                except Exception:
                    pass

        # Export normalized relational CSVs under `relational_csv/`
        self.relational_csv_dir.mkdir(parents=True, exist_ok=True)
        expected_rel_csvs = {
            f"{_sanitize_identifier(t_name)}.csv"
            for t_name, rows in relational_tables.items()
            if rows
        }
        for stale_rel_csv in self.relational_csv_dir.glob("*.csv"):
            if stale_rel_csv.name not in expected_rel_csvs:
                try:
                    stale_rel_csv.unlink()
                except Exception:
                    pass

        for t_name, rows in relational_tables.items():
            if not rows:
                continue
            safe_name = _sanitize_identifier(t_name)
            csv_path = self.relational_csv_dir / f"{safe_name}.csv"
            df = _build_typed_dataframe(rows, table_specs.get(t_name))
            df.to_csv(csv_path, index=False, encoding="utf-8")
            _log_agg_checkpoint(
                "Phase 4: CSV Export",
                f"Saved 'relational_csv/{csv_path.name}' ({len(df)} rows, {len(df.columns)} columns).",
                self.print_checkpoints,
            )

        # Export root `consolidated_wide.csv`
        if wide_rows:
            wide_csv_path = self.tables_dir / wide_csv_name
            df_wide = _build_typed_dataframe(wide_rows, table_specs.get(self.wide_table_name))
            df_wide.to_csv(wide_csv_path, index=False, encoding="utf-8")
            _log_agg_checkpoint(
                "Phase 4: CSV Export",
                f"Saved '{wide_csv_path.name}' ({len(df_wide)} rows, {len(df_wide.columns)} columns).",
                self.print_checkpoints,
            )

        # Export root `data_dictionary.csv`
        if dict_rows:
            dict_csv_path = self.tables_dir / "data_dictionary.csv"
            df_dict = pd.DataFrame(dict_rows)
            df_dict.to_csv(dict_csv_path, index=False, encoding="utf-8")
            _log_agg_checkpoint(
                "Phase 4: CSV Export",
                f"Saved 'data_dictionary.csv' ({len(df_dict)} documented columns across {len(relational_tables) + (1 if wide_rows else 0)} tables).",
                self.print_checkpoints,
            )

    def _export_parquets(
        self,
        relational_tables: Dict[str, List[Dict[str, Any]]],
        wide_rows: List[Dict[str, Any]],
        table_specs: Dict[str, TableSpec],
    ) -> None:
        """
        Exports `consolidated_wide.parquet` at root of `tables_dir` and normalized relational
        Parquet tables under `tables_dir/relational_parquet/` using true nullable Arrow/pandas dtypes.
        """
        if wide_rows:
            safe_wide = _sanitize_identifier(self.wide_table_name)
            pq_path = self.tables_dir / f"{safe_wide}.parquet"
            try:
                df_wide = _build_typed_dataframe(wide_rows, table_specs.get(self.wide_table_name))
                df_wide.to_parquet(pq_path, index=False)
                _log_agg_checkpoint(
                    "Phase 4: Parquet Export",
                    f"Saved '{pq_path.name}' ({len(df_wide)} rows, {len(df_wide.columns)} columns).",
                    self.print_checkpoints,
                )
            except Exception as e:
                logger.warning(f"Could not export Parquet file {pq_path}: {e}")

        if relational_tables:
            self.relational_parquet_dir.mkdir(parents=True, exist_ok=True)
            expected_rel_pqs = {
                f"{_sanitize_identifier(t_name)}.parquet"
                for t_name, rows in relational_tables.items()
                if rows
            }
            for stale_pq in self.relational_parquet_dir.glob("*.parquet"):
                if stale_pq.name not in expected_rel_pqs:
                    try:
                        stale_pq.unlink()
                    except Exception:
                        pass

            exported_rel_count = 0
            for t_name, rows in relational_tables.items():
                if not rows:
                    continue
                pq_rel_path = self.relational_parquet_dir / f"{_sanitize_identifier(t_name)}.parquet"
                try:
                    df_rel = _build_typed_dataframe(rows, table_specs.get(t_name))
                    df_rel.to_parquet(pq_rel_path, index=False)
                    exported_rel_count += 1
                except Exception as e:
                    logger.warning(f"Could not export relational Parquet {pq_rel_path}: {e}")

            if exported_rel_count > 0:
                _log_agg_checkpoint(
                    "Phase 4: Parquet Export",
                    f"Saved {exported_rel_count} typed relational Parquet table(s) under 'relational_parquet/'.",
                    self.print_checkpoints,
                )

    def _export_sqlite(
        self,
        all_data_tables: Dict[str, List[Dict[str, Any]]],
        catalog_rows: List[Dict[str, Any]],
        dict_rows: List[Dict[str, Any]],
        table_specs: Dict[str, TableSpec],
    ) -> List[str]:
        """
        Exports all normalized tables, `consolidated_wide`, `schema_catalog`, `column_dictionary`,
        and pre-built `v_<Schema>` summary views into `aggregated_data.db` with `PRIMARY KEY`,
        `FOREIGN KEY`, and automatic index definitions.
        """
        db_path = self.tables_dir / self.db_filename
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        views_created: List[str] = []

        role_priority = {
            "cohort_spine": 0,
            "entity_1_to_1": 1,
            "child_1_to_many": 2,
            "grandchild_1_to_many": 3,
            "wide_analytical": 4,
        }
        ordered_table_names = sorted(
            all_data_tables.keys(),
            key=lambda n: (
                role_priority.get(table_specs[n].role, 5) if n in table_specs else 5,
                n.count("__"),
                n,
            ),
        )
        sanitized_existing_tables = {_sanitize_identifier(n) for n in ordered_table_names if all_data_tables.get(n)}

        try:
            cursor.execute("PRAGMA foreign_keys = OFF;")

            # Drop any existing views and tables cleanly before rebuilding
            existing_views = [
                r[0] for r in cursor.execute("SELECT name FROM sqlite_master WHERE type='view'").fetchall()
            ]
            for v_name in existing_views:
                safe_v = v_name.replace('"', '""')
                cursor.execute(f'DROP VIEW IF EXISTS "{safe_v}"')

            existing_tbls = [
                r[0]
                for r in cursor.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            ]
            for e_tbl in reversed(existing_tbls):
                safe_t = e_tbl.replace('"', '""')
                cursor.execute(f'DROP TABLE IF EXISTS "{safe_t}"')

            for raw_table_name in ordered_table_names:
                rows = all_data_tables[raw_table_name]
                if not rows:
                    continue

                table_name = _sanitize_identifier(raw_table_name)
                tspec = table_specs.get(raw_table_name)
                columns = (
                    list(tspec.columns.keys())
                    if tspec and tspec.columns
                    else list(rows[0].keys())
                )

                col_defs: List[str] = []
                for col in columns:
                    cmeta = tspec.columns.get(col) if tspec else None
                    col_type = (
                        cmeta.sql_type
                        if cmeta
                        else infer_sqlite_type([r.get(col) for r in rows])
                    )
                    safe_col = col.replace('"', '""')
                    not_null_clause = " NOT NULL" if (tspec and col in tspec.primary_key) else ""
                    check_clause = (
                        f' CHECK ("{safe_col}" IN (0, 1) OR "{safe_col}" IS NULL)'
                        if (cmeta and cmeta.is_bool)
                        else ""
                    )
                    col_defs.append(f'"{safe_col}" {col_type}{not_null_clause}{check_clause}')

                table_constraints: List[str] = []
                if tspec and tspec.primary_key and all(pk in columns for pk in tspec.primary_key):
                    pk_quoted = ", ".join(f'"{pk.replace(chr(34), chr(34)*2)}"' for pk in tspec.primary_key)
                    table_constraints.append(f"PRIMARY KEY ({pk_quoted})")

                if (
                    tspec
                    and tspec.foreign_key_cols
                    and tspec.foreign_ref_table
                    and _sanitize_identifier(tspec.foreign_ref_table) in sanitized_existing_tables
                    and all(fk in columns for fk in tspec.foreign_key_cols)
                ):
                    fk_quoted = ", ".join(f'"{fk.replace(chr(34), chr(34)*2)}"' for fk in tspec.foreign_key_cols)
                    ref_tbl_safe = _sanitize_identifier(tspec.foreign_ref_table).replace('"', '""')
                    ref_cols_quoted = ", ".join(
                        f'"{rc.replace(chr(34), chr(34)*2)}"' for rc in tspec.foreign_ref_cols
                    )
                    table_constraints.append(
                        f'FOREIGN KEY ({fk_quoted}) REFERENCES "{ref_tbl_safe}" ({ref_cols_quoted})'
                    )

                all_defs_sql = ", ".join(col_defs + table_constraints)
                cursor.execute(f'CREATE TABLE "{table_name}" ({all_defs_sql})')

                placeholders = ", ".join(["?"] * len(columns))
                quoted_cols = ", ".join(f'"{c.replace(chr(34), chr(34)*2)}"' for c in columns)
                insert_stmt = f'INSERT INTO "{table_name}" ({quoted_cols}) VALUES ({placeholders})'

                values_to_insert: List[Tuple[Any, ...]] = []
                for r in rows:
                    row_tuple: List[Any] = []
                    for col in columns:
                        val = r.get(col)
                        if val is None or (isinstance(val, float) and pd.isna(val)):
                            row_tuple.append(None)
                        elif isinstance(val, bool):
                            row_tuple.append(int(val))
                        elif isinstance(val, Enum):
                            row_tuple.append(val.value)
                        elif isinstance(val, Decimal):
                            row_tuple.append(float(val))
                        elif isinstance(val, (list, dict)):
                            row_tuple.append(json.dumps(val, ensure_ascii=False))
                        else:
                            row_tuple.append(val)
                    values_to_insert.append(tuple(row_tuple))

                cursor.executemany(insert_stmt, values_to_insert)

                idx_candidates: List[str] = []
                if "source_id" in columns:
                    idx_candidates.append("source_id")
                if tspec:
                    for ic in tspec.indexed_cols:
                        if ic in columns and ic not in idx_candidates:
                            idx_candidates.append(ic)
                for ic in idx_candidates:
                    idx_name = _sanitize_identifier(f"idx_{table_name}_{ic}")
                    safe_ic = ic.replace('"', '""')
                    cursor.execute(
                        f'CREATE INDEX IF NOT EXISTS "{idx_name}" ON "{table_name}" ("{safe_ic}")'
                    )

            # Write `schema_catalog` and `column_dictionary` metadata tables into SQLite
            for meta_name, meta_rows, pk_cols in (
                ("schema_catalog", catalog_rows, ["table_name"]),
                ("column_dictionary", dict_rows, ["table_name", "column_name"]),
            ):
                if not meta_rows:
                    continue
                m_cols = list(meta_rows[0].keys())
                m_defs = []
                for mc in m_cols:
                    m_type = infer_sqlite_type([mr.get(mc) for mr in meta_rows])
                    safe_mc = mc.replace('"', '""')
                    m_defs.append(f'"{safe_mc}" {m_type}')
                pk_q = ", ".join(f'"{pk}"' for pk in pk_cols)
                m_defs.append(f"PRIMARY KEY ({pk_q})")
                cursor.execute(f'CREATE TABLE "{meta_name}" ({", ".join(m_defs)})')
                m_ph = ", ".join(["?"] * len(m_cols))
                m_qc = ", ".join(f'"{mc}"' for mc in m_cols)
                cursor.executemany(
                    f'INSERT INTO "{meta_name}" ({m_qc}) VALUES ({m_ph})',
                    [tuple(mr.get(mc) for mc in m_cols) for mr in meta_rows],
                )

            # Create pre-joined `v_<Schema>` convenience views for parent tables with 1:N child tables
            children_by_parent: Dict[str, List[str]] = defaultdict(list)
            for raw_tname in ordered_table_names:
                ts = table_specs.get(raw_tname)
                if ts and ts.role == "child_1_to_many" and all_data_tables.get(raw_tname):
                    if ts.parent_table in all_data_tables and all_data_tables.get(ts.parent_table):
                        children_by_parent[ts.parent_table].append(raw_tname)

            for parent_raw, child_raw_list in children_by_parent.items():
                parent_sql_name = _sanitize_identifier(parent_raw).replace('"', '""')
                view_name = _sanitize_identifier(f"v_{parent_raw}").replace('"', '""')
                p_spec = table_specs.get(parent_raw)
                parent_cols = set(p_spec.columns.keys()) if p_spec else set()

                subquery_exprs: List[str] = []
                for c_raw in child_raw_list:
                    c_spec = table_specs.get(c_raw)
                    if not c_spec:
                        continue
                    c_sql_name = _sanitize_identifier(c_raw).replace('"', '""')
                    non_pk_cols = [
                        cn for cn in c_spec.columns.keys()
                        if cn not in c_spec.primary_key and not cn.endswith("__count")
                    ]
                    if not non_pk_cols:
                        continue
                    summary_src_col = non_pk_cols[0].replace('"', '""')
                    rel_suffix = c_raw[len(parent_raw) + 2:] if c_raw.startswith(parent_raw + "__") else c_raw
                    alias_col = f"{rel_suffix}__items"
                    if alias_col in parent_cols:
                        alias_col = f"{rel_suffix}__joined"
                    safe_alias = alias_col.replace('"', '""')
                    subquery_exprs.append(
                        f'(SELECT GROUP_CONCAT(CAST(c."{summary_src_col}" AS TEXT), \'; \') '
                        f'FROM "{c_sql_name}" c '
                        f'WHERE c."source_id" = p."source_id" AND c."{summary_src_col}" IS NOT NULL) '
                        f'AS "{safe_alias}"'
                    )

                if subquery_exprs:
                    select_clause = "p.*, " + ", ".join(subquery_exprs)
                    cursor.execute(f'CREATE VIEW "{view_name}" AS SELECT {select_clause} FROM "{parent_sql_name}" p')
                    views_created.append(view_name)

            cursor.execute("PRAGMA foreign_keys = ON;")
            conn.commit()
            _log_agg_checkpoint(
                "Phase 4: SQLite Export",
                f"Saved relational & wide SQLite database to '{db_path}' "
                f"({len(all_data_tables)} data tables, 2 dictionary tables, {len(views_created)} SQL view(s)).",
                self.print_checkpoints,
            )
            return views_created
        except Exception as e:
            logger.error(f"SQLite export failed: {e}")
            conn.rollback()
            raise
        finally:
            conn.close()
