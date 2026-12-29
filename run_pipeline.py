#!/usr/bin/env python3
"""
SemanticPrism Master Pipeline Execution Script
This script sequentially executes Stages 1 through 5 of the SemanticPrism pipeline.
It utilizes subprocesses to ensure memory and VRAM are cleanly garbage collected
between each intensive LLM and mathematical operation, writes an ontology build report
after Stage 4 (`outputs/SemanticPrism_OntologyBuild.txt`), and writes a final end-to-end
pipeline summary report to `outputs/pipeline_summary.txt` and `outputs/pipeline_summary.json`.
"""

from __future__ import annotations

import argparse
import ast
import csv
from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

STAGES: List[Tuple[int, str, str, bool]] = [
    (1, "stages/run_stage_1_extraction.py", "Stage 1: Relational Extraction (Theme Discovery & SVO Parsing)", True),
    (2, "stages/run_stage_2_refinement.py", "Stage 2: Hypernym Lifting (Vector Clustering & Canonicalization)", True),
    (3, "stages/run_stage_3_topology.py", "Stage 3: Community Partitioning (Hub Decoupling & Tiering)", True),
    (4, "stages/run_stage_4_synthesis.py", "Stage 4: Schema Synthesis (AST-Verified Pydantic Compilation)", True),
    (5, "stages/run_stage_5_mapping.py", "Stage 5: Tabular Projection (Schema-Guided Extraction & Export)", True),
]


def _load_json_safe(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _extract_ast_classes(py_path: Path) -> Tuple[List[str], List[str]]:
    """Returns (basemodel_names, enum_names) parsed from a Python schema file."""
    basemodels: List[str] = []
    enums: List[str] = []
    if not py_path.exists():
        return basemodels, enums
    try:
        source = py_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                base_names = []
                for b in node.bases:
                    if isinstance(b, ast.Name):
                        base_names.append(b.id)
                    elif isinstance(b, ast.Attribute):
                        base_names.append(b.attr)
                if "BaseModel" in base_names:
                    basemodels.append(node.name)
                elif any("Enum" in bn for bn in base_names):
                    enums.append(node.name)
    except Exception:
        pass
    return basemodels, enums


def _format_stage_model_line(meta: Dict[str, Any], default_model: str, extra_info: str = "") -> str:
    """Formats a human-readable model status line, highlighting fallback usage if any."""
    active = meta.get("active_model") or default_model
    configured = meta.get("configured_model") or default_model
    quant = meta.get("quantization") or meta.get("quantization_or_dtype") or "default"
    fallback_used = bool(meta.get("fallback_used", False))
    fallback_reason = meta.get("fallback_reason")
    suffix = f" ({extra_info})" if extra_info else ""
    if fallback_used:
        reason_str = f" — Reason: {fallback_reason}" if fallback_reason else ""
        return (
            f"{active} [quantization: {quant}]{suffix} "
            f"⚠️ FALLBACK USED (configured primary: '{configured}'{reason_str})"
        )
    return f"{active} [quantization: {quant}]{suffix}"


def generate_pipeline_summary(
    outputs_dir: Path = Path("outputs"),
    total_duration: Optional[float] = None,
    write_files: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    """
    Collects key metrics, model provenance, and artifacts across Stages 1–5 and writes:
      - outputs/pipeline_summary.txt
      - outputs/pipeline_summary.json
    """
    outputs_dir.mkdir(parents=True, exist_ok=True)

    try:
        from model_config import CODER_MODEL, EMBEDDING_MODEL, MODEL_NAME
    except Exception:
        MODEL_NAME = "Qwen/Qwen3.6-27B"
        EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
        CODER_MODEL = "Qwen/Qwen2.5-Coder-32B-Instruct"

    # =========================================================================
    # MODEL EXECUTION METADATA ACROSS STAGES
    # =========================================================================
    s1_model_meta = _load_json_safe(outputs_dir / "01_extraction" / "model_execution_metadata.json") or {
        "stage": "Stage 1: Triplet Extraction & Theme Discovery",
        "configured_model": MODEL_NAME,
        "active_model": MODEL_NAME,
        "quantization": "bfloat16 (default)",
        "fallback_used": False,
        "fallback_reason": None,
    }
    s2_model_meta = _load_json_safe(outputs_dir / "02_refinement" / "model_execution_metadata.json") or {
        "stage": "Stage 2: Vector Clustering & Taxonomic Lifting",
        "configured_model": MODEL_NAME,
        "active_model": MODEL_NAME,
        "embedding_model": EMBEDDING_MODEL,
        "quantization": "bfloat16 (default)",
        "fallback_used": False,
        "fallback_reason": None,
    }
    s3_model_meta = {
        "stage": "Stage 3: Topology Graphing & Structural Clustering",
        "configured_model": "NetworkX / Leiden (Deterministic Graph Topology — No LLM)",
        "active_model": "NetworkX / Leiden (Deterministic Graph Topology — No LLM)",
        "quantization": "N/A",
        "fallback_used": False,
        "fallback_reason": None,
    }
    s4_model_meta = _load_json_safe(outputs_dir / "04_synthesis" / "logs" / "model_execution_metadata.json") or {
        "stage": "Stage 4: Pydantic Schema Synthesis",
        "configured_model": CODER_MODEL,
        "active_model": CODER_MODEL,
        "quantization": "bfloat16 (default)",
        "fallback_used": False,
        "fallback_reason": None,
        "fallback_history": [],
    }
    s5_model_meta = _load_json_safe(outputs_dir / "05_extraction" / "model_execution_metadata.json") or {
        "stage": "Stage 5: Schema-Driven Extraction & Aggregation",
        "configured_model": MODEL_NAME,
        "active_model": MODEL_NAME,
        "quantization": "bfloat16 (default)",
        "fallback_used": False,
        "fallback_reason": None,
        "fallback_history": [],
    }

    # =========================================================================
    # STAGE 1 METRICS
    # =========================================================================
    s1_dir = outputs_dir / "01_extraction"
    all_themes = _load_json_safe(s1_dir / "all_themes.json") or []
    master_themes_data = _load_json_safe(s1_dir / "master_themes.json") or {}
    original_triplets = _load_json_safe(s1_dir / "original_triplets.json") or []

    # Count ingested documents across triplet_counts.csv, themes/, triples/, and JSON records
    doc_ids = set()
    triplet_counts_csv = s1_dir / "triplet_counts.csv"
    if triplet_counts_csv.exists():
        try:
            with open(triplet_counts_csv, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get("document_name"):
                        doc_ids.add(row["document_name"])
        except Exception:
            pass
    for t in original_triplets:
        if isinstance(t, dict) and t.get("source_document"):
            doc_ids.add(str(t["source_document"]))
    if (s1_dir / "themes").exists():
        for tf in (s1_dir / "themes").glob("*_themes.json"):
            doc_ids.add(tf.stem[: -len("_themes")])

    docs_ingested_count = len(doc_ids)
    themes_identified_count = len(all_themes) if isinstance(all_themes, list) else 0
    master_themes_list: List[str] = (
        master_themes_data.get("master_themes", [])
        if isinstance(master_themes_data, dict)
        else []
    )
    master_domain: str = (
        str(master_themes_data.get("master_domain", "")).strip()
        if isinstance(master_themes_data, dict)
        else ""
    )
    triples_extracted_count = len(original_triplets) if isinstance(original_triplets, list) else 0

    # =========================================================================
    # STAGE 2 METRICS
    # =========================================================================
    s2_dir = outputs_dir / "02_refinement"
    subj_tax_map = _load_json_safe(s2_dir / "subject_taxonomic_map.json") or {}
    pred_tax_map = _load_json_safe(s2_dir / "predicate_taxonomic_map.json") or {}
    obj_tax_map = _load_json_safe(s2_dir / "object_taxonomic_map.json") or {}
    refined_triplets = _load_json_safe(s2_dir / "refined_triplets.json") or []

    subjects_lifted_count = len(subj_tax_map) if isinstance(subj_tax_map, dict) else 0
    subjects_unique_hypernyms = len(set(subj_tax_map.values())) if isinstance(subj_tax_map, dict) else 0
    predicates_lifted_count = len(pred_tax_map) if isinstance(pred_tax_map, dict) else 0
    predicates_unique_hypernyms = len(set(pred_tax_map.values())) if isinstance(pred_tax_map, dict) else 0
    objects_lifted_count = len(obj_tax_map) if isinstance(obj_tax_map, dict) else 0
    objects_unique_hypernyms = len(set(obj_tax_map.values())) if isinstance(obj_tax_map, dict) else 0

    # =========================================================================
    # STAGE 3 METRICS
    # =========================================================================
    s3_dir = outputs_dir / "03_topology"
    raw_diag = _load_json_safe(s3_dir / "01_raw_graph_evaluation" / "raw_graph_diagnostics.json") or {}
    hubs_reg = _load_json_safe(s3_dir / "01_raw_graph_evaluation" / "global_hubs_registry.json") or {}
    core_diag = _load_json_safe(s3_dir / "02_core_separation" / "core_graph_diagnostics.json") or {}
    comm_diag = _load_json_safe(s3_dir / "03_results" / "community_path_diagnostics.json") or {}
    baseline_parts = _load_json_safe(s3_dir / "03_results" / "topology_partitions_baseline.json") or {}
    final_parts = _load_json_safe(s3_dir / "03_results" / "topology_partitions.json") or {}
    agglom_report = _load_json_safe(s3_dir / "03_results" / "community_agglomeration_report.json") or {}

    raw_scale = raw_diag.get("graph_scale", {})
    raw_nodes = raw_scale.get("num_nodes", 0)
    raw_dir_edges = raw_scale.get("num_directed_edges", 0)
    raw_undir_edges = raw_scale.get("num_undirected_edges", 0)
    raw_density = raw_scale.get("density", 0.0)
    raw_total_graph_size = raw_nodes + raw_dir_edges
    global_hubs_removed = hubs_reg.get("total_global_hubs_removed", len(final_parts.get("global_hubs", [])))

    core_scale = core_diag.get("graph_scale", {})
    final_sub_nodes = core_scale.get("num_nodes", comm_diag.get("total_partitioned_nodes", 0))
    final_sub_edges = core_scale.get("num_edges", 0)
    dense_cluster_nodes = core_scale.get("cluster_subgraph_nodes", comm_diag.get("dense_core_nodes", 0))
    dense_cluster_edges = core_scale.get("cluster_subgraph_edges", 0)

    final_clusters_count = comm_diag.get(
        "total_communities",
        len(final_parts.get("communities", [])) if isinstance(final_parts, dict) else 0,
    )
    if isinstance(baseline_parts, dict) and "communities" in baseline_parts:
        initial_clusters_count = len(baseline_parts["communities"])
    else:
        total_merges = agglom_report.get("total_merges", 0) if isinstance(agglom_report, dict) else 0
        initial_clusters_count = final_clusters_count + total_merges

    # =========================================================================
    # STAGE 4 METRICS
    # =========================================================================
    s4_comm_dir = outputs_dir / "04_synthesis" / "schemas" / "community"
    schema_files: List[Path] = []
    if s4_comm_dir.exists():
        schema_files = sorted([
            p for p in s4_comm_dir.glob("*.py")
            if p.name not in ("__init__.py", "master_ontology.py", "comprehensive_ontology.py")
        ])

    schema_names = [p.name for p in schema_files]

    # Collect BaseModel and Enum classes across individual schema modules and consolidated ontology
    per_schema_basemodels: List[str] = []
    per_schema_enums: List[str] = []
    seen_bm = set()
    seen_en = set()
    for pf in schema_files:
        bms, ens = _extract_ast_classes(pf)
        for bm in bms:
            if bm not in seen_bm:
                seen_bm.add(bm)
                per_schema_basemodels.append(bm)
        for en in ens:
            if en not in seen_en:
                seen_en.add(en)
                per_schema_enums.append(en)

    master_ontology_path = outputs_dir / "04_synthesis" / "schemas" / "master_ontology.py"
    if not master_ontology_path.exists():
        master_ontology_path = s4_comm_dir / "master_ontology.py"
    consolidated_basemodels, consolidated_enums = _extract_ast_classes(master_ontology_path)
    final_basemodels = consolidated_basemodels if consolidated_basemodels else per_schema_basemodels
    final_enums = consolidated_enums if consolidated_enums else per_schema_enums

    # =========================================================================
    # STAGE 5 METRICS
    # =========================================================================
    s5_dir = outputs_dir / "05_extraction"
    s5_extracts_dir = s5_dir / "extracts"
    s5_tables_dir = s5_dir / "aggregated_tables"

    s5_docs_processed = 0
    s5_total_extractions = 0
    s5_populated_extractions = 0
    s5_state_db = s5_dir / "extraction_state.db"
    loaded_from_s5_db = False
    if s5_state_db.exists():
        try:
            import sqlite3 as _sqlite3
            with _sqlite3.connect(f"file:{s5_state_db}?mode=ro", uri=True, timeout=5.0) as _conn:
                row = _conn.execute(
                    "SELECT COUNT(DISTINCT doc_id), COUNT(*), COALESCE(SUM(is_populated), 0) FROM completed_doc_schemas"
                ).fetchone()
                if row and int(row[1] or 0) > 0:
                    s5_docs_processed = int(row[0] or 0)
                    s5_total_extractions = int(row[1] or 0)
                    s5_populated_extractions = int(row[2] or 0)
                    loaded_from_s5_db = True
        except Exception:
            loaded_from_s5_db = False

    if not loaded_from_s5_db and s5_extracts_dir.exists():
        doc_dirs = [d for d in s5_extracts_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
        s5_docs_processed = len(doc_dirs)
        extract_jsons = [
            f for f in s5_extracts_dir.rglob("*.json")
            if not f.name.startswith(".") and "chunks" not in f.parts
        ]
        s5_total_extractions = len(extract_jsons)
        for jf in extract_jsons:
            data = _load_json_safe(jf)
            if data and (
                (isinstance(data, dict) and any(v is not None and v != [] and v != {} and v != "" for v in data.values()))
                or (isinstance(data, list) and len(data) > 0)
            ):
                s5_populated_extractions += 1

    s5_csv_tables: List[str] = []
    s5_rel_parquet_tables: List[str] = []
    s5_data_dict_exists = False
    s5_wide_csv_exists = False
    s5_wide_parquet_exists = False
    s5_sqlite_exists = False
    s5_wide_rows = 0
    s5_wide_cols = 0
    if s5_tables_dir.exists():
        rel_csv_dir = s5_tables_dir / "relational_csv"
        rel_pq_dir = s5_tables_dir / "relational_parquet"
        if rel_csv_dir.is_dir():
            s5_csv_tables = [f.name for f in sorted(rel_csv_dir.glob("*.csv"))]
        if rel_pq_dir.is_dir():
            s5_rel_parquet_tables = [f.name for f in sorted(rel_pq_dir.glob("*.parquet"))]

        for csv_f in sorted(s5_tables_dir.glob("*.csv")):
            if csv_f.name == "consolidated_wide.csv":
                s5_wide_csv_exists = True
                try:
                    with open(csv_f, "r", encoding="utf-8") as f:
                        reader = csv.reader(f)
                        header = next(reader, None)
                        if header:
                            s5_wide_cols = len(header)
                            s5_wide_rows = sum(1 for _ in reader)
                except Exception:
                    pass
            elif csv_f.name == "data_dictionary.csv":
                s5_data_dict_exists = True
            elif not rel_csv_dir.is_dir():
                # Fallback for legacy flat-directory outputs
                s5_csv_tables.append(csv_f.name)
        s5_wide_parquet_exists = (s5_tables_dir / "consolidated_wide.parquet").exists()
        s5_sqlite_exists = (s5_tables_dir / "aggregated_data.db").exists()

    # =========================================================================
    # BUILD HUMAN-READABLE & JSON SUMMARY
    # =========================================================================
    s1_triple_model = s1_model_meta.get("triple_model")
    s1_active_main = s1_model_meta.get("active_model", MODEL_NAME)
    s1_extra_parts: List[str] = []
    if s1_triple_model and s1_triple_model != s1_active_main:
        s1_extra_parts.append(f"Phase 3 Triple Model: {s1_triple_model}")
    if s1_model_meta.get("triple_discovery_sampled_docs"):
        s1_extra_parts.append(f"Stratified Triple Docs: {s1_model_meta['triple_discovery_sampled_docs']}")
    s1_model_line = _format_stage_model_line(
        s1_model_meta,
        MODEL_NAME,
        extra_info="; ".join(s1_extra_parts) if s1_extra_parts else None,
    )
    s2_embed = s2_model_meta.get("embedding_model") or EMBEDDING_MODEL
    s2_model_line = _format_stage_model_line(
        s2_model_meta, MODEL_NAME, extra_info=f"Embedding Model: {s2_embed}"
    )
    s3_model_line = "NetworkX / Leiden (Deterministic Graph Topology — No LLM)"
    s4_model_line = _format_stage_model_line(s4_model_meta, CODER_MODEL)
    s5_model_line = _format_stage_model_line(s5_model_meta, MODEL_NAME)

    summary_data: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "total_execution_seconds": round(total_duration, 2) if total_duration is not None else None,
        "models_used": {
            "stage_1_extraction": s1_model_meta,
            "stage_2_refinement": s2_model_meta,
            "stage_3_topology": s3_model_meta,
            "stage_4_synthesis": s4_model_meta,
            "stage_5_mapping": s5_model_meta,
        },
        "stage_1_extraction": {
            "model_used": s1_model_meta.get("active_model", MODEL_NAME),
            "triple_model_used": s1_model_meta.get("triple_model") or s1_model_meta.get("active_model", MODEL_NAME),
            "configured_model": s1_model_meta.get("configured_model", MODEL_NAME),
            "quantization": s1_model_meta.get("quantization", "bfloat16 (default)"),
            "fallback_used": bool(s1_model_meta.get("fallback_used", False)),
            "fallback_reason": s1_model_meta.get("fallback_reason"),
            "documents_ingested": docs_ingested_count,
            "triple_discovery_sampled_docs": s1_model_meta.get("triple_discovery_sampled_docs"),
            "themes_identified": themes_identified_count,
            "master_themes_consolidated_count": len(master_themes_list),
            "master_themes_consolidated": master_themes_list,
            "master_theme_domain": master_domain,
            "triples_extracted": triples_extracted_count,
        },
        "stage_2_refinement": {
            "model_used": s2_model_meta.get("active_model", MODEL_NAME),
            "configured_model": s2_model_meta.get("configured_model", MODEL_NAME),
            "embedding_model_used": s2_embed,
            "quantization": s2_model_meta.get("quantization", "bfloat16 (default)"),
            "fallback_used": bool(s2_model_meta.get("fallback_used", False)),
            "fallback_reason": s2_model_meta.get("fallback_reason"),
            "subjects_hypernym_lifted": subjects_lifted_count,
            "subjects_unique_hypernyms": subjects_unique_hypernyms,
            "predicates_hypernym_lifted": predicates_lifted_count,
            "predicates_unique_hypernyms": predicates_unique_hypernyms,
            "objects_hypernym_lifted": objects_lifted_count,
            "objects_unique_hypernyms": objects_unique_hypernyms,
            "refined_triplets_total": len(refined_triplets) if isinstance(refined_triplets, list) else 0,
        },
        "stage_3_topology": {
            "model_used": s3_model_line,
            "raw_graph": {
                "total_nodes": raw_nodes,
                "total_directed_edges": raw_dir_edges,
                "total_undirected_edges": raw_undir_edges,
                "total_graph_size": raw_total_graph_size,
                "density": raw_density,
                "global_hubs_removed": global_hubs_removed,
            },
            "final_subgraph": {
                "core_nodes": final_sub_nodes,
                "core_edges": final_sub_edges,
                "dense_clustering_nodes": dense_cluster_nodes,
                "dense_clustering_edges": dense_cluster_edges,
                "clusters_identified_pre_merge": initial_clusters_count,
                "final_clusters_after_merging": final_clusters_count,
            },
        },
        "stage_4_synthesis": {
            "model_used": s4_model_meta.get("active_model", CODER_MODEL),
            "configured_model": s4_model_meta.get("configured_model", CODER_MODEL),
            "quantization": s4_model_meta.get("quantization", "bfloat16 (default)"),
            "fallback_used": bool(s4_model_meta.get("fallback_used", False)),
            "fallback_reason": s4_model_meta.get("fallback_reason"),
            "fallback_history": s4_model_meta.get("fallback_history", []),
            "final_schemas_count": len(schema_names),
            "final_schemas": schema_names,
            "final_basemodels_count": len(final_basemodels),
            "final_basemodels": final_basemodels,
            "consolidated_enums_count": len(final_enums),
            "consolidated_enums": final_enums,
        },
        "stage_5_mapping": {
            "model_used": s5_model_meta.get("active_model", MODEL_NAME),
            "configured_model": s5_model_meta.get("configured_model", MODEL_NAME),
            "quantization": s5_model_meta.get("quantization", "bfloat16 (default)"),
            "fallback_used": bool(s5_model_meta.get("fallback_used", False)),
            "fallback_reason": s5_model_meta.get("fallback_reason"),
            "fallback_history": s5_model_meta.get("fallback_history", []),
            "documents_processed": s5_docs_processed,
            "total_schema_extractions": s5_total_extractions,
            "populated_schema_extractions": s5_populated_extractions,
            "relational_csv_tables_count": len(s5_csv_tables),
            "relational_csv_tables": s5_csv_tables,
            "relational_parquet_tables_count": len(s5_rel_parquet_tables),
            "data_dictionary_csv": s5_data_dict_exists,
            "consolidated_wide_csv": s5_wide_csv_exists,
            "consolidated_wide_parquet": s5_wide_parquet_exists,
            "consolidated_wide_rows": s5_wide_rows,
            "consolidated_wide_columns": s5_wide_cols,
            "sqlite_database": s5_sqlite_exists,
        },
    }

    # Shared Stage 1–4 summary lines (used by both SemanticPrism_OntologyBuild.txt and pipeline_summary.txt)
    core_stage_lines: List[str] = []

    # Stage 1
    core_stage_lines.append("Stage 1: Relational Extraction")
    core_stage_lines.append(f"  - Model Used: {s1_model_line}")
    core_stage_lines.append(f"  - {docs_ingested_count} documents ingested")
    core_stage_lines.append(f"  - {themes_identified_count} themes identified")
    core_stage_lines.append(f"  - {len(master_themes_list)} master themes consolidated:")
    if master_themes_list:
        for idx, mt in enumerate(master_themes_list, start=1):
            core_stage_lines.append(f"      {idx}. {mt}")
    else:
        core_stage_lines.append("      (none)")
    core_stage_lines.append(f"  - 1 master theme (domain): {master_domain or '(not available)'}")
    core_stage_lines.append(f"  - {triples_extracted_count} triples extracted")
    core_stage_lines.append("")

    # Stage 2
    core_stage_lines.append("Stage 2: Hypernym Lifting")
    core_stage_lines.append(f"  - Model Used: {s2_model_line}")
    core_stage_lines.append(
        f"  - {subjects_lifted_count} Subjects hypernym lifted "
        f"(-> {subjects_unique_hypernyms} canonical concepts)"
    )
    if predicates_lifted_count > 0:
        core_stage_lines.append(
            f"  - {predicates_lifted_count} Predicates hypernym lifted "
            f"(-> {predicates_unique_hypernyms} canonical relations)"
        )
    core_stage_lines.append(
        f"  - {objects_lifted_count} Objects hypernym lifted "
        f"(-> {objects_unique_hypernyms} canonical concepts)"
    )
    core_stage_lines.append("")

    # Stage 3
    core_stage_lines.append("Stage 3: Community Partitioning")
    core_stage_lines.append(f"  - Engine Used: {s3_model_line}")
    core_stage_lines.append("  Original raw graph details:")
    core_stage_lines.append(f"    - {raw_nodes} total nodes, {raw_dir_edges} total edges ({raw_undir_edges} undirected)")
    core_stage_lines.append(
        f"    - Total Graph size: {raw_total_graph_size} (nodes + edges) | "
        f"Density: {raw_density} | Global hubs separated: {global_hubs_removed}"
    )
    core_stage_lines.append("  Final subgraph details:")
    core_stage_lines.append(
        f"    - {final_sub_nodes} core nodes, {final_sub_edges} core edges "
        f"(dense clustering core: {dense_cluster_nodes} nodes, {dense_cluster_edges} edges)"
    )
    core_stage_lines.append(f"    - {initial_clusters_count} clusters identified")
    core_stage_lines.append(f"    - {final_clusters_count} final clusters after merging")
    core_stage_lines.append("")

    # Stage 4
    core_stage_lines.append("Stage 4: Schema Synthesis")
    core_stage_lines.append(f"  - Model Used: {s4_model_line}")
    core_stage_lines.append(f"  - {len(schema_names)} final schemas created:")
    if schema_names:
        for s_name in schema_names:
            core_stage_lines.append(f"      * {s_name}")
    else:
        core_stage_lines.append("      (none)")
    core_stage_lines.append(f"  - {len(final_basemodels)} final BaseModels created:")
    if final_basemodels:
        for bm_name in final_basemodels:
            core_stage_lines.append(f"      * {bm_name}")
    else:
        core_stage_lines.append("      (none)")
    core_stage_lines.append("")

    lines: List[str] = [
        "=" * 70,
        "SEMANTIC PRISM — END-TO-END PIPELINE EXECUTION SUMMARY",
        "=" * 70,
    ]
    if total_duration is not None:
        lines.append(f"Total Execution Time: {total_duration:.2f} seconds")
    lines.append(f"Generated At: {summary_data['generated_at']}")
    lines.append("")

    # Models Used Section
    lines.append("Models Used Across Pipeline:")
    lines.append(f"  - Stage 1 (Relational Extraction):  {s1_model_line}")
    lines.append(f"  - Stage 2 (Hypernym Lifting):       {s2_model_line}")
    lines.append(f"  - Stage 3 (Community Partitioning): {s3_model_line}")
    lines.append(f"  - Stage 4 (Schema Synthesis):       {s4_model_line}")
    lines.append(f"  - Stage 5 (Tabular Projection):     {s5_model_line}")
    lines.append("")

    lines.extend(core_stage_lines)

    # Stage 5
    lines.append("Stage 5: Tabular Projection")
    lines.append(f"  - Model Used: {s5_model_line}")
    lines.append(f"  - {s5_docs_processed} documents processed")
    lines.append(
        f"  - {s5_populated_extractions}/{s5_total_extractions} populated (document, schema) extraction files"
    )
    lines.append(
        f"  - {len(s5_csv_tables)} relational CSV tables generated "
        f"(Parquet tables: {len(s5_rel_parquet_tables)}, Data Dictionary: {s5_data_dict_exists})"
    )
    lines.append(
        f"  - Consolidated wide table: {s5_wide_rows} rows x {s5_wide_cols} columns "
        f"(CSV: {s5_wide_csv_exists}, Parquet: {s5_wide_parquet_exists}, SQLite DB: {s5_sqlite_exists})"
    )
    lines.append("=" * 70)

    report_text = "\n".join(lines) + "\n"

    if write_files:
        txt_path = outputs_dir / "pipeline_summary.txt"
        json_path = outputs_dir / "pipeline_summary.json"
        txt_path.write_text(report_text, encoding="utf-8")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary_data, f, indent=2)

    return report_text, summary_data


def generate_ontology_build_summary(
    outputs_dir: Path = Path("outputs"),
    total_duration: Optional[float] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Collects key metrics, model provenance, and artifacts across Stages 1–4 (prior to Stage 5)
    and writes `outputs/SemanticPrism_OntologyBuild.txt` with all summary outputs up to Stage 4.
    """
    outputs_dir.mkdir(parents=True, exist_ok=True)
    full_report_text, summary_data = generate_pipeline_summary(
        outputs_dir=outputs_dir,
        total_duration=total_duration,
        write_files=False,
    )

    try:
        from model_config import CODER_MODEL, EMBEDDING_MODEL, MODEL_NAME
    except Exception:
        MODEL_NAME = "Qwen/Qwen3.6-27B"
        EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
        CODER_MODEL = "Qwen/Qwen2.5-Coder-32B-Instruct"

    models_used = summary_data.get("models_used", {})
    s1_meta = models_used.get("stage_1_extraction", {})
    s2_meta = models_used.get("stage_2_refinement", {})
    s4_meta = models_used.get("stage_4_synthesis", {})

    s1_model_line = _format_stage_model_line(s1_meta, MODEL_NAME)
    s2_embed = s2_meta.get("embedding_model") or EMBEDDING_MODEL
    s2_model_line = _format_stage_model_line(
        s2_meta, MODEL_NAME, extra_info=f"Embedding Model: {s2_embed}"
    )
    s3_model_line = "NetworkX / Leiden (Deterministic Graph Topology — No LLM)"
    s4_model_line = _format_stage_model_line(s4_meta, CODER_MODEL)

    # Extract the exact Stage 1–4 body block from full_report_text (from "Stage 1:" up to "Stage 5:")
    marker_start = "Stage 1: Relational Extraction"
    marker_end = "\nStage 5: Tabular Projection"
    start_idx = full_report_text.find(marker_start)
    end_idx = full_report_text.find(marker_end)
    if start_idx != -1 and end_idx != -1:
        stages_1_to_4_body = full_report_text[start_idx:end_idx].rstrip()
    else:
        stages_1_to_4_body = full_report_text.rstrip()

    ont_lines: List[str] = [
        "=" * 70,
        "SEMANTIC PRISM — ONTOLOGY BUILD SUMMARY (STAGES 1–4)",
        "=" * 70,
    ]
    if total_duration is not None:
        ont_lines.append(f"Total Ontology Build Time: {total_duration:.2f} seconds")
    ont_lines.append(f"Generated At: {summary_data['generated_at']}")
    ont_lines.append("")
    ont_lines.append("Models Used Across Ontology Build:")
    ont_lines.append(f"  - Stage 1 (Relational Extraction):  {s1_model_line}")
    ont_lines.append(f"  - Stage 2 (Hypernym Lifting):       {s2_model_line}")
    ont_lines.append(f"  - Stage 3 (Community Partitioning): {s3_model_line}")
    ont_lines.append(f"  - Stage 4 (Schema Synthesis):       {s4_model_line}")
    ont_lines.append("")
    ont_lines.append(stages_1_to_4_body)
    ont_lines.append("=" * 70)

    ontology_report_text = "\n".join(ont_lines) + "\n"
    ont_path = outputs_dir / "SemanticPrism_OntologyBuild.txt"
    ont_path.write_text(ontology_report_text, encoding="utf-8")

    ontology_summary_data = {
        k: v for k, v in summary_data.items() if k != "stage_5_mapping"
    }
    if "models_used" in ontology_summary_data and isinstance(ontology_summary_data["models_used"], dict):
        ontology_summary_data["models_used"] = {
            k: v for k, v in ontology_summary_data["models_used"].items() if k != "stage_5_mapping"
        }

    return ontology_report_text, ontology_summary_data


def run_stage(
    stage_num: int,
    script_name: str,
    stage_desc: str,
    extra_args: List[str] | None = None,
) -> None:
    print("\n" + "=" * 60, flush=True)
    print(f"🚀 INITIATING {stage_desc.upper()}", flush=True)
    print("=" * 60, flush=True)

    start_time = time.time()
    script_path = REPO_ROOT / script_name
    cmd = [sys.executable, "-u", str(script_path)]
    if extra_args:
        cmd.extend(extra_args)

    log_dir = REPO_ROOT / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stage_log_path = log_dir / f"stage_{stage_num:02d}_console.log"

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["SEMANTIC_PRISM_ORCHESTRATOR"] = "1"
    try:
        from model_config import HF_TOKEN
        if HF_TOKEN and HF_TOKEN.strip():
            env["HF_TOKEN"] = HF_TOKEN.strip()
            env["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN.strip()
    except Exception:
        pass
    recent_lines: deque[str] = deque(maxlen=40)

    try:
        with open(stage_log_path, "w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                log_file.write(line)
                log_file.flush()
                recent_lines.append(line.rstrip("\n"))
            return_code = proc.wait()
            if return_code != 0:
                raise subprocess.CalledProcessError(return_code, cmd)
    except subprocess.CalledProcessError as err:
        rc = err.returncode
        sig_hint = ""
        if rc < 0:
            import signal as _signal
            sig_num = -rc
            try:
                sig_name = _signal.Signals(sig_num).name
            except Exception:
                sig_name = f"SIG{sig_num}"
            oom_note = " — killed by OS kernel, typically Out-Of-Memory (OOM)" if sig_num == 9 else ""
            sig_hint = f" [{sig_name}{oom_note}]"
        elif rc == 137:
            sig_hint = " [SIGKILL (128+9) — killed by OS kernel, typically Out-Of-Memory (OOM)]"

        if recent_lines:
            print("\n--- Last output lines from stage ---", flush=True)
            for rl in recent_lines:
                print(f"  {rl}", flush=True)
        print(f"\n❌ CRITICAL ERROR in {script_name} (exit code {rc}{sig_hint})!", flush=True)
        print(f"Full stage console log saved to: {stage_log_path}", flush=True)
        print(f"Pipeline halted at {stage_desc}.", flush=True)
        sys.exit(1)

    duration = time.time() - start_time
    print(f"\n✅ {stage_desc} completed in {duration:.2f} seconds.", flush=True)


def clear_embedding_model_cache(outputs_dir: Path = Path("outputs")) -> List[Path]:
    """
    Clears cached embedding matrices (.npy) and vocab metadata (_meta.json) in
    `outputs/02_refinement/cache/` for the active `EMBEDDING_MODEL` when
    `CLEAR_CACHE` in `model_config.py` is enabled.
    """
    try:
        import model_config as _mc
        if hasattr(_mc, "clear_cache"):
            should_clear = bool(_mc.clear_cache)
        else:
            should_clear = bool(getattr(_mc, "CLEAR_CACHE", True))
        configured_embed = getattr(_mc, "EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
    except Exception:
        should_clear = True
        configured_embed = "BAAI/bge-large-en-v1.5"

    if not should_clear:
        return []

    cache_dir = outputs_dir / "02_refinement" / "cache"
    if not cache_dir.exists() or not cache_dir.is_dir():
        return []

    s2_meta = _load_json_safe(outputs_dir / "02_refinement" / "model_execution_metadata.json") or {}
    model_names = {configured_embed}
    if s2_meta.get("embedding_model"):
        model_names.add(str(s2_meta["embedding_model"]))

    removed: List[Path] = []
    for m_name in model_names:
        if not m_name:
            continue
        model_slug = re.sub(r"[^a-zA-Z0-9_]", "_", str(m_name))
        for pattern in (f"*_{model_slug}_embeddings.npy", f"*_{model_slug}_meta.json"):
            for fp in sorted(cache_dir.glob(pattern)):
                try:
                    fp.unlink()
                    removed.append(fp)
                except Exception:
                    pass

    # Remove cache directory itself if no cache artifacts remain
    try:
        remaining = [p for p in cache_dir.iterdir() if p.name != ".DS_Store"]
        if not remaining:
            ds_store = cache_dir / ".DS_Store"
            if ds_store.exists():
                ds_store.unlink()
            cache_dir.rmdir()
    except Exception:
        pass

    return removed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SemanticPrism Master Pipeline Orchestrator (Stages 1-5)"
    )
    parser.add_argument(
        "--stages",
        type=int,
        nargs="+",
        choices=[1, 2, 3, 4, 5],
        default=[1, 2, 3, 4, 5],
        help="Stages to execute in order (default: 1 2 3 4 5)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Pass --dry-run to all stages (Stages 1-5) without loading LLMs or overwriting upstream outputs",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Generate and save the pipeline summary from existing outputs without running stages",
    )
    args = parser.parse_args()

    if args.summary_only:
        generate_ontology_build_summary()
        report_text, _ = generate_pipeline_summary()
        print("\n" + report_text)
        print(
            "Saved summaries to 'outputs/SemanticPrism_OntologyBuild.txt', "
            "'outputs/pipeline_summary.txt', and 'outputs/pipeline_summary.json'."
        )
        return

    print("Welcome to SemanticPrism.")
    print(f"Starting pipeline for stages: {args.stages}...\n")

    global_start = time.time()

    for stage_num, script, desc, supports_dry_run in STAGES:
        if stage_num not in args.stages:
            continue
        stage_args = ["--dry-run"] if (args.dry_run and supports_dry_run) else []
        run_stage(stage_num, script, desc, stage_args)

        # Save and print SemanticPrism_OntologyBuild.txt immediately after Stage 4 (prior to Stage 5)
        if stage_num == 4:
            ontology_duration = time.time() - global_start
            ont_report_text, _ = generate_ontology_build_summary(
                total_duration=ontology_duration
            )
            if 5 in args.stages:
                print("\n" + ont_report_text, flush=True)
            print(
                "📄 Ontology build summary saved to: 'outputs/SemanticPrism_OntologyBuild.txt'",
                flush=True,
            )

    global_duration = time.time() - global_start
    report_text, _ = generate_pipeline_summary(total_duration=global_duration)
    print("\n" + report_text)

    if not args.dry_run and 5 in args.stages:
        cleared_files = clear_embedding_model_cache()
        if cleared_files:
            print(
                f"🧹 Cleared {len(cleared_files)} embedding cache file(s) from 'outputs/02_refinement/cache/' "
                "(CLEAR_CACHE=True in model_config.py)."
            )

    print("🎉 SEMANTIC PRISM PIPELINE COMPLETE!")
    print("Summary saved to: 'outputs/pipeline_summary.txt' and 'outputs/pipeline_summary.json'.")


if __name__ == "__main__":
    main()
