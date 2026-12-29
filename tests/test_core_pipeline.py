"""
Fast, zero-GPU CPU unit test suite for SemanticPrism core invariants:
  1. Stage 4 AST Sanitizer, Enum `Other` fallback injection, complexity caps & class merging
  2. Stage 5 prose-free (`include_source_text=False`) wide-table & relational SQLite/CSV/Parquet export
  3. Master pipeline summary generation & official 5-stage naming alignment
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from run_pipeline import REPO_ROOT, STAGES, generate_ontology_build_summary, generate_pipeline_summary
from stages import run_stage_5_mapping as s5_cli
from src.mapping import (
    STAGE5_USER_PROMPT_TEMPLATE,
    DataAggregator,
    ResumeTracker,
    SemanticPrismStage5Pipeline,
    TriageResult,
    build_consolidated_wide_table,
    chunk_text,
    get_top_level_schemas,
    load_schemas,
    merge_pydantic_instances,
    resolve_stage5_batch_size,
)
from src.synthesis.sanitizers import (
    clean_python_code,
    deduplicate_consolidated_classes,
    validate_python_syntax,
)


class TestStage4ASTSanitizer(unittest.TestCase):
    def test_clean_and_validate_enum_and_reserved_keywords(self) -> None:
        raw_llm_code = '''```python
from enum import Enum
from typing import Optional
from pydantic import BaseModel

class MedicationCategory(Enum):
    STIMULANT = "Stimulant"
    SSRI = "SSRI"

class ClinicalVisit(BaseModel):
    from: Optional[str] = None
    follow-up_plan: Optional[MedicationCategory] = None
```'''
        cleaned = clean_python_code(raw_llm_code)
        sanitized = deduplicate_consolidated_classes(cleaned, context_label="unit_test")
        validate_python_syntax(sanitized)

        namespace: dict = {}
        exec(sanitized, namespace)
        enum_cls = namespace["MedicationCategory"]
        model_cls = namespace["ClinicalVisit"]

        # Verify (str, Enum) inheritance & mandatory OTHER = 'Other' placed last
        self.assertTrue(issubclass(enum_cls, str))
        members = list(enum_cls)
        self.assertEqual(members[-1].name, "OTHER")
        self.assertEqual(members[-1].value, "Other")

        # Verify reserved keyword & hyphenated field repair
        self.assertIn("from_field", model_cls.model_fields)
        self.assertIn("follow_up_plan", model_cls.model_fields)

    def test_duplicate_class_consolidation_and_field_cap(self) -> None:
        fields_a = "\n".join(f"    metric_{i}: Optional[int] = None" for i in range(10))
        fields_b = "\n".join(f"    metric_{i}: Optional[int] = None" for i in range(8, 20))
        combined_raw = f"""
from typing import Optional
from pydantic import BaseModel

class CognitivePanel(BaseModel):
    \"\"\"First community panel.\"\"\"
{fields_a}

class CognitivePanel(BaseModel):
    \"\"\"Second community panel.\"\"\"
{fields_b}
"""
        merged = deduplicate_consolidated_classes(combined_raw, context_label="merge_test")
        validate_python_syntax(merged)

        ns: dict = {}
        exec(merged, ns)
        panel_cls = ns["CognitivePanel"]
        self.assertLessEqual(len(panel_cls.model_fields), 15)


class TestStage5PrivacyAndAggregation(unittest.TestCase):
    def test_consolidated_wide_table_omits_source_text_by_default(self) -> None:
        grouped = {
            ("01_pharmacology", "PatientMedication"): [
                {
                    "_source_id": "doc_001",
                    "_source_file": "doc_001__01_pharmacology__PatientMedication.json",
                    "_item_index": 0,
                    "medication_type": "Stimulant",
                    "rebound_symptoms": True,
                }
            ]
        }
        source_texts = {"doc_001": "CONFIDENTIAL RAW PATIENT PROSE THAT MUST NOT LEAK."}

        # Default privacy-safe behavior: prose-free wide table
        rows_default = build_consolidated_wide_table(grouped, source_texts=source_texts)
        self.assertEqual(len(rows_default), 1)
        self.assertNotIn("source_text", rows_default[0])
        self.assertEqual(rows_default[0]["PatientMedication__medication_type"], "Stimulant")
        self.assertTrue(rows_default[0]["PatientMedication__rebound_symptoms"])

        # Explicit opt-in includes source_text
        rows_opt_in = build_consolidated_wide_table(
            grouped, source_texts=source_texts, include_source_text=True
        )
        self.assertIn("source_text", rows_opt_in[0])

    def test_data_aggregator_exports_csv_parquet_and_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext_dir = root / "extracts" / "doc_1"
            tbl_dir = root / "tables"
            ext_dir.mkdir(parents=True)

            sample_json = ext_dir / "doc_1__mod__SleepManagement.json"
            sample_json.write_text(
                json.dumps({"sleep_onset_latency": 35.0, "avoid_stimulants": True}),
                encoding="utf-8",
            )

            agg = DataAggregator(extracts_dir=root / "extracts", tables_dir=tbl_dir)
            stats = agg.run(source_texts={"doc_1": "Verbatim clinical note"})

            self.assertGreaterEqual(stats["tables_created"], 2)
            self.assertTrue((tbl_dir / "consolidated_wide.csv").exists())
            self.assertTrue((tbl_dir / "consolidated_wide.parquet").exists())
            self.assertTrue((tbl_dir / "aggregated_data.db").exists())

            with sqlite3.connect(tbl_dir / "aggregated_data.db") as conn:
                cols = [r[1] for r in conn.execute("PRAGMA table_info(consolidated_wide)").fetchall()]
                self.assertNotIn("source_text", cols)


class TestPipelineSummaries(unittest.TestCase):
    def test_official_five_stage_names_in_summaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            ont_txt, _ = generate_ontology_build_summary(outputs_dir=out_dir, total_duration=12.5)
            full_txt, _ = generate_pipeline_summary(outputs_dir=out_dir, total_duration=20.0)

            for label in [
                "Stage 1: Relational Extraction",
                "Stage 2: Hypernym Lifting",
                "Stage 3: Community Partitioning",
                "Stage 4: Schema Synthesis",
            ]:
                self.assertIn(label, ont_txt)
                self.assertIn(label, full_txt)

            self.assertNotIn("Stage 5: Tabular Projection", ont_txt)
            self.assertIn("Stage 5: Tabular Projection", full_txt)

    def test_stage_entrypoints_live_in_stages_directory(self) -> None:
        self.assertEqual(len(STAGES), 5)
        for stage_num, rel_script, _, _ in STAGES:
            self.assertTrue(rel_script.startswith("stages/run_stage_"), rel_script)
            self.assertTrue((REPO_ROOT / rel_script).is_file(), f"Missing Stage {stage_num}: {rel_script}")
        root_stage_files = list(REPO_ROOT.glob("run_stage_*.py"))
        self.assertEqual(root_stage_files, [])


class TestStage5ThroughputOptimizations(unittest.TestCase):
    def test_default_3000_word_chunking_and_unclamped_context_budget(self) -> None:
        self.assertEqual(s5_cli.CHUNK_SIZE_WORDS, 3000)

        # A 2,800-word note should remain a single whole chunk; a 9,000-word (~20-page) note should be 4 or fewer chunks
        short_doc = " ".join(["clinical_word."] * 2800)
        long_doc = " ".join(["clinical_word."] * 9000)
        self.assertEqual(len(chunk_text(short_doc)), 1)

        with tempfile.TemporaryDirectory() as tmp:
            pipe = SemanticPrismStage5Pipeline(
                outputs_dir=tmp,
                print_checkpoints=False,
            )
            self.assertEqual(pipe.chunk_size_words, 3000)
            # Even before `init_engine()` runs (when PrismPipeline.context_window == 4096),
            # `_safe_chunk_document` must NOT clamp 2,800 words into multiple tiny chunks.
            self.assertEqual(len(pipe._safe_chunk_document(short_doc)), 1)
            long_chunks = pipe._safe_chunk_document(long_doc)
            self.assertEqual(len(long_chunks), 3)
            pipe.tracker.close()

    def test_no_duplicate_schema_block_in_user_prompt_template(self) -> None:
        self.assertNotIn("{schema_block}", STAGE5_USER_PROMPT_TEMPLATE)
        try:
            from prismrunner.prompt import PromptTemplate
        except ImportError:
            return

        tmpl = PromptTemplate.load(source=STAGE5_USER_PROMPT_TEMPLATE, default_task="extract")
        rendered = PromptTemplate.render(
            template=tmpl,
            text="Patient creatinine 1.8 mg/dL.",
            schema_block="DUPLICATE_SCHEMA_BLOAT_THAT_MUST_NOT_APPEAR",
            instruction="Extract sparse JSON.",
        )
        self.assertNotIn("DUPLICATE_SCHEMA_BLOAT_THAT_MUST_NOT_APPEAR", rendered)
        self.assertNotIn("Named entities, organizations", rendered)
        self.assertIn("Patient creatinine 1.8 mg/dL.", rendered)

    def test_gqa_batch_size_calculation_bypasses_singleton_clamp(self) -> None:
        from unittest.mock import patch

        class DummyConfig:
            num_hidden_layers = 64
            num_attention_heads = 40
            num_key_value_heads = 8
            hidden_size = 5120
            head_dim = 128
            vocab_size = 152064

        class DummyModel:
            config = DummyConfig()

        items = [{"id": f"c_{i}", "text": "word " * 2500} for i in range(40)]
        try:
            import torch  # noqa: F401
        except ImportError:
            b_cpu = resolve_stage5_batch_size("auto", DummyModel(), "cpu", items, 2000, 1280)
            self.assertGreaterEqual(b_cpu, 1)
            return

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.mem_get_info", return_value=(40 * 1024**3, 95 * 1024**3)),
            patch("torch.cuda.memory_allocated", return_value=54 * 1024**3),
            patch("torch.cuda.memory_reserved", return_value=55 * 1024**3),
        ):
            b_size = resolve_stage5_batch_size(
                requested_batch_size="auto",
                model=DummyModel(),
                device="cuda",
                items=items,
                sys_prompt_tokens=2000,
                max_new_tokens=1280,
            )
        self.assertGreaterEqual(b_size, 8)
        self.assertLessEqual(b_size, 24)

    def test_static_bundles_prevent_queue_shattering_across_17_schemas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            schema_file = root / "master_ontology.py"
            schema_defs = [
                "from typing import Optional\nfrom pydantic import BaseModel\n"
            ]
            for idx in range(17):
                schema_defs.append(
                    f"class DomainSchema{idx:02d}(BaseModel):\n"
                    f"    '''Domain schema {idx}.'''\n"
                    f"    score_{idx}: Optional[int] = None\n"
                    f"    note_{idx}: Optional[str] = None\n"
                )
            schema_file.write_text("\n".join(schema_defs), encoding="utf-8")

            pipe = SemanticPrismStage5Pipeline(
                schema_path=schema_file,
                outputs_dir=root / "outputs",
                chunk_size_words=3000,
                max_schemas_per_envelope=6,
                enable_triage=True,
                triage_threshold=6,
                print_checkpoints=False,
            )
            # Pretend engine is already loaded so no HuggingFace weights are fetched
            pipe.prism.engine = object()  # type: ignore[assignment]
            pipe.prism.context_window = 32768

            # 12 distinct documents, each getting a DIFFERENT triage subset across the 17 schemas
            docs = [{"id": f"doc_{d:02d}", "text": f"Clinical report #{d} with findings."} for d in range(12)]
            prism_calls = []

            def fake_prism_run(**kwargs):
                schema_cls = kwargs["schema_cls"]
                input_data = kwargs["input_data"]
                on_chunk = kwargs.get("on_chunk_processed")
                prism_calls.append((schema_cls.__name__, len(input_data), kwargs.get("prompt_template")))

                if schema_cls is TriageResult:
                    for i, rec in enumerate(input_data):
                        # Every document gets a distinct 6-schema subset spanning static bundles!
                        chosen = [
                            f"DomainSchema{(i + offset) % 17:02d}"
                            for offset in (0, 1, 6, 7, 12, 13)
                        ]
                        res = {
                            "record_id": rec["id"],
                            "parsed_items": [TriageResult(relevant_schemas=chosen)],
                        }
                        if on_chunk:
                            on_chunk(res)
                    return []

                # Static unified bundle or single-schema call: return SPARSE JSON (omitting null keys!)
                first_field = next(iter(schema_cls.model_fields.keys()))
                is_envelope = schema_cls.__name__.startswith("UnifiedExtractionEnvelope")
                for rec in input_data:
                    if is_envelope:
                        idx_num = int(first_field[-2:])
                        inst = schema_cls.model_validate({first_field: {f"score_{idx_num}": 42}})
                    else:
                        inst = schema_cls.model_validate({first_field: 42})
                    res = {"record_id": rec["id"], "parsed_items": [inst]}
                    if on_chunk:
                        on_chunk(res)
                return []

            pipe.prism.run = fake_prism_run  # type: ignore[method-assign]
            target_schemas = pipe.resolve_target_schemas()
            self.assertEqual(len(target_schemas), 17)

            pipe.run_extraction(documents=docs, target_schemas=target_schemas, dry_run=False)

            # Instead of shattered subset queues per document, total calls are bounded strictly
            # by 1 Triage + <=3 Static Bundles + single-match schema queues (here 1 + 3 + 5 = 9 vs 12+ subsets,
            # and on 20,000 chunks it stays <= 21 calls total instead of thousands!)
            unified_calls = [c for c in prism_calls if c[0].startswith("UnifiedExtractionEnvelope")]
            self.assertEqual(prism_calls[0][0], "TriageResult")
            self.assertLessEqual(len(unified_calls), 3)
            for _, _, tmpl in prism_calls:
                self.assertEqual(tmpl, STAGE5_USER_PROMPT_TEMPLATE)

            # Verify zero legacy `chunks/` file bloat was written while SQLite tracked all progress
            chunk_files = list((root / "outputs/05_extraction/extracts").rglob("*chunk*.json"))
            self.assertEqual(len(chunk_files), 0)
            self.assertTrue((root / "outputs/05_extraction/extraction_state.db").exists())

            # Re-running immediately should skip 100% of completed (doc, schema) pairs with 0 LLM calls
            prism_calls.clear()
            pipe.run_extraction(documents=docs, target_schemas=target_schemas, dry_run=False)
            self.assertEqual(len(prism_calls), 0)
            pipe.tracker.close()

    def test_resume_tracker_reads_legacy_manifest_and_chunk_files(self) -> None:
        from pydantic import BaseModel
        from typing import Optional
        from src.mapping.schemas import SchemaMeta

        class LegacyModel(BaseModel):
            val: Optional[int] = None

        meta = SchemaMeta(
            name="LegacyModel",
            schema_cls=LegacyModel,
            source_file=Path("mod.py"),
            module_name="mod",
            is_top_level=True,
            is_child=False,
            referenced_models=set(),
        )

        with tempfile.TemporaryDirectory() as tmp:
            ext_dir = Path(tmp) / "extracts"
            doc_dir = ext_dir / "legacy_doc"
            doc_dir.mkdir(parents=True)
            (doc_dir / ".completed.json").write_text(
                json.dumps({"doc_id": "legacy_doc", "completed_schemas": ["mod.LegacyModel"]}),
                encoding="utf-8",
            )
            (doc_dir / "legacy_doc__mod__LegacyModel.json").write_text(
                json.dumps({"val": 7}),
                encoding="utf-8",
            )

            tracker = ResumeTracker(ext_dir, mode="skip")
            self.assertTrue(tracker.is_schema_completed("legacy_doc", meta))
            tracker.close()


class TestStage2RefinementVRAMAndMMRCap(unittest.TestCase):
    def test_mmr_incremental_matches_exact_prefix_and_caps_mega_clusters(self) -> None:
        import numpy as np
        from src.refinement import RefinementPipeline

        rng = np.random.default_rng(42)
        raw = rng.normal(size=(220, 32)).astype(np.float32)
        vecs = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        loo_dists = rng.uniform(0.05, 0.85, size=220).astype(np.float32)
        seeds = [0, 5, 11]

        full_order = RefinementPipeline._select_mmr_order(vecs, loo_dists, seed_indices=seeds)
        capped_order = RefinementPipeline._select_mmr_order(
            vecs, loo_dists, seed_indices=seeds, max_select=128
        )
        self.assertEqual(len(full_order), 220)
        self.assertEqual(len(capped_order), 128)
        self.assertEqual(capped_order, full_order[:128])

    def test_stage2_caps_prompt_terms_maps_all_members_and_unloads_owned_llm(self) -> None:
        import numpy as np
        from unittest.mock import MagicMock
        from src.refinement import RefinementPipeline, TaxonomicVerification

        with tempfile.TemporaryDirectory() as tmp:
            pipe = RefinementPipeline(
                outputs_dir=tmp,
                print_checkpoints=False,
                max_lift_terms_per_cluster=128,
            )
            terms = [f"clinical_term_{i:03d}" for i in range(200)]
            rng = np.random.default_rng(7)
            raw = rng.normal(size=(200, 16)).astype(np.float32)
            embs = raw / np.linalg.norm(raw, axis=1, keepdims=True)
            clusters = [{"cluster_number": 0, "centroid_term": terms[0], "members": terms}]

            captured_payloads: list = []

            def _fake_run(**kwargs):
                captured_payloads.extend(kwargs["input_data"])
                return [
                    {
                        "id": row["uid"],
                        "extracted_items": [
                            TaxonomicVerification(
                                formal_hypernym="Depressive Symptom",
                                excluded_opposite="Cardiovascular Procedure",
                                confidence_score=0.92,
                            )
                        ],
                    }
                    for row in kwargs["input_data"]
                ]

            pipe.prism.context_window = 32768
            pipe.prism.engine = MagicMock()
            pipe.prism.run = _fake_run
            pipe.prism.unload = MagicMock()

            mapped = pipe._lift_component_clusters(
                clusters=clusters,
                term_embeddings_l2=embs,
                terms_list=terms,
                label_prefix="Object",
                normalized_frequencies={t: 1 for t in terms},
                dry_run=False,
            )

            # Prompt only carries <= 128 MMR-representative terms, yet all 200 members receive the hypernym
            self.assertEqual(len(captured_payloads), 1)
            prompt_txt = captured_payloads[0]["text"]
            json_start = prompt_txt.index("{")
            payload_obj = json.loads(prompt_txt[json_start:])
            self.assertEqual(len(payload_obj["cluster_terms"]), 128)
            self.assertEqual(len(mapped), 200)
            self.assertTrue(all(v == "Depressive Symptom" for v in mapped.values()))

            # Owned PrismPipeline unloads cleanly when _unload_llm_engine() runs at end of Step 3
            pipe._unload_llm_engine()
            pipe.prism.unload.assert_called_once_with(clear_cache=True)


class TestStage1CohortIsolationAndCSVEscaping(unittest.TestCase):
    def test_cohort_scoping_excludes_stale_testdocs_and_escapes_csv_ids(self) -> None:
        import csv
        from src.extraction.pipeline import SemanticPrismStage1Pipeline

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipe = SemanticPrismStage1Pipeline(outputs_dir=str(root), print_checkpoints=False)

            # Simulate leftover quickstart testdocs artifacts alongside a real cohort doc with commas & quotes
            real_doc_id = 'patient_01, visit "A"'
            real_safe = pipe.sanitize_filename(real_doc_id)

            (pipe.themes_dir / "doc_1_themes.json").write_text(
                json.dumps([{"title": "Stale Testdoc Theme", "summary": "Leftover quickstart theme"}]),
                encoding="utf-8",
            )
            (pipe.themes_dir / f"{real_safe}_themes.json").write_text(
                json.dumps([{"title": "Acute Renal Dysfunction", "summary": "Elevated creatinine"}]),
                encoding="utf-8",
            )

            (pipe.triples_dir / "doc_1_triplets.json").write_text(
                json.dumps([
                    {
                        "subject": "testdoc",
                        "predicate": "has",
                        "object": "noise",
                        "source_document": "doc_1",
                    }
                ]),
                encoding="utf-8",
            )
            (pipe.triples_dir / f"{real_safe}_triplets.json").write_text(
                json.dumps([
                    {
                        "subject": "patient",
                        "predicate": "exhibits",
                        "object": "elevated creatinine",
                        "source_document": real_doc_id,
                    }
                ]),
                encoding="utf-8",
            )

            scoped_themes = pipe.aggregate_themes(allowed_safe_names={real_safe})
            self.assertEqual([t.title for t in scoped_themes], ["Acute Renal Dysfunction"])

            scoped_triples = pipe.aggregate_triplets(allowed_safe_names={real_safe})
            self.assertEqual(len(scoped_triples), 1)
            self.assertEqual(scoped_triples[0]["source_document"], real_doc_id)

            # Verify RFC-4180 CSV escaping for document IDs containing commas and quotes
            with open(pipe.out_dir / "triplet_counts.csv", "r", newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], ["document_name", "triplet_count"])
            self.assertEqual(rows[1], [real_doc_id, "1"])

            # Standalone unscoped call (None) preserves backward compatibility by reading all files
            all_themes = pipe.aggregate_themes(allowed_safe_names=None)
            self.assertEqual(len(all_themes), 2)

    def test_synthesize_master_themes_detects_stale_theme_signature(self) -> None:
        import hashlib
        from unittest.mock import patch
        from src.extraction.pipeline import SemanticPrismStage1Pipeline

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipe = SemanticPrismStage1Pipeline(outputs_dir=str(root), resume_mode="skip", print_checkpoints=False)

            (pipe.themes_dir / "doc_a_themes.json").write_text(
                json.dumps([{"title": "Sleep Disturbance", "summary": "Insomnia symptoms"}]),
                encoding="utf-8",
            )
            pipe.aggregate_themes()

            # Write matching master_themes.json, theme_mapping_clusters.json, and matching signature
            sig_v1 = hashlib.sha256(
                json.dumps(["Sleep Disturbance"], ensure_ascii=False).encode("utf-8")
            ).hexdigest()[:16]
            (pipe.out_dir / "master_themes.json").write_text(
                json.dumps({
                    "master_domain": "Clinical Psychiatry",
                    "master_themes": ["Sleep Disorders"],
                }),
                encoding="utf-8",
            )
            (pipe.out_dir / "theme_mapping_clusters.json").write_text(
                json.dumps({"Sleep Disorders": [{"raw_theme": "Sleep Disturbance", "confidence": "high"}]}),
                encoding="utf-8",
            )
            (pipe.out_dir / "clustering_summary.json").write_text(
                json.dumps({"total_themes": 1, "themes_signature": sig_v1}),
                encoding="utf-8",
            )

            # Matching signature -> skips clustering and returns existing master_themes.json
            res_cached = pipe.synthesize_master_themes(dry_run=True)
            self.assertIsNotNone(res_cached)
            self.assertEqual(res_cached.master_themes[0], "Sleep Disorders")

            # Change discovered themes on disk -> stale signature triggers re-clustering
            (pipe.themes_dir / "doc_b_themes.json").write_text(
                json.dumps([{"title": "Cardiometabolic Risk", "summary": "Hypertension"}]),
                encoding="utf-8",
            )
            with patch("src.extraction.pipeline.ThemeClusteringEngine") as mock_cls:
                mock_inst = mock_cls.return_value
                mock_inst.cluster_themes.return_value = {
                    "partitions": {"default": {"clusters": {}}},
                    "active_exemplars": [],
                }
                mock_inst.get_active_partition.return_value = {"clusters": {}}
                pipe.synthesize_master_themes(dry_run=True)
                mock_cls.assert_called_once()


class TestStage3AndStage4Boundary(unittest.TestCase):
    def test_single_canonical_target_resolver_and_boundary_degree_accounting(self) -> None:
        import numpy as np
        from unittest.mock import patch
        from src.synthesis import TargetResolver as SynthTargetResolver
        from src.topology.resolver import TargetResolver as TopoTargetResolver

        self.assertIs(SynthTargetResolver, TopoTargetResolver)

        topology = {
            "global_hubs": ["patient"],
            "communities": [
                {"community_id": 0, "nodes": ["anxiety", "worry", "insomnia", "restlessness"]},
                {"community_id": 1, "nodes": ["hypertension", "tachycardia", "chest pain", "dyspnea"]},
            ],
            "orphans": [],
        }
        # Intra-community edges plus a cross-community edge (insomnia -> tachycardia) and a global hub edge
        triplets = [
            {"subject": "anxiety", "predicate": "causes", "object": "worry"},
            {"subject": "worry", "predicate": "triggers", "object": "insomnia"},
            {"subject": "insomnia", "predicate": "co_occurs_with", "object": "restlessness"},
            {"subject": "hypertension", "predicate": "associated_with", "object": "tachycardia"},
            {"subject": "tachycardia", "predicate": "causes", "object": "chest pain"},
            {"subject": "chest pain", "predicate": "accompanied_by", "object": "dyspnea"},
            {"subject": "insomnia", "predicate": "worsens", "object": "tachycardia"},
            {"subject": "patient", "predicate": "reports", "object": "anxiety"},
        ]
        fake_embs = {
            node: np.full(8, float(idx + 1), dtype=np.float32) / np.sqrt(8.0)
            for idx, node in enumerate(
                ["anxiety", "worry", "insomnia", "restlessness", "hypertension", "tachycardia", "chest pain", "dyspnea"]
            )
        }
        cfg = {
            "synthesis": {"min_cluster_size": 3, "max_triplets_per_target": 100},
            "topology": {
                "semantic_clustering": {
                    "center_agglomeration_embeddings": False,
                    "exclude_hub_triplets_from_communities": True,
                },
                "architectural_tiers": {"enabled": True},
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            with (
                patch.object(TopoTargetResolver, "_get_or_load_concept_embeddings", return_value=fake_embs),
                patch.object(TopoTargetResolver, "center_concept_embeddings", wraps=TopoTargetResolver.center_concept_embeddings) as spy_center,
            ):
                out_json = TopoTargetResolver.export_resolved_targets_json(
                    topology=topology,
                    path_type="community",
                    output_dir=out_dir,
                    config=cfg,
                    refined_triplets=triplets,
                )
                # Respects topology.semantic_clustering.center_agglomeration_embeddings == False
                spy_center.assert_not_called()

            exported = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(exported["global_hubs"], ["patient"])

            tiers_payload = json.loads((out_dir / "community_architectural_tiers.json").read_text(encoding="utf-8"))
            comm0_rec = next(c for c in tiers_payload if c["community_id"] == 0)
            comm0_entities = {
                e["entity"]: e
                for tier_key in ("tier_1_nucleus", "tier_2_mechanics", "tier_3_modifiers")
                for e in comm0_rec.get(tier_key, [])
            }
            # Cross-community edge (insomnia -> tachycardia) gives insomnia boundary_degree == 1 (while hub edge was excluded)
            self.assertEqual(comm0_entities["insomnia"]["boundary_degree"], 1)
            self.assertEqual(comm0_entities["anxiety"]["boundary_degree"], 0)

    def test_stage4_entrypoint_reuses_stage3_resolved_targets_without_exiting(self) -> None:
        from unittest.mock import MagicMock, patch
        from stages import run_stage_4_synthesis as s4_cli

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_path = root / "02_refinement" / "refined_triplets.json"
            topo_dir = root / "03_topology" / "03_results"
            ref_path.parent.mkdir(parents=True)
            topo_dir.mkdir(parents=True)

            triplets = [{"subject": "anxiety", "predicate": "causes", "object": "insomnia"}]
            ref_path.write_text(json.dumps(triplets), encoding="utf-8")

            part_path = topo_dir / "topology_partitions.json"
            part_path.write_text(
                json.dumps({"global_hubs": ["patient"], "communities": [{"community_id": 0, "nodes": ["anxiety", "insomnia"]}]}),
                encoding="utf-8",
            )
            resolved_path = topo_dir / "resolved_community_targets.json"
            resolved_payload = {"global_hubs": ["patient"], "targets": [{"id": 0, "nodes": ["anxiety", "insomnia"], "triplets": triplets}]}
            resolved_path.write_text(json.dumps(resolved_payload), encoding="utf-8")

            fake_pipe = MagicMock()
            with (
                patch.object(s4_cli, "OUTPUTS_DIR", str(root)),
                patch.object(s4_cli, "REFINED_TRIPLETS_PATH", str(ref_path)),
                patch.object(s4_cli, "TOPOLOGY_PARTITIONS_PATH", str(part_path)),
                patch.object(s4_cli, "RESOLVED_TARGETS_OUTPUT_DIR", str(topo_dir)),
                patch.object(s4_cli, "DRY_RUN", False),
                patch.object(s4_cli, "SynthesisPipeline", return_value=fake_pipe),
                patch("sys.argv", ["run_stage_4_synthesis.py"]),
                patch.dict("os.environ", {"SEMANTIC_PRISM_ORCHESTRATOR": "1"}),
            ):
                s4_cli.main()

            fake_pipe.execute.assert_called_once_with(
                comm_targets=resolved_payload,
                refined_triplets=triplets,
            )

    def test_partition_louvain_fallback_and_comparative_csv_sign_formatting(self) -> None:
        import networkx as nx
        from unittest.mock import patch
        from src.topology import graph_builder
        from src.topology.tabular_exporter import TopologyTabularExporter

        # Two dense 5-cliques connected by a single weak bridge edge
        ug = nx.Graph()
        for i in range(5):
            for j in range(i + 1, 5):
                ug.add_edge(f"a_{i}", f"a_{j}", weight=5.0)
                ug.add_edge(f"b_{i}", f"b_{j}", weight=5.0)
        ug.add_edge("a_0", "b_0", weight=0.1)

        with patch.object(graph_builder, "algorithms", None):
            with patch.dict("sys.modules", {"leidenalg": None, "igraph": None}):
                comms = graph_builder._partition_undirected_graph(ug, resolution=1.0, weighted=True)
        # Louvain fallback separates the two cliques rather than collapsing into 1 connected component
        self.assertGreaterEqual(len(comms), 2)

        with tempfile.TemporaryDirectory() as tmp:
            csv_out = Path(tmp) / "comparative.csv"
            exporter = TopologyTabularExporter()
            exporter.export_comparative_summary(
                raw_diag={"baseline_modularity": {"leiden_raw_modularity": 0.2000}},
                core_diag={"modular_separation": {"core_leiden_modularity": 0.4500}},
                separation_report={
                    "modularity_enhancement": {
                        "raw_modularity_q": 0.2000,
                        "core_modularity_q": 0.4500,
                        "modularity_gain_delta_q": 0.2500,
                        "percent_modularity_increase": 125.0,
                    }
                },
                output_path=csv_out,
            )
            csv_txt = csv_out.read_text(encoding="utf-8")
            self.assertIn("+0.2500 (+125.0%)", csv_txt)
            self.assertNotIn("++", csv_txt)
            self.assertNotIn("+-", csv_txt)


class TestStage5HybridBatchCohortAndSchemaHash(unittest.TestCase):
    def test_hybrid_qwen36_batch_sizing_accounts_for_linear_attention_and_mlp(self) -> None:
        from unittest.mock import patch

        class PureGQAConfig:
            num_hidden_layers = 64
            num_attention_heads = 40
            num_key_value_heads = 8
            hidden_size = 5120
            head_dim = 128
            intermediate_size = 5120
            vocab_size = 152064

        class HybridQwen36Config:
            num_hidden_layers = 64
            num_attention_heads = 40
            num_key_value_heads = 8
            hidden_size = 5120
            head_dim = 128
            intermediate_size = 17408
            vocab_size = 248320
            layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 16
            linear_num_key_heads = 16
            linear_num_value_heads = 32
            linear_key_head_dim = 128
            linear_value_head_dim = 128
            linear_conv_kernel_dim = 4

        class DummyModel:
            def __init__(self, cfg):
                self.config = cfg

        items = [{"id": f"c_{i}", "text": "clinical " * 2800} for i in range(40)]
        try:
            import torch  # noqa: F401
        except ImportError:
            return

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.mem_get_info", return_value=(18 * 1024**3, 95 * 1024**3)),
            patch("torch.cuda.memory_allocated", return_value=55 * 1024**3),
            patch("torch.cuda.memory_reserved", return_value=56 * 1024**3),
        ):
            b_gqa = resolve_stage5_batch_size(
                "auto", DummyModel(PureGQAConfig()), "cuda", items, sys_prompt_tokens=2000, max_new_tokens=1280
            )
            b_hybrid = resolve_stage5_batch_size(
                "auto", DummyModel(HybridQwen36Config()), "cuda", items, sys_prompt_tokens=2000, max_new_tokens=1280
            )
        self.assertGreaterEqual(b_hybrid, 1)
        self.assertLessEqual(b_hybrid, b_gqa)

    def test_aggregator_cohort_filtering_and_non_disruptive_schema_hash_migration(self) -> None:
        from typing import Optional
        from pydantic import BaseModel
        from src.mapping.schemas import SchemaMeta

        class VisitSchemaV1(BaseModel):
            heart_rate: Optional[int] = None

        class VisitSchemaV2(BaseModel):
            heart_rate: Optional[int] = None
            systolic_bp: Optional[int] = None

        meta_v1 = SchemaMeta(
            name="VisitSchema",
            schema_cls=VisitSchemaV1,
            source_file=Path("mod.py"),
            module_name="mod",
            is_top_level=True,
            is_child=False,
            referenced_models=set(),
        )
        meta_v2 = SchemaMeta(
            name="VisitSchema",
            schema_cls=VisitSchemaV2,
            source_file=Path("mod.py"),
            module_name="mod",
            is_top_level=True,
            is_child=False,
            referenced_models=set(),
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext_dir = root / "05_extraction" / "extracts"
            tbl_dir = root / "05_extraction" / "aggregated_tables"
            tbl_dir.mkdir(parents=True)
            (tbl_dir / "obsolete_table.csv").write_text("stale,data\n1,2\n", encoding="utf-8")

            # Simulate an older pre-migration SQLite DB without `schema_hash` column
            db_path = root / "05_extraction" / "extraction_state.db"
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    "CREATE TABLE completed_doc_schemas ("
                    "doc_id TEXT NOT NULL, qualified_name TEXT NOT NULL, is_populated INTEGER NOT NULL DEFAULT 0, "
                    "PRIMARY KEY (doc_id, qualified_name))"
                )
                conn.execute(
                    "INSERT INTO completed_doc_schemas (doc_id, qualified_name, is_populated) VALUES ('legacy_active_doc', 'mod.VisitSchema', 0)"
                )
                conn.commit()

            tracker = ResumeTracker(ext_dir, mode="skip")
            # Active in-progress row with empty migrated schema_hash MUST remain valid!
            self.assertTrue(tracker.is_schema_completed("legacy_active_doc", meta_v1))

            # Newly saved completion records schema_hash for V1; changing schema to V2 invalidates it cleanly
            tracker.save_extraction("cohort_doc_1", meta_v1, {"heart_rate": 72})
            self.assertTrue(tracker.is_schema_completed("cohort_doc_1", meta_v1))
            self.assertFalse(tracker.is_schema_completed("cohort_doc_1", meta_v2))
            tracker.save_extraction("cohort_doc_1", meta_v2, {"heart_rate": 72, "systolic_bp": 118})
            tracker.close()

            # Write leftover testdoc extraction that must be excluded when allowed_doc_ids is passed
            stale_dir = ext_dir / "doc_1"
            stale_dir.mkdir(parents=True)
            (stale_dir / "doc_1__mod__VisitSchema.json").write_text(
                json.dumps({"heart_rate": 999}), encoding="utf-8"
            )

            agg = DataAggregator(
                extracts_dir=ext_dir,
                tables_dir=tbl_dir,
                allowed_doc_ids={"cohort_doc_1"},
            )
            stats = agg.run()
            self.assertEqual(stats["wide_rows"], 1)
            self.assertFalse((tbl_dir / "obsolete_table.csv").exists())

            # Master pipeline summary reads Stage 5 stats directly from extraction_state.db
            full_summary, _ = generate_pipeline_summary(outputs_dir=root, total_duration=5.0)
            self.assertIn("- 2 documents processed", full_summary)
            self.assertIn("- 1/2 populated (document, schema) extraction files", full_summary)


class TestGalaxy3DGraphNetworkOverlay(unittest.TestCase):
    def test_separate_3d_galaxy_network_overlay_excludes_cross_and_hub_edges_and_defaults_off(self) -> None:
        import numpy as np
        from unittest.mock import patch
        from src.topology.galaxy_3d_overlay import Galaxy3DNetworkOverlayVisualizer
        from src.topology.resolver import TargetResolver

        vocab_list = [
            "anxiety", "worry", "insomnia", "panic",
            "hypertension", "tachycardia", "chest pain", "dyspnea",
        ]
        vocab_map = {term: idx for idx, term in enumerate(vocab_list)}
        rng = np.random.default_rng(123)
        raw_mat = rng.normal(size=(len(vocab_list), 16)).astype(np.float32)
        emb_mat = raw_mat / np.linalg.norm(raw_mat, axis=1, keepdims=True)

        # Agglomerated: 2 macro-communities (0: 4 nodes, 1: 4 nodes)
        tiers_data = [
            {
                "community_id": 0,
                "community_label": "Community #0",
                "tier_counts": {"tier_1_nucleus": 2, "tier_2_mechanics": 2, "tier_3_modifiers": 0},
                "tier_1_nucleus": [
                    {"entity": "anxiety", "composite_score": 0.91, "prototypicality": 0.88, "centrality": 0.85, "fidelity": 0.72, "exemplar_quote": "Reported anxiety."},
                    {"entity": "worry", "composite_score": 0.84, "prototypicality": 0.82, "centrality": 0.75, "fidelity": 0.68, "exemplar_quote": "Persistent worry."},
                ],
                "tier_2_mechanics": [
                    {"entity": "insomnia", "composite_score": 0.65, "prototypicality": 0.70, "centrality": 0.55, "fidelity": 0.60, "exemplar_quote": "Severe insomnia."},
                    {"entity": "panic", "composite_score": 0.61, "prototypicality": 0.68, "centrality": 0.50, "fidelity": 0.58, "exemplar_quote": "Acute panic."},
                ],
                "tier_3_modifiers": [],
            },
            {
                "community_id": 1,
                "community_label": "Community #1",
                "tier_counts": {"tier_1_nucleus": 2, "tier_2_mechanics": 2, "tier_3_modifiers": 0},
                "tier_1_nucleus": [
                    {"entity": "hypertension", "composite_score": 0.89, "prototypicality": 0.86, "centrality": 0.80, "fidelity": 0.75, "exemplar_quote": "History of hypertension."},
                    {"entity": "tachycardia", "composite_score": 0.81, "prototypicality": 0.79, "centrality": 0.72, "fidelity": 0.70, "exemplar_quote": "Sinus tachycardia."},
                ],
                "tier_2_mechanics": [
                    {"entity": "chest pain", "composite_score": 0.62, "prototypicality": 0.65, "centrality": 0.52, "fidelity": 0.61, "exemplar_quote": "Exertional chest pain."},
                    {"entity": "dyspnea", "composite_score": 0.58, "prototypicality": 0.60, "centrality": 0.48, "fidelity": 0.55, "exemplar_quote": "Mild dyspnea."},
                ],
                "tier_3_modifiers": [],
            },
        ]

        # Baseline splits Community #0 into sub-communities 0 (anxiety, worry) and 2 (insomnia, panic)
        baseline_partitions = {
            "global_hubs": ["patient"],
            "communities": [
                {"community_id": 0, "nodes": ["anxiety", "worry"]},
                {"community_id": 2, "nodes": ["insomnia", "panic"]},
                {"community_id": 1, "nodes": ["hypertension", "tachycardia", "chest pain", "dyspnea"]},
            ],
        }

        refined_triplets = [
            # Intra-community in both agglom & baseline (Comm 0)
            {"subject": "anxiety", "predicate": "causes", "object": "worry"},
            {"subject": "anxiety", "predicate": "causes", "object": "worry"},
            # Intra-community in agglom Comm 0, but cross-community in baseline (0 -> 2)
            {"subject": "worry", "predicate": "triggers", "object": "insomnia"},
            # Intra-community in both agglom & baseline (Comm 1)
            {"subject": "hypertension", "predicate": "associated_with", "object": "tachycardia"},
            # Cross-community edge (0 -> 1) -> MUST BE EXCLUDED
            {"subject": "panic", "predicate": "induces", "object": "tachycardia"},
            # Global hub edge -> MUST BE EXCLUDED
            {"subject": "patient", "predicate": "reports", "object": "anxiety"},
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "03_topology"
            ref_dir = root / "02_refinement"
            (base_dir / "03_results").mkdir(parents=True)
            ref_dir.mkdir(parents=True)

            (base_dir / "03_results" / "community_architectural_tiers.json").write_text(
                json.dumps(tiers_data), encoding="utf-8"
            )
            (base_dir / "03_results" / "topology_partitions_baseline.json").write_text(
                json.dumps(baseline_partitions), encoding="utf-8"
            )
            (ref_dir / "refined_triplets.json").write_text(
                json.dumps(refined_triplets), encoding="utf-8"
            )

            with patch.object(TargetResolver, "load_raw_concept_matrix", return_value=(emb_mat, vocab_map, vocab_list)):
                vis = Galaxy3DNetworkOverlayVisualizer()
                data = vis.compute_3d_galaxy_overlay_data(base_dir=base_dir, refinement_dir=ref_dir)
                out_html = vis.generate_3d_galaxy_network_overlay(base_dir=base_dir, refinement_dir=ref_dir)

            # Separate output file created; original cluster_3d_galaxy_visualization.html not touched
            self.assertEqual(out_html.name, "cluster_3d_galaxy_network_overlay.html")
            self.assertTrue(out_html.is_file())
            self.assertFalse((base_dir / "visuals" / "cluster_3d_galaxy_visualization.html").exists())

            # Default edge toggle is OFF
            self.assertFalse(data["meta"]["show_graph_edges_default"])

            # Agglom has exactly 3 intra-community pairs (anxiety-worry [w=2], worry-insomnia [w=1], hypertension-tachycardia [w=1])
            self.assertEqual(len(data["agglom"]["intra_edges"]), 3)
            # Baseline has 2 intra-community pairs (worry-insomnia crosses baseline 0 -> 2 so is excluded in baseline)
            self.assertEqual(len(data["baseline"]["intra_edges"]), 2)

            html_text = out_html.read_text(encoding="utf-8")
            self.assertIn("btn-toggle-graph-edges", html_text)
            self.assertIn("Graph Edges: OFF", html_text)
            self.assertIn("THREE.LineSegments", html_text)


class TestStage5ProcessRestartAndChunkOrderResume(unittest.TestCase):
    def test_cross_process_pythonhashseed_resume_and_legacy_hash_compat(self):
        """
        Verifies that dynamically loaded schemas containing Enums and nested BaseModels
        produce identical `v2:` schema hashes across separate Python processes with
        different `PYTHONHASHSEED` values, while keeping legacy salted hashes valid and
        self-healing corrupted 0-byte extraction JSON files.
        """
        import os
        import sqlite3
        import subprocess
        import sys

        schema_code = (
            "from enum import Enum\n"
            "from typing import List, Optional\n"
            "from pydantic import BaseModel\n\n"
            "class MoodPolarity(str, Enum):\n"
            "    EUTHYMIC = 'euthymic'\n"
            "    DEPRESSED = 'depressed'\n\n"
            "class SymptomNote(BaseModel):\n"
            "    symptom: Optional[str] = None\n\n"
            "class ClinicalStatus(BaseModel):\n"
            "    mood: Optional[MoodPolarity] = None\n"
            "    notes: Optional[List[SymptomNote]] = None\n"
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            schema_file = root / "master_ontology.py"
            schema_file.write_text(schema_code, encoding="utf-8")
            extracts_dir = root / "05_mapping" / "extracts"

            sub_script = (
                "import json, sys\n"
                "from pathlib import Path\n"
                "from src.mapping.schemas import load_schemas_from_file\n"
                "from src.mapping.pipeline import ResumeTracker, _compute_schema_hash\n"
                "mode = sys.argv[1]\n"
                "schema_file = Path(sys.argv[2])\n"
                "extracts_dir = Path(sys.argv[3])\n"
                "metas = [m for m in load_schemas_from_file(schema_file) if m.name == 'ClinicalStatus']\n"
                "meta = metas[0]\n"
                "h = _compute_schema_hash(meta)\n"
                "tracker = ResumeTracker(extracts_dir, mode='skip')\n"
                "if mode == 'save':\n"
                "    tracker.save_extraction('doc_restart_1', meta, {'mood': 'euthymic', 'notes': [{'symptom': 'calm'}]})\n"
                "    done = tracker.is_schema_completed('doc_restart_1', meta)\n"
                "else:\n"
                "    done = tracker.is_schema_completed('doc_restart_1', meta)\n"
                "tracker.close()\n"
                "print(json.dumps({'hash': h, 'completed': done}))\n"
            )

            repo_root = str(Path(__file__).resolve().parents[1])
            env_a = dict(os.environ, PYTHONHASHSEED="101", PYTHONPATH=repo_root)
            env_b = dict(os.environ, PYTHONHASHSEED="909", PYTHONPATH=repo_root)

            proc_a = subprocess.run(
                [sys.executable, "-c", sub_script, "save", str(schema_file), str(extracts_dir)],
                cwd=repo_root,
                env=env_a,
                capture_output=True,
                text=True,
                check=True,
            )
            res_a = json.loads(proc_a.stdout.strip().splitlines()[-1])

            proc_b = subprocess.run(
                [sys.executable, "-c", sub_script, "check", str(schema_file), str(extracts_dir)],
                cwd=repo_root,
                env=env_b,
                capture_output=True,
                text=True,
                check=True,
            )
            res_b = json.loads(proc_b.stdout.strip().splitlines()[-1])

            self.assertTrue(res_a["hash"].startswith("v2:"))
            self.assertEqual(res_a["hash"], res_b["hash"])
            self.assertTrue(res_a["completed"])
            self.assertTrue(res_b["completed"])

            # Verify legacy unprefixed 16-hex salted hashes from older active runs remain valid
            from src.mapping.schemas import load_schemas_from_file
            from src.mapping.pipeline import ResumeTracker

            meta = [m for m in load_schemas_from_file(schema_file) if m.name == "ClinicalStatus"][0]
            db_path = extracts_dir.parent / "extraction_state.db"
            conn = sqlite3.connect(str(db_path))
            conn.execute(
                "UPDATE completed_doc_schemas SET schema_hash = ? WHERE doc_id = ?",
                ("6bc5c9b9b3c0b1ae", "doc_restart_1"),
            )
            conn.commit()
            conn.close()

            tracker_legacy = ResumeTracker(extracts_dir, mode="skip")
            self.assertTrue(tracker_legacy.is_schema_completed("doc_restart_1", meta))
            out_json = tracker_legacy.get_output_file("doc_restart_1", meta)
            tracker_legacy.close()

            # Verify truncated 0-byte JSON output files self-heal by invalidating completion
            out_json.write_text("", encoding="utf-8")
            tracker_corrupt = ResumeTracker(extracts_dir, mode="skip")
            self.assertFalse(tracker_corrupt.is_schema_completed("doc_restart_1", meta))
            tracker_corrupt.close()

    def test_multichunk_resume_preserves_chunk_index_order_and_prunes_sqlite_chunks(self):
        """
        Verifies that when a later chunk (`chunk #1`) was already cached in `schema_chunks`
        before an interruption and `chunk #0` is extracted on resume, consolidation merges
        strictly in `(chunk #0 -> chunk #1)` order and prunes finalized `schema_chunks` rows.
        """
        import sqlite3
        from typing import List, Optional
        from unittest.mock import patch
        from pydantic import BaseModel
        from src.mapping.schemas import SchemaMeta
        from src.mapping.pipeline import SemanticPrismStage5Pipeline

        class NarrativeSummary(BaseModel):
            primary_diagnosis: Optional[str] = None
            findings: Optional[List[str]] = None

        meta = SchemaMeta(
            name="NarrativeSummary",
            schema_cls=NarrativeSummary,
            source_file=Path("master_ontology.py"),
            module_name="master_ontology",
            is_top_level=True,
            is_child=False,
            referenced_models=set(),
        )

        with tempfile.TemporaryDirectory() as tmp:
            pipe = SemanticPrismStage5Pipeline(
                schema_path=Path(tmp),
                outputs_dir=Path(tmp),
                chunk_size_words=50,
                chunk_overlap_words=0,
                enable_triage=False,
                print_checkpoints=False,
            )

            # Pre-populate cached result for chunk #1 (simulating an interrupted prior run)
            tail_inst = NarrativeSummary(primary_diagnosis="TAIL_DIAGNOSIS_CHUNK_1", findings=["tail_finding"])
            pipe.tracker.save_chunk_result("doc_multi", meta, chunk_idx=1, instance=tail_inst)

            # Craft a 2-chunk document (~80 words -> chunk #0 = 50 words, chunk #1 = 30 words)
            doc_text = ("opening_word " * 50) + ("closing_word " * 30)

            def _fake_prism_run(*, input_data, on_chunk_processed=None, **kwargs):
                results = []
                for item in input_data:
                    rec = {
                        "record_id": item["id"],
                        "id": item["id"],
                        "parsed_items": [
                            {"primary_diagnosis": "OPENING_DIAGNOSIS_CHUNK_0", "findings": ["opening_finding"]}
                        ],
                    }
                    if on_chunk_processed is not None:
                        on_chunk_processed(rec)
                    results.append(rec)
                return results

            with patch.object(pipe, "_ensure_engine_loaded", return_value=None), patch.object(
                pipe.prism, "run", side_effect=_fake_prism_run
            ) as mock_run:
                pipe.run_extraction([{"id": "doc_multi", "text": doc_text}], [meta], dry_run=False)
                # Only chunk #0 should have been sent to PrismRunner; chunk #1 was resumed from SQLite
                self.assertEqual(mock_run.call_count, 1)
                sent_inputs = mock_run.call_args.kwargs["input_data"]
                self.assertEqual(len(sent_inputs), 1)
                self.assertIn("::chunk_0::", sent_inputs[0]["id"])

            out_file = pipe.tracker.get_output_file("doc_multi", meta)
            self.assertTrue(out_file.is_file())
            consolidated = json.loads(out_file.read_text(encoding="utf-8"))

            # Scalar `primary_diagnosis` MUST come from chunk #0, and `findings` MUST be ordered [chunk #0, chunk #1]
            self.assertEqual(consolidated["primary_diagnosis"], "OPENING_DIAGNOSIS_CHUNK_0")
            self.assertEqual(consolidated["findings"], ["opening_finding", "tail_finding"])

            # Finalized `schema_chunks` rows for ("doc_multi", meta.qualified_name) should be pruned
            pipe.tracker.close()
            conn = sqlite3.connect(str(pipe.tracker.db_path))
            remaining = conn.execute(
                "SELECT COUNT(*) FROM schema_chunks WHERE doc_id = ? AND qualified_name = ?",
                ("doc_multi", meta.qualified_name),
            ).fetchone()[0]
            conn.close()
            self.assertEqual(remaining, 0)


class TestStage5SchemaDrivenRelationalProjection(unittest.TestCase):
    def test_cardinality_coercion_and_overlap_child_dedup(self) -> None:
        """
        Verifies upstream single-item <-> list coercion across str, int, bool, Enum, and
        ChildModel fields, plus chunk-overlap subsumption merging on List[ChildModel].
        """
        with tempfile.TemporaryDirectory() as tmp:
            schema_file = Path(tmp) / "clinical_rx.py"
            schema_file.write_text(
                "from enum import Enum\n"
                "from typing import List, Optional\n"
                "from pydantic import BaseModel, Field\n\n"
                "class RouteEnum(str, Enum):\n"
                "    ORAL = 'Oral'\n"
                "    IV = 'IV'\n"
                "    OTHER = 'Other'\n\n"
                "class VitalsBlock(BaseModel):\n"
                "    '''1:1 nested vitals.'''\n"
                "    heart_rate: Optional[int] = Field(default=None, description='BPM')\n\n"
                "class MedicationItem(BaseModel):\n"
                "    '''Single medication entry.'''\n"
                "    drug_name: Optional[str] = Field(default=None, description='Drug name')\n"
                "    dose_mg: Optional[float] = Field(default=None, description='Dose in mg')\n"
                "    route: Optional[RouteEnum] = Field(default=None, description='Route')\n"
                "    frequency: Optional[str] = Field(default=None, description='Schedule')\n\n"
                "class ClinicalRxPanel(BaseModel):\n"
                "    '''Top-level clinical panel.'''\n"
                "    patient_age: Optional[int] = Field(default=None, description='Age in years')\n"
                "    adherent: Optional[bool] = Field(default=None, description='Adherence flag')\n"
                "    chief_complaint: Optional[str] = Field(default=None, description='Primary complaint')\n"
                "    vitals: Optional[VitalsBlock] = Field(default=None, description='Vitals')\n"
                "    triggers: Optional[List[str]] = Field(default=None, description='Reported triggers')\n"
                "    medications: Optional[List[MedicationItem]] = Field(default=None, description='Medications')\n",
                encoding="utf-8",
            )

            metas = {m.name: m for m in load_schemas(schema_file)}
            panel_cls = metas["ClinicalRxPanel"].schema_cls
            med_cls = metas["MedicationItem"].schema_cls

            # Singleton emitted for List[str] & List[ChildModel]; [scalar] emitted for scalar/1:1 fields; numeric string & null-like string
            coerced = panel_cls.model_validate(
                {
                    "patient_age": ["42"],
                    "adherent": ["yes"],
                    "chief_complaint": "N/A",
                    "vitals": [{"heart_rate": "78"}],
                    "triggers": "sleep deprivation",
                    "medications": {"drug_name": "Sertraline", "dose_mg": "50", "route": "oral"},
                }
            )
            self.assertEqual(coerced.patient_age, 42)
            self.assertIs(coerced.adherent, True)
            self.assertIsNone(coerced.chief_complaint)
            self.assertEqual(coerced.vitals.heart_rate, 78)
            self.assertEqual(coerced.triggers, ["sleep deprivation"])
            self.assertEqual(len(coerced.medications), 1)
            self.assertEqual(coerced.medications[0].route.value, "Oral")

            # Overlap subsumption: chunk 0 has partial Sertraline 50mg; chunk 1 overlap has Sertraline 50mg daily + distinct Melatonin 3mg
            c0 = panel_cls(
                triggers=["Academic Stress"],
                medications=[med_cls(drug_name="Sertraline", dose_mg=50.0)],
            )
            c1 = panel_cls(
                triggers=["academic stress", "Insomnia"],
                medications=[
                    med_cls(drug_name="sertraline", dose_mg=50.0, route="Oral", frequency="daily"),
                    med_cls(drug_name="Melatonin", dose_mg=3.0, route="Oral"),
                ],
            )
            merged = merge_pydantic_instances([c0, c1], panel_cls)
            self.assertEqual(merged.triggers, ["Academic Stress", "Insomnia"])
            self.assertEqual(len(merged.medications), 2)
            self.assertEqual(merged.medications[0].drug_name, "Sertraline")
            self.assertEqual(merged.medications[0].frequency, "daily")
            self.assertEqual(merged.medications[1].drug_name, "Melatonin")

    def test_schema_driven_relational_hierarchy_wide_types_fk_views_and_dictionary(self) -> None:
        """
        End-to-end verification of:
          1. Full cohort in `documents` & `consolidated_wide` vs populated-only per-schema tables.
          2. Exact original `source_id` preservation (spaces, slashes, parentheses, `__`).
          3. Unpopulated schema fields retained in exact schema order.
          4. 1:1 inline flattening, 1:N field-named scalar lists, and 1:N:M grandchild normalization.
          5. SQLite PRIMARY KEY + FOREIGN KEY integrity (`PRAGMA foreign_key_check`), `v_<Schema>` views,
             `schema_catalog`, `column_dictionary`, and `data_dictionary.csv`.
          6. Type-invariant `consolidated_wide` (`List[Enum]` `1/0/NULL` indicators, `__min`/`__max`/`__mean`,
             `__any`) and true nullable Parquet `boolean`/`Int64`/`Float64` dtypes.
        """
        import pandas as pd
        import sqlite3
        from src.mapping import DataAggregator, ResumeTracker, get_top_level_schemas, load_schemas

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            schema_file = root / "master_ontology.py"
            schema_file.write_text(
                "from enum import Enum\n"
                "from typing import List, Optional\n"
                "from pydantic import BaseModel, Field\n\n"
                "class DiagnosisCategory(str, Enum):\n"
                "    ADHD = 'ADHD'\n"
                "    ANXIETY = 'Generalized Anxiety'\n"
                "    OTHER = 'Other'\n\n"
                "class SeverityLevel(str, Enum):\n"
                "    MILD = 'Mild'\n"
                "    SEVERE = 'Severe'\n"
                "    OTHER = 'Other'\n\n"
                "class VitalSigns(BaseModel):\n"
                "    '''1:1 vital signs block.'''\n"
                "    systolic_bp: Optional[int] = Field(default=None, description='Systolic BP mmHg')\n"
                "    diastolic_bp: Optional[int] = Field(default=None, description='Diastolic BP mmHg')\n\n"
                "class AdverseEvent(BaseModel):\n"
                "    '''Repeated adverse event child model with nested 1:N:M interventions list.'''\n"
                "    event_name: Optional[str] = Field(default=None, description='Adverse event label')\n"
                "    severity: Optional[SeverityLevel] = Field(default=None, description='Event severity')\n"
                "    treatment_related: Optional[bool] = Field(default=None, description='Drug causality')\n"
                "    onset_day: Optional[int] = Field(default=None, description='Day of onset')\n"
                "    interventions: Optional[List[str]] = Field(default=None, description='Actions taken')\n\n"
                "class ClinicalEncounter(BaseModel):\n"
                "    '''Comprehensive clinical encounter domain schema.'''\n"
                "    followup_needed: Optional[bool] = Field(default=None, description='Follow-up required')\n"
                "    unmentioned_biomarker: Optional[float] = Field(default=None, description='Never populated field')\n"
                "    vitals: Optional[VitalSigns] = Field(default=None, description='Baseline vitals')\n"
                "    diagnoses: Optional[List[DiagnosisCategory]] = Field(default=None, description='Confirmed diagnoses')\n"
                "    adverse_events: Optional[List[AdverseEvent]] = Field(default=None, description='Observed adverse events')\n",
                encoding="utf-8",
            )

            top_schemas = get_top_level_schemas(load_schemas(schema_file))
            self.assertEqual(len(top_schemas), 1)
            enc_meta = top_schemas[0]

            ext_dir = root / "05_extraction" / "extracts"
            tbl_dir = root / "05_extraction" / "aggregated_tables"
            tracker = ResumeTracker(ext_dir, mode="skip")

            # Complex document IDs with slashes, parentheses, spaces, and double underscores + 1 healthy control doc
            doc_complex_1 = "Subject 01 / Visit (Baseline)__ArmA"
            doc_complex_2 = "Subject 02 / Follow-Up"
            doc_control_3 = "Subject 03 (Healthy Control)"

            tracker.save_extraction(
                doc_complex_1,
                enc_meta,
                {
                    "followup_needed": True,
                    "vitals": {"systolic_bp": 122},
                    "diagnoses": ["ADHD", "Generalized Anxiety"],
                    "adverse_events": [
                        {
                            "event_name": "Insomnia",
                            "severity": "Mild",
                            "treatment_related": True,
                            "onset_day": 4,
                            "interventions": ["melatonin", "dose timing shift"],
                        },
                        {
                            "event_name": "Headache",
                            "severity": "Severe",
                            "treatment_related": False,
                            "onset_day": 10,
                            "interventions": ["acetaminophen"],
                        },
                    ],
                },
            )
            tracker.save_extraction(
                doc_complex_2,
                enc_meta,
                {
                    "followup_needed": False,
                    "adverse_events": [
                        {
                            "event_name": "Nausea",
                            "severity": "Mild",
                            "treatment_related": False,
                            "onset_day": 2,
                        }
                    ],
                },
            )
            tracker.save_extraction(doc_control_3, enc_meta, [])
            tracker.close()

            source_texts = {
                doc_complex_1: "Baseline clinical note with nine words for word count.",
                doc_complex_2: "Follow up clinical note.",
                doc_control_3: "Unremarkable healthy control visit.",
            }

            agg = DataAggregator(
                extracts_dir=ext_dir,
                tables_dir=tbl_dir,
                schemas=top_schemas,
                cohort_doc_ids=[doc_complex_1, doc_complex_2, doc_control_3],
                state_db_path=ext_dir.parent / "extraction_state.db",
                print_checkpoints=False,
            )
            stats = agg.run(source_texts=source_texts)

            # 1. Verify clean root vs subfolder layout
            self.assertTrue((tbl_dir / "aggregated_data.db").is_file())
            self.assertTrue((tbl_dir / "consolidated_wide.csv").is_file())
            self.assertTrue((tbl_dir / "consolidated_wide.parquet").is_file())
            self.assertTrue((tbl_dir / "data_dictionary.csv").is_file())
            self.assertTrue((tbl_dir / "relational_csv" / "documents.csv").is_file())
            self.assertTrue((tbl_dir / "relational_csv" / "ClinicalEncounter.csv").is_file())
            self.assertTrue((tbl_dir / "relational_csv" / "ClinicalEncounter__diagnoses.csv").is_file())
            self.assertTrue((tbl_dir / "relational_csv" / "ClinicalEncounter__adverse_events.csv").is_file())
            self.assertTrue(
                (tbl_dir / "relational_csv" / "ClinicalEncounter__adverse_events__interventions.csv").is_file()
            )
            self.assertTrue((tbl_dir / "relational_parquet" / "ClinicalEncounter.parquet").is_file())

            # 2. Verify full cohort (3 rows) in `documents` & `consolidated_wide`, populated-only (2 rows) in `ClinicalEncounter`
            self.assertEqual(stats["wide_rows"], 3)
            df_wide = pd.read_parquet(tbl_dir / "consolidated_wide.parquet")
            self.assertEqual(list(df_wide["source_id"]), [doc_complex_1, doc_complex_2, doc_control_3])
            self.assertEqual(list(df_wide["has_extracted_data"]), [True, True, False])

            # 3. Verify nullable Parquet dtypes (booleans stay boolean, NEVER degraded to 'True'/'False' strings!)
            self.assertEqual(str(df_wide["ClinicalEncounter__followup_needed"].dtype), "boolean")
            self.assertIs(bool(df_wide.loc[0, "ClinicalEncounter__followup_needed"]), True)
            self.assertIs(bool(df_wide.loc[1, "ClinicalEncounter__followup_needed"]), False)
            self.assertTrue(pd.isna(df_wide.loc[2, "ClinicalEncounter__followup_needed"]))

            # Unmentioned schema field is STILL present in exact schema order with Float64 dtype
            self.assertIn("ClinicalEncounter__unmentioned_biomarker", df_wide.columns)
            self.assertEqual(str(df_wide["ClinicalEncounter__unmentioned_biomarker"].dtype), "Float64")
            self.assertIn("ClinicalEncounter__vitals__diastolic_bp", df_wide.columns)

            # 4. Verify tri-state (1 / 0 / <NA>) List[Enum] indicator columns & type-invariant child rollups
            self.assertEqual(df_wide.loc[0, "ClinicalEncounter__diagnoses"], "ADHD; Generalized Anxiety")
            self.assertEqual(df_wide.loc[0, "ClinicalEncounter__diagnoses__has_adhd"], 1)
            self.assertEqual(df_wide.loc[0, "ClinicalEncounter__diagnoses__has_other"], 0)
            self.assertTrue(pd.isna(df_wide.loc[1, "ClinicalEncounter__diagnoses__has_adhd"]))
            self.assertTrue(pd.isna(df_wide.loc[2, "ClinicalEncounter__diagnoses__has_adhd"]))

            # Child numeric & boolean rollups stay numeric/boolean across 2-event doc_1 and 1-event doc_2
            self.assertEqual(df_wide.loc[0, "ClinicalEncounter__adverse_events__onset_day__min"], 4.0)
            self.assertEqual(df_wide.loc[0, "ClinicalEncounter__adverse_events__onset_day__max"], 10.0)
            self.assertEqual(df_wide.loc[0, "ClinicalEncounter__adverse_events__onset_day__mean"], 7.0)
            self.assertEqual(df_wide.loc[1, "ClinicalEncounter__adverse_events__onset_day__min"], 2.0)
            self.assertIs(bool(df_wide.loc[0, "ClinicalEncounter__adverse_events__treatment_related__any"]), True)
            self.assertIs(bool(df_wide.loc[1, "ClinicalEncounter__adverse_events__treatment_related__any"]), False)
            self.assertTrue(pd.isna(df_wide.loc[2, "ClinicalEncounter__adverse_events__treatment_related__any"]))

            # 5. Verify SQLite PK/FK integrity, field-named child column, 1:N:M grandchild join, and v_ClinicalEncounter view
            with sqlite3.connect(tbl_dir / "aggregated_data.db") as conn:
                conn.execute("PRAGMA foreign_keys = ON;")
                fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
                self.assertEqual(fk_violations, [])

                enc_rows = conn.execute("SELECT source_id, diagnoses__count, adverse_events__count FROM ClinicalEncounter ORDER BY rowid").fetchall()
                self.assertEqual(enc_rows, [(doc_complex_1, 2, 2), (doc_complex_2, 0, 1)])

                # Scalar list column is named `diagnoses` (NOT generic `value`)
                diag_cols = [r[1] for r in conn.execute("PRAGMA table_info(ClinicalEncounter__diagnoses)").fetchall()]
                self.assertEqual(diag_cols, ["source_id", "item_index", "diagnoses"])

                # Grandchild 1:N:M join query works cleanly without JSON parsing
                joined_iv = conn.execute(
                    """
                    SELECT ae.event_name, iv.interventions
                    FROM ClinicalEncounter__adverse_events ae
                    JOIN ClinicalEncounter__adverse_events__interventions iv
                      ON iv.source_id = ae.source_id AND iv.parent_item_index = ae.item_index
                    WHERE ae.source_id = ?
                    ORDER BY ae.item_index, iv.item_index
                    """,
                    (doc_complex_1,),
                ).fetchall()
                self.assertEqual(
                    joined_iv,
                    [("Insomnia", "melatonin"), ("Insomnia", "dose timing shift"), ("Headache", "acetaminophen")],
                )

                # Pre-built SQLite summary view `v_ClinicalEncounter` preserves exact parent row count (no Cartesian fan-out)
                view_rows = conn.execute(
                    "SELECT source_id, diagnoses__items, adverse_events__items FROM v_ClinicalEncounter"
                ).fetchall()
                self.assertEqual(len(view_rows), 2)
                self.assertEqual(view_rows[0], (doc_complex_1, "ADHD; Generalized Anxiety", "Insomnia; Headache"))

                # Self-documenting metadata tables exist and capture descriptions & Enum choices
                enum_doc_row = conn.execute(
                    "SELECT allowed_enum_values, description FROM column_dictionary "
                    "WHERE table_name = 'ClinicalEncounter__diagnoses' AND column_name = 'diagnoses'"
                ).fetchone()
                self.assertIn("ADHD; Generalized Anxiety; Other", enum_doc_row[0])
                self.assertEqual(enum_doc_row[1], "Confirmed diagnoses")

            # 6. Verify master pipeline summary discovers `relational_csv/` and `data_dictionary.csv`
            summary_txt, summary_json = generate_pipeline_summary(outputs_dir=root, total_duration=3.0)
            self.assertEqual(summary_json["stage_5_mapping"]["relational_csv_tables_count"], 5)
            self.assertTrue(summary_json["stage_5_mapping"]["data_dictionary_csv"])
            self.assertIn("5 relational CSV tables generated", summary_txt)


class TestStage1LargeScaleThemeClustering(unittest.TestCase):
    def test_large_scale_12k_theme_clustering_bounded_memory_and_compact_summary(self) -> None:
        """
        Verifies that Stage 1 Phase 2 (`ThemeClusteringEngine`) clusters >10,000 themes
        (e.g., 12,000 themes across 4 planted spherical clusters) using bounded-RAM
        Spherical Micro-Prototype Coarsening + Weighted Manifold Leiden and incremental MMR
        without allocating dense O(N^2) matrices, while keeping `all_themes` in memory for
        `theme_mapping_clusters.json` and writing a compact `clustering_summary.json`.
        """
        import numpy as np
        from unittest.mock import patch
        from src.extraction.clustering import ThemeClusteringEngine
        from src.extraction.pipeline import SemanticPrismStage1Pipeline

        n_themes = 12000
        dim = 64
        rng = np.random.default_rng(42)
        # 4 well-separated orthogonal cluster centers in 64-D
        centers = np.zeros((4, dim), dtype=np.float32)
        for c in range(4):
            centers[c, c * 16 : (c + 1) * 16] = 1.0
            centers[c] /= np.linalg.norm(centers[c])

        raw_themes = []
        synth_embs = np.empty((n_themes, dim), dtype=np.float32)
        for i in range(n_themes):
            c = i % 4
            vec = centers[c] + 0.08 * rng.standard_normal(dim).astype(np.float32)
            vec /= np.linalg.norm(vec)
            synth_embs[i] = vec
            raw_themes.append(
                {
                    "title": f"Topic_{c}_Theme_{i % 500}",
                    "description": f"Substantive clinical theme description for cluster {c} item {i}.",
                    "reasoning": "Grounded in narrative evidence.",
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s1_dir = root / "01_extraction"
            s1_dir.mkdir(parents=True)
            themes_path = s1_dir / "all_themes.json"
            themes_path.write_text(json.dumps(raw_themes), encoding="utf-8")

            engine = ThemeClusteringEngine(
                themes_path=themes_path,
                output_dir=s1_dir,
                exemplar_count=10,
                map_max_themes=50,
            )
            with patch.object(engine, "_compute_embeddings", return_value=synth_embs):
                res = engine.cluster_themes()

            active_part = engine.get_active_partition(res["partitions"])
            clusters = active_part["clusters"]
            self.assertEqual(len(clusters), 4)
            total_assigned = sum(c["count"] for c in clusters.values())
            self.assertEqual(total_assigned, n_themes)

            # Map payloads and reduce anchors have full descriptions intact
            map_payloads = engine.get_map_payload(max_themes_per_cluster=25)
            self.assertEqual(len(map_payloads), 4)
            for mp in map_payloads:
                self.assertEqual(mp["displayed_count"], 25)

            master_names = [f"Master Domain {idx}" for idx in range(4)]
            summary_path = engine.export_clustering_summary(
                master_themes=master_names,
                master_domain="Psychiatric Chatlogs",
                themes_signature="abc123def4567890",
            )
            disk_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(disk_summary["total_themes"], n_themes)
            for c_disk in disk_summary["partitions"]["dynamic_leiden"]["clusters"].values():
                self.assertNotIn("all_themes", c_disk)
                self.assertTrue(c_disk["all_themes_omitted_for_scale"])

            # In-memory `active_part` still retains `all_themes` so `_export_cluster_theme_mapping` maps all 12,000 themes
            pipe = SemanticPrismStage1Pipeline(outputs_dir=str(root), print_checkpoints=False)
            pipe._export_cluster_theme_mapping(active_part, master_names)
            mapping_data = json.loads((s1_dir / "theme_mapping_clusters.json").read_text(encoding="utf-8"))
            mapped_total = sum(len(v) for v in mapping_data.values())
            self.assertEqual(mapped_total, n_themes)


class TestStage1FastCompactTripleExtraction(unittest.TestCase):
    def test_compact_tuple_resolution_truncation_salvage_and_phatic_prefilter(self) -> None:
        """
        Verifies:
          1. Compact `[sent_id, subj, pred, obj, theme_id]` tuples map deterministically to
             exact verbatim `source_quote` and `theme_association`, with token-overlap fallback
             on out-of-range `sent_id` and full legacy verbose dict compatibility.
          2. Truncated JSON streams salvage all completed `[...]` tuples.
          3. Zero-entity-loss phatic filter drops pure conversational backchannels/greetings while
             preserving short clinical negations ('No seizures.'), named-entity greetings, and
             coalescing short Q&A replies so `len(quote) >= 35`.
        """
        from src.extraction import (
            CompactTripleExtractionResult,
            SemanticPrismStage1Pipeline,
            resolve_compact_triples,
            salvage_partial_compact_triples,
        )

        sent_map = {
            1: "Patient Leo presents with severe sleep-onset insomnia lasting 4 months.",
            2: "Psychometric WISC-V evaluation yielded a Full Scale IQ of 108.",
        }
        theme_id_map = {0: "Other", 1: "Sleep Disorders", 2: "Psychometric Assessment"}
        allowed_ci = {"sleep disorders": "Sleep Disorders", "psychometric assessment": "Psychometric Assessment", "other": "Other"}

        parsed_env = CompactTripleExtractionResult.model_validate(
            {
                "t": [
                    [1, "patient Leo", "presents with", "severe sleep-onset insomnia", 1],
                    [99, "WISC-V evaluation", "yielded Full Scale IQ of", "108", 2],
                    {"subject": "melatonin", "predicate": "improved", "object": "sleep latency", "sent_id": 1, "theme": "Sleep Disorders"},
                ]
            }
        )
        resolved = resolve_compact_triples(parsed_env.t, sent_map, theme_id_map, allowed_ci)
        self.assertEqual(len(resolved), 3)
        self.assertEqual(resolved[0].source_quote, sent_map[1])
        self.assertEqual(resolved[0].theme_association, "Sleep Disorders")
        # Out-of-range sid=99 automatically grounds to sentence #2 via lexical overlap
        self.assertEqual(resolved[1].source_quote, sent_map[2])
        self.assertEqual(resolved[1].theme_association, "Psychometric Assessment")
        self.assertEqual(resolved[2].source_quote, sent_map[1])

        # Verify PrismRunner UniversalOutputParser handles empty `{"t": []}` with success=True
        try:
            from prismrunner.schema import UniversalOutputParser

            empty_parse = UniversalOutputParser.parse('{"t": []}', model_cls=CompactTripleExtractionResult)
            self.assertTrue(empty_parse.success)
            self.assertEqual(len(empty_parse.items), 1)
        except ImportError:
            pass

        # Truncated JSON stream recovers all complete tuples before truncation point
        truncated_stream = '{"t": [[1, "patient Leo", "presents with", "insomnia", 1], [2, "WISC-V", "yielded", "108", 2], [2, "broken'
        salvaged = salvage_partial_compact_triples(truncated_stream)
        self.assertEqual(len(salvaged), 2)
        salvaged_triples = resolve_compact_triples(salvaged, sent_map, theme_id_map, allowed_ci)
        self.assertEqual(salvaged_triples[1].object, "108")

        # Zero-entity-loss phatic pre-filter invariants
        self.assertTrue(SemanticPrismStage1Pipeline._is_pure_phatic_filler_line("Assistant: Hello! How can I help you today?"))
        self.assertTrue(SemanticPrismStage1Pipeline._is_pure_phatic_filler_line("User: Okay, got it, thanks so much!"))
        self.assertTrue(SemanticPrismStage1Pipeline._is_pure_phatic_filler_line("No worries!"))
        # Must NEVER strip clinical negations, digits, or lines introducing named entities/acronyms
        self.assertFalse(SemanticPrismStage1Pipeline._is_pure_phatic_filler_line("Patient: No seizures."))
        self.assertFalse(SemanticPrismStage1Pipeline._is_pure_phatic_filler_line("No."))
        self.assertFalse(SemanticPrismStage1Pipeline._is_pure_phatic_filler_line("Denies fever."))
        self.assertFalse(SemanticPrismStage1Pipeline._is_pure_phatic_filler_line("Hi Dr. Patel, my son Leo has anxiety."))
        self.assertFalse(SemanticPrismStage1Pipeline._is_pure_phatic_filler_line("Yes, ADHD."))

        chat_doc = (
            "Assistant: Hello! How can I help you today?\n"
            "Hi Dr. Patel, my 9-year-old son Leo wakes up screaming nightly.\n"
            "User: Thanks!\n"
            "## Neurological Review\n"
            "Clinician: Any history of febrile convulsions?\n"
            "Patient: No seizures.\n"
        )
        chunks = SemanticPrismStage1Pipeline._prepare_indexed_triple_chunks(
            chat_doc, max_words=600, overlap_words=30, prefilter_phatic=True
        )
        self.assertEqual(len(chunks), 1)
        joined_raw = chunks[0]["raw_chunk_text"]
        self.assertNotIn("How can I help you today", joined_raw)
        self.assertIn("9-year-old son Leo", joined_raw)
        self.assertIn("No seizures.", joined_raw)
        # Coalesced short Q&A ensures every numbered span >= 35 characters for Stage 4 observations
        for s_txt in chunks[0]["sent_map"].values():
            self.assertGreaterEqual(len(s_txt), 35)

    def test_wave_execution_triple_model_handoff_stratified_sampling_and_stage2_contract(self) -> None:
        """
        Verifies:
          1. Wave-based Phase 3 execution (`triple_wave_docs=2`) with dedicated `triple_model_name`
             (`Qwen/Qwen2.5-7B-Instruct`) unloads Phase 1/2 engine, uses `<2048` `max_new_tokens`,
             omits `{schema_block}`, and unloads dedicated engine upon completion.
          2. Theme-stratified discovery sampling (`triple_discovery_max_docs=6` across 20 skewed docs)
             guarantees minority Master Theme coverage, reuses cached `*_triplets.json`, persists
             `triple_discovery_selected_docs.json`, and outputs 6-key JSON records valid for Stage 2.
        """
        from unittest.mock import MagicMock, patch
        from src.extraction import CompactTripleExtractionResult, MasterThemeSynthesisResult, SemanticPrismStage1Pipeline
        from src.refinement.schemas import RawTriple as Stage2RawTriple

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipe = SemanticPrismStage1Pipeline(
                model_name="Qwen/Qwen3.6-27B",
                triple_model_name="Qwen/Qwen2.5-7B-Instruct",
                triple_discovery_max_docs=6,
                triple_wave_docs=2,
                outputs_dir=str(root),
                print_checkpoints=False,
            )
            pipe.context.master_themes = MasterThemeSynthesisResult(
                master_domain="Pediatric Psychiatry",
                master_themes=["Majority Anxiety Theme", "Rare Metabolic Theme"],
            )

            # Seed theme_mapping_clusters.json + per-doc themes: 17 majority docs + 3 rare minority docs
            mapping = {
                "Majority Anxiety Theme": [{"raw_theme": "School Anxiety", "confidence": "high"}],
                "Rare Metabolic Theme": [{"raw_theme": "Mitochondrial Biomarker", "confidence": "high"}],
            }
            (pipe.out_dir / "theme_mapping_clusters.json").write_text(json.dumps(mapping), encoding="utf-8")
            (pipe.out_dir / "master_themes.json").write_text(
                pipe.context.master_themes.model_dump_json(indent=2), encoding="utf-8"
            )

            docs = []
            for i in range(17):
                did = f"maj_doc_{i:02d}"
                (pipe.themes_dir / f"{did}_themes.json").write_text(
                    json.dumps([{"title": "School Anxiety", "description": "Anxiety"}]), encoding="utf-8"
                )
                docs.append({
                    "id": did,
                    "text": f"Patient {i} exhibits severe school separation anxiety and morning panic attacks during classroom drop-off.",
                })
            for j in range(3):
                did = f"rare_doc_{j:02d}"
                (pipe.themes_dir / f"{did}_themes.json").write_text(
                    json.dumps([{"title": "Mitochondrial Biomarker", "description": "Metabolic"}]), encoding="utf-8"
                )
                docs.append({
                    "id": did,
                    "text": f"Laboratory panel {j} revealed elevated serum lactate concentration and carnitine deficiency.",
                })

            # Pre-cache 1 document on disk to verify resume integration
            pre_cached_triple = [{
                "subject": "patient 0",
                "predicate": "exhibits",
                "object": "separation anxiety",
                "source_quote": docs[0]["text"],
                "theme_association": "Majority Anxiety Theme",
                "source_document": "maj_doc_00",
            }]
            (pipe.triples_dir / "maj_doc_00_triplets.json").write_text(json.dumps(pre_cached_triple), encoding="utf-8")

            # Simulate loaded Phase 1/2 main engine to verify clean unload before dedicated triple engine runs
            pipe.prism.engine = object()
            pipe.prism.unload = MagicMock()

            fake_triple_prism = MagicMock()
            fake_triple_prism.engine = object()
            fake_triple_prism.context_window = 32768
            fake_triple_prism.tokenizer = None
            run_calls = []

            def _fake_triple_run(**kwargs):
                run_calls.append(kwargs)
                on_chunk = kwargs.get("on_chunk_processed")
                out = []
                for row in kwargs["input_data"]:
                    # Verify no `{schema_block}` placeholder or verbose schema dump leaked into prompt
                    self.assertNotIn("{schema_block}", kwargs["prompt_template"]["prompt"])
                    self.assertIn("<source_text>\n[1]", row["text"])
                    theme_idx = 2 if "rare_doc" in row["doc_id"] else 1
                    res = {
                        "record_id": row["chunk_uid"],
                        "parse_success": True,
                        "parsed_items": [
                            CompactTripleExtractionResult(
                                t=[[1, f"entity_{row['doc_id']}", "demonstrates", "clinical finding", theme_idx]]
                            )
                        ],
                    }
                    if on_chunk:
                        on_chunk(res)
                    out.append(res)
                return out

            fake_triple_prism.run.side_effect = _fake_triple_run

            with patch.object(pipe, "_build_prism_instance", return_value=fake_triple_prism) as mock_build:
                all_triples = pipe.extract_triples_across_documents(docs, dry_run=False)

            # Main 27B engine unloaded once, 7B triple engine built, executed in waves of <=2 docs, and unloaded
            pipe.prism.unload.assert_called_once_with(clear_cache=True)
            mock_build.assert_called_once_with("Qwen/Qwen2.5-7B-Instruct")
            fake_triple_prism.unload.assert_called_once()

            # 6 selected docs total - 1 pre-cached = 5 pending docs -> ceil(5 / 2) = 3 waves!
            self.assertEqual(len(run_calls), 3)
            for call_kw in run_calls:
                self.assertLess(call_kw["max_new_tokens"], 2048)
                self.assertEqual(call_kw["max_new_tokens"], 896)  # 7B mid-tier compact budget
                self.assertFalse(call_kw["dedup"])

            # Verify stratified selection guaranteed minority Rare Metabolic Theme representation
            sel_meta = json.loads((pipe.out_dir / "triple_discovery_selected_docs.json").read_text(encoding="utf-8"))
            self.assertEqual(sel_meta["selected_count"], 6)
            rare_selected = [d_id for d_id in sel_meta["selected_doc_ids"] if d_id.startswith("rare_doc_")]
            self.assertGreaterEqual(len(rare_selected), 2)

            # Verify every aggregated triple in original_triplets.json validates directly against Stage 2 RawTriple
            self.assertEqual(len(all_triples), 6)
            for tr in all_triples:
                s2_obj = Stage2RawTriple(**tr)
                self.assertTrue(len(s2_obj.source_quote) >= 35)
                self.assertIn(s2_obj.theme_association, {"Majority Anxiety Theme", "Rare Metabolic Theme"})

            # Verify pipeline summary reports dedicated Phase 3 Triple Model & Stratified Triple Docs
            summary_txt, summary_json = generate_pipeline_summary(outputs_dir=root, total_duration=4.0)
            self.assertEqual(summary_json["stage_1_extraction"]["triple_model_used"], "Qwen/Qwen2.5-7B-Instruct")
            self.assertIn("Phase 3 Triple Model: Qwen/Qwen2.5-7B-Instruct", summary_txt)
            self.assertIn("Stratified Triple Docs: 6", summary_txt)

    def test_cpu_clause_localization_eliminates_compound_sentence_bleed_and_citations(self) -> None:
        """
        Verifies that multi-clause compound sentences (and assistant citation tags like `【turn0news6】`)
        are localized on CPU down to each triple's narrow supporting clause (`>= 15` chars) so unrelated
        clauses never dilute Stage 2 `contextual_fidelity` or bleed into Stage 4 community quote blobs,
        while preserving shared negation verbs (`denies`) on coordinated objects.
        """
        from src.extraction import (
            SemanticPrismStage1Pipeline,
            localize_triple_source_quote,
            resolve_compact_triples,
        )

        compound_sent = (
            "The NFL is reviewing these issues, and while Nacua has returned to practice "
            "after a minor groin injury, his availability for the upcoming season opener "
            "against the San Francisco 49ers remains uncertain. "
            "\u3010turn0news6\u3011\u3010turn0news5\u3011\u3010turn0news3\u3011\u3010turn0news2\u3011"
        )
        sent_map = {1: compound_sent}
        theme_id_map = {0: "Other", 1: "Legal Governance", 2: "Clinical Assessment"}
        allowed_ci = {"other": "Other", "legal governance": "Legal Governance", "clinical assessment": "Clinical Assessment"}

        tuples = [
            [1, "NFL", "is reviewing", "issues regarding {PERSON}", 1],
            [1, "Nacua", "has returned to", "practice", 0],
            [1, "Nacua", "suffered from", "minor groin injury", 2],
            [1, "{PERSON}", "suffered from", "minor groin injury", 2],
            [1, "availability for upcoming season opener", "remains", "uncertain", 0],
        ]
        resolved = resolve_compact_triples(tuples, sent_map, theme_id_map, allowed_ci)
        self.assertEqual(len(resolved), 5)

        # 1. Clause 1 isolated cleanly (no groin injury, no 49ers, no citation brackets)
        self.assertEqual(resolved[0].source_quote, "The NFL is reviewing these issues")
        # 2. Clause 2a isolated cleanly (no NFL, no groin injury, no 49ers)
        self.assertEqual(resolved[1].source_quote, "Nacua has returned to practice")
        # 3. Clause 2b isolated cleanly for both named entity and `{PERSON}` subject
        self.assertEqual(resolved[2].source_quote, "after a minor groin injury")
        self.assertEqual(resolved[3].source_quote, "after a minor groin injury")
        # 4. Clause 3 isolated cleanly (no NFL, no groin injury, no citation brackets)
        self.assertEqual(
            resolved[4].source_quote,
            "his availability for the upcoming season opener against the San Francisco 49ers remains uncertain",
        )
        for tr in resolved:
            self.assertNotIn("\u3010", tr.source_quote)
            self.assertGreaterEqual(len(tr.source_quote), 15)

        # 5. Clinical multi-clause vs. shared-verb negation preservation
        neg_list = "The patient denies suicidal ideation, homicidal intent, and auditory hallucinations."
        q_neg = localize_triple_source_quote(neg_list, "patient", "denies", "auditory hallucinations")
        self.assertIn("denies", q_neg.lower())
        self.assertIn("auditory hallucinations", q_neg.lower())

        clin_compound = "He denies chest pain, though he reports severe morning headaches after starting sertraline."
        self.assertEqual(
            localize_triple_source_quote(clin_compound, "patient", "denies", "chest pain"),
            "He denies chest pain",
        )
        q_headache = localize_triple_source_quote(clin_compound, "patient", "reports", "severe morning headaches")
        self.assertIn("reports severe morning headaches", q_headache)
        self.assertNotIn("chest pain", q_headache)
        self.assertNotIn("sertraline", q_headache)
        self.assertEqual(
            localize_triple_source_quote(clin_compound, "patient", "started", "sertraline"),
            "after starting sertraline",
        )

        # 6. Retroactive `aggregate_triplets` localization cleans pre-existing compound quotes & citation tags
        with tempfile.TemporaryDirectory() as tmp:
            pipe = SemanticPrismStage1Pipeline(outputs_dir=tmp, print_checkpoints=False)
            preexisting = [
                {
                    "subject": "{PERSON}",
                    "predicate": "suffered from",
                    "object": "minor groin injury",
                    "source_quote": compound_sent,
                    "theme_association": "Clinical Assessment",
                    "source_document": "1",
                }
            ]
            (pipe.triples_dir / "1_triplets.json").write_text(json.dumps(preexisting), encoding="utf-8")
            agg = pipe.aggregate_triplets()
            self.assertEqual(len(agg), 1)
            self.assertEqual(agg[0]["source_quote"], "after a minor groin injury")


if __name__ == "__main__":
    unittest.main()

