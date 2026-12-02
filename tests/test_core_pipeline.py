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


if __name__ == "__main__":
    unittest.main()

