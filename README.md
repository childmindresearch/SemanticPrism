# SemanticPrism

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)

**SemanticPrism** turns unstructured text documents—such as clinical notes, research papers, incident reports, or interview summaries—into **clean, ready-to-analyze tables** (`CSV`, `Parquet`, and `SQLite`) and **validated Python schemas** (`Pydantic`).

Everything runs **100% locally on your own hardware** (powered by [PrismRunner](https://github.com/childmindresearch/PrismRunner)) with zero cloud APIs and no hand-written templates. Instead of asking an AI model to invent spreadsheet columns on the fly—which causes inconsistent column names and guessed values—SemanticPrism discovers the recurring concepts in your text first, compiles a clean Python schema (`master_ontology.py`), and then extracts structured tables with raw prose omitted by default.

---

## How It Works at a Glance

```mermaid
flowchart LR
    In(["📄 Your Text Files<br/>Parquet • CSV • JSON • TXT"])
    --> S1["1. Relational Extraction<br/>Finds Themes & Facts"]
    --> S2["2. Hypernym Lifting<br/>Merges Synonyms"]
    --> S3["3. Community Partitioning<br/>Groups Related Concepts"]
    --> S4["4. Schema Synthesis<br/>Writes Python Schemas"]
    --> S5["5. Tabular Projection<br/>Populates Clean Tables"]
    --> Out(["📊 Structured Outputs<br/>CSV • Parquet • SQLite"])
```

- **Stages 1–4 (One-Time Schema Discovery):** Reads a discovery set of documents and builds `outputs/04_synthesis/schemas/master_ontology.py`.
- **Stage 5 (Corpus Extraction):** Uses that frozen Python schema to extract normalized relational tables and a one-row-per-document wide table across your full dataset.

---

## Quickstart (3 Steps)

### Step 1: Install

Requires **Python 3.10+** and a GPU (NVIDIA CUDA or Apple Silicon recommended).

```bash
git clone https://github.com/childmindresearch/SemanticPrism.git
cd SemanticPrism
pip install -r requirements.txt
```

### Step 2: Configure `model_config.py`

Open **[model_config.py](model_config.py)** in the root folder—this is the **only file** you need to edit to pick your AI models and point to your data:

```python
# 1. Pick a GPU preset matching your hardware (presets are ready to uncomment in model_config.py)
MODEL_NAME      = "Qwen/Qwen3.6-27B"                 # Reads text & extracts records (Stages 1, 2 & 5)
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"           # Groups similar concepts (Stages 1–3)
CODER_MODEL     = "Qwen/Qwen2.5-Coder-32B-Instruct"  # Writes Python schemas (Stage 4)

# 2. Point to your discovery documents (used in Stages 1–4 to learn topics & build schemas)
INPUT_PATH  = "inputs/testdocs.parquet"              # .parquet, .csv, .json, .jsonl, or folder of .txt files
ID_COLUMN   = "unique_val"                           # Column with each document's unique ID
TEXT_COLUMN = "report"                               # Column with the document text

# 3. Point to the documents you want extracted into final tables (Stage 5)
STAGE5_INPUT_PATH  = "inputs/testdocs.parquet"       # Can match INPUT_PATH or point to a larger dataset
STAGE5_ID_COLUMN   = "unique_val"
STAGE5_TEXT_COLUMN = "report"
```

| Your GPU Memory (VRAM) | Preset in `model_config.py` |
| :--- | :--- |
| **8–12 GB** *(Laptop / Small GPU)* | Uncomment the **Lightweight** preset (`Qwen2.5-3B` + `MiniLM` + `Coder-7B`) |
| **16–24 GB** *(Workstation GPU)* | Uncomment the **Mid-Range** preset (`Qwen2.5-7B` + `bge-large` + `Coder-7B`) |
| **48–60 GB** *(Server GPU)* | Uncomment the **Standard Server** preset (`Qwen3.6-27B` + `bge-large` + `Coder-14B`) |
| **80 GB+** *(Large Server GPU)* | Ready out of the box (uses default `27B` + `32B` models) |

> **Try it right away:** `inputs/testdocs.parquet` contains 15 synthetic, fictional sample reports (zero real patient data), so you can test the full pipeline immediately before plugging in your own dataset.

### Step 3: Run

**Run the entire pipeline (Stages 1 through 5):**
```bash
python3 run_pipeline.py
```

**Common shortcuts:**
```bash
# Build the Python schema only (Stages 1–4), so you can inspect master_ontology.py first:
python3 run_pipeline.py --stages 1 2 3 4

# Extract tables on a dataset using an existing schema (Stage 5 only):
python3 run_pipeline.py --stages 5

# Or run any individual stage script directly from `stages/`:
python3 stages/run_stage_1_extraction.py
python3 stages/run_stage_2_refinement.py
python3 stages/run_stage_3_topology.py
python3 stages/run_stage_4_synthesis.py
python3 stages/run_stage_5_mapping.py
```

> **Automatic Resume:** Long runs save progress automatically. If interrupted, simply re-run the same command to pick up right where it left off (pass `--overwrite` to start fresh).

---

## Where to Find Your Results (`outputs/`)

| Output Path | What You Get |
| :--- | :--- |
| `outputs/05_extraction/aggregated_tables/consolidated_wide.csv` *(and `.parquet`)* | **Main analysis table:** 1 row per document across all extracted fields (raw source text excluded by default for privacy). |
| `outputs/05_extraction/aggregated_tables/aggregated_data.db` | **SQLite database** containing normalized parent/child tables plus `consolidated_wide`. |
| `outputs/04_synthesis/schemas/master_ontology.py` | **Compiled Python schema:** Human-readable `Pydantic` classes and `Enum` lists discovered from your text (editable before running Stage 5). |
| `outputs/03_topology/visuals/*.html` | **Interactive browser visuals:** Open `cluster_3d_galaxy_visualization.html` or `reduced_core_graph.html` in any browser to explore discovered concept clusters. |
| `outputs/pipeline_summary.txt` *(and `.json`)* | **Run summary:** Models used, execution time, discovered schemas, and final table row/column counts. |

---

## What Each Stage Does

1. **Stage 1 — Relational Extraction (`stages/run_stage_1_extraction.py`):** Scans your documents to identify broad recurring themes, then extracts grounded *Subject – Predicate – Object* facts linked to exact source sentences.
2. **Stage 2 — Hypernym Lifting (`stages/run_stage_2_refinement.py`):** Groups different phrasings of the same idea (for example, *"heart attack"* and *"myocardial infarction"*) using vector embeddings and maps each group to one clean parent term.
3. **Stage 3 — Community Partitioning (`stages/run_stage_3_topology.py`):** Builds a concept network, sets aside generic filler nouns (like *"patient"* or *"person"*), separates distinct topic clusters without using any LLM calls, and ranks core vs. supporting concepts.
4. **Stage 4 — Schema Synthesis (`stages/run_stage_4_synthesis.py`):** Turns each topic cluster into validated Python `Pydantic` classes and `Enum` category lists (each with a safe `'Other'` catch-all), saving the unified schema to `master_ontology.py`.
5. **Stage 5 — Tabular Projection (`stages/run_stage_5_mapping.py`):** Reads your target dataset in `3,000`-word windows, extracts structured fields against `master_ontology.py` (leaving unmentioned fields as `None` instead of guessing), and exports `CSV`, `Parquet`, and `SQLite` tables.

---

## Repository Structure

```text
SemanticPrism/
├── model_config.py             # Start here: set your AI models and input files
├── run_pipeline.py             # Main command to run all (or selected) stages
├── stages/                     # Standalone runners for each individual stage
│   ├── run_stage_1_extraction.py
│   ├── run_stage_2_refinement.py
│   ├── run_stage_3_topology.py
│   ├── run_stage_4_synthesis.py
│   └── run_stage_5_mapping.py
├── inputs/                     # Synthetic sample documents for quick testing
├── configs/                    # Optional advanced settings (topology.yaml & AST_toggle.py)
├── src/                        # Core implementation modules for Stages 1–5
├── docs/                       # Detailed mathematical & AST reference guides
└── tests/                      # Fast CPU unit tests
```

---

## Optional Fine-Tuning & Documentation

Most users never need to change anything outside `model_config.py`. For advanced customization:
- **[configs/topology.yaml](configs/topology.yaml):** Adjust how broad or granular discovered schemas are (`"macro"`, `"balanced"`, or `"granular"`).
- **[configs/AST_toggle.py](configs/AST_toggle.py):** Adjust maximum fields per class or maximum options per `Enum` (`15` by default).
- **[docs/Custom_Process.md](docs/Custom_Process.md)** & **[docs/AST_Sanitization_Rules.md](docs/AST_Sanitization_Rules.md):** Full mathematical details and AST compiler validation rules.

---

## Citation

If you use **SemanticPrism** in your research, please cite:

```bibtex
@article{semanticprism2026,
  title   = {Semantic Prism: Unsupervised, Local-First Neuro-Symbolic Schema Induction for Text-to-Table Extraction},
  author  = {LoBue, David and {Child Mind Institute}},
  year    = {2026},
  url     = {https://github.com/childmindresearch/SemanticPrism}
}
```
