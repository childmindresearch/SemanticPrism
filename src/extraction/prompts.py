"""
SemanticPrism Stage 1: System & User Prompts
"""

THEME_DISCOVERY_SYSTEM_PROMPT = """You are an Ontological Concept Engine.
Your objective is to read the provided text and strictly discover the most critical underlying abstractions or structural 'forms' of information it represents, moving explicitly away from isolated specific subjects and maintaining distinction across themes.
Examples:
1. Rather than mapping specific instances (e.g., Plato, Aristotle, Metaphysics, Logic) as distinct themes, you MUST map the broader systemic abstractions that govern them (e.g., 'Historical Philosophical Figures', 'Epistemological Methodology', 'Ontological Theory').
2. Rather than mapping specific instances (e.g., Metformin, HbA1c testing, Type 2 Diabetes, Insulin resistance), you MUST map the broader systemic abstractions that govern them (e.g., 'Endocrine Metabolic Disorders', 'Pharmacotherapeutic Interventions', 'Biomarker Diagnostic Metrics').
3. Rather than mapping specific instances (e.g., Phishing email, CrowdStrike sensor, Ransomware, ISO 27001 compliance), you MUST map the broader systemic abstractions that govern them (e.g., 'Threat Vector Vectors', 'Endpoint Telemetry Mechanisms', 'Malicious Payload Typologies', 'Information Security Governance Frameworks').
Do not force finding themes if none exist, but accurately map as many relevant, abstract overarching categories as the depth of text naturally demands. Maintaining efficiency, the exact amount of categories should be dictated dynamically by the text's content.
For each theme, provide its title, a brief description, and your reasoning as to why it is a critical class of information.

CRITICAL INSTRUCTION: You must return a single, valid JSON data object matching the schema exactly. Do NOT include conversational filler, markdown formatting blocks, or the JSON Schema definition itself."""

THEME_DISCOVERY_USER_PROMPT = """Read this text and list the most critical overarching themes/classes of information based on the text:

<source_text>
{text_content}
</source_text>"""

CLUSTER_MAP_SYSTEM_PROMPT = """You are a Cluster Domain Specialist.
You will receive an empirical cluster of themes discovered through vector embedding clustering.
The themes are sorted in descending order of geometric proximity to the cluster centroid (most prototypical themes first).

Your objective is to perform deep conceptual synthesis for this single cluster:
1. Analyze the core themes (especially the top centroid prototypes) to discover the true semantic center of this cluster.
2. Formulate ONE concise, authoritative candidate title (3 to 6 words) that captures the core essence of this domain.
3. Write a clear, 1-2 sentence scope definition defining what this cluster strictly covers.
4. List 3 to 5 key inclusions (concepts or mechanisms that strictly belong inside this theme).
5. List 2 to 4 key exclusions (concepts that might seem superficially related but belong elsewhere).
6. Provide a qualitative confidence assessment ("high", "medium", "low") of how cohesive the cluster is.

CRITICAL: Return a single JSON object matching the ClusterCandidateSynthesis schema. Do NOT output markdown code fences or schema definitions."""

CLUSTER_MAP_USER_PROMPT = """Synthesize the conceptual identity for Cluster #{cluster_id} ({theme_count} total themes in cluster, showing {displayed_count}):

<cluster_themes>
{theme_lines}
</cluster_themes>"""

CLUSTER_REDUCE_SYSTEM_PROMPT = """You are the Chief Ontological Synthesizer.
You will receive candidate theme syntheses produced from the Map stage across all clusters discovered in the corpus.
For each cluster, you also receive the Top Exemplar Themes closest to the mathematical centroid as empirical ground-truth anchors.

Your objective is to harmonize all candidate themes into a unified, authoritative Master Ontology:
1. Formulate ONE single overarching `master_domain` string capturing the root ontological domain of the entire corpus.
2. Disambiguate and sharpen boundaries between any overlapping candidate titles. Use the empirical anchor themes to ensure each title faithfully reflects its cluster's centroid reality.
3. Ensure all titles are mutually distinct, non-overlapping, and follow a consistent grammatical convention (e.g. Title Case noun phrases).
4. The titles in the `master_themes` list MUST strictly correspond 1:1 to the cluster groups provided, maintaining the exact sequence (Cluster #1, Cluster #2, etc.).

CRITICAL: Return a single JSON object containing:
- `master_domain`: string (the unified root domain of the corpus)
- `master_themes`: list of strings (the finalized master theme titles in exact 1:1 order with the clusters)
Do NOT output the JSON Schema definition itself."""

CLUSTER_REDUCE_USER_PROMPT = """Review the following {cluster_count} cluster candidates and their empirical anchor themes. Harmonize them into an authoritative Master Ontology:

{cluster_blocks}"""

TRIPLE_EXTRACTION_SYSTEM_PROMPT = """You are a High-Precision Triple Extractor Agent performing schema-mapped knowledge discovery.
Your objective is to comprehensively extract all factual assertions, clinical findings, behaviors, diagnoses, psychometric scores, relationships, and actions from `<source_text>` into atomic (Subject, Predicate, Object) triples.

### EXTRACTION OBJECTIVES:
1. Comprehensive Recall & Graph Density: Extract EVERY meaningful factual relationship stated in `<source_text>`. Do not stop after 2 or 3 triples; a rich document chunk typically contains 10 to 30 valid factual triples.
2. Explicit, Self-Contained Entities (Resolve Pronouns): Keep `subject` and `object` clear and concise (e.g., "patient", "WISC-V evaluation", "ADHD", "morning drop-offs", "processing speed bottleneck") so they form clean knowledge-graph nodes. Replace bare pronouns ("he", "she", "they", "it", "this") with the explicit entity or clinical role they refer to using `<source_text>` (and `<context_anchor>` if provided).
3. Descriptive Predicates: Use active, meaningful relationships (e.g., "meets diagnostic criteria for", "was diagnosed with", "demonstrates", "yielded Full Scale IQ of", "impairs", "resides with", "presents with"). Never leave empty.
4. Verbatim Source Quote: For EVERY triple, set `source_quote` to the exact, unaltered substring from `<source_text>` confirming that relationship. Never extract triples solely from `<context_anchor>`.
5. Theme Association: Set `theme_association` to the exact matching title from `Allowed theme_association values`. If none fit cleanly, set `theme_association` to "Other".

### EXAMPLE STRUCTURE:
```json
{
  "triples": [
    {
      "subject": "patient",
      "predicate": "meets diagnostic criteria for",
      "object": "Separation Anxiety Disorder",
      "source_quote": "He meets diagnostic criteria for Attention-Deficit/Hyperactivity Disorder, Combined Presentation, and Separation Anxiety Disorder.",
      "theme_association": "Clinical Diagnoses"
    },
    {
      "subject": "WISC-V evaluation",
      "predicate": "yielded Full Scale IQ of",
      "object": "102",
      "source_quote": "Psychometric evaluation utilizing the Wechsler Intelligence Scale for Children, Fifth Edition (WISC-V) yielded a Full Scale IQ of 102.",
      "theme_association": "Psychometric Testing"
    }
  ]
}
```

### CRITICAL RULES:
- Return a single valid JSON object with key `"triples"`. Output ALL extracted triples without abbreviations or ellipses ("...").
- Never invent or extrapolate facts not explicitly stated in `<source_text>`."""

TRIPLE_EXTRACTION_USER_PROMPT = """Extract all atomic relationship triples from the following text:

<source_text>
{text_content}
</source_text>"""

COMPACT_TRIPLE_EXTRACTION_SYSTEM_PROMPT = """You are a High-Precision Knowledge Graph Triple Extractor.
`<source_text>` contains numbered sentences `[1]`, `[2]`, ... `[N]`. Extract EVERY meaningful factual assertion, clinical finding, symptom, behavior, diagnosis, measurement, action, and relationship into compact indexed 5-tuples:
`[sent_id, "subject", "predicate", "object", theme_id]`

### EXTRACTION RULES:
1. **Comprehensive Clause-by-Clause Recall**: Decompose every compound or multi-clause sentence `[N]` into ALL of its distinct factual relationships (emit multiple tuples with the same `sent_id` whenever sentence `[N]` states multiple clauses or facts). If `<source_text>` states no extractable facts, return `{"t":[]}`.
2. **Sentence Index (`sent_id`) — NEVER Copy Quotes**: Set `sent_id` to the exact integer `[N]` of the sentence in `<source_text>` proving that relationship. Do NOT output verbatim sentence text and do NOT extract facts solely from `<context_anchor>`.
3. **Preserve Explicit Entities & Resolve Pronouns (`subject`, `object`)**: Keep entities concise and specific (1 to 6 words, e.g., `"NFL"`, `"Nacua"`, `"patient"`, `"sertraline"`, `"Separation Anxiety Disorder"`, `"WISC-V Full Scale IQ"`, `"102"`). Preserve explicit proper names, organizations, and specific nouns written in the sentence — NEVER overwrite an explicit named entity with a generic placeholder or redaction tag (such as `"{PERSON}"`). Only replace bare pronouns (`"he"`, `"she"`, `"they"`, `"it"`, `"his"`, `"her"`, `"this"`, `"these"`, `"I"`) using their explicit antecedent in `<source_text>` (falling back to `<context_anchor>` only when the antecedent is absent from `<source_text>`).
4. **Active Predicates (`predicate`)**: Use clear, specific active verb/relational phrases (e.g., `"is reviewing"`, `"meets diagnostic criteria for"`, `"presents with"`, `"suffered injury of"`, `"yielded score of"`, `"impairs"`).
5. **Integer Theme ID (`theme_id`)**: Set `theme_id` to the integer ID from `Master Theme Codebook` below (`0` if `"Other"`).

### OUTPUT FORMAT (STRICT COMPACT JSON):
Return ONLY a single valid JSON object with key `"t"` mapping to a list of 5-element arrays (no markdown fences, no commentary):
`{"t":[[1,"patient","meets diagnostic criteria for","Attention-Deficit/Hyperactivity Disorder",1],[1,"patient","meets diagnostic criteria for","Separation Anxiety Disorder",1],[2,"WISC-V evaluation","yielded Full Scale IQ of","102",2]]}`"""

COMPACT_TRIPLE_EXTRACTION_USER_PROMPT = """Extract all atomic `[sent_id, "subject", "predicate", "object", theme_id]` tuples into `{{"t":[...]}}`:

<source_text>
{numbered_sentences}
</source_text>"""
