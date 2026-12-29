"""
SemanticPrism Stage 1: Pydantic Schemas
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple
import json
import re
from pydantic import BaseModel, Field, field_validator, model_validator


class Theme(BaseModel):
    """Represents an isolated, high-level structural theme."""

    title: str = Field(description="The formal title of the extracted theme.")
    description: Optional[str] = Field(default="", description="A brief description of the theme.")
    reasoning: Optional[str] = Field(default="", description="Reasoning for classifying this as a critical theme.")

    @model_validator(mode="before")
    @classmethod
    def remap_and_clean(cls, data: Any) -> Any:
        if isinstance(data, str):
            return {"title": data.strip(), "description": "", "reasoning": ""}
        if isinstance(data, dict):
            title = data.get("title") or data.get("name") or data.get("theme") or data.get("theme_title") or ""
            desc = data.get("description") or data.get("desc") or data.get("summary") or data.get("scope") or ""
            reason = data.get("reasoning") or data.get("rationale") or data.get("justification") or data.get("reason") or ""
            return {
                "title": str(title).strip(),
                "description": str(desc).strip(),
                "reasoning": str(reason).strip(),
            }
        return data

    @field_validator("title")
    @classmethod
    def validate_title(cls, v: str) -> str:
        if not v or len(v.strip()) == 0:
            raise ValueError("Theme title cannot be empty")
        return v.strip()


class ThemeDiscoveryResult(BaseModel):
    """The aggregate output of the Theme Discovery phase."""

    themes: List[Theme] = Field(default_factory=list, description="List of themes discovered in the text.")

    @model_validator(mode="before")
    @classmethod
    def handle_raw_payloads(cls, data: Any) -> Any:
        if isinstance(data, list):
            return {"themes": data}
        if isinstance(data, dict):
            if "themes" not in data:
                for alt_key in ["discovered_themes", "theme_list", "raw_themes", "categories", "items", "results"]:
                    if alt_key in data and isinstance(data[alt_key], list):
                        data["themes"] = data[alt_key]
                        break
                else:
                    if any(k in data for k in ("title", "name", "theme", "theme_title")):
                        return {"themes": [data]}
        return data

    @field_validator("themes", mode="before")
    @classmethod
    def filter_and_salvage_themes(cls, v: Any) -> List[Any]:
        if not isinstance(v, list):
            return []
        valid_themes = []
        for item in v:
            try:
                if isinstance(item, str) and item.strip():
                    valid_themes.append(Theme(title=item.strip()))
                elif isinstance(item, dict):
                    valid_themes.append(Theme.model_validate(item))
                elif isinstance(item, Theme):
                    valid_themes.append(item)
            except Exception:
                pass
        return valid_themes


class ClusterCandidateSynthesis(BaseModel):
    """Intermediate candidate synthesis for an individual cluster produced during the Map phase."""

    cluster_id: int = Field(default=0, description="The numeric ID of the cluster.")
    candidate_title: str = Field(description="A concise, authoritative candidate title (3 to 6 words).")
    scope_definition: str = Field(default="", description="1-2 sentences defining what this cluster strictly covers.")
    key_inclusions: List[str] = Field(default_factory=list, description="Key concepts or mechanisms that strictly belong to this theme.")
    key_exclusions: List[str] = Field(default_factory=list, description="Concepts or mechanisms that might seem related but belong elsewhere.")
    confidence: Optional[str] = Field(default="high", description="Assessment of cluster coherence: high, medium, or low.")


class MasterThemeSynthesisResult(BaseModel):
    """The normalized global output consolidating multiple document themes."""

    master_domain: str = Field(description="The singular, overarching domain describing the entire corpus.")
    master_themes: List[str] = Field(description="The consolidated, deduplicated list of formal theme names.")


class RawTriple(BaseModel):
    """Extracts a high-fidelity subject-predicate-object relationship."""

    subject: str = Field(
        ...,
        description=(
            "The primary entity, actor, or concept (concise and explicit; resolve bare pronouns "
            "like 'he', 'she', 'it', or 'they' to their named referent in the text)."
        ),
    )
    predicate: str = Field(..., description="The active, specific relationship or action connecting subject and object.")
    object: str = Field(
        ...,
        description="The target entity, concept, outcome, or measured value (concise and explicit; avoid bare pronouns).",
    )
    source_quote: str = Field(default="", description="The EXACT, verbatim substring from the text confirming this relationship.")
    theme_association: Optional[str] = Field(default="Other", description="The master theme this triple most closely aligns with.")

    @model_validator(mode="before")
    @classmethod
    def align_keys(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "subject" not in data:
                for k in ("subj", "head", "entity", "source"):
                    if k in data:
                        data["subject"] = data[k]
                        break
            if "predicate" not in data:
                for k in ("pred", "relation", "relationship", "edge", "action"):
                    if k in data:
                        data["predicate"] = data[k]
                        break
            if "object" not in data:
                for k in ("obj", "tail", "target", "value"):
                    if k in data:
                        data["object"] = data[k]
                        break
            if "source_quote" not in data:
                for k in ("quote", "evidence", "sentence", "context"):
                    if k in data:
                        data["source_quote"] = data[k]
                        break
            if "theme_association" not in data:
                for k in ("theme", "master_theme", "category"):
                    if k in data:
                        data["theme_association"] = data[k]
                        break
        return data

    @field_validator("subject", "predicate", "object")
    @classmethod
    def prevent_empty(cls, v: Any) -> str:
        cleaned = re.sub(r"\s+", " ", str(v or "")).strip()
        if not cleaned:
            raise ValueError("Fields cannot be empty strings")
        return cleaned

    @field_validator("source_quote", mode="before")
    @classmethod
    def clean_source_quote(cls, v: Any) -> str:
        if v is None:
            return ""
        return strip_citation_artifacts(str(v))


_CITATION_ARTIFACT_RE = re.compile(
    r"(?:\u3010[^\u3011]{1,100}\u3011|\ue200[^\ue201]{0,200}\ue201|[\ue000-\uf8ff]+)"
)


def strip_citation_artifacts(text: str) -> str:
    """
    Removes machine web/tool citation tokens commonly embedded in assistant chatlogs
    (e.g., `【turn0news6】`, `【4:0†source】`, OpenAI PUA `\ue200cite\ue202...\ue201`) while
    preserving normal brackets (`[1]`, `[REDACTED]`) and anonymization tags (`{PERSON}`).
    """
    if not text:
        return ""
    cleaned = _CITATION_ARTIFACT_RE.sub("", str(text))
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([,.;:!?])", r"\1", cleaned)
    return cleaned.strip()


def salvage_partial_triples(raw_text: str) -> List[RawTriple]:
    """
    Recover complete RawTriple JSON objects from a truncated or partially malformed
    LLM JSON output stream (e.g., when a smaller model hits max_new_tokens mid-array).
    """
    if not raw_text or not isinstance(raw_text, str):
        return []

    brace_stack: List[int] = []
    candidate_spans: List[Tuple[int, str]] = []
    in_string = False
    escape = False

    for idx, ch in enumerate(raw_text):
        if escape:
            escape = False
            continue
        if in_string:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            brace_stack.append(idx)
        elif ch == "}" and brace_stack:
            start_idx = brace_stack.pop()
            candidate_spans.append((start_idx, raw_text[start_idx : idx + 1]))

    candidate_spans.sort(key=lambda pair: pair[0])
    salvaged: List[RawTriple] = []
    wrapper_keys = {"triples", "triplets", "relationships", "items", "results", "extractions"}

    for _, snippet in candidate_spans:
        cleaned_snippet = re.sub(r",\s*}", "}", snippet)
        try:
            obj = json.loads(cleaned_snippet)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        if any(wk in obj and isinstance(obj[wk], list) for wk in wrapper_keys):
            continue
        try:
            salvaged.append(RawTriple.model_validate(obj))
        except Exception:
            continue

    return salvaged


class TripleExtractionResult(BaseModel):
    """The aggregate result grouping multiple triples from a single text block."""

    triples: List[RawTriple] = Field(default_factory=list, description="The complete list of extracted node-edge relationships.")

    @model_validator(mode="before")
    @classmethod
    def align_triples(cls, data: Any) -> Any:
        if isinstance(data, str):
            return {"triples": salvage_partial_triples(data)}
        if isinstance(data, list):
            return {"triples": data}
        if isinstance(data, dict):
            if "triples" not in data:
                for alt_key in ("triplets", "relationships", "items", "results", "extractions"):
                    if alt_key in data and isinstance(data[alt_key], list):
                        data["triples"] = data[alt_key]
                        break
                else:
                    if any(k in data for k in ("subject", "subj", "head")):
                        return {"triples": [data]}
        return data

    @field_validator("triples", mode="before")
    @classmethod
    def drop_invalid_triples(cls, v: Any) -> List[Any]:
        if not isinstance(v, list):
            return []
        valid_chunk = []
        for item in v:
            try:
                if isinstance(item, dict):
                    valid_chunk.append(RawTriple.model_validate(item))
                elif isinstance(item, RawTriple):
                    valid_chunk.append(item)
            except Exception:
                pass
        return valid_chunk


class CompactTripleExtractionResult(BaseModel):
    """
    Ultra-compact sentence-indexed SVO tuple envelope:
      `{"t": [[sent_id, "subject", "predicate", "object", theme_id], ...]}`
    Defines two fields (`t` and optional `triples`) so PrismRunner's `UniversalOutputParser`
    sets `can_wrap_scalar = False` (enabling proper truncated-JSON salvage while validating
    empty `{"t": []}` chunks with `parse_success = True`).
    """

    t: List[Any] = Field(
        default_factory=list,
        description="List of compact [sent_id, subject, predicate, object, theme_id] 5-tuples.",
    )
    triples: Optional[List[Any]] = Field(
        default=None,
        description="Optional alias for legacy dict/tuple lists.",
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_compact_envelope(cls, data: Any) -> Any:
        if isinstance(data, str):
            return {"t": salvage_partial_compact_triples(data)}
        if isinstance(data, list):
            return {"t": data}
        if isinstance(data, dict):
            if "t" in data and isinstance(data["t"], list):
                return data
            for alt_key in ("triples", "tuples", "triplets", "relationships", "items", "results", "extractions"):
                if alt_key in data and isinstance(data[alt_key], list):
                    return {"t": data[alt_key]}
            if any(k in data for k in ("subject", "subj", "head", "s")):
                return {"t": [data]}
        return data


_STOPWORDS_FOR_QUOTE_MATCH: Set[str] = {
    "the", "and", "for", "with", "that", "this", "from", "was", "were", "are", "has", "have", "had", "not", "into",
}

_QUOTE_LOCALIZER_STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "nor", "so", "yet", "for", "with", "from", "into", "onto", "upon",
    "about", "regarding", "concerning", "of", "to", "in", "on", "at", "by", "as", "is", "are", "was", "were",
    "be", "been", "being", "has", "have", "had", "do", "does", "did", "this", "that", "these", "those",
    "his", "her", "their", "its", "our", "your", "my", "he", "she", "they", "it", "we", "you", "who", "whom",
    "which", "what", "there", "here", "status",
}

_PLACEHOLDER_TAG_RE = re.compile(r"\{[A-Za-z0-9_]+\}")

_PRIMARY_CLAUSE_SPLIT_RE = re.compile(
    r"(?:"
    r";\s+"
    r"|(?<!\d):\s+(?=[A-Za-z\"'(])"
    r"|\s+[—–]\s+"
    r"|,\s+(?=(?:and|but|or|nor|so|yet|while|whereas|although|though|even\s+though|because|since|unless|until|where|which|who)\b)"
    r")",
    re.IGNORECASE,
)

_SUBORD_MAIN_COMMA_RE = re.compile(
    r"^\s*((?:(?:and|but|yet|so)\s+)?(?:while|although|though|even\s+though|because|since|after|before|when|whenever|if|unless|until|once|despite|following|during|given|whereas)\b[^,]{10,}),\s+(.{15,})$",
    re.IGNORECASE,
)

_SUBCLAUSE_PIVOT_RE = re.compile(
    r"\s+(?=(?:after|before|following|prior\s+to|due\s+to|because\s+of|because|since|while|although|though|whereas|despite|in\s+spite\s+of|resulting\s+in|leading\s+to|accompanied\s+by|associated\s+with|characterized\s+by|secondary\s+to|unless|until)\b)",
    re.IGNORECASE,
)

_LEADING_CONNECTOR_TRIM_RE = re.compile(
    r"^(?:(?:and|but|yet|so)\s+(?:(?:while|although|though)\s+)?|(?:while|although|though)\s+)",
    re.IGNORECASE,
)


def _stem_quote_token(tok: str) -> str:
    """Lightweight deterministic stemmer aligning surface noun/verb inflections for clause matching."""
    t = tok.lower()
    if len(t) <= 3 or t.isdigit():
        return t
    if t.endswith("ies") and len(t) >= 5:
        t = t[:-3] + "y"
    elif t.endswith("s") and not t.endswith(("ss", "us", "is")) and len(t) >= 4:
        t = t[:-1]
    if t.endswith("ing") and len(t) >= 6:
        t = t[:-3]
        if len(t) >= 4 and t[-1] == t[-2] and t[-1] not in "aeioulsz":
            t = t[:-1]
    elif t.endswith("ed") and len(t) >= 5:
        t = t[:-2]
    if t.endswith("e") and len(t) >= 5:
        t = t[:-1]
    return t


def _extract_content_stems(text: Any, sent_lower: Optional[str] = None) -> Set[str]:
    raw = str(text or "")
    if not raw:
        return set()
    if sent_lower is not None:
        raw = _PLACEHOLDER_TAG_RE.sub(
            lambda m: m.group(0) if m.group(0).lower() in sent_lower else " ",
            raw,
        )
    stems: Set[str] = set()
    for tok in re.findall(r"[a-z0-9]{2,}", raw.lower()):
        if tok in _QUOTE_LOCALIZER_STOPWORDS:
            continue
        stems.add(_stem_quote_token(tok))
    return stems


def _clean_verbatim_subspan(span: str, full_sent: str, min_chars: int = 15) -> str:
    """Trims outer punctuation/whitespace while guaranteeing `result` remains an exact substring of `full_sent`."""
    cand = span.strip().strip(",;").strip()
    if cand.endswith(".") and not full_sent.endswith(cand):
        cand = cand[:-1].strip()
    elif cand.endswith(".") and len(cand) > min_chars + 1 and cand[:-1] in full_sent:
        # Match original excerpt style (no trailing period on sub-sentence excerpts when full sentence was split)
        if cand != full_sent:
            cand = cand[:-1].strip()
    if len(cand) >= min_chars and cand in full_sent:
        return cand
    raw_strip = span.strip()
    return raw_strip if raw_strip in full_sent else full_sent


def localize_triple_source_quote(
    sentence: str,
    subj: Any,
    pred: Any,
    obj: Any,
    min_chars: int = 15,
) -> str:
    """
    Deterministically narrows a multi-clause sentence down to the tightest verbatim clause or
    sub-clause supporting `(subj, pred, obj)` (`>= min_chars`, default 15 matching Stage 4's
    `MIN_SENTENCE_LENGTH`), preventing unrelated clauses in compound sentences from diluting
    Stage 2 `contextual_fidelity` (`gamma_e`) or leaking cross-community terms into Stage 4's
    `cluster_quote_blobs` and `thematic_observations`.
    """
    clean_sent = strip_citation_artifacts(sentence)
    if not clean_sent:
        return ""

    # Short single-fact sentences need no splitting
    sent_words = clean_sent.split()
    if len(clean_sent) <= 45 or len(sent_words) <= 8:
        return clean_sent

    sent_low = clean_sent.lower()
    sent_stems = _extract_content_stems(clean_sent)
    if not sent_stems:
        return clean_sent

    s_stems = _extract_content_stems(subj, sent_low) & sent_stems
    p_stems = _extract_content_stems(pred, sent_low) & sent_stems
    o_stems = _extract_content_stems(obj, sent_low) & sent_stems
    po_stems = p_stems | o_stems
    all_stems = s_stems | po_stems
    if not all_stems:
        return clean_sent

    # 1. Build Tier-1 primary clauses
    raw_tier1 = [seg.strip() for seg in _PRIMARY_CLAUSE_SPLIT_RE.split(clean_sent) if seg.strip()]
    tier1_clauses: List[str] = []
    for seg in raw_tier1:
        sub_m = _SUBORD_MAIN_COMMA_RE.match(seg)
        if sub_m:
            tier1_clauses.append(sub_m.group(1).strip())
            tier1_clauses.append(sub_m.group(2).strip())
        else:
            tier1_clauses.append(seg)

    # Merge any fragment shorter than `min_chars` with an adjacent clause via exact substring recovery
    merged_tier1: List[str] = []
    for seg in tier1_clauses:
        if merged_tier1 and len(seg) < min_chars:
            prev = merged_tier1[-1]
            p_idx = clean_sent.find(prev)
            s_idx = clean_sent.find(seg, p_idx + len(prev) if p_idx >= 0 else 0)
            if p_idx >= 0 and s_idx >= p_idx:
                merged_tier1[-1] = clean_sent[p_idx : s_idx + len(seg)]
                continue
        merged_tier1.append(seg)

    # 2. Collect candidate verbatim spans: Tier-1 clauses, connector-trimmed variants,
    #    Tier-2 prepositional/adverbial sub-clauses, and adjacent Tier-1 pairs
    candidates: List[str] = []
    seen_cands: Set[str] = set()

    def _add_cand(raw_span: str) -> None:
        c = _clean_verbatim_subspan(raw_span, clean_sent, min_chars=min_chars)
        if len(c) >= min_chars and c in clean_sent and c not in seen_cands:
            seen_cands.add(c)
            candidates.append(c)
        # Also offer a clean connector-trimmed variant (e.g. "and while Nacua..." -> "Nacua...")
        trimmed = _LEADING_CONNECTOR_TRIM_RE.sub("", c).strip()
        if trimmed != c and len(trimmed) >= min_chars and len(trimmed.split()) >= 3 and trimmed in clean_sent and trimmed not in seen_cands:
            seen_cands.add(trimmed)
            candidates.append(trimmed)

    for cl in merged_tier1:
        _add_cand(cl)
        if len(cl.split()) >= 8:
            sub_parts = [sp.strip() for sp in _SUBCLAUSE_PIVOT_RE.split(cl) if sp.strip()]
            if len(sub_parts) > 1:
                for sp in sub_parts:
                    if len(sp) >= min_chars and len(sp.split()) >= 3:
                        _add_cand(sp)

    for idx_c in range(len(merged_tier1) - 1):
        c_a, c_b = merged_tier1[idx_c], merged_tier1[idx_c + 1]
        ia = clean_sent.find(c_a)
        ib = clean_sent.find(c_b, ia + len(c_a) if ia >= 0 else 0)
        if ia >= 0 and ib >= ia:
            _add_cand(clean_sent[ia : ib + len(c_b)])

    _add_cand(clean_sent)

    if len(candidates) <= 1:
        return clean_sent

    # 3. Evaluate each candidate on triple stem coverage vs. unrelated cross-topic stems
    evaluated: List[Dict[str, Any]] = []
    for cand in candidates:
        c_stems = _extract_content_stems(cand)
        hit_all = len(all_stems & c_stems)
        hit_po = len(po_stems & c_stems)
        extra = len(c_stems - all_stems)
        evaluated.append({
            "text": cand,
            "c_stems": c_stems,
            "hit_all": hit_all,
            "full_all": hit_all == len(all_stems),
            "hit_po": hit_po,
            "full_po": bool(po_stems) and (hit_po == len(po_stems)),
            "extra": extra,
            "words": len(cand.split()),
            "chars": len(cand),
        })

    # Shortest candidate covering 100% of sentence-present (S u P u O) stems
    full_all_cands = [e for e in evaluated if e["full_all"]]
    best_full_all = min(full_all_cands, key=lambda e: (e["extra"], e["words"], e["chars"])) if full_all_cands else None

    # Self-contained predicate+object sub-clause (`>= 2` matched P/O stems, 100% of P u O covered,
    # e.g., "after a minor groin injury" where `p_stems` contains no negated verb in another clause)
    if len(po_stems) >= 2:
        full_po_cands = [e for e in evaluated if e["full_po"]]
        if full_po_cands:
            best_full_po = min(full_po_cands, key=lambda e: (e["extra"], e["words"], e["chars"]))
            if best_full_all is None or (best_full_all["extra"] - best_full_po["extra"] >= 2):
                return best_full_po["text"]

    if best_full_all is not None:
        return best_full_all["text"]

    # High-overlap fallback (>= 75% of matched stems and >= 2 stems, shedding >= 3 unrelated content words)
    full_sent_extra = len(sent_stems - all_stems)
    partial_cands = [
        e for e in evaluated
        if e["hit_all"] >= max(2, int(0.75 * len(all_stems))) and (full_sent_extra - e["extra"] >= 3)
    ]
    if partial_cands:
        best_partial = max(partial_cands, key=lambda e: (e["hit_all"], -e["extra"], -e["words"], -e["chars"]))
        return best_partial["text"]

    return clean_sent


def _parse_int_id(val: Any) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float) and val.is_integer():
        return int(val)
    s = str(val).strip().strip("[]()#")
    if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
        return int(s)
    return None


def _match_best_sentence(
    subj: Any,
    pred: Any,
    obj: Any,
    sent_map: Dict[int, str],
) -> str:
    """Deterministically selects the sentence in `sent_map` with highest lexical overlap when `sent_id` is missing/out-of-range."""
    if not sent_map:
        return ""
    if len(sent_map) == 1:
        return next(iter(sent_map.values()))

    query_text = f"{subj} {pred} {obj}".lower()
    q_tokens = {
        tok for tok in re.findall(r"[a-z0-9]{2,}", query_text)
        if tok not in _STOPWORDS_FOR_QUOTE_MATCH
    }
    subj_low = str(subj or "").strip().lower()
    obj_low = str(obj or "").strip().lower()

    best_quote = next(iter(sent_map.values()))
    best_score = -1.0
    for s_text in sent_map.values():
        s_low = s_text.lower()
        score = 0.0
        if subj_low and len(subj_low) >= 3 and subj_low in s_low:
            score += 3.0
        if obj_low and len(obj_low) >= 2 and obj_low in s_low:
            score += 3.0
        if q_tokens:
            s_tokens = set(re.findall(r"[a-z0-9]{2,}", s_low))
            score += float(len(q_tokens & s_tokens))
        if score > best_score:
            best_score = score
            best_quote = s_text
    return best_quote


def _resolve_theme_label(
    raw_tid: Any,
    theme_id_map: Dict[int, str],
    allowed_theme_ci: Dict[str, str],
) -> str:
    parsed_id = _parse_int_id(raw_tid)
    if parsed_id is not None:
        return theme_id_map.get(parsed_id, "Other")
    raw_s = str(raw_tid or "").strip()
    if not raw_s:
        return "Other"
    return allowed_theme_ci.get(raw_s.lower(), "Other")


def salvage_partial_compact_triples(raw_text: str) -> List[Any]:
    """
    Recovers complete `[sent_id, "subject", "predicate", "object", theme_id]` JSON arrays
    (as well as legacy `{...}` RawTriple JSON objects) from truncated or malformed outputs.
    """
    if not raw_text or not isinstance(raw_text, str):
        return []

    recovered: List[Any] = []
    bracket_stack: List[int] = []
    in_string = False
    escape = False

    for idx, ch in enumerate(raw_text):
        if escape:
            escape = False
            continue
        if in_string:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "[":
            bracket_stack.append(idx)
        elif ch == "]" and bracket_stack:
            start_idx = bracket_stack.pop()
            snippet = raw_text[start_idx : idx + 1]
            cleaned = re.sub(r",\s*]", "]", snippet)
            try:
                arr = json.loads(cleaned)
            except Exception:
                continue
            if (
                isinstance(arr, list)
                and 3 <= len(arr) <= 6
                and not any(isinstance(el, (list, dict)) for el in arr)
            ):
                recovered.append(arr)

    if recovered:
        return recovered

    return salvage_partial_triples(raw_text)


def resolve_compact_triples(
    raw_entries: List[Any],
    sent_map: Dict[int, str],
    theme_id_map: Dict[int, str],
    allowed_theme_ci: Dict[str, str],
) -> List[RawTriple]:
    """
    Deterministically converts compact `[sent_id, subj, pred, obj, theme_id]` tuples
    (or compact/legacy dicts) into full `RawTriple` models with exact verbatim `source_quote`
    and canonical `theme_association`.
    """
    resolved: List[RawTriple] = []
    for entry in raw_entries:
        if isinstance(entry, RawTriple):
            t_copy = entry.model_copy()
            base_quote = (
                t_copy.source_quote
                if t_copy.source_quote
                else (_match_best_sentence(t_copy.subject, t_copy.predicate, t_copy.object, sent_map) if sent_map else "")
            )
            if base_quote:
                t_copy.source_quote = localize_triple_source_quote(
                    base_quote, t_copy.subject, t_copy.predicate, t_copy.object
                )
            t_copy.theme_association = _resolve_theme_label(t_copy.theme_association, theme_id_map, allowed_theme_ci)
            resolved.append(t_copy)
            continue

        if isinstance(entry, (list, tuple)) and len(entry) >= 3:
            first_id = _parse_int_id(entry[0])
            if first_id is not None:
                if len(entry) < 4:
                    continue
                sid: Optional[int] = first_id
                subj, pred, obj = entry[1], entry[2], entry[3]
                raw_tid = entry[4] if len(entry) >= 5 else 0
            else:
                sid = None
                subj, pred, obj = entry[0], entry[1], entry[2]
                raw_tid = entry[3] if len(entry) >= 4 else 0

            base_quote = (
                sent_map[sid]
                if (sid is not None and sid in sent_map)
                else _match_best_sentence(subj, pred, obj, sent_map)
            )
            quote = localize_triple_source_quote(base_quote, subj, pred, obj)
            theme_lbl = _resolve_theme_label(raw_tid, theme_id_map, allowed_theme_ci)
            try:
                resolved.append(
                    RawTriple(
                        subject=str(subj or ""),
                        predicate=str(pred or ""),
                        object=str(obj or ""),
                        source_quote=quote,
                        theme_association=theme_lbl,
                    )
                )
            except Exception:
                continue
            continue

        if isinstance(entry, dict):
            subj = entry.get("subject") or entry.get("s") or entry.get("subj") or entry.get("head")
            pred = entry.get("predicate") or entry.get("p") or entry.get("pred") or entry.get("relation")
            obj = entry.get("object") or entry.get("o") or entry.get("obj") or entry.get("tail")
            sid = _parse_int_id(entry.get("sent_id") if "sent_id" in entry else entry.get("sid"))
            raw_quote = str(entry.get("source_quote") or entry.get("quote") or "").strip()
            if sid is not None and sid in sent_map:
                base_quote = sent_map[sid]
            elif raw_quote:
                base_quote = raw_quote
            else:
                base_quote = _match_best_sentence(subj, pred, obj, sent_map)

            quote = localize_triple_source_quote(base_quote, subj, pred, obj)
            raw_theme = (
                entry.get("theme_id")
                if "theme_id" in entry
                else (entry.get("tid") if "tid" in entry else entry.get("theme_association", entry.get("theme", 0)))
            )
            theme_lbl = _resolve_theme_label(raw_theme, theme_id_map, allowed_theme_ci)
            try:
                resolved.append(
                    RawTriple(
                        subject=str(subj or ""),
                        predicate=str(pred or ""),
                        object=str(obj or ""),
                        source_quote=quote,
                        theme_association=theme_lbl,
                    )
                )
            except Exception:
                continue

    return resolved
