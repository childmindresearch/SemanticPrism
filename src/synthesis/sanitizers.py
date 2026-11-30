"""
Domain-Agnostic Structural AST Sanitizers & Deduplication Helpers for Stage 4
=============================================================================
"""

from __future__ import annotations

import ast
from collections import Counter
from datetime import datetime
import keyword
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple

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


import sys

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import configs.AST_toggle as ast_cfg

# Module-level configurable defaults (synced with configs/AST_toggle.py)
DEFAULT_MAX_ENUM_MEMBERS_PER_CLASS: int = ast_cfg.MAX_ENUM_MEMBERS_PER_CLASS
DEFAULT_MAX_BASEMODEL_FIELDS_PER_CLASS: int = ast_cfg.MAX_BASEMODEL_FIELDS_PER_CLASS
DEFAULT_OUTPUTS_DIR: str = "outputs"
DEFAULT_PRINT_CHECKPOINTS: bool = True


def configure_sanitizer_defaults(
    max_enum_members_per_class: Optional[int] = None,
    max_basemodel_fields_per_class: Optional[int] = None,
    outputs_dir: str = "outputs",
    print_checkpoints: bool = True,
) -> None:
    """Updates module-level sanitizer settings to match runtime configuration."""
    global DEFAULT_MAX_ENUM_MEMBERS_PER_CLASS
    global DEFAULT_MAX_BASEMODEL_FIELDS_PER_CLASS
    global DEFAULT_OUTPUTS_DIR
    global DEFAULT_PRINT_CHECKPOINTS
    if max_enum_members_per_class is not None:
        ast_cfg.MAX_ENUM_MEMBERS_PER_CLASS = max_enum_members_per_class
    if max_basemodel_fields_per_class is not None:
        ast_cfg.MAX_BASEMODEL_FIELDS_PER_CLASS = max_basemodel_fields_per_class
    DEFAULT_MAX_ENUM_MEMBERS_PER_CLASS = ast_cfg.MAX_ENUM_MEMBERS_PER_CLASS
    DEFAULT_MAX_BASEMODEL_FIELDS_PER_CLASS = ast_cfg.MAX_BASEMODEL_FIELDS_PER_CLASS
    DEFAULT_OUTPUTS_DIR = outputs_dir
    DEFAULT_PRINT_CHECKPOINTS = print_checkpoints


def _log_sanitization_detail(
    context_label: str,
    class_name: str,
    class_kind: str,
    kept_count: int,
    stripped_items: List[str],
    collapsed_items: Optional[List[str]] = None,
    extra_note: Optional[str] = None,
    outputs_dir: Optional[str] = None,
    print_checkpoints: Optional[bool] = None,
) -> None:
    """
    Logs detailed post-processing AST sanitization events (stripped or collapsed Enum members
    and BaseModel fields) to both the console and `outputs/04_synthesis/logs/schema_sanitization.log`.
    """
    if not stripped_items and not collapsed_items and not extra_note:
        return

    out_dir = outputs_dir if outputs_dir is not None else DEFAULT_OUTPUTS_DIR
    do_print = (
        (print_checkpoints if print_checkpoints is not None else DEFAULT_PRINT_CHECKPOINTS)
        and ast_cfg.PRINT_SANITIZATION_CHECKPOINTS
    )

    ts = datetime.now().strftime("%H:%M:%S")
    iso_ts = datetime.now().isoformat()
    header = (
        f"[{ts} | AST Sanitizer | {context_label}] {class_kind} '{class_name}' "
        f"(kept={kept_count}, stripped={len(stripped_items)}"
        f"{f', collapsed_groups={len(collapsed_items)}' if collapsed_items else ''})"
    )
    detail_lines: List[str] = [header]
    if extra_note:
        detail_lines.append(f"      * Note: {extra_note}")
    if collapsed_items:
        for c_item in collapsed_items:
            detail_lines.append(f"      ~ Collapsed: {c_item}")
    for s_item in stripped_items:
        detail_lines.append(f"      - Stripped : {s_item}")

    full_msg = "\n".join(detail_lines)
    if do_print:
        print(full_msg, flush=True)

    if ast_cfg.LOG_SANITIZATION_TO_FILE:
        try:
            log_dir = Path(out_dir) / "04_synthesis" / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            audit_log_path = log_dir / "schema_sanitization.log"
            with open(audit_log_path, "a", encoding="utf-8") as lf:
                lf.write(f"[{iso_ts}] {full_msg}\n")
        except Exception:
            pass


def _is_verbose_or_runaway_enum_member(member_name: str, member_val: Optional[str] = None) -> bool:
    """
    Domain-agnostic structural check: returns True if an Enum member identifier or string value
    exceeds atomic token/character bounds configured in `configs/AST_toggle.py`.
    """
    max_words = ast_cfg.ENUM_MEMBER_NAME_MAX_WORDS
    max_chars = ast_cfg.ENUM_MEMBER_NAME_MAX_CHARS
    val_max_words = ast_cfg.ENUM_MEMBER_VALUE_MAX_WORDS
    val_max_chars = ast_cfg.ENUM_MEMBER_VALUE_MAX_CHARS
    ident = str(member_name).strip().upper()
    if not ident:
        return True
    words = [w for w in ident.split("_") if w]
    if len(words) > max_words or len(ident) > max_chars:
        return True
    if member_val is not None:
        val_str = str(member_val).strip()
        val_words = [w for w in re.split(r"[\s_-]+", val_str) if w]
        if len(val_words) > val_max_words or len(val_str) > val_max_chars:
            return True
    return False


def _sanitize_ast_enums(
    code: str,
    context_label: str = "schema",
    max_enum_members_per_class: Optional[int] = None,
) -> str:
    """
    Domain-agnostic AST post-processor for Enum classes controlled by `configs/AST_toggle.py`:
      1. Strips non-atomic Enum members (`STRIP_VERBOSE_ENUM_MEMBERS`).
      2. Deduplicates Enum member names (`STRIP_DUPLICATE_ENUM_NAMES`) and values (`STRIP_DUPLICATE_ENUM_VALUES`).
      3. Caps each Enum class at `MAX_ENUM_MEMBERS_PER_CLASS` (`ENFORCE_MAX_ENUM_MEMBERS_CAP`).
      4. Places `OTHER` / `'Other'` last (`PLACE_ENUM_OTHER_LAST`).
      5. Removes empty Enums and rewrites referencing BaseModel fields to `str` (`REMOVE_EMPTY_ENUMS_AND_REWRITE_REFS`).
    """
    if not ast_cfg.ENABLE_ENUM_AST_SANITIZER:
        return code

    max_members = (
        max_enum_members_per_class
        if max_enum_members_per_class is not None
        else ast_cfg.MAX_ENUM_MEMBERS_PER_CLASS
    )
    try:
        tree = ast.parse(code)
    except Exception:
        return code

    def is_enum_class(node: ast.ClassDef) -> bool:
        for b in node.bases:
            if isinstance(b, ast.Name) and "Enum" in b.id:
                return True
            if isinstance(b, ast.Attribute) and "Enum" in b.attr:
                return True
        return False

    new_body: List[ast.AST] = []
    dropped_enum_names: set = set()
    modified = False

    for node in tree.body:
        if isinstance(node, ast.ClassDef) and is_enum_class(node):
            kept_stmts: List[ast.stmt] = []
            seen_names: set = set()
            seen_vals: set = set()
            member_count = 0
            stripped_details: List[str] = []

            for stmt in node.body:
                m_name = None
                m_val = None
                if isinstance(stmt, ast.Assign) and stmt.targets and isinstance(stmt.targets[0], ast.Name):
                    m_name = stmt.targets[0].id
                    if isinstance(stmt.value, ast.Constant):
                        m_val = stmt.value.value
                elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    m_name = stmt.target.id
                    if stmt.value and isinstance(stmt.value, ast.Constant):
                        m_val = stmt.value.value

                if m_name is not None:
                    reason: Optional[str] = None
                    if ast_cfg.STRIP_VERBOSE_ENUM_MEMBERS and _is_verbose_or_runaway_enum_member(m_name, m_val):
                        reason = (
                            f"verbose/non-atomic member (>{ast_cfg.ENUM_MEMBER_NAME_MAX_WORDS} words "
                            f"or >{ast_cfg.ENUM_MEMBER_NAME_MAX_CHARS} chars)"
                        )
                    elif ast_cfg.STRIP_DUPLICATE_ENUM_NAMES and m_name in seen_names:
                        reason = "duplicate member name"
                    elif (
                        ast_cfg.STRIP_DUPLICATE_ENUM_VALUES
                        and m_val is not None
                        and str(m_val).lower().strip() in seen_vals
                    ):
                        reason = "duplicate member value"
                    elif ast_cfg.ENFORCE_MAX_ENUM_MEMBERS_CAP and member_count >= max_members:
                        reason = f"exceeded MAX_ENUM_MEMBERS_PER_CLASS ({max_members})"

                    if reason is not None:
                        modified = True
                        stripped_details.append(f"{m_name} = {m_val!r} [reason: {reason}]")
                        continue

                    seen_names.add(m_name)
                    if m_val is not None:
                        seen_vals.add(str(m_val).lower().strip())
                    member_count += 1
                    kept_stmts.append(stmt)
                else:
                    kept_stmts.append(stmt)

            if member_count > 0:
                if getattr(ast_cfg, "ENSURE_STR_ENUM_INHERITANCE", True):
                    base_ids = [
                        b.id if isinstance(b, ast.Name) else (b.attr if isinstance(b, ast.Attribute) else "")
                        for b in node.bases
                    ]
                    if "str" not in base_ids and not any("Int" in b or "Flag" in b for b in base_ids):
                        node.bases = [ast.Name(id="str", ctx=ast.Load()), ast.Name(id="Enum", ctx=ast.Load())]
                        modified = True

                has_other = any(
                    n.strip().upper() == "OTHER" for n in seen_names
                ) or ("other" in seen_vals)
                if getattr(ast_cfg, "ENSURE_ENUM_OTHER_FALLBACK", True) and not has_other:
                    other_stmt = ast.Assign(
                        targets=[ast.Name(id="OTHER", ctx=ast.Store())],
                        value=ast.Constant(value="Other"),
                    )
                    ast.fix_missing_locations(other_stmt)
                    if ast_cfg.ENFORCE_MAX_ENUM_MEMBERS_CAP and member_count >= max_members and kept_stmts:
                        # Replace final member slot with OTHER = 'Other' so max_members cap is respected
                        for rev_idx in range(len(kept_stmts) - 1, -1, -1):
                            st_cand = kept_stmts[rev_idx]
                            if isinstance(st_cand, (ast.Assign, ast.AnnAssign)):
                                kept_stmts[rev_idx] = other_stmt
                                break
                    else:
                        kept_stmts.append(other_stmt)
                        member_count += 1
                    modified = True

                if ast_cfg.PLACE_ENUM_OTHER_LAST:
                    non_field_stmts: List[ast.stmt] = []
                    regular_member_stmts: List[ast.stmt] = []
                    other_member_stmts: List[ast.stmt] = []
                    for k_stmt in kept_stmts:
                        k_name = None
                        k_val = None
                        if isinstance(k_stmt, ast.Assign) and k_stmt.targets and isinstance(k_stmt.targets[0], ast.Name):
                            k_name = k_stmt.targets[0].id
                            if isinstance(k_stmt.value, ast.Constant):
                                k_val = k_stmt.value.value
                        elif isinstance(k_stmt, ast.AnnAssign) and isinstance(k_stmt.target, ast.Name):
                            k_name = k_stmt.target.id
                            if k_stmt.value and isinstance(k_stmt.value, ast.Constant):
                                k_val = k_stmt.value.value
                        if k_name is None:
                            non_field_stmts.append(k_stmt)
                        elif k_name.strip().upper() == "OTHER" or (k_val is not None and str(k_val).strip().lower() == "other"):
                            other_member_stmts.append(k_stmt)
                        else:
                            regular_member_stmts.append(k_stmt)
                    reordered_stmts = non_field_stmts + regular_member_stmts + other_member_stmts
                    if reordered_stmts != kept_stmts:
                        modified = True
                    node.body = reordered_stmts
                else:
                    node.body = kept_stmts
                new_body.append(node)
                if stripped_details:
                    _log_sanitization_detail(
                        context_label=context_label,
                        class_name=node.name,
                        class_kind="Enum",
                        kept_count=member_count,
                        stripped_items=stripped_details,
                    )
            elif ast_cfg.REMOVE_EMPTY_ENUMS_AND_REWRITE_REFS:
                dropped_enum_names.add(node.name)
                modified = True
                _log_sanitization_detail(
                    context_label=context_label,
                    class_name=node.name,
                    class_kind="Enum",
                    kept_count=0,
                    stripped_items=stripped_details,
                    extra_note="Enum class had 0 valid members remaining and was removed (field references rewritten to 'str').",
                )
            else:
                node.body = kept_stmts + [ast.Pass()]
                modified = True
                new_body.append(node)
        else:
            new_body.append(node)

    if dropped_enum_names and ast_cfg.REMOVE_EMPTY_ENUMS_AND_REWRITE_REFS:
        class _DroppedEnumRewriter(ast.NodeTransformer):
            def visit_Name(self, n: ast.Name) -> ast.AST:
                if n.id in dropped_enum_names and isinstance(n.ctx, ast.Load):
                    return ast.copy_location(ast.Name(id="str", ctx=ast.Load()), n)
                return n

        rewriter = _DroppedEnumRewriter()
        new_body = [rewriter.visit(n) for n in new_body]

    if not modified:
        return code

    tree.body = new_body
    try:
        return ast.unparse(tree)
    except Exception:
        return code


def _sanitize_ast_models(
    code: str,
    context_label: str = "schema",
    max_basemodel_fields_per_class: Optional[int] = None,
) -> str:
    """
    Domain-agnostic AST post-processor for Pydantic BaseModel classes that:
      1. Renames fields shadowing reserved Pydantic BaseModel attributes or Python keywords.
      2. Rewrites undefined/dangling non-builtin type annotations to `str`.
      3. Deduplicates fields within each BaseModel.
      4. Caps/collapses shared 2-token snake_case prefixes (prevents flattened sub-entity attribute dumps).
      5. Caps/collapses shared non-generic suffix tokens.
      6. Enforces MAX_BASEMODEL_FIELDS_PER_CLASS per BaseModel, prioritizing core/typed/collection fields.
      7. Guarantees every BaseModel has a descriptive triple-quoted docstring (\"\"\"...\"\"\").
      8. Ensures `from __future__ import annotations` and canonical top-level ordering (Imports -> Enums -> Topological BaseModels).
    """
    if not getattr(ast_cfg, "ENABLE_BASEMODEL_AST_SANITIZER", True):
        return code

    max_fields = (
        max_basemodel_fields_per_class
        if max_basemodel_fields_per_class is not None
        else getattr(ast_cfg, "MAX_BASEMODEL_FIELDS_PER_CLASS", DEFAULT_MAX_BASEMODEL_FIELDS_PER_CLASS)
    )
    max_shared_prefix = getattr(ast_cfg, "MAX_SHARED_PREFIX_FIELDS", 2)
    max_shared_suffix = getattr(ast_cfg, "MAX_SHARED_SUFFIX_FIELDS", 2)
    prefix_min_tokens = getattr(ast_cfg, "PREFIX_MIN_TOKENS", 3)
    prefix_collapse_threshold = getattr(ast_cfg, "SHARED_PREFIX_COLLAPSE_THRESHOLD", 3)
    suffix_min_tokens = getattr(ast_cfg, "SUFFIX_MIN_TOKENS", 2)
    suffix_collapse_threshold = getattr(ast_cfg, "SHARED_SUFFIX_COLLAPSE_THRESHOLD", 3)
    try:
        tree = ast.parse(code)
    except Exception:
        return code

    def is_enum_class(node: ast.ClassDef) -> bool:
        for b in node.bases:
            if isinstance(b, ast.Name) and "Enum" in b.id:
                return True
            if isinstance(b, ast.Attribute) and "Enum" in b.attr:
                return True
        return False

    exempt_suffixes = set(
        getattr(
            ast_cfg,
            "EXEMPT_FIELD_SUFFIXES",
            (
                "id", "name", "type", "types", "status", "level", "score", "range",
                "date", "time", "plan", "notes", "summary", "description", "details",
                "count", "rate", "list", "items", "category", "mode", "source",
            ),
        )
    )

    pydantic_reserved_attrs = {
        "schema", "json", "copy", "dict", "validate", "fields",
        "model_config", "model_fields", "model_computed_fields",
        "model_extra", "model_fields_set", "model_dump",
        "model_dump_json", "model_validate", "model_json_schema",
        "model_construct", "model_copy", "model_rebuild",
        "update_forward_refs", "parse_obj", "parse_raw",
        "parse_file", "from_orm", "construct",
    }
    python_keywords = set(keyword.kwlist) | {"async", "await"}

    # Collect all defined or imported type names to guard against dangling type references
    known_type_names: set = {
        "str", "int", "float", "bool", "bytes", "list", "dict", "set", "tuple",
        "object", "None", "Any", "Optional", "List", "Dict", "Set", "Tuple",
        "Union", "Literal", "Callable", "Sequence", "Mapping", "Iterable",
        "Type", "ClassVar", "Final", "Annotated", "BaseModel", "Field", "Enum",
        "date", "datetime", "time", "timedelta", "UUID", "Decimal", "Path",
    }
    defined_custom_types: set = set()
    for top_node in tree.body:
        if isinstance(top_node, ast.ClassDef):
            known_type_names.add(top_node.name)
            defined_custom_types.add(top_node.name)
        elif isinstance(top_node, ast.Import):
            for alias in top_node.names:
                known_type_names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(top_node, ast.ImportFrom):
            for alias in top_node.names:
                known_type_names.add(alias.asname or alias.name)
        elif isinstance(top_node, ast.Assign):
            for t in top_node.targets:
                if isinstance(t, ast.Name):
                    known_type_names.add(t.id)

    class _DanglingTypeRewriter(ast.NodeTransformer):
        def __init__(self) -> None:
            self.replaced: List[str] = []

        def visit_Subscript(self, sub_node: ast.Subscript) -> ast.AST:
            # Do not rewrite string/identifier arguments inside Literal[...]
            if isinstance(sub_node.value, ast.Name) and sub_node.value.id == "Literal":
                return sub_node
            if isinstance(sub_node.value, ast.Attribute) and sub_node.value.attr == "Literal":
                return sub_node
            return self.generic_visit(sub_node)

        def visit_Name(self, name_node: ast.Name) -> ast.AST:
            if isinstance(name_node.ctx, ast.Load) and name_node.id not in known_type_names:
                self.replaced.append(name_node.id)
                return ast.copy_location(ast.Name(id="str", ctx=ast.Load()), name_node)
            return name_node

    modified = False
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or is_enum_class(node):
            continue

        non_field_prefix_stmts: List[ast.stmt] = []
        non_field_suffix_stmts: List[ast.stmt] = []
        field_entries: List[Tuple[int, str, ast.stmt, bool, List[str], str]] = []
        seen_fields: set = set()
        stripped_details: List[str] = []
        collapsed_details: List[str] = []

        for idx, stmt in enumerate(node.body):
            f_name: Optional[str] = None
            ann_str = ""
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                f_name = stmt.target.id
                if getattr(ast_cfg, "REWRITE_DANGLING_TYPE_REFERENCES", True):
                    # Rewrite any dangling/undefined type references in field annotation to `str`
                    rewriter = _DanglingTypeRewriter()
                    stmt.annotation = rewriter.visit(stmt.annotation)
                    if rewriter.replaced:
                        modified = True
                        try:
                            ann_str = ast.unparse(stmt.annotation)
                        except Exception:
                            ann_str = ""
                        collapsed_details.append(
                            f"'{f_name}' type annotation -> '{ann_str}' "
                            f"[reason: rewrote undefined type reference(s) {sorted(set(rewriter.replaced))} to 'str']"
                        )
                if not ann_str:
                    try:
                        ann_str = ast.unparse(stmt.annotation)
                    except Exception:
                        ann_str = ""
            elif isinstance(stmt, ast.Assign) and stmt.targets and isinstance(stmt.targets[0], ast.Name):
                f_name = stmt.targets[0].id

            if f_name is None:
                if not field_entries:
                    non_field_prefix_stmts.append(stmt)
                else:
                    non_field_suffix_stmts.append(stmt)
                continue

            norm_name = f_name.strip().lower()
            # Rename fields that shadow Pydantic BaseModel attributes or Python keywords
            if getattr(ast_cfg, "RENAME_SHADOWED_BASEMODEL_ATTRIBUTES", True) and (
                norm_name in pydantic_reserved_attrs or norm_name in python_keywords
            ):
                new_f_name = f"{norm_name}_field"
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    stmt.target.id = new_f_name
                elif isinstance(stmt, ast.Assign) and stmt.targets and isinstance(stmt.targets[0], ast.Name):
                    stmt.targets[0].id = new_f_name
                modified = True
                collapsed_details.append(
                    f"'{f_name}' -> '{new_f_name}' [reason: renamed field shadowing reserved keyword/BaseModel attribute]"
                )
                f_name = new_f_name
                norm_name = new_f_name

            if getattr(ast_cfg, "STRIP_DUPLICATE_BASEMODEL_FIELDS", True) and norm_name in seen_fields:
                modified = True
                stripped_details.append(f"{f_name}: {ann_str or 'Any'} [reason: duplicate field name]")
                continue
            seen_fields.add(norm_name)

            is_bool = bool(re.search(r"\bbool\b", ann_str))
            parts = [p for p in norm_name.split("_") if p]
            field_entries.append((idx, norm_name, stmt, is_bool, parts, ann_str or "Any"))

        if not field_entries:
            continue

        # Pass 1: Structural prefix-entropy & suffix-repetition filtering
        protect_custom_types = getattr(ast_cfg, "PROTECT_ENUM_AND_MODEL_FIELDS_FROM_COLLAPSE", True)

        def _is_custom_typed_annotation(ann_s: str) -> bool:
            if not ann_s or not defined_custom_types:
                return False
            tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", ann_s)
            return any(t in defined_custom_types for t in tokens)

        raw_prefix2_counts: Counter = Counter(
            f"{e[4][0]}_{e[4][1]}"
            for e in field_entries
            if len(e[4]) >= prefix_min_tokens and not (protect_custom_types and _is_custom_typed_annotation(e[5]))
        )
        raw_suffix_counts: Counter = Counter(
            e[4][-1]
            for e in field_entries
            if len(e[4]) >= suffix_min_tokens and not (protect_custom_types and _is_custom_typed_annotation(e[5]))
        )
        prefix2_counts: Counter = Counter()
        suffix_counts: Counter = Counter()
        filtered_entries: List[Tuple[int, str, ast.stmt, bool, List[str], str]] = []

        for entry in field_entries:
            idx, norm_name, stmt, is_bool, parts, ann_str = entry
            is_protected_custom = protect_custom_types and _is_custom_typed_annotation(ann_str)

            # 1a. Shared 2-token prefix collapse/cap (collapses 3+ flattened sub-entity fields into a List[str] field)
            if len(parts) >= prefix_min_tokens and not is_protected_custom:
                prefix2 = f"{parts[0]}_{parts[1]}"
                if getattr(ast_cfg, "COLLAPSE_SHARED_PREFIX_FIELDS", True) and raw_prefix2_counts[prefix2] >= prefix_collapse_threshold:
                    modified = True
                    if prefix2_counts[prefix2] == 0:
                        collapsed_name = prefix2 if prefix2.endswith("s") else f"{prefix2}s"
                        grouped_names = [
                            e[1]
                            for e in field_entries
                            if len(e[4]) >= prefix_min_tokens
                            and f"{e[4][0]}_{e[4][1]}" == prefix2
                            and not (protect_custom_types and _is_custom_typed_annotation(e[5]))
                        ]
                        if collapsed_name not in seen_fields:
                            seen_fields.add(collapsed_name)
                            human_label = collapsed_name.replace("_", " ")
                            stmt = ast.parse(
                                f'{collapsed_name}: Optional[List[str]] = Field(default=None, description="Associated {human_label}.")'
                            ).body[0]
                            norm_name = collapsed_name
                            is_bool = False
                            parts = [p for p in collapsed_name.split("_") if p]
                            ann_str = "Optional[List[str]]"
                        prefix2_counts[prefix2] += 1
                        filtered_entries.append((idx, norm_name, stmt, is_bool, parts, ann_str))
                        collapsed_details.append(
                            f"{grouped_names} -> '{norm_name}: Optional[List[str]]' "
                            f"[reason: collapsed {len(grouped_names)} fields sharing prefix '{prefix2}_*']"
                        )
                    continue
                if getattr(ast_cfg, "ENFORCE_SHARED_PREFIX_CAP", True) and prefix2_counts[prefix2] >= max_shared_prefix:
                    modified = True
                    stripped_details.append(
                        f"{norm_name}: {ann_str} [reason: exceeded shared prefix cap ({max_shared_prefix}) for '{prefix2}_*']"
                    )
                    continue
            else:
                prefix2 = None

            # 1b. Shared suffix collapse/cap (collapses 3+ repeated suffix/checklist fields into a List[str] field)
            suffix1 = parts[-1] if (len(parts) >= suffix_min_tokens and not is_protected_custom) else None
            if suffix1 and suffix1 not in exempt_suffixes:
                if getattr(ast_cfg, "COLLAPSE_SHARED_SUFFIX_FIELDS", True) and raw_suffix_counts[suffix1] >= suffix_collapse_threshold:
                    modified = True
                    if suffix_counts[suffix1] == 0:
                        collapsed_name = suffix1 if suffix1.endswith("s") else f"{suffix1}s"
                        grouped_names = [
                            e[1]
                            for e in field_entries
                            if len(e[4]) >= suffix_min_tokens
                            and e[4][-1] == suffix1
                            and not (protect_custom_types and _is_custom_typed_annotation(e[5]))
                        ]
                        if collapsed_name not in seen_fields:
                            seen_fields.add(collapsed_name)
                            human_label = collapsed_name.replace("_", " ")
                            stmt = ast.parse(
                                f'{collapsed_name}: Optional[List[str]] = Field(default=None, description="Associated {human_label}.")'
                            ).body[0]
                            norm_name = collapsed_name
                            is_bool = False
                            parts = [p for p in collapsed_name.split("_") if p]
                            ann_str = "Optional[List[str]]"
                        suffix_counts[suffix1] += 1
                        filtered_entries.append((idx, norm_name, stmt, is_bool, parts, ann_str))
                        collapsed_details.append(
                            f"{grouped_names} -> '{norm_name}: Optional[List[str]]' "
                            f"[reason: collapsed {len(grouped_names)} fields sharing suffix '*_{suffix1}']"
                        )
                    continue
                if getattr(ast_cfg, "ENFORCE_SHARED_SUFFIX_CAP", True) and suffix_counts[suffix1] >= max_shared_suffix:
                    modified = True
                    stripped_details.append(
                        f"{norm_name}: {ann_str} [reason: exceeded shared suffix cap ({max_shared_suffix}) for '*_{suffix1}']"
                    )
                    continue

            if prefix2:
                prefix2_counts[prefix2] += 1
            if suffix1 and suffix1 not in exempt_suffixes:
                suffix_counts[suffix1] += 1

            filtered_entries.append((idx, norm_name, stmt, is_bool, parts, ann_str))

        # Pass 2: Enforce hard cap of MAX_BASEMODEL_FIELDS_PER_CLASS
        if getattr(ast_cfg, "ENFORCE_MAX_BASEMODEL_FIELDS_CAP", True) and len(filtered_entries) > max_fields:
            modified = True
            scored = sorted(
                filtered_entries,
                key=lambda item: (
                    0 if _is_custom_typed_annotation(item[5]) else 1,  # Enum / BaseModel typed fields prioritized first
                    0 if item[3] else 1,                               # bool (True/False) fields prioritized ahead of generic str
                    1 if (len(item[4]) >= 3 and raw_prefix2_counts[f"{item[4][0]}_{item[4][1]}"] > 1) else 0,
                    1 if len(item[4]) >= 3 else 0,                     # 1-2 token core fields before 3+ token compound fields
                    item[0],                                           # original declaration order
                ),
            )
            kept_top = scored[:max_fields]
            dropped_overflow = sorted(scored[max_fields:], key=lambda item: item[0])
            for d_item in dropped_overflow:
                stripped_details.append(
                    f"{d_item[1]}: {d_item[5]} [reason: exceeded MAX_BASEMODEL_FIELDS_PER_CLASS ({max_fields})]"
                )
            kept_top.sort(key=lambda item: item[0])
            filtered_entries = kept_top

        # Guarantee every BaseModel class begins with a descriptive triple-quoted docstring
        has_docstring = (
            bool(non_field_prefix_stmts)
            and isinstance(non_field_prefix_stmts[0], ast.Expr)
            and isinstance(non_field_prefix_stmts[0].value, ast.Constant)
            and isinstance(non_field_prefix_stmts[0].value.value, str)
            and bool(str(non_field_prefix_stmts[0].value.value).strip())
        )
        if getattr(ast_cfg, "ENSURE_BASEMODEL_DOCSTRING", True) and not has_docstring:
            human_cls = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", node.name).strip()
            sample_fields = [e[1].replace("_", " ") for e in filtered_entries[:4]]
            if sample_fields:
                synth_doc = f"Represents {human_cls} domain attributes, including {', '.join(sample_fields)}."
            else:
                synth_doc = f"Represents {human_cls} domain entity and its associated attributes."
            non_field_prefix_stmts.insert(0, ast.Expr(value=ast.Constant(value=synth_doc)))
            modified = True

        if stripped_details or collapsed_details:
            _log_sanitization_detail(
                context_label=context_label,
                class_name=node.name,
                class_kind="BaseModel",
                kept_count=len(filtered_entries),
                stripped_items=stripped_details,
                collapsed_items=collapsed_details,
            )

        if filtered_entries:
            node.body = non_field_prefix_stmts + [e[2] for e in filtered_entries] + non_field_suffix_stmts
        elif getattr(ast_cfg, "ENSURE_EMPTY_CLASS_PASS_FALLBACK", True):
            node.body = non_field_prefix_stmts + [ast.Pass()] + non_field_suffix_stmts
            modified = True

    if getattr(ast_cfg, "CANONICAL_TOPOLOGICAL_CLASS_ORDERING", True):
        # Canonical top-level ordering:
        # (__future__ (if any) -> standard imports -> constants/aliases -> Enums -> topologically ordered BaseModels)
        future_nodes: List[ast.AST] = []
        import_nodes: List[ast.AST] = []
        enum_nodes: List[ast.ClassDef] = []
        model_nodes: List[ast.ClassDef] = []
        other_top_nodes: List[ast.AST] = []

        for top_node in tree.body:
            if isinstance(top_node, ast.ImportFrom) and top_node.module == "__future__":
                future_nodes.append(top_node)
            elif isinstance(top_node, (ast.Import, ast.ImportFrom)):
                import_nodes.append(top_node)
            elif isinstance(top_node, ast.ClassDef):
                if is_enum_class(top_node):
                    enum_nodes.append(top_node)
                else:
                    model_nodes.append(top_node)
            else:
                other_top_nodes.append(top_node)

        # Topologically order BaseModel classes so referenced child BaseModels precede parent BaseModels
        if len(model_nodes) >= 1:
            model_map = {m.name: m for m in model_nodes}
            deps_by_model: Dict[str, List[str]] = {}
            for m in model_nodes:
                refs: List[str] = []
                for st in m.body:
                    if isinstance(st, ast.AnnAssign):
                        for sub in ast.walk(st.annotation):
                            if isinstance(sub, ast.Name) and sub.id in model_map and sub.id != m.name and sub.id not in refs:
                                refs.append(sub.id)
                deps_by_model[m.name] = refs

            ordered_models: List[ast.ClassDef] = []
            visited_models: set = set()
            visiting_models: set = set()

            def _visit_model(m_name: str) -> None:
                if m_name in visited_models or m_name in visiting_models:
                    return
                visiting_models.add(m_name)
                for dep in deps_by_model.get(m_name, []):
                    if dep in model_map:
                        _visit_model(dep)
                visiting_models.remove(m_name)
                visited_models.add(m_name)
                ordered_models.append(model_map[m_name])

            for m in model_nodes:
                _visit_model(m.name)
            if [m.name for m in ordered_models] != [m.name for m in model_nodes]:
                modified = True
            model_nodes = ordered_models

            # Quote any remaining self-reference or cyclic forward reference so class creation never raises NameError
            if getattr(ast_cfg, "QUOTE_CYCLIC_FORWARD_REFERENCES", True):
                defined_so_far: set = set()
                for m in model_nodes:
                    class _ForwardRefQuoter(ast.NodeTransformer):
                        def __init__(self, current_cls: str, ready: set) -> None:
                            self.current_cls = current_cls
                            self.ready = ready
                            self.quoted = False

                        def visit_Name(self, n: ast.Name) -> ast.AST:
                            if isinstance(n.ctx, ast.Load) and n.id in model_map and (n.id == self.current_cls or n.id not in self.ready):
                                self.quoted = True
                                return ast.copy_location(ast.Constant(value=n.id), n)
                            return n

                    quoter = _ForwardRefQuoter(m.name, defined_so_far)
                    for st in m.body:
                        if isinstance(st, ast.AnnAssign):
                            st.annotation = quoter.visit(st.annotation)
                    if quoter.quoted:
                        modified = True
                    defined_so_far.add(m.name)

        new_tree_body = future_nodes + import_nodes + other_top_nodes + enum_nodes + model_nodes
        if new_tree_body != tree.body:
            tree.body = new_tree_body
            modified = True
    elif getattr(ast_cfg, "QUOTE_CYCLIC_FORWARD_REFERENCES", True):
        model_nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and not is_enum_class(n)]
        model_map = {m.name: m for m in model_nodes}
        defined_so_far = set()
        for m in model_nodes:
            class _ForwardRefQuoterOnly(ast.NodeTransformer):
                def __init__(self, current_cls: str, ready: set) -> None:
                    self.current_cls = current_cls
                    self.ready = ready
                    self.quoted = False

                def visit_Name(self, n: ast.Name) -> ast.AST:
                    if isinstance(n.ctx, ast.Load) and n.id in model_map and (n.id == self.current_cls or n.id not in self.ready):
                        self.quoted = True
                        return ast.copy_location(ast.Constant(value=n.id), n)
                    return n

            quoter = _ForwardRefQuoterOnly(m.name, defined_so_far)
            for st in m.body:
                if isinstance(st, ast.AnnAssign):
                    st.annotation = quoter.visit(st.annotation)
            if quoter.quoted:
                modified = True
            defined_so_far.add(m.name)

    # Ensure all referenced standard typing/pydantic/enum/stdlib symbols are explicitly imported
    _STD_MODULE_SYMBOLS: Dict[str, Tuple[str, ...]] = {
        "pydantic": ("BaseModel", "Field"),
        "typing": (
            "Optional", "List", "Dict", "Set", "Tuple", "Union", "Any", "Literal",
            "Callable", "Sequence", "Mapping", "Iterable", "Type", "ClassVar", "Final", "Annotated",
        ),
        "enum": ("Enum",),
        "datetime": ("date", "datetime", "time", "timedelta"),
        "uuid": ("UUID",),
        "decimal": ("Decimal",),
        "pathlib": ("Path",),
    }
    imported_or_defined: set = set()
    import_from_by_mod: Dict[str, ast.ImportFrom] = {}
    for top_n in tree.body:
        if isinstance(top_n, ast.ClassDef):
            imported_or_defined.add(top_n.name)
        elif isinstance(top_n, ast.Import):
            for alias in top_n.names:
                imported_or_defined.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(top_n, ast.ImportFrom):
            if top_n.module and (top_n.level or 0) == 0 and top_n.module not in import_from_by_mod:
                import_from_by_mod[top_n.module] = top_n
            for alias in top_n.names:
                imported_or_defined.add(alias.asname or alias.name)
        elif isinstance(top_n, ast.Assign):
            for t in top_n.targets:
                if isinstance(t, ast.Name):
                    imported_or_defined.add(t.id)

    referenced_load_names: set = {
        sub.id
        for top_n in tree.body
        if not isinstance(top_n, (ast.Import, ast.ImportFrom))
        for sub in ast.walk(top_n)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
    }

    new_import_nodes: List[ast.AST] = []
    for mod_name, sym_tuple in _STD_MODULE_SYMBOLS.items():
        missing_syms = [
            s for s in sym_tuple
            if s in referenced_load_names and s not in imported_or_defined
        ]
        if not missing_syms:
            continue
        modified = True
        if mod_name in import_from_by_mod:
            existing_imp = import_from_by_mod[mod_name]
            existing_names = {a.name for a in existing_imp.names}
            for s in missing_syms:
                if s not in existing_names:
                    existing_imp.names.append(ast.alias(name=s, asname=None))
                    imported_or_defined.add(s)
        else:
            imp_node = ast.ImportFrom(
                module=mod_name,
                names=[ast.alias(name=s, asname=None) for s in missing_syms],
                level=0,
            )
            import_from_by_mod[mod_name] = imp_node
            new_import_nodes.append(imp_node)
            imported_or_defined.update(missing_syms)

    if new_import_nodes:
        insert_pos = 0
        for idx_b, top_n in enumerate(tree.body):
            if isinstance(top_n, (ast.Import, ast.ImportFrom)):
                insert_pos = idx_b + 1
        tree.body[insert_pos:insert_pos] = new_import_nodes

    if not modified and "'''" not in code:
        return code

    try:
        return ast.unparse(tree)
    except Exception:
        return code


def clean_python_code(
    code: str,
    context_label: str = "schema",
    run_ast_sanitizers: bool = True,
) -> str:
    """Removes markdown formatting, invalid characters, and escapes that LLMs often inject."""
    if not code:
        return ""
    code = code.strip()
    if getattr(ast_cfg, "STRIP_MARKDOWN_CODE_FENCES", True):
        fenced_py = re.search(r"```(?:python|py)?\s*([\s\S]*?)\s*```", code, flags=re.IGNORECASE)
        if fenced_py and ("class " in fenced_py.group(1) or "import " in fenced_py.group(1)):
            code = fenced_py.group(1).strip()
        else:
            if code.startswith("```python"):
                code = code[9:]
            elif code.startswith("```"):
                code = code[3:]
            if code.endswith("```"):
                code = code[:-3]
            code = code.strip()

    if getattr(ast_cfg, "UNESCAPE_QUOTES_AND_NEWLINES", True):
        # Only unescape literal \n and \" if the code is single-line JSON-escaped or fails ast.parse as-is
        needs_unescape = "\n" not in code and "\\n" in code
        if not needs_unescape and ("\\n" in code or '\\"' in code):
            try:
                ast.parse(code)
            except SyntaxError:
                needs_unescape = True

        if needs_unescape:
            candidate_unescaped = code.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "    ").replace('\\"', '"')
            try:
                ast.parse(candidate_unescaped)
                code = candidate_unescaped
            except SyntaxError:
                # If only \n was escaped outside strings, try unescaping \n without breaking inner \"
                line_unescaped = code.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "    ")
                try:
                    ast.parse(line_unescaped)
                    code = line_unescaped
                except SyntaxError:
                    code = candidate_unescaped

    python_keywords = set(keyword.kwlist) | {"async", "await"}
    keyword_renames: List[str] = []
    fix_lhs = getattr(ast_cfg, "FIX_ASSIGNMENT_LHS_IDENTIFIERS", True)
    fix_hyphens = getattr(ast_cfg, "FIX_FIELD_HYPHENS", True)
    fix_keywords = getattr(ast_cfg, "RENAME_PYTHON_RESERVED_KEYWORDS", True)

    def fix_line(line: str) -> str:
        # 1. Assignment '=' fix
        if fix_lhs:
            m = re.match(r"^(\s+)([a-zA-Z0-9_, ]+?)(\s*=\s*.*)$", line)
            if m:
                indent, var, rest = m.groups()
                stripped_var = var.strip()
                if ("," in stripped_var or " " in stripped_var) and not stripped_var.startswith(
                    ("def ", "class ", "return ", "if ", "elif ")
                ):
                    clean_var = re.sub(r"[, ]+", "_", stripped_var)
                    line = f"{indent}{clean_var}{rest}"

        # 2. Type annotation ':' fix for hyphens & Python reserved keywords
        if fix_hyphens or fix_keywords:
            m_ann = re.match(r"^(\s+)([a-zA-Z_][a-zA-Z0-9_-]*)(\s*:\s*.*)$", line)
            if m_ann:
                indent, var, rest = m_ann.groups()
                clean_var = var.replace("-", "_") if (fix_hyphens and "-" in var) else var
                if fix_keywords and clean_var in python_keywords:
                    renamed_kw = f"{clean_var}_field"
                    keyword_renames.append(f"'{clean_var}' -> '{renamed_kw}' [reason: Python reserved keyword used as field name]")
                    clean_var = renamed_kw
                if clean_var != var:
                    line = f"{indent}{clean_var}{rest}"
        return line

    code = "\n".join(fix_line(line_str) for line_str in code.splitlines())
    if keyword_renames:
        _log_sanitization_detail(
            context_label=context_label,
            class_name="<module>",
            class_kind="KeywordFieldFix",
            kept_count=len(keyword_renames),
            stripped_items=[],
            collapsed_items=keyword_renames,
        )

    # Strip rogue CJK / non-ASCII character leakage from bilingual models in comments or docstrings
    if getattr(ast_cfg, "STRIP_CJK_CHARACTERS", True):
        code = re.sub(r"[\u4e00-\u9fff]+", "", code)

    # Strip any accidental meta-modeling classes that mirror the prompt/JSON wrapper
    if getattr(ast_cfg, "STRIP_META_MODEL_CLASSES", True):
        banned_classes = getattr(
            ast_cfg,
            "BANNED_META_MODEL_CLASSES",
            ("ThemeObservation", "ThematicObservation", "GeneratedModule"),
        )
        if banned_classes:
            cls_pattern = "|".join(re.escape(c) for c in banned_classes)
            meta_matches = re.findall(
                rf"(?m)^class\s+({cls_pattern})\s*\([^)]*\):",
                code,
            )
            if meta_matches:
                code = re.sub(
                    rf"(?m)^class\s+({cls_pattern})\s*\([^)]*\):.*?(?=(?:\nclass\s+|\n[A-Za-z0-9_]+\s*=|\Z))",
                    "",
                    code,
                    flags=re.DOTALL,
                )
                for m_cls in meta_matches:
                    _log_sanitization_detail(
                        context_label=context_label,
                        class_name=m_cls,
                        class_kind="MetaModel",
                        kept_count=0,
                        stripped_items=[f"class {m_cls} [reason: banned prompt-wrapper meta-model]"],
                        extra_note="Meta-model class mirroring prompt envelope was stripped completely.",
                    )
    if run_ast_sanitizers:
        code = _sanitize_ast_enums(code.strip(), context_label=context_label)
        code = _sanitize_ast_models(code.strip(), context_label=context_label)
    return code.strip()


def deduplicate_consolidated_classes(code: str, context_label: str = "master_ontology") -> str:
    """
    Programmatic AST post-processor for consolidated ontologies (master_ontology.py and comprehensive_ontology.py).
    Merges duplicate Enums and BaseModels, disambiguates Enum vs BaseModel naming collisions,
    and enforces MAX_ENUM_MEMBERS_PER_CLASS and MAX_BASEMODEL_FIELDS_PER_CLASS.
    """
    clean_code = clean_python_code(code, context_label=context_label, run_ast_sanitizers=False)
    if not getattr(ast_cfg, "ENABLE_CONSOLIDATED_ONTOLOGY_MERGER", True):
        return clean_python_code(clean_code, context_label=context_label, run_ast_sanitizers=True)
    try:
        tree = ast.parse(clean_code)
    except Exception:
        return clean_code

    def is_enum_class(node: ast.ClassDef) -> bool:
        for b in node.bases:
            if isinstance(b, ast.Name) and "Enum" in b.id:
                return True
            if isinstance(b, ast.Attribute) and "Enum" in b.attr:
                return True
        return False

    def get_assigned_name(stmt: ast.AST) -> Optional[str]:
        if isinstance(stmt, ast.Assign) and stmt.targets and isinstance(stmt.targets[0], ast.Name):
            return stmt.targets[0].id
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            return stmt.target.id
        return None

    enums_by_name: Dict[str, ast.ClassDef] = {}
    models_by_name: Dict[str, ast.ClassDef] = {}
    other_nodes: List[ast.AST] = []
    merge_enums = getattr(ast_cfg, "MERGE_DUPLICATE_ENUM_CLASSES", True)
    merge_models = getattr(ast_cfg, "MERGE_DUPLICATE_BASEMODEL_CLASSES", True)

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            name = node.name
            if is_enum_class(node):
                if name not in enums_by_name:
                    enums_by_name[name] = node
                elif merge_enums:
                    existing_members = {
                        get_assigned_name(stmt)
                        for stmt in enums_by_name[name].body
                        if get_assigned_name(stmt) is not None
                    }
                    added_members, skipped_members = [], []
                    for stmt in node.body:
                        m_name = get_assigned_name(stmt)
                        if m_name:
                            if m_name not in existing_members:
                                enums_by_name[name].body.append(stmt)
                                existing_members.add(m_name)
                                added_members.append(m_name)
                            else:
                                skipped_members.append(f"{m_name} [reason: duplicate member across merged Enum '{name}']")
                    _log_sanitization_detail(
                        context_label=context_label,
                        class_name=name,
                        class_kind="Enum (Consolidation Merge)",
                        kept_count=len(existing_members),
                        stripped_items=skipped_members,
                        extra_note=f"Merged duplicate Enum class '{name}' (added {len(added_members)} unique member(s)).",
                    )
                else:
                    other_nodes.append(node)
            else:
                if name not in models_by_name:
                    models_by_name[name] = node
                elif merge_models:
                    # If the existing model lacks a docstring and the merged one has a docstring, adopt it
                    existing_has_doc = (
                        bool(models_by_name[name].body)
                        and isinstance(models_by_name[name].body[0], ast.Expr)
                        and isinstance(models_by_name[name].body[0].value, ast.Constant)
                        and isinstance(models_by_name[name].body[0].value.value, str)
                    )
                    incoming_has_doc = (
                        bool(node.body)
                        and isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and isinstance(node.body[0].value.value, str)
                    )
                    if not existing_has_doc and incoming_has_doc:
                        models_by_name[name].body.insert(0, node.body[0])

                    existing_field_idx = {
                        get_assigned_name(stmt): idx_s
                        for idx_s, stmt in enumerate(models_by_name[name].body)
                        if get_assigned_name(stmt) is not None
                    }
                    existing_fields = set(existing_field_idx.keys())
                    added_fields, skipped_fields = [], []
                    for stmt in node.body:
                        f_name = get_assigned_name(stmt)
                        if f_name:
                            if f_name not in existing_fields:
                                models_by_name[name].body.append(stmt)
                                existing_field_idx[f_name] = len(models_by_name[name].body) - 1
                                existing_fields.add(f_name)
                                added_fields.append(f_name)
                            else:
                                # Upgrade existing 'str' field to Enum-typed field if incoming field uses an Enum
                                prev_idx = existing_field_idx[f_name]
                                prev_stmt = models_by_name[name].body[prev_idx]
                                try:
                                    prev_ann = ast.unparse(prev_stmt.annotation) if isinstance(prev_stmt, ast.AnnAssign) else ""
                                    new_ann = ast.unparse(stmt.annotation) if isinstance(stmt, ast.AnnAssign) else ""
                                except Exception:
                                    prev_ann, new_ann = "", ""
                                prev_has_enum = any(en in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", prev_ann) for en in enums_by_name)
                                new_has_enum = any(en in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", new_ann) for en in enums_by_name)
                                prev_is_bool = bool(re.search(r"\bbool\b", prev_ann))
                                new_is_bool = bool(re.search(r"\bbool\b", new_ann))
                                if (new_has_enum and not prev_has_enum) or (new_is_bool and not prev_is_bool and not prev_has_enum):
                                    models_by_name[name].body[prev_idx] = stmt
                                    added_fields.append(f"{f_name} (upgraded to {new_ann})")
                                else:
                                    skipped_fields.append(f"{f_name} [reason: duplicate field across merged BaseModel '{name}']")
                    _log_sanitization_detail(
                        context_label=context_label,
                        class_name=name,
                        class_kind="BaseModel (Consolidation Merge)",
                        kept_count=len(existing_fields),
                        stripped_items=skipped_fields,
                        extra_note=f"Merged duplicate BaseModel class '{name}' (added {len(added_fields)} unique field(s)).",
                    )
                else:
                    other_nodes.append(node)
        else:
            other_nodes.append(node)

    # Deduplicate and merge top-level import statements across combined modules
    deduped_other_nodes: List[ast.AST] = []
    seen_imports: Dict[str, ast.Import] = {}
    seen_import_froms: Dict[Tuple[Optional[str], int], ast.ImportFrom] = {}
    seen_other_src: set = set()
    for o_node in other_nodes:
        if isinstance(o_node, ast.Import):
            for alias in o_node.names:
                key = f"{alias.name}:{alias.asname or ''}"
                if key not in seen_imports:
                    imp_stmt = ast.Import(names=[alias])
                    seen_imports[key] = imp_stmt
                    deduped_other_nodes.append(imp_stmt)
        elif isinstance(o_node, ast.ImportFrom):
            mod_key = (o_node.module, o_node.level or 0)
            if mod_key not in seen_import_froms:
                seen_import_froms[mod_key] = ast.ImportFrom(
                    module=o_node.module,
                    names=list(o_node.names),
                    level=o_node.level or 0,
                )
                deduped_other_nodes.append(seen_import_froms[mod_key])
            else:
                existing_imp = seen_import_froms[mod_key]
                existing_alias_keys = {(a.name, a.asname) for a in existing_imp.names}
                for alias in o_node.names:
                    if (alias.name, alias.asname) not in existing_alias_keys:
                        existing_imp.names.append(alias)
                        existing_alias_keys.add((alias.name, alias.asname))
        else:
            try:
                src_sig = ast.unparse(o_node).strip()
            except Exception:
                src_sig = ""
            if not src_sig or src_sig not in seen_other_src:
                if src_sig:
                    seen_other_src.add(src_sig)
                deduped_other_nodes.append(o_node)
    other_nodes = deduped_other_nodes

    # Merge synonymous Enum classes across communities (matching normalized core stem or high member overlap)
    if getattr(ast_cfg, "MERGE_SYNONYMOUS_ENUM_CLASSES", True) and len(enums_by_name) >= 2:
        enum_generic_suffixes = {
            "enum", "enums", "type", "types", "category", "categories",
            "kind", "kinds", "status", "level", "levels", "mode", "modes", "class",
        }
        enum_names_list = list(enums_by_name.keys())
        enum_core_tokens: Dict[str, Set[str]] = {}
        enum_member_vals: Dict[str, Set[str]] = {}
        for en_name, en_node in enums_by_name.items():
            raw_toks = [_normalize_stem(t) for t in _camel_to_snake(en_name).split("_") if t]
            core_toks = {t for t in raw_toks if t not in enum_generic_suffixes}
            enum_core_tokens[en_name] = core_toks if core_toks else set(raw_toks)
            m_vals: Set[str] = set()
            for st in en_node.body:
                m_n = get_assigned_name(st)
                if m_n and m_n.strip().upper() != "OTHER":
                    val_obj = None
                    if isinstance(st, ast.Assign) and isinstance(st.value, ast.Constant):
                        val_obj = st.value.value
                    elif isinstance(st, ast.AnnAssign) and st.value and isinstance(st.value, ast.Constant):
                        val_obj = st.value.value
                    norm_v = str(val_obj if val_obj is not None else m_n).strip().lower()
                    if norm_v and norm_v != "other":
                        m_vals.add(norm_v)
            enum_member_vals[en_name] = m_vals

        enum_alias_map: Dict[str, str] = {}
        for i_en in range(len(enum_names_list)):
            primary_en = enum_names_list[i_en]
            if primary_en not in enums_by_name:
                continue
            for j_en in range(i_en + 1, len(enum_names_list)):
                sec_en = enum_names_list[j_en]
                if sec_en not in enums_by_name:
                    continue
                ct_a = enum_core_tokens[primary_en]
                ct_b = enum_core_tokens[sec_en]
                union_ct = ct_a | ct_b
                name_sim = len(ct_a & ct_b) / len(union_ct) if union_ct else 0.0
                exact_core = bool(ct_a and ct_a == ct_b)

                mv_a = enum_member_vals[primary_en]
                mv_b = enum_member_vals[sec_en]
                shared_mv = len(mv_a & mv_b)
                min_mv = min(len(mv_a), len(mv_b))
                mv_containment = shared_mv / max(1, min_mv) if min_mv > 0 else 0.0

                if (exact_core and shared_mv >= 1) or (mv_containment >= 0.60 and shared_mv >= 2 and name_sim >= 0.50):
                    sec_node = enums_by_name.pop(sec_en)
                    existing_m = {
                        get_assigned_name(st)
                        for st in enums_by_name[primary_en].body
                        if get_assigned_name(st) is not None
                    }
                    for st in sec_node.body:
                        m_n = get_assigned_name(st)
                        if m_n and m_n not in existing_m:
                            enums_by_name[primary_en].body.append(st)
                            existing_m.add(m_n)
                    enum_member_vals[primary_en] |= mv_b
                    enum_alias_map[sec_en] = primary_en
                    _log_sanitization_detail(
                        context_label=context_label,
                        class_name=primary_en,
                        class_kind="Enum (Synonymous Merge)",
                        kept_count=len(existing_m),
                        stripped_items=[f"{sec_en} -> {primary_en}"],
                        extra_note=f"Merged synonymous Enum '{sec_en}' into '{primary_en}'.",
                    )

        if enum_alias_map:
            class _EnumAliasRewriter(ast.NodeTransformer):
                def visit_Name(self, n: ast.Name) -> ast.AST:
                    if isinstance(n.ctx, ast.Load) and n.id in enum_alias_map:
                        return ast.copy_location(ast.Name(id=enum_alias_map[n.id], ctx=ast.Load()), n)
                    return n

                def visit_Constant(self, n: ast.Constant) -> ast.AST:
                    if isinstance(n.value, str) and n.value in enum_alias_map:
                        return ast.copy_location(ast.Constant(value=enum_alias_map[n.value]), n)
                    return n

            en_rewriter = _EnumAliasRewriter()
            for m_node in models_by_name.values():
                for st in m_node.body:
                    if isinstance(st, ast.AnnAssign) and st.annotation is not None:
                        st.annotation = en_rewriter.visit(st.annotation)

    # Disambiguate Enum vs BaseModel name collisions
    if getattr(ast_cfg, "DISAMBIGUATE_ENUM_BASEMODEL_COLLISIONS", True):
        collision_suffix = getattr(ast_cfg, "COLLISION_RENAME_SUFFIX", "Detail") or "Detail"
        for m_name in list(models_by_name.keys()):
            if m_name in enums_by_name:
                new_name = f"{m_name}{collision_suffix}"
                model_node = models_by_name.pop(m_name)
                model_node.name = new_name
                models_by_name[new_name] = model_node
                _log_sanitization_detail(
                    context_label=context_label,
                    class_name=m_name,
                    class_kind="BaseModel (Collision Rename)",
                    kept_count=len(model_node.body),
                    stripped_items=[],
                    extra_note=f"Renamed BaseModel '{m_name}' -> '{new_name}' to disambiguate collision with Enum '{m_name}'.",
                )

    tree.body = other_nodes + list(enums_by_name.values()) + list(models_by_name.values())
    try:
        merged_code = ast.unparse(tree)
        if getattr(ast_cfg, "RESANITIZE_MERGED_ONTOLOGY", True):
            merged_code = _sanitize_ast_enums(merged_code, context_label=f"{context_label} (merged)")
            merged_code = _sanitize_ast_models(merged_code, context_label=f"{context_label} (merged)")
        return merged_code
    except Exception:
        return clean_code


def sanitize_module_name(name: str, fallback: str = "domain_schema") -> str:
    """Normalizes a module_name string into a valid snake_case Python module identifier."""
    if not name:
        return fallback
    cleaned = re.sub(r"\.py$", "", str(name).strip().lower())
    cleaned = re.sub(r"[^a-z0-9_]+", "_", cleaned).strip("_")
    stripped_suffix = re.sub(r"_(?:schema|schemas|module|ontology|models|model)$", "", cleaned).strip("_")
    if stripped_suffix and stripped_suffix not in ("domain", "community", "master", "comprehensive"):
        cleaned = stripped_suffix
    return cleaned or fallback


def _camel_to_snake(name: str) -> str:
    """Converts a PascalCase / CamelCase identifier into snake_case."""
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", str(name).strip())
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()
    return re.sub(r"[^a-z0-9_]+", "_", s2).strip("_")


def _extract_ast_basemodel_names(code: str) -> List[str]:
    """Returns snake_case names of all non-Enum BaseModel classes defined in `code`."""
    try:
        tree = ast.parse(code)
    except Exception:
        return []

    def is_enum_class(node: ast.ClassDef) -> bool:
        for b in node.bases:
            if isinstance(b, ast.Name) and "Enum" in b.id:
                return True
            if isinstance(b, ast.Attribute) and "Enum" in b.attr:
                return True
        return False

    names: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and not is_enum_class(node):
            snake = sanitize_module_name(_camel_to_snake(node.name), fallback="")
            if snake and snake not in names:
                names.append(snake)
    return names


def _resolve_unique_module_name(
    raw_mod_name: str,
    code: str,
    top_terms: Optional[List[str]],
    used_names: set,
    fallback: str,
) -> str:
    """
    Ensures each community `.py` file receives a distinct, specific snake_case module name.
    If the LLM's `raw_mod_name` is generic or collides with an already-used module name in
    `used_names`, disambiguates using the module's AST BaseModel class names and C-TF-IDF
    `top_domain_terms`.
    """
    candidate = sanitize_module_name(raw_mod_name, fallback=fallback)
    is_generic = candidate in ("domain_schema", "community_schema", fallback) or candidate.startswith("community_")
    model_names = _extract_ast_basemodel_names(code)
    term_slugs = [
        sanitize_module_name(t, fallback="")
        for t in (top_terms or [])
        if sanitize_module_name(t, fallback="")
    ]

    if not is_generic and candidate not in used_names:
        used_names.add(candidate)
        return candidate

    # 1. Try primary BaseModel class names directly (in snake_case)
    for m_name in model_names:
        if m_name not in used_names:
            used_names.add(m_name)
            return m_name

    # 2. Try combining the top distinctive C-TF-IDF term with the primary BaseModel name or candidate
    for t_slug in term_slugs:
        if model_names:
            t_tokens = [tok for tok in t_slug.split("_") if tok and tok not in model_names[0].split("_")]
            if t_tokens:
                combined_model = f"{'_'.join(t_tokens[:2])}_{model_names[0]}"
                if combined_model not in used_names:
                    used_names.add(combined_model)
                    return combined_model
        if not is_generic:
            t_tokens = [tok for tok in t_slug.split("_") if tok and tok not in candidate.split("_")]
            if t_tokens:
                combined_cand = f"{candidate}_{'_'.join(t_tokens[:2])}"
                if combined_cand not in used_names:
                    used_names.add(combined_cand)
                    return combined_cand
        if len(t_slug.split("_")) >= 2 and t_slug not in used_names:
            used_names.add(t_slug)
            return t_slug

    # 3. Try combining top two BaseModel names
    if len(model_names) >= 2:
        pair_name = f"{model_names[0]}_{model_names[1]}"
        if pair_name not in used_names:
            used_names.add(pair_name)
            return pair_name

    # 4. Deterministic fallback with target suffix
    base = model_names[0] if model_names else (term_slugs[0] if term_slugs else candidate)
    unique_cand = f"{base}_{fallback}" if base != fallback else fallback
    used_names.add(unique_cand)
    return unique_cand


def validate_python_syntax(code: str) -> Tuple[bool, Optional[str]]:
    """Checks whether cleaned Python code parses into a non-empty AST with at least one class."""
    if not code or not code.strip():
        return False, "Empty source_code returned."
    try:
        tree = ast.parse(code)
        has_class = any(isinstance(node, ast.ClassDef) for node in tree.body)
        if not has_class:
            return False, "Generated source_code contains no Python class definitions (BaseModel or Enum)."
        return True, None
    except SyntaxError as err:
        return False, f"SyntaxError: {err}"
    except Exception as err:
        return False, str(err)


_GENERIC_CLASS_SUFFIX_TOKENS = {
    "record",
    "records",
    "profile",
    "profiles",
    "model",
    "models",
    "info",
    "information",
    "data",
    "detail",
    "details",
    "entry",
    "entries",
    "item",
    "items",
    "object",
    "entity",
    "summary",
    "workflow",
    "schema",
    "specification",
    "specifications",
    "attributes",
    "metadata",
}


def _normalize_stem(token: str) -> str:
    t = token.lower().strip()
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("es") and not t.endswith(("ses", "xes", "zes")):
        return t[:-1]
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def detect_and_merge_semantic_duplicate_classes(
    comprehensive_code: str,
    llm_merge_fn: Optional[Any] = None,
    context_label: str = "master_ontology",
) -> Tuple[str, List[str]]:
    """
    Phase 2 Targeted Semantic Duplicate Resolver:
      1. Parses `comprehensive_code` (the lossless AST union of all Phase 1 community schemas).
      2. Identifies pairs/clusters of differently-named `BaseModel` classes across communities
         that model the same underlying entity (based on core class-name stems + field overlap),
         while never merging classes that have a parent-child composition reference.
      3. Leaves all unique/non-overlapping `BaseModel` classes 100% untouched (zero token loss),
         merges only the overlapping class clusters (via `llm_merge_fn` if provided, with automatic
         fallback to deterministic AST field union), and rewrites any type references to merged
         class names across the ontology AST.
    Returns `(master_ontology_code, merge_notes)`.
    """
    try:
        tree = ast.parse(comprehensive_code)
    except Exception:
        return comprehensive_code, []

    def is_enum_class(node: ast.ClassDef) -> bool:
        for b in node.bases:
            if isinstance(b, ast.Name) and "Enum" in b.id:
                return True
            if isinstance(b, ast.Attribute) and "Enum" in b.attr:
                return True
        return False

    def get_assigned_name(stmt: ast.AST) -> Optional[str]:
        if isinstance(stmt, ast.Assign) and stmt.targets and isinstance(stmt.targets[0], ast.Name):
            return stmt.targets[0].id
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            return stmt.target.id
        return None

    other_nodes: List[ast.AST] = []
    enums_by_name: Dict[str, ast.ClassDef] = {}
    models_by_name: Dict[str, ast.ClassDef] = {}

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            if is_enum_class(node):
                enums_by_name[node.name] = node
            else:
                models_by_name[node.name] = node
        else:
            other_nodes.append(node)

    model_names = list(models_by_name.keys())
    if len(model_names) < 2:
        return comprehensive_code, []

    # Extract signature features for each BaseModel
    core_tokens_by_model: Dict[str, Set[str]] = {}
    all_tokens_by_model: Dict[str, Set[str]] = {}
    fields_by_model: Dict[str, Set[str]] = {}
    refs_by_model: Dict[str, Set[str]] = {}

    for m_name, m_node in models_by_name.items():
        raw_toks = [_normalize_stem(t) for t in _camel_to_snake(m_name).split("_") if t]
        core_toks = {t for t in raw_toks if t not in _GENERIC_CLASS_SUFFIX_TOKENS}
        all_tokens_by_model[m_name] = set(raw_toks)
        core_tokens_by_model[m_name] = core_toks if core_toks else set(raw_toks)

        f_set: Set[str] = set()
        r_set: Set[str] = set()
        for stmt in m_node.body:
            f_name = get_assigned_name(stmt)
            if f_name:
                f_set.add(_normalize_stem(f_name))
            if isinstance(stmt, ast.AnnAssign) and stmt.annotation is not None:
                for sub in ast.walk(stmt.annotation):
                    if isinstance(sub, ast.Name):
                        r_set.add(sub.id)
                    elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        r_set.add(sub.value)
        fields_by_model[m_name] = f_set
        refs_by_model[m_name] = r_set

    # Pairwise duplicate detection
    adj: Dict[str, Set[str]] = {m: set() for m in model_names}
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            a, b = model_names[i], model_names[j]
            # Never merge parent and child models that reference one another
            if b in refs_by_model[a] or a in refs_by_model[b]:
                continue

            ct_a, ct_b = core_tokens_by_model[a], core_tokens_by_model[b]
            union_ct = ct_a | ct_b
            name_sim = len(ct_a & ct_b) / len(union_ct) if union_ct else 0.0
            exact_core_name = bool(ct_a and ct_a == ct_b)

            f_a, f_b = fields_by_model[a], fields_by_model[b]
            shared_fields = len(f_a & f_b)
            min_fields = min(len(f_a), len(f_b))
            field_containment = shared_fields / max(1, min_fields) if min_fields > 0 else 0.0

            is_dup = False
            if exact_core_name and (shared_fields >= 1 or len(ct_a) >= 2):
                is_dup = True
            elif field_containment >= 0.50 and shared_fields >= 2 and name_sim >= 0.30:
                is_dup = True
            elif (0.55 * field_containment + 0.45 * name_sim) >= 0.60 and shared_fields >= 2:
                is_dup = True

            if is_dup:
                adj[a].add(b)
                adj[b].add(a)

    # Extract connected components of size >= 2
    visited: Set[str] = set()
    duplicate_clusters: List[List[str]] = []
    for m in model_names:
        if m not in visited and adj[m]:
            comp: List[str] = []
            queue = [m]
            visited.add(m)
            while queue:
                curr = queue.pop(0)
                comp.append(curr)
                for nxt in sorted(adj[curr]):
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
            # Order cluster members by field count descending so the richest class is primary
            comp.sort(key=lambda x: (len(fields_by_model[x]), -model_names.index(x)), reverse=True)
            duplicate_clusters.append(comp)

    if not duplicate_clusters:
        return comprehensive_code, []

    alias_map: Dict[str, str] = {}
    merge_notes: List[str] = []

    for cluster_idx, cluster in enumerate(duplicate_clusters, start=1):
        primary_name = cluster[0]
        secondary_names = cluster[1:]
        merged_via_llm = False

        if callable(llm_merge_fn):
            try:
                # Collect only the Enums referenced by this cluster and the BaseModels in this cluster
                cluster_enum_names: List[str] = []
                for c_name in cluster:
                    for r_name in refs_by_model.get(c_name, set()):
                        if r_name in enums_by_name and r_name not in cluster_enum_names:
                            cluster_enum_names.append(r_name)
                snippet_nodes: List[ast.AST] = (
                    [enums_by_name[en] for en in cluster_enum_names]
                    + [models_by_name[cn] for cn in cluster]
                )
                snippet_mod = ast.Module(body=snippet_nodes, type_ignores=[])
                snippet_code = ast.unparse(snippet_mod)
                llm_merged_code = llm_merge_fn(
                    f"dup_cluster_{cluster_idx}_{primary_name}",
                    snippet_code,
                    primary_name,
                )
                if llm_merged_code:
                    llm_tree = ast.parse(llm_merged_code)
                    llm_models = [n for n in llm_tree.body if isinstance(n, ast.ClassDef) and not is_enum_class(n)]
                    llm_enums = [n for n in llm_tree.body if isinstance(n, ast.ClassDef) and is_enum_class(n)]
                    if llm_models:
                        chosen_model = next((m for m in llm_models if m.name == primary_name), llm_models[0])
                        target_name = chosen_model.name
                        for en_node in llm_enums:
                            enums_by_name[en_node.name] = en_node
                        for old_c in cluster:
                            models_by_name.pop(old_c, None)
                            if old_c != target_name:
                                alias_map[old_c] = target_name
                        models_by_name[target_name] = chosen_model
                        merged_via_llm = True
                        merge_notes.append(
                            f"Merged semantic duplicate cluster {cluster} -> '{target_name}' (targeted LLM merge)"
                        )
            except Exception:
                merged_via_llm = False

        if not merged_via_llm:
            # Deterministic AST field union into primary_name
            primary_node = models_by_name[primary_name]
            for sec_name in secondary_names:
                sec_node = models_by_name.pop(sec_name, None)
                if sec_node is not None:
                    sec_Node_copy = ast.ClassDef(
                        name=primary_name,
                        bases=sec_node.bases,
                        keywords=sec_node.keywords,
                        body=sec_node.body,
                        decorator_list=sec_node.decorator_list,
                    )
                    # Append fields; deduplicate_consolidated_classes will unify and cap them cleanly
                    primary_node.body.extend(sec_Node_copy.body)
                    alias_map[sec_name] = primary_name
            merge_notes.append(
                f"Merged semantic duplicate cluster {cluster} -> '{primary_name}' (deterministic AST union)"
            )

        _log_sanitization_detail(
            context_label=context_label,
            class_name=primary_name,
            class_kind="BaseModel (Semantic Duplicate Merge)",
            kept_count=len(cluster),
            stripped_items=[f"{s} -> {alias_map.get(s, primary_name)}" for s in secondary_names],
            extra_note=merge_notes[-1],
        )

    # Rewrite any type annotation referencing a merged secondary class name across all remaining models
    if alias_map:
        class _ClassAliasRewriter(ast.NodeTransformer):
            def visit_Name(self, n: ast.Name) -> ast.AST:
                if isinstance(n.ctx, ast.Load) and n.id in alias_map:
                    return ast.copy_location(ast.Name(id=alias_map[n.id], ctx=ast.Load()), n)
                return n

            def visit_Constant(self, n: ast.Constant) -> ast.AST:
                if isinstance(n.value, str) and n.value in alias_map:
                    return ast.copy_location(ast.Constant(value=alias_map[n.value]), n)
                return n

        rewriter = _ClassAliasRewriter()
        for m_node in models_by_name.values():
            for st in m_node.body:
                if isinstance(st, ast.AnnAssign) and st.annotation is not None:
                    st.annotation = rewriter.visit(st.annotation)

    tree.body = other_nodes + list(enums_by_name.values()) + list(models_by_name.values())
    try:
        raw_merged = ast.unparse(tree)
        final_master = deduplicate_consolidated_classes(raw_merged, context_label=context_label)
        return final_master, merge_notes
    except Exception:
        return comprehensive_code, merge_notes
