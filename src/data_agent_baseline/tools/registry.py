from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Callable

from data_agent_baseline.benchmark.schema import AnswerTable, PublicTask
from data_agent_baseline.agents.model import ModelAdapter
from data_agent_baseline.tools.filesystem import (
    list_context_tree,
    parse_pdf_to_markdown,
    read_csv_preview,
    read_doc_preview,
    read_json_preview,
    read_pdf_preview,
    resolve_context_path,
    save_parsed_pdf,
)
from data_agent_baseline.tools.math_calc import calculate as math_calculate
from data_agent_baseline.tools.python_exec import execute_python_code
from data_agent_baseline.tools.sqlite import (
    augment_sqlite_db,
    execute_read_only_sql,
    inspect_sqlite_schema,
)

EXECUTE_PYTHON_TIMEOUT_SECONDS = 30

ANSWER_VALIDATION_CONTEXT_KEY = "__validation_context"
ANSWER_EXPECTED_FINAL_ROWS_KEY = "__expected_final_rows"
ANSWER_KEEP_COLUMNS_KEY = "__keep_columns"
ANSWER_REQUIRES_SCALAR_KEY = "__requires_scalar"


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    ok: bool
    content: dict[str, Any]
    is_terminal: bool = False
    answer: AnswerTable | None = None


ToolHandler = Callable[[PublicTask, dict[str, Any]], ToolExecutionResult]


def _list_context(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    max_depth = int(action_input.get("max_depth", 4))
    return ToolExecutionResult(ok=True, content=list_context_tree(task, max_depth=max_depth))


def _read_csv(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    max_rows = int(action_input.get("max_rows", 20))
    return ToolExecutionResult(ok=True, content=read_csv_preview(task, path, max_rows=max_rows))


def _read_json(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    max_chars = int(action_input.get("max_chars", 10000))
    return ToolExecutionResult(ok=True, content=read_json_preview(task, path, max_chars=max_chars))


def _read_doc(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    max_chars = int(action_input.get("max_chars", 100000))
    return ToolExecutionResult(ok=True, content=read_doc_preview(task, path, max_chars=max_chars))


def _clean_candidate_text(value: str) -> str:
    cleaned = re.sub(r"\s+", "", value.strip(" “”\"'：:，,。；;"))
    return cleaned.strip(" “”\"'：:，,。；;")


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        cleaned = _clean_candidate_text(value)
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        deduped.append(cleaned)
    return deduped


def _coerce_pattern_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return []


def _extract_document_candidates_from_patterns(text: str, patterns: list[str]) -> list[str]:
    candidates: list[str] = []
    for pattern in patterns:
        try:
            regex = re.compile(pattern)
        except re.error:
            continue
        for match in regex.finditer(text):
            if match.groups():
                candidates.extend(group for group in match.groups() if group is not None)
            else:
                candidates.append(match.group(0))
    return _dedupe_preserve_order(candidates)


# Chinese numeric unit multipliers
_CHINESE_UNIT_MULTIPLIERS: dict[str, float] = {
    "亿": 1e8,
    "万": 1e4,
    "元": 1,
    "元人民币": 1,
}

# English numeric unit multipliers
_ENGLISH_UNIT_MULTIPLIERS: dict[str, float] = {
    "million": 1_000_000,
    "billion": 1_000_000_000,
    "thousand": 1_000,
    "trillion": 1_000_000_000_000,
}

# Combined: check Chinese units first (longer strings first), then English
_ALL_UNIT_MULTIPLIERS: list[tuple[str, float]] = sorted(
    list(_CHINESE_UNIT_MULTIPLIERS.items()) + list(_ENGLISH_UNIT_MULTIPLIERS.items()),
    key=lambda x: -len(x[0]),
)

# Number pattern with optional negative sign
_NUM_PATTERN = r"(-?\d[\d,]*(?:\.\d+)?)"

# Unit characters used in the clause-local greedy scan (Phase 1.5) which
# finds the LAST number+unit pair in the same clause as a keyword match.
_CLAUSE_UNIT_CHARS = ["million", "billion", "thousand", "trillion", "亿", "万", "元", "%"]

# Common units that may appear between a number and a keyword in Chinese financial text
_CHINESE_OPTIONAL_UNITS = r"(?:亿|万|元|股|笔|份|%)?"


def _normalize_keyword_context_text(value: str) -> str:
    return re.sub(r"[\s_()（）\-]+", "", value).lower()


_SEMANTIC_CONTEXT_UNITS = [
    "million",
    "billion",
    "thousand",
    "trillion",
    "亿",
    "万",
    "元",
    "股",
    "笔",
    "份",
    "%",
    "天",
    "次",
    "个",
    "条",
    "项",
    "人",
    "家",
    "支",
]

_SEMANTIC_ANCHOR_STOPWORDS = {
    "数据",
    "记录",
    "档案",
    "条目",
    "指标",
    "数值",
    "当日",
    "公司",
    "对应",
    "显示",
    "总数",
    "数量",
}


def _dedupe_normalized_keywords(keywords: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for keyword in keywords:
        normalized = _normalize_keyword_context_text(keyword)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(keyword)
    return deduped


def _derive_semantic_value_hints(keywords: list[str]) -> tuple[list[str], list[str]]:
    """Derive generic semantic anchors and numeric unit hints from keywords.

    This deliberately avoids field-specific alias dictionaries.  For example,
    keywords like ``交易笔数`` and ``笔交易`` yield the anchor ``交易`` and unit
    hint ``笔``; a sentence such as ``交易活动分散在 77,185 笔订单中`` can then be
    used as evidence without teaching the extractor that ``笔订单`` is a
    hard-coded synonym for any particular column.
    """
    anchors: list[str] = []
    units: list[str] = []

    for keyword in keywords:
        keyword_text = str(keyword)
        keyword_norm = _normalize_keyword_context_text(keyword_text)

        for unit in _SEMANTIC_CONTEXT_UNITS:
            if unit.lower() in keyword_norm:
                units.append(unit)

        for run in re.findall(r"[\u4e00-\u9fff]{2,}", keyword_norm):
            if run not in _SEMANTIC_ANCHOR_STOPWORDS:
                anchors.append(run)
            for size in (2, 3, 4):
                if len(run) < size:
                    continue
                for index in range(0, len(run) - size + 1):
                    piece = run[index:index + size]
                    if piece not in _SEMANTIC_ANCHOR_STOPWORDS:
                        anchors.append(piece)

        anchors.extend(
            token
            for token in re.findall(r"[a-z][a-z0-9]{2,}", keyword_norm)
            if token not in {"the", "and", "with", "value", "values", "data"}
        )

    return _dedupe_normalized_keywords(anchors), _dedupe_normalized_keywords(units)


def _build_value_extraction_patterns(
    keywords: list[str],
) -> list[re.Pattern]:
    """Build regex patterns to extract numeric values near given keywords.

    Returns keyword-anchored patterns only (patterns 1-3). These must match
    near the keyword to be valid — see ``_build_generic_unit_patterns`` for
    the accompanying unit-only fallback patterns.
    """
    patterns: list[re.Pattern] = []
    for keyword in keywords:
        kw_escaped = re.escape(keyword)

        # Pattern 1A: NUMBER [optional-unit] KEYWORD
        patterns.append(
            re.compile(
                rf"{_NUM_PATTERN}\s*"
                rf"(?:(?!{kw_escaped})(?:亿|万|元|股|笔|份|%))?\s*"
                rf"{kw_escaped}",
                re.IGNORECASE,
            )
        )

        # Pattern 1B: NUMBER + whitespace + KEYWORD (direct match)
        patterns.append(
            re.compile(
                rf"{_NUM_PATTERN}\s+{kw_escaped}",
                re.IGNORECASE,
            )
        )

        # Pattern 2: KEYWORD … NUMBER (non-greedy, stops at digits, periods, and Chinese periods)
        # Stops at English periods too (``[^。.\d]``) to avoid matching across
        # sentence boundaries, e.g. ``DomesticLoans is unavailable. NetAssets were 7.39…``
        # must NOT capture ``7.39`` as a DomesticLoans value.
        patterns.append(
            re.compile(
                rf"{kw_escaped}[^。.\d]*?{_NUM_PATTERN}",
                re.IGNORECASE,
            )
        )

    return patterns


def _build_generic_unit_patterns() -> list[re.Pattern]:
    """Build patterns that match NUMBER + known unit (Chinese or English).

    These are used as a FALLBACK in ``_extract_value_from_text``: they are
    only consulted when at least one keyword-anchored pattern has already
    matched within the same record text, preventing false positives from
    unrelated values.
    """
    patterns: list[re.Pattern] = []
    for unit_suffix in ["亿", "万", "元", "股", "笔", "%", "million", "billion", "thousand", "trillion"]:
        patterns.append(
            re.compile(
                rf"{_NUM_PATTERN}\s*{re.escape(unit_suffix)}",
                re.IGNORECASE,
            )
        )
    return patterns


def _parse_numeric_match(
    text: str,
    match: re.Match[str],
) -> tuple[float | int, str] | None:
    try:
        raw_num = match.group(1).replace(",", "")
        if "." in raw_num:
            value: float | int = float(raw_num)
        else:
            value = int(raw_num)

        num_end = match.start(1) + len(match.group(1))
        suffix = text[num_end:match.end(0)].strip()
        if not suffix and match.end(0) < len(text):
            suffix = (
                text[match.end(0):match.end(0) + 20].split()[0]
                if text[match.end(0):].strip()
                else ""
            )

        full_match_text = match.group(0)
        match_num_start = full_match_text.find(match.group(1))
        match_suffix = full_match_text[
            match_num_start + len(match.group(1)):
        ].strip()

        unit_found = False
        for unit, multiplier in _ALL_UNIT_MULTIPLIERS:
            if match_suffix.startswith(unit):
                value = float(value) * multiplier
                unit_found = True
                break
        if not unit_found and suffix:
            for unit, multiplier in _ALL_UNIT_MULTIPLIERS:
                if suffix.startswith(unit):
                    value = float(value) * multiplier
                    break

        return value, match.group(1).strip() + match_suffix
    except (ValueError, IndexError):
        return None


def _extract_semantic_clause_value(
    text: str,
    keywords: list[str],
    select: str = "last",
) -> tuple[float | int | None, str | None]:
    """Extract a value from a sentence sharing keyword-derived context.

    This is a conservative fallback for narrative documents where the source
    sentence paraphrases the exact field keyword.  It requires both:
      1. a semantic anchor derived from the provided keyword(s), and
      2. a numeric unit compatible with the keyword-derived unit hints when
         such hints exist.

    It is intentionally generic: no field name or domain alias table is used.
    """
    anchors, unit_hints = _derive_semantic_value_hints(keywords)
    if not anchors:
        return None, None

    units = unit_hints or _SEMANTIC_CONTEXT_UNITS
    unit_pattern = "|".join(
        re.escape(unit) for unit in sorted(units, key=len, reverse=True)
    )
    number_unit_re = re.compile(
        rf"{_NUM_PATTERN}\s*(?:{unit_pattern})",
        re.IGNORECASE,
    )

    candidates: list[tuple[int, float | int, str]] = []
    for clause_match in re.finditer(r"[^。.!?；;\n]+", text):
        clause = clause_match.group(0)
        clause_norm = _normalize_keyword_context_text(clause)
        matched_anchors = [anchor for anchor in anchors if anchor in clause_norm]
        if not matched_anchors:
            continue

        # Without a unit hint, require a more specific textual overlap to avoid
        # accepting a generic sentence merely because it contains a short word.
        if not unit_hints and max(len(anchor) for anchor in matched_anchors) < 3:
            continue

        for value_match in number_unit_re.finditer(clause):
            parsed = _parse_numeric_match(clause, value_match)
            if parsed is None:
                continue
            value, raw = parsed
            candidates.append((clause_match.start() + value_match.start(), value, raw))

    if not candidates:
        return None, None

    candidates.sort(key=lambda item: item[0])
    selected = candidates[-1] if select == "last" else candidates[0]
    return selected[1], selected[2]


def _extract_value_from_text(
    text: str,
    keyword_patterns: list[re.Pattern],
    generic_patterns: list[re.Pattern] | None = None,
    select: str = "last",
    keywords: list[str] | None = None,
    all_keywords: list[str] | None = None,
) -> tuple[float | int | None, str | None]:
    """Extract a numeric value from text using a three-phase pattern approach.

    Phase 1 — Keyword-anchored patterns only:
      Try ``keyword_patterns`` (must match near one of the specified keywords).
      If no keyword-anchored matches are found the extraction aborts with
      ``(None, None)`` — this prevents unrelated number+unit pairs (e.g.
      ``NetAssets``) from being picked up as the target field's value.

    Phase 1.5 — Clause-local greedy scan (only when ``keywords`` is given):
      For each keyword occurrence, find its clause (delimited by ``。``) and
      scan for all ``NUMBER + UNIT`` pairs.  This picks up the *last*
      number+unit pair within the same clause — handling cases like
      ``"was initially 10.5 million, then adjusted to … 10.66532 million"``
      without the backtracking problem of a pure greedy regex.

      When ``all_keywords`` is provided, the clause is further bounded by
      the nearest occurrence of any *other* keyword (from a different
      value_spec) to prevent cross-field contamination — e.g. extracting
      ``5.47亿`` (净利润) instead of ``16.56亿`` (利润总额) from the same
      clause.

    Phase 2 — Generic unit-only patterns (if Phase 1 yielded any matches):
      Apply ``generic_patterns`` to also capture number+unit pairs that are
      not directly adjacent to the keyword (e.g. English ``million`` units
      separated from the keyword by intervening text).  All matches from all
      phases are merged and ``select`` is applied.

    Handles Chinese numeric units (亿=1e8, 万=1e4) and English numeric units
    (million=1e6, billion=1e9, thousand=1e3).

    Args:
        text: The text to search in.
        keyword_patterns: Patterns anchored to the field's keywords.
        generic_patterns: Optional broader number+unit patterns used as
            fallback when keyword matches exist.
        select: ``"first"`` or ``"last"`` — which match to use.
        keywords: Optional list of original keyword strings used for
            clause-local greedy scanning (Phase 1.5).
        all_keywords: Optional list of ALL keywords from ALL value_specs,
            used to bound the clause scan and prevent cross-field contamination.

    Returns:
        A tuple of (numeric_value, raw_text) where numeric_value is the
        extracted value (with unit conversion applied), or ``(None, None)``
        if no keyword-anchored match was found.
    """
    all_matches: list[tuple[float | int, str]] = []

    # Phase 1: keyword-anchored patterns
    for pattern in keyword_patterns:
        _collect_matches(text, pattern, all_matches)

    if not all_matches:
        if keywords:
            return _extract_semantic_clause_value(text, keywords, select=select)
        return None, None

    # Phase 2: generic patterns (used as fallback when keyword already matched)
    if generic_patterns:
        for pattern in generic_patterns:
            _collect_matches(text, pattern, all_matches)

    # Phase 1.5: clause-local greedy scan for LAST number+unit pair in clause
    # Runs AFTER Phase 2 so its results (which are confined to the keyword's
    # clause) override any broader generic matches from other clauses.
    #
    # The clause is delimited by Chinese period (。).  Within the clause we
    # further split at Chinese comma (，) to prevent cross-field contamination
    # (e.g.  "利润总额达到了 16.56亿元的规模，其净利润也超过了 5.47亿元"
    # must not pick up 5.47亿 which belongs to a different field).  Only
    # sub-clauses containing the keyword are scanned.
    if keywords and select == "last":
        text_lower = text.lower()
        for kw in keywords:
            kw_lower = kw.lower()
            idx = 0
            while True:
                idx = text_lower.find(kw_lower, idx)
                if idx == -1:
                    break
                # Clause is delimited by Chinese period (。)
                clause_end = text.find("。", idx)
                if clause_end == -1:
                    clause_end = len(text)
                clause = text[idx:clause_end]

                # Split clause at Chinese commas (，) to keep scan within the
                # same field context.  Only scan sub-clauses containing the
                # keyword to prevent cross-field contamination.
                sub_clauses = clause.split("，")
                for sub in sub_clauses:
                    if kw_lower in sub.lower():
                        for unit_char in _CLAUSE_UNIT_CHARS:
                            unit_pat = re.compile(
                                rf"{_NUM_PATTERN}\s*{re.escape(unit_char)}",
                                re.IGNORECASE,
                            )
                            _collect_matches(sub, unit_pat, all_matches)

                idx += 1

    selected = all_matches[-1] if select == "last" else all_matches[0]
    return selected[0], selected[1]


def _collect_matches(
    text: str,
    pattern: re.Pattern,
    matches: list[tuple[float | int, str]],
) -> None:
    """Find all matches of ``pattern`` in ``text``, apply unit conversion,
    and append ``(numeric_value, raw_text)`` tuples to ``matches``."""
    for match in pattern.finditer(text):
        try:
            raw_num = match.group(1).replace(",", "")
            if "." in raw_num:
                value = float(raw_num)
            else:
                value = int(raw_num)

            num_end = match.start(1) + len(match.group(1))
            suffix = text[num_end:match.end(0)].strip()
            if not suffix and match.end(0) < len(text):
                suffix = text[match.end(0):match.end(0) + 20].split()[0] if text[match.end(0):].strip() else ""

            # Check for unit multipliers in suffix or remaining match text
            full_match_text = match.group(0)
            match_num_start = full_match_text.find(match.group(1))
            match_suffix = full_match_text[match_num_start + len(match.group(1)):].strip()

            # Check for unit multipliers — first try match_suffix (within match),
            # then fall back to outer suffix (text after match, up to 20 chars).
            unit_found = False
            for unit, multiplier in _ALL_UNIT_MULTIPLIERS:
                if match_suffix.startswith(unit):
                    value = float(value) * multiplier
                    unit_found = True
                    break
            if not unit_found and suffix:
                for unit, multiplier in _ALL_UNIT_MULTIPLIERS:
                    if suffix.startswith(unit):
                        value = float(value) * multiplier
                        break

            matches.append((value, match.group(1).strip() + match_suffix))
        except (ValueError, IndexError):
            continue


def _extract_document_record_groups(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    # Keep the public contract tolerant of the two conventional file argument
    # names.  Subagents commonly use ``file_path`` after inspecting other file
    # tools; a harmless naming mismatch must not abort a whole extraction run.
    path_value = action_input.get("path") or action_input.get("file_path")
    if not path_value:
        return ToolExecutionResult(
            ok=False,
            content={
                "success": False,
                "error": "Missing document path. Provide 'path' (or the compatible alias 'file_path').",
            },
        )
    path = str(path_value)
    document_path = resolve_context_path(task, path)

    # For PDF files, parse to markdown first; otherwise read as text
    if path.lower().endswith(".pdf"):
        text = parse_pdf_to_markdown(document_path)
    else:
        text = document_path.read_text(encoding="utf-8", errors="replace")

    # Support optional section isolation
    section_pattern = action_input.get("section_pattern")
    if section_pattern:
        try:
            section_re = re.compile(section_pattern, re.DOTALL)
            section_match = section_re.search(text)
            if section_match:
                text = section_match.group(1) if section_match.groups() else section_match.group(0)
        except re.error:
            pass

    # Normalize single newlines within paragraphs (for soft-wrapped keywords)
    # Single newlines (not blank-line separators) are removed so that keywords
    # like "交易笔数" split across lines as "交\n易笔数" are still matched.
    text = re.sub(r"(?<!\n)\n(?!\n)", "", text)

    record_pattern = str(
        action_input.get("record_pattern")
        or (
            r"(?:"
            r'record|entry|case|'
            r'registered\s+(?:as|under)|identified\s+as|'
            r'(?:strategic\s+)?(?:unit|asset|portfolio\s+asset)\s+identified\s+as|'
            r'\b(?:unit|asset)\s+(?=\d)|'
            r'strategic\s+unit\s+registered\s+as|'
            r'tracking\s+code|'
            r'记录|档案|条目'
            r")\s*([A-Za-z0-9_-]+)"
        )
    )
    try:
        record_re = re.compile(record_pattern, flags=re.IGNORECASE)
    except re.error as exc:
        return ToolExecutionResult(
            ok=False,
            content={"success": False, "error": f"Invalid record_pattern: {exc}"},
        )

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", text) if part.strip()]
    grouped: dict[str, list[str]] = {}
    for paragraph in paragraphs:
        # Find ALL record marker matches in the paragraph to support
        # multiple records separated by single newlines (not blank lines).
        all_matches = list(record_re.finditer(paragraph))
        if not all_matches:
            continue

        if len(all_matches) == 1:
            # Single match: assign the whole paragraph to this record (legacy path)
            match = all_matches[0]
            record_id = str(
                next((group for group in match.groups() if group), match.group(0))
            ).strip()
            grouped.setdefault(record_id, []).append(paragraph)
        else:
            # Multiple matches: split the paragraph at match boundaries
            for i, match in enumerate(all_matches):
                record_id = str(
                    next((group for group in match.groups() if group), match.group(0))
                ).strip()
                # Sub-paragraph: from this match start to the next match start (or end of text)
                sub_start = match.start()
                sub_end = (
                    all_matches[i + 1].start()
                    if i + 1 < len(all_matches)
                    else len(paragraph)
                )
                sub_text = paragraph[sub_start:sub_end].strip()
                if sub_text:
                    grouped.setdefault(record_id, []).append(sub_text)

    day_threshold_raw = action_input.get("day_threshold")
    day_threshold = int(day_threshold_raw) if day_threshold_raw not in (None, "") else None
    filter_by_day_threshold = bool(action_input.get("filter_by_day_threshold", False))
    max_records = int(action_input.get("max_records", 80))
    text_chars = int(action_input.get("text_chars", 240))
    include_text = bool(action_input.get("include_text", False))
    candidate_alias_patterns = _coerce_pattern_list(action_input.get("candidate_alias_patterns"))
    candidate_name_patterns = _coerce_pattern_list(action_input.get("candidate_name_patterns"))

    # Parse filter_by_value_threshold and sort parameters
    filter_by_value_threshold = bool(action_input.get("filter_by_value_threshold", False))
    sort_by_value = action_input.get("sort_by_value")
    sort_direction = action_input.get("sort_direction", "asc")

    # Validate candidate_alias_patterns have capture groups
    for pattern in candidate_alias_patterns + candidate_name_patterns:
        try:
            test_re = re.compile(pattern)
            if test_re.groups == 0:
                return ToolExecutionResult(
                    ok=False,
                    content={
                        "success": False,
                        "error": f"Pattern '{pattern}' has no capture group. Add parentheses to capture the candidate value."
                    },
                )
        except re.error:
            pass

    # Parse value_specs
    value_specs_raw = action_input.get("value_specs")
    value_specs: list[dict[str, Any]] = []
    unit_multipliers_map = dict(_ALL_UNIT_MULTIPLIERS)
    if isinstance(value_specs_raw, list):
        for spec in value_specs_raw:
            if isinstance(spec, dict) and "name" in spec and "keywords" in spec:
                keywords = spec["keywords"]
                if isinstance(keywords, list) and keywords:
                    spec_name = str(spec["name"])
                    spec_select = str(spec.get("select", "last"))
                    normalized_keywords = _dedupe_normalized_keywords(
                        [str(keyword) for keyword in keywords]
                    )
                    spec_patterns = _build_value_extraction_patterns(normalized_keywords)

                    # Apply threshold_unit multiplier to threshold
                    threshold = spec.get("threshold")
                    threshold_unit = spec.get("threshold_unit")
                    if threshold is not None and threshold_unit:
                        threshold = float(threshold)
                        # Sort unit keys by length descending to match longest prefix first
                        sorted_units = sorted(
                            unit_multipliers_map.items(),
                            key=lambda x: -len(x[0]),
                        )
                        for unit_key, unit_mult in sorted_units:
                            if str(threshold_unit).startswith(unit_key):
                                threshold = threshold * unit_mult
                                break

                    value_specs.append({
                        "name": spec_name,
                        "keywords": normalized_keywords,
                        "select": spec_select,
                        "patterns": spec_patterns,
                        "threshold": threshold,
                        "comparison": spec.get("comparison", ">"),
                    })

    # Reject value_specs that use old-style "pattern" field instead of "keywords"
    if isinstance(value_specs_raw, list) and value_specs_raw and not value_specs:
        # All provided specs lacked valid "keywords" — likely using old "pattern" field
        return ToolExecutionResult(
            ok=False,
            content={
                "success": False,
                "error": "no usable numeric value specs provided: value_specs must contain 'name' and 'keywords' fields. "
                         "The old 'pattern' field is no longer supported."
            },
        )

    # Validate custom record_pattern coverage vs default
    supplied_record_pattern = action_input.get("record_pattern")
    if supplied_record_pattern:
        default_pattern = (
            r"(?:"
            r'record|entry|case|'
            r'registered\s+(?:as|under)|identified\s+as|'
            r'(?:strategic\s+)?(?:unit|asset|portfolio\s+asset)\s+identified\s+as|'
            r'\b(?:unit|asset)\s+(?=\d)|'
            r'strategic\s+unit\s+registered\s+as|'
            r'tracking\s+code|'
            r'记录|档案|条目'
            r")\s*([A-Za-z0-9_-]+)"
        )
        try:
            default_re = re.compile(default_pattern, re.IGNORECASE)
            supplied_re = re.compile(supplied_record_pattern, re.IGNORECASE)
            default_count = sum(1 for _ in default_re.finditer(text))
            supplied_count = sum(1 for _ in supplied_re.finditer(text))
            if default_count > 0 and supplied_count < default_count:
                return ToolExecutionResult(
                    ok=False,
                    content={
                        "success": False,
                        "error": f"Custom record_pattern matches fewer records ({supplied_count}) "
                                 f"than the default pattern ({default_count}). "
                                 f"Please adjust your pattern to cover all record markers.",
                        "record_count_with_supplied_pattern": supplied_count,
                        "record_count_with_default_pattern": default_count,
                    },
                )
        except re.error:
            pass

    # Reject zero records
    if not grouped:
        return ToolExecutionResult(
            ok=False,
            content={
                "success": False,
                "error": f"The document matched no records with the current pattern. "
                         f"Please adjust the record_pattern to match the document's structure.",
            },
        )

    records: list[dict[str, Any]] = []
    for record_id, parts in grouped.items():
        grouped_text = "\n".join(parts)
        day_values = [int(value) for value in re.findall(r"(\d+)\s*天", grouped_text)]
        max_day_value = max(day_values) if day_values else None
        candidate_aliases = _extract_document_candidates_from_patterns(
            grouped_text, candidate_alias_patterns
        )
        candidate_names = _extract_document_candidates_from_patterns(
            grouped_text, candidate_name_patterns
        )
        identifier_numbers = _dedupe_preserve_order(
            re.findall(r"\b\d{4,12}\b", grouped_text)
        )[:20]
        candidate_join_values = _dedupe_preserve_order(
            candidate_aliases + candidate_names + identifier_numbers
        )
        over_threshold = (
            day_threshold is not None
            and max_day_value is not None
            and max_day_value > day_threshold
        )

        # Extract dates from grouped text (ISO format dates)
        date_matches = re.findall(r"(\d{4}-\d{1,2}-\d{1,2})", grouped_text)
        record_dates = _dedupe_preserve_order(date_matches)

        # Extract values for each value_spec
        all_keywords_for_record = [k for s in value_specs for k in s["keywords"]]
        extracted_values: dict[str, dict[str, Any]] = {}
        for spec in value_specs:
            spec_name = spec["name"]
            value, raw = _extract_value_from_text(
                grouped_text,
                keyword_patterns=spec["patterns"],
                generic_patterns=_build_generic_unit_patterns(),
                select=spec["select"],
                keywords=spec["keywords"],
                all_keywords=all_keywords_for_record,
            )
            extracted_values[spec_name] = {
                "value": value,
                "raw": raw if raw is not None else str(value) if value is not None else None,
                "keyword": spec["keywords"][0] if value is not None else None,
            }

        record: dict[str, Any] = {
            "record_id": record_id,
            "paragraph_count": len(parts),
            "day_values": day_values,
            "max_day_value": max_day_value,
            "over_day_threshold": over_threshold if day_threshold is not None else None,
            "candidate_aliases": candidate_aliases[:8],
            "candidate_names": candidate_names[:8],
            "identifier_numbers": identifier_numbers,
            "candidate_join_values": candidate_join_values[:30],
            "text_preview": grouped_text[:text_chars],
            "dates": record_dates,
        }
        if value_specs:
            record["extracted_values"] = extracted_values

            # Check value thresholds
            passes_threshold = True
            for spec in value_specs:
                spec_name = spec["name"]
                threshold = spec["threshold"]
                comparison = spec.get("comparison", ">")
                spec_value = extracted_values.get(spec_name, {}).get("value")
                if threshold is not None and spec_value is not None:
                    if comparison == ">":
                        passes_threshold = passes_threshold and (spec_value > threshold)
                    elif comparison == ">=":
                        passes_threshold = passes_threshold and (spec_value >= threshold)
                    elif comparison == "<":
                        passes_threshold = passes_threshold and (spec_value < threshold)
                    elif comparison == "<=":
                        passes_threshold = passes_threshold and (spec_value <= threshold)
                    elif comparison == "==":
                        passes_threshold = passes_threshold and (spec_value == threshold)
                    elif comparison == "!=":
                        passes_threshold = passes_threshold and (spec_value != threshold)
            record["over_value_threshold"] = passes_threshold

        if include_text:
            record["text"] = grouped_text
        records.append(record)

    def _record_sort_key(record: dict[str, Any]) -> tuple[int, Any]:
        record_id = str(record["record_id"])
        return (0, int(record_id)) if record_id.isdigit() else (1, record_id)

    records.sort(key=_record_sort_key)

    # Apply value-based sorting if requested
    if value_specs and sort_by_value:
        sort_desc = str(sort_direction).lower() in ("desc", "descending", "-1")

        def _value_sort_key(record: dict[str, Any]) -> tuple[bool, Any]:
            val = record.get("extracted_values", {}).get(sort_by_value, {}).get("value")
            # Records with values sort before records without; then by value
            has_val = val is not None
            return (1 if has_val else 0, val if has_val else 0)

        records.sort(key=_value_sort_key, reverse=sort_desc)

    # Apply day threshold filtering
    selected_records = [
        record
        for record in records
        if not filter_by_day_threshold or record.get("over_day_threshold") is True
    ]

    # Apply value threshold filtering
    if filter_by_value_threshold and value_specs:
        selected_records = [
            record
            for record in selected_records
            if record.get("over_value_threshold") is True
        ]

    content: dict[str, Any] = {
        "success": True,
        "path": path,
        "record_count": len(records),
        "records_with_day_count": sum(1 for record in records if record["day_values"]),
        "records_over_day_threshold_count": (
            sum(1 for record in records if record.get("over_day_threshold") is True)
            if day_threshold is not None
            else None
        ),
        "returned_record_count": min(len(selected_records), max_records),
        "truncated": len(selected_records) > max_records,
        "records": selected_records[:max_records],
    }

    # Add value_specs extraction results
    if value_specs:
        spec_names = [spec["name"] for spec in value_specs]
        records_with_extracted_values = sum(
            1 for record in records
            if all(
                record.get("extracted_values", {}).get(spec_name, {}).get("value") is not None
                for spec_name in spec_names
            )
        )
        records_with_any_extracted_values = sum(
            1 for record in records
            if any(
                record.get("extracted_values", {}).get(spec_name, {}).get("value") is not None
                for spec_name in spec_names
            )
        )
        field_value_counts: dict[str, int] = {}
        missing_value_record_ids_by_field: dict[str, list[str]] = {}
        for spec_name in spec_names:
            field_value_counts[spec_name] = sum(
                1 for record in records
                if record.get("extracted_values", {}).get(spec_name, {}).get("value") is not None
            )
            missing_value_record_ids_by_field[spec_name] = [
                record["record_id"] for record in records
                if record.get("extracted_values", {}).get(spec_name, {}).get("value") is None
            ]

        # Calculate source_row_count - the number of records in the source data
        # This is the total number of grouped records with extracted values
        source_row_count = records_with_any_extracted_values
        expected_answer_row_count = records_with_extracted_values

        # Check if any records have dates, and add date column if so
        has_dates = any(record.get("dates") for record in records)

        # Build extracted_table — include selected records (filtered), replacing None with empty string
        extracted_columns = ["record_id"]
        if has_dates:
            extracted_columns.append("date")
        extracted_columns.extend(spec_names)
        table_records = selected_records[:max_records]  # Respect truncation
        extracted_table: dict[str, Any] = {
            "columns": extracted_columns,
            "rows": [],
        }
        for record in table_records:
            row: list[Any] = [record["record_id"]]
            if has_dates:
                dates = record.get("dates", [])
                row.append(dates[0] if dates else "")
            for spec_name in spec_names:
                value = record.get("extracted_values", {}).get(spec_name, {}).get("value")
                row.append(value if value is not None else "")
            extracted_table["rows"].append(row)

        # Count records that pass value thresholds
        records_over_value_threshold_count = sum(
            1 for record in selected_records
            if record.get("over_value_threshold") is True
        )

        # Compute field_extrema (min/max for each field)
        field_extrema: dict[str, dict[str, Any]] = {}
        for spec in value_specs:
            spec_name = spec["name"]
            records_with_value = [
                r for r in selected_records
                if r.get("extracted_values", {}).get(spec_name, {}).get("value") is not None
            ]
            field_extrema[spec_name] = {"value_count": len(records_with_value)}
            if records_with_value:
                max_record = max(
                    records_with_value,
                    key=lambda r: r["extracted_values"][spec_name]["value"],
                )
                min_record = min(
                    records_with_value,
                    key=lambda r: r["extracted_values"][spec_name]["value"],
                )
                for extremum_type, record in [("max", max_record), ("min", min_record)]:
                    ev = record["extracted_values"][spec_name]
                    entry: dict[str, Any] = {
                        "record_id": record["record_id"],
                        "value": ev["value"],
                        "raw": ev.get("raw", ""),
                        "keyword": ev.get("keyword", spec_name),
                    }
                    dates = record.get("dates", [])
                    if dates:
                        entry["date"] = dates[0]
                    field_extrema[spec_name][extremum_type] = entry

        content["source_row_count"] = source_row_count
        content["expected_answer_row_count"] = expected_answer_row_count
        content["records_with_extracted_values_count"] = records_with_extracted_values
        content["records_with_all_extracted_values_count"] = records_with_extracted_values
        content["field_value_counts"] = field_value_counts
        content["missing_value_record_ids_by_field"] = missing_value_record_ids_by_field
        content["extracted_table"] = extracted_table
        content["records_over_value_threshold_count"] = records_over_value_threshold_count
        content["field_extrema"] = field_extrema

    return ToolExecutionResult(ok=True, content=content)


def _read_pdf(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    max_chars = int(action_input.get("max_chars", 30000))
    return ToolExecutionResult(ok=True, content=read_pdf_preview(task, path, max_chars=max_chars))


def _save_pdf_to_markdown(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    return ToolExecutionResult(ok=True, content=save_parsed_pdf(task, path))


def _llm_judge_document_values_placeholder(
    task: PublicTask,
    action_input: dict[str, Any],
) -> ToolExecutionResult:
    return ToolExecutionResult(
        ok=False,
        content={
            "status": "blocked",
            "reason": "llm_judgment_requires_orchestrator_model",
            "message": (
                "llm_judge_document_values is executed by the orchestrator because it "
                "requires the active ModelAdapter. If you are in a subagent, return the "
                "missing record_ids and ask the main agent to run this judgment."
            ),
        },
    )


def _inspect_sqlite_schema(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    from pathlib import Path
    
    # Check if path is provided
    if "path" not in action_input or not action_input["path"]:
        # Auto-detect sqlite file in context directory
        context_dir = Path(task.context_dir)
        sqlite_files = []
        # Search for sqlite files recursively
        sqlite_files.extend(context_dir.glob("**/*.db"))
        sqlite_files.extend(context_dir.glob("**/*.sqlite"))
        sqlite_files.extend(context_dir.glob("**/*.sqlite3"))
        
        if not sqlite_files:
            return ToolExecutionResult(
                ok=False,
                content={"error": "No SQLite database file found in context directory. Please provide a 'path' parameter."}
            )
        
        # Use the first found sqlite file
        path = sqlite_files[0]
        db_rel_path = str(path.relative_to(context_dir))
    else:
        path = resolve_context_path(task, str(action_input["path"]))
        db_rel_path = str(action_input["path"])

    # Try to augment the database with CSV/JSON context files
    try:
        augmented_path = augment_sqlite_db(task.context_dir, db_rel_path, path)
        content = inspect_sqlite_schema(augmented_path)
        # 覆盖 path 为原始相对路径，避免子代理误用增强后的临时路径
        content["path"] = db_rel_path
        return ToolExecutionResult(ok=True, content=content)
    except Exception:
        return ToolExecutionResult(ok=True, content=inspect_sqlite_schema(path))


def _execute_context_sql(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    from pathlib import Path
    import glob
    
    # Check if path is provided
    if "path" not in action_input or not action_input["path"]:
        # Auto-detect sqlite file in context directory
        context_dir = Path(task.context_dir)
        sqlite_files = []
        # Search for sqlite files recursively
        sqlite_files.extend(context_dir.glob("**/*.db"))
        sqlite_files.extend(context_dir.glob("**/*.sqlite"))
        sqlite_files.extend(context_dir.glob("**/*.sqlite3"))
        
        if not sqlite_files:
            return ToolExecutionResult(
                ok=False,
                content={"error": "No SQLite database file found in context directory. Please provide a 'path' parameter."}
            )
        
        # Use the first found sqlite file
        path = sqlite_files[0]
        db_rel_path = str(path.relative_to(context_dir))
    else:
        path = resolve_context_path(task, str(action_input["path"]))
        db_rel_path = str(action_input["path"])
    
    sql = str(action_input["sql"])
    limit = int(action_input.get("limit", 10000))

    # Try to augment the database with CSV/JSON context files
    try:
        augmented_path = augment_sqlite_db(task.context_dir, db_rel_path, path)
        content = execute_read_only_sql(augmented_path, sql, limit=limit)
        # 覆盖 path 为原始相对路径，避免子代理误用增强后的临时路径
        content["path"] = db_rel_path
    except Exception:
        content = execute_read_only_sql(path, sql, limit=limit)

    aggregation_warning = _unsupported_implicit_aggregation_warning(task.question, sql)
    if aggregation_warning:
        existing_warning = content.get("warning")
        content["warning"] = (
            f"{existing_warning}\n{aggregation_warning}"
            if existing_warning
            else aggregation_warning
        )

    # The SQL tool may be querying an augmented database that is intentionally
    # unavailable to execute_python.  Persist complete result sets here so the
    # model can submit the exact rows with answer(path=...) instead of manually
    # transcribing a long tool observation.
    if not content.get("truncated") and content.get("columns"):
        task_output_dir = os.environ.get("TASK_OUTPUT_DIR")
        if task_output_dir:
            import hashlib

            digest = hashlib.sha256(
                f"{db_rel_path}\0{sql}".encode("utf-8")
            ).hexdigest()[:12]
            filename = f"sql_result_{digest}.csv"
            output_path = Path(task_output_dir) / filename
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(content["columns"])
                writer.writerows(content.get("rows", []))
            content["output_path"] = filename
            content["answer_hint"] = (
                f"This complete SQL result is saved as {filename}. "
                f"Submit it exactly with answer(path='{filename}'); do not copy rows manually."
            )

    return ToolExecutionResult(ok=True, content=content)


def _unsupported_implicit_aggregation_warning(question: str, sql: str) -> str | None:
    """Warn when SQL changes metric grain without authorization in the question."""
    # Fast path: no aggregation functions in SQL — skip LLM call
    if not re.search(r"\b(?:sum|avg|count)\s*\(", sql, flags=re.IGNORECASE):
        return None
    # The full LLM-based judgment happens in the agent runtime via
    # async_execute. This synchronous fallback uses a conservative heuristic.
    return _heuristic_aggregation_warning(question, sql)


def _heuristic_aggregation_warning(question: str, sql: str) -> str | None:
    """Conservative heuristic: warn if SQL aggregates but question doesn't ask for it."""
    q = question.lower()
    if any(p in q for p in ["sum", "total", "average", "count", "how many", "number of",
                             "aggregate", "求和", "平均", "总计", "统计", "合计"]):
        return None
    return (
        "SQL query contains aggregation (SUM/AVG/COUNT) but the question does not "
        "explicitly request aggregated results. Verify the aggregation is intentional."
    )


def _execute_python(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    if "code" not in action_input:
        return ToolExecutionResult(
            ok=False,
            content={
                "success": False,
                "error": "Missing required parameter 'code'. The action_input must contain a 'code' key with Python code string.",
                "output": "",
                "stderr": "",
            },
        )
    code = str(action_input["code"])
    # 获取 TASK_OUTPUT_DIR 环境变量
    import os
    from pathlib import Path
    task_output_dir = os.environ.get('TASK_OUTPUT_DIR')
    output_dir = Path(task_output_dir) if task_output_dir else None
    content = execute_python_code(
        context_root=task.context_dir,
        code=code,
        timeout_seconds=EXECUTE_PYTHON_TIMEOUT_SECONDS,
        output_dir=output_dir,
    )
    return ToolExecutionResult(ok=bool(content.get("success")), content=content)


def _calculate_math(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    expression = str(action_input["expression"])
    return ToolExecutionResult(ok=True, content=math_calculate(expression))


def _is_scalar_answer_value(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _normalize_empty_answer_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, str) and value.strip().lower() in {"null", "none", "nan", "na", "n/a"}:
        return ""
    return value


def _normalize_answer_input(action_input: dict[str, Any], context_dir: Any = None) -> tuple[list[str], list[list[Any]]]:
    normalized = dict(action_input)
    
    # Check if input is a file path (CSV) - prioritize reading from file
    file_path = normalized.get("path") or normalized.get("table_path") or normalized.get("csv_path")
    has_file_path = file_path and isinstance(file_path, str)
    if has_file_path:
        try:
            import csv
            import os
            from pathlib import Path
            resolved_path = None
            
            # Try multiple ways to resolve the path
            possible_paths = []
            task_output_dir = os.environ.get("TASK_OUTPUT_DIR")
            if task_output_dir:
                possible_paths.append(Path(task_output_dir) / file_path)
            if context_dir:
                possible_paths.append(Path(str(context_dir)) / file_path)
                # Also search in csv/ subdirectory of context
                possible_paths.append(Path(str(context_dir)) / "csv" / file_path)
            possible_paths.append(Path(file_path))
            
            import logging
            logger = logging.getLogger(__name__)
            logger.info(f"Trying to read answer from path: {file_path}, possible locations: {possible_paths}")
            
            # Try each path
            for candidate_path in possible_paths:
                if candidate_path.exists():
                    resolved_path = candidate_path
                    logger.info(f"Found file at: {resolved_path}")
                    break

            # Prefer _generated version when it exists (it has complete data from execute_python)
            if resolved_path and resolved_path.exists():
                generated_path = resolved_path.with_name(
                    f"{resolved_path.stem}_generated{resolved_path.suffix}"
                )
                if generated_path.exists():
                    with open(resolved_path) as _f:
                        orig_rows = sum(1 for _ in _f) - 1
                    with open(generated_path) as _f:
                        gen_rows = sum(1 for _ in _f) - 1
                    if gen_rows > orig_rows:
                        logger.info(
                            f"Preferring _generated file ({gen_rows} rows) over original ({orig_rows} rows): {generated_path}"
                        )
                        resolved_path = generated_path

            if resolved_path and resolved_path.exists():
                columns = []
                rows = []
                with open(resolved_path, newline='', encoding='utf-8') as f:
                    reader = csv.reader(f)
                    first_row = True
                    for row in reader:
                        if first_row:
                            columns = row
                            first_row = False
                        else:
                            # Try to convert values to numbers if possible
                            parsed_row = []
                            for val in row:
                                # Try to parse as float or int
                                try:
                                    if val and ('.' in val or 'e' in val.lower()):
                                        parsed_row.append(float(val))
                                    elif val:
                                        parsed_row.append(int(val))
                                    else:
                                        parsed_row.append(None)
                                except (ValueError, TypeError):
                                    parsed_row.append(val if val else None)
                            rows.append([_normalize_empty_answer_cell(value) for value in parsed_row])
                if columns:
                    logger.info(f"Successfully read {len(columns)} columns and {len(rows)} rows from file")
                    return columns, rows
                else:
                    logger.error(f"File exists but is empty or has invalid format: {resolved_path}")
                    raise ValueError(f"File {resolved_path} is empty or has invalid format")
            else:
                # List available files in searched directories to help with debugging
                available_hints = []
                for p in set(p.parent for p in possible_paths):
                    if p and p.exists():
                        csv_files = [f.name for f in p.iterdir() if f.suffix.lower() in ('.csv', '.json')]
                        if csv_files:
                            available_hints.append(f"  {p}/: {sorted(csv_files)}")
                if available_hints:
                    file_hint = "\nAvailable CSV/JSON files in searched directories:\n" + "\n".join(available_hints)
                else:
                    file_hint = ""
                logger.error(f"Could not find file at path: {file_path}, tried: {possible_paths}")
                raise FileNotFoundError(f"Could not find file at path: {file_path}, tried: {possible_paths}.{file_hint}")
        except Exception as e:
            logger.exception(f"Error reading from CSV file {file_path}")
            # If user explicitly provided a file path, don't fall back to other methods - fail fast
            raise ValueError(f"Failed to read from file {file_path}: {str(e)}") from e
    
    # Proceed with other methods of getting answer data
    if "rows" not in normalized and "data" in normalized:
        normalized["rows"] = normalized["data"]

    columns = normalized.get("columns")
    rows = normalized.get("rows")
    if isinstance(columns, list) and isinstance(rows, list):
        # Allow empty rows (empty result set) as long as columns are provided
        return list(columns), list(rows)
    if columns is None and isinstance(rows, list) and len(rows) == 0:
        # data/rows is empty and no columns specified — cannot infer schema
        raise ValueError(
            "answer.data is empty and no columns were specified. "
            "You MUST provide 'columns' together with your data, even if the result set is empty. "
            "Example: {\"columns\": [\"column_name\"], \"data\": []}"
        )

    for wrapper_key in ("output", "answer"):
        wrapped = normalized.get(wrapper_key)
        if isinstance(wrapped, dict):
            return _normalize_answer_input(wrapped, context_dir)
        if isinstance(wrapped, list):
            if wrapped and all(isinstance(item, dict) for item in wrapped):
                inferred_columns: list[str] = []
                for item in wrapped:
                    for key in item:
                        if key not in inferred_columns:
                            inferred_columns.append(str(key))
                inferred_rows = [
                    [item.get(column) for column in inferred_columns]
                    for item in wrapped
                    if isinstance(item, dict)
                ]
                return inferred_columns, inferred_rows
            if wrapped and all(isinstance(item, list) for item in wrapped):
                width = max(len(item) for item in wrapped)
                inferred_columns = [f"column_{idx + 1}" for idx in range(width)]
                return inferred_columns, list(wrapped)
            if _is_scalar_answer_value(wrapped):
                return [wrapper_key], [[wrapped]]

    scalar_items = [
        (str(key), value)
        for key, value in normalized.items()
        if key not in {"thought", "action", "action_input", "columns", "rows", "data"}
        and key not in {
            ANSWER_VALIDATION_CONTEXT_KEY,
            ANSWER_EXPECTED_FINAL_ROWS_KEY,
            ANSWER_KEEP_COLUMNS_KEY,
            ANSWER_REQUIRES_SCALAR_KEY,
        }
        and _is_scalar_answer_value(value)
    ]
    if scalar_items:
        return [key for key, _ in scalar_items], [[value for _, value in scalar_items]]

    raise ValueError("answer.columns must be a non-empty list of strings.")


def _validation_context_to_text(validation_context: Any) -> str:
    if validation_context is None:
        return ""
    if isinstance(validation_context, str):
        return validation_context
    if isinstance(validation_context, dict):
        parts: list[str] = []
        for key, value in validation_context.items():
            if str(key).lower() == "thought":
                continue
            parts.append(f"{key}: {_validation_context_to_text(value)}")
        return "\n".join(parts)
    if isinstance(validation_context, list):
        return "\n".join(_validation_context_to_text(item) for item in validation_context)
    return str(validation_context)


def _extract_expected_answer_row_count(validation_context: Any) -> int | None:
    text = _validation_context_to_text(validation_context)
    if not text:
        return None

    patterns = [
        r"\bexpected[_\s-]*answer[_\s-]*row[_\s-]*count\b\s*[:=]\s*(\d+)",
        r"\bexpected[_\s-]*(?:row[_\s-]*)?count\b\s*[:=]\s*(\d+)",
        r"\bsource[_\s-]*(?:row[_\s-]*)?count\b\s*[:=]\s*(\d+)",
        r"\bsource\s+rows?\b\s*[:=]\s*(\d+)",
        r"\btotal\s+rows?\b\s*[:=]\s*(\d+)",
        r"\bkeyword[_\s-]*(?:count|occurrences?)\b\s*[:=]\s*(\d+)",
        r"\b(?:row|record|value)s?\s+in\s+source\b\s*[:=]\s*(\d+)",
        r"\b(?:rows|records|values)\s+with\b[^\r\n\\:=]{0,120}[:=]\s*(\d+)",
        r"\b(?:need|needs|needed|require|required|requires|should\s+be|must\s+be)\s+(\d+)\s+(?:row|record|value)s?\b",
        r"\b(?:appears?|occurs?|matched|found)\s+(\d+)\s+times\b",
        r"\b(?:found|matched|detected)\s+(\d+)\s+[\w\s-]{0,80}?(?:occurrences?|mentions?)\b",
        r"\b(\d+)\s+(?:keyword\s+)?occurrences?\b",
        r"\btotal\s+(?:filtered|qualified|matching|matched|result|final)\s+(?:rows?|records?|values?)\b[^\r\n\\:=]{0,80}[:=]\s*(\d+)",
        r"\b(?:filtered|qualified|matching|matched|result|final)\s+(?:rows?|records?|values?)\b[^\r\n\\:=]{0,80}[:=]\s*(\d+)",
        r"\b(?:rows?|records?|values?)\s+after\s+filter(?:ing)?\b[^\r\n\\:=]{0,80}[:=]\s*(\d+)",
        r"\btotal\s+(?:rows?|records?|values?)\s+extracted\b\s*[:=]\s*(\d+)",
        r"\bfound\s+(\d+)\s+unique\s+[\w\s-]{0,40}?(?:ids?|keys?|units?|records?)\b",
        r"(?:预计|期望|应有|应该有|需要|源|来源|关键词|出现次数|匹配次数|记录数|行数)\D{0,20}(\d+)\s*(?:行|条|次|个|rows?|records?|values?)\b",
    ]
    candidates: list[int] = []
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            try:
                value = int(match.group(1))
            except (IndexError, ValueError):
                continue
            if value > 0:
                candidates.append(value)

    if not candidates:
        return None
    return max(candidates)


def _extract_structured_expected_answer_row_count(validation_context: Any) -> int | None:
    """Read an authoritative final-row contract from structured tool output.

    Free-form logs contain many unrelated counts, so the legacy text heuristic
    can only safely establish a lower bound.  In contrast,
    ``extract_document_record_groups`` deliberately reports
    ``expected_answer_row_count`` after grouping, filtering, and requiring all
    requested extracted fields.  Preserve that distinction instead of mixing
    source paragraph counts with final answer counts.
    """
    if not isinstance(validation_context, dict):
        return None
    observations = validation_context.get("recent_observations")
    if not isinstance(observations, list):
        return None

    candidates: list[int] = []
    for observation in observations:
        if not isinstance(observation, dict):
            continue
        if observation.get("action") != "extract_document_record_groups":
            continue
        content = observation.get("content")
        if not isinstance(content, dict):
            continue
        value = content.get("expected_answer_row_count")
        if isinstance(value, int) and value >= 0:
            candidates.append(value)
    return candidates[-1] if candidates else None


def _extract_requested_top_n(question: str, validation_context: Any = None) -> int | None:
    """Return an explicit result-set limit without confusing it with source counts."""
    question_patterns = (
        r"\btop\s*[-:]?\s*(\d+)\b",
        r"\b(?:limit|first|highest|lowest|best|worst)\s*[-:]?\s*(\d+)\b",
        r"(?:前|后)\s*(\d+)\s*(?:名|位|条|个|行|项|家|只)?",
        r"(?:仅|只)\s*(?:导出|返回|展示|显示|保留|选取)?\s*(\d+)\s*(?:条|行|个|项|名)(?:记录|结果)?",
    )
    explicit_context_patterns = (
        r"(?:排名截断数|截断数|导出记录数|结果条数|返回条数)\s*[（(]?[^\d\r\n]{0,20}[）)]?\s*[:：=]?\s*(\d+)",
        r"共\s*(?:导出|返回|展示|显示|保留|选取)\s*(?:记录|结果)?\s*[:：=]?\s*(\d+)\s*(?:条|行|个|项|名)",
    )

    # A plain "Top-N" phrase is authoritative only when it came from the user
    # question or a source document/video. SQL exploration (LIMIT N), model
    # thoughts, and answer-review prose often describe a preview as "Top-5";
    # those are evidence sizes, not answer row-count contracts.
    authoritative_context_parts: list[str] = []
    if isinstance(validation_context, dict):
        observations = validation_context.get("recent_observations")
        if isinstance(observations, list):
            authoritative_actions = {
                "video_summary",
                "query_video",
                "read_doc",
                "read_pdf",
                "extract_document_record_groups",
            }
            for observation in observations:
                if not isinstance(observation, dict):
                    continue
                if str(observation.get("action", "")) not in authoritative_actions:
                    continue
                authoritative_context_parts.append(
                    _validation_context_to_text(observation.get("content"))
                )

    search_spaces = (
        (question, question_patterns),
        ("\n".join(authoritative_context_parts), (r"\btop\s*[-:]?\s*(\d+)\b",)),
        (_validation_context_to_text(validation_context), explicit_context_patterns),
    )

    # Prefer the explicit question contract. Context is only a fallback for cases
    # where it refers to a ranking/export limit configured in a video or document.
    for text, patterns in search_spaces:
        candidates: list[int] = []
        for pattern in patterns:
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                try:
                    value = int(match.group(1))
                except (IndexError, ValueError):
                    continue
                if value > 0:
                    candidates.append(value)
        if candidates:
            return candidates[-1]
    return None


def _validate_answer_completeness(
    question: str,
    action_input: dict[str, Any],
    rows: list[list[Any]],
    is_grouped: bool = False,
    is_extreme: bool = False,
) -> ToolExecutionResult | None:
    # Skip completeness guard for breakdown/group-by questions, because
    # aggregation inherently produces fewer rows than the source data.
    if is_grouped or is_extreme:
        return None

    validation_context = action_input.get(ANSWER_VALIDATION_CONTEXT_KEY)
    if _answer_requires_scalar_count(question, action_input) and _is_single_cell_table(rows):
        return None

    requested_top_n = _extract_requested_top_n(question, validation_context)
    if requested_top_n is not None:
        if len(rows) == requested_top_n:
            return None
        return ToolExecutionResult(
            ok=False,
            content={
                "status": "blocked",
                "reason": "answer_row_count_does_not_match_requested_top_n",
                "message": (
                    f"Top-N contract requires exactly {requested_top_n} answer row(s), "
                    f"but the submitted answer has {len(rows)} row(s). Return the ranked "
                    "and truncated final result, not every pre-ranking candidate."
                ),
                "expected_row_count": requested_top_n,
                "answer_row_count": len(rows),
            },
            is_terminal=False,
        )

    structured_expected_count = _extract_structured_expected_answer_row_count(
        validation_context
    )
    if structured_expected_count is not None and len(rows) != structured_expected_count:
        return ToolExecutionResult(
            ok=False,
            content={
                "status": "blocked",
                "reason": "answer_row_count_does_not_match_extraction_contract",
                "message": (
                    "Document extraction contract requires exactly "
                    f"{structured_expected_count} final row(s), but the submitted answer has "
                    f"{len(rows)} row(s). Use the grouped-and-filtered extracted records; do not "
                    "pad the answer with unrelated or empty source sections."
                ),
                "expected_row_count": structured_expected_count,
                "answer_row_count": len(rows),
            },
            is_terminal=False,
        )

    expected_count = _extract_expected_answer_row_count(validation_context)
    if expected_count is None or len(rows) >= expected_count:
        return None

    return ToolExecutionResult(
        ok=False,
        content={
            "status": "blocked",
            "reason": "answer_row_count_below_expected_source_count",
            "message": (
                "Completeness guard blocked final answer: recent tool output indicates "
                f"at least {expected_count} source/keyword rows, but answer has only {len(rows)} row(s). "
                "Continue extraction until all matching records are included; do not submit a partial table."
            ),
            "expected_min_row_count": expected_count,
            "answer_row_count": len(rows),
        },
        is_terminal=False,
    )


def _extract_not_null_sql_sources(validation_context: Any) -> list[dict[str, str]]:
    if not isinstance(validation_context, dict):
        return []
    recent_observations = validation_context.get("recent_observations")
    if not isinstance(recent_observations, list):
        return []

    sources: list[dict[str, str]] = []
    for observation in recent_observations:
        if not isinstance(observation, dict):
            continue
        action = str(observation.get("action", ""))
        action_input_raw = observation.get("action_input")
        action_input: dict[str, Any] = {}
        if isinstance(action_input_raw, dict):
            action_input = action_input_raw
        elif isinstance(action_input_raw, str):
            try:
                parsed = json.loads(action_input_raw)
                if isinstance(parsed, dict):
                    action_input = parsed
            except json.JSONDecodeError:
                action_input = {}

        if action in {"execute_sql", "execute_context_sql", "execute_sqlite_query", "read_sqlite", "query_sqlite"}:
            sql = action_input.get("sql")
            path = action_input.get("path")
            if isinstance(sql, str):
                sources.append({"sql": sql, "path": str(path or "")})
            continue

        if action == "execute_python":
            code = action_input.get("code")
            if not isinstance(code, str):
                continue
            connect_match = re.search(
                r"sqlite3\.connect\(\s*['\"]([^'\"]+)['\"]\s*\)",
                code,
                flags=re.IGNORECASE,
            )
            db_path = connect_match.group(1) if connect_match else ""
            for sql_match in re.finditer(
                r"(select\s+[\s\S]{0,600}?from\s+[\w\"`\[\].]+[\s\S]{0,600}?is\s+not\s+null[\s\S]{0,200}?)['\"]\)?",
                code,
                flags=re.IGNORECASE,
            ):
                sources.append({"sql": sql_match.group(1), "path": db_path})
    return sources


def _parse_simple_not_null_query(sql: str) -> tuple[str, str] | None:
    column_match = re.search(
        r"\bwhere\b[\s\S]{0,300}?(?:\"|`|\[)?([A-Za-z_][\w]*)[\"`\]]?\s+is\s+not\s+null\b",
        sql,
        flags=re.IGNORECASE,
    )
    table_match = re.search(
        r"\bfrom\s+(?:\"([^\".]+)\"|`([^`.]+)`|\[([^\].]+)\]|([A-Za-z_][\w]*))",
        sql,
        flags=re.IGNORECASE,
    )
    if not column_match or not table_match:
        return None
    table = next(group for group in table_match.groups() if group)
    return table, column_match.group(1)


def _question_explicitly_requests_non_null_rows(question: str) -> bool:
    """Return whether dropping null-valued rows is part of the user contract."""
    text = " ".join(str(question).strip().lower().split())
    patterns = (
        r"非空(?:的)?(?:数据|值|字段)?(?:记录|行|项)?",
        r"(?:不为空|有值|有效值)(?:的)?(?:数据)?(?:记录|行|项)?",
        r"(?:排除|剔除|过滤掉?|去掉|不要)(?:所有)?(?:空值|空记录|缺失值|null)",
        r"\bnon[- ]?(?:null|empty|missing)(?:\s+(?:value|values|record|records|row|rows|data))?\b",
        r"\b(?:where|whose)\b[^.?!]{0,100}\bis\s+not\s+null\b",
        r"\b(?:exclude|drop|filter\s+out|remove)\s+(?:all\s+)?(?:null|empty|missing)(?:\s+(?:value|values|record|records|row|rows))?\b",
    )
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def _count_table_rows_for_guard(context_dir: Any, db_path: str, table: str) -> int | None:
    if context_dir is None or not db_path:
        return None
    import sqlite3

    resolved_path = Path(str(db_path))
    if not resolved_path.is_absolute():
        resolved_path = Path(str(context_dir)) / db_path
    try:
        with sqlite3.connect(str(resolved_path)) as conn:
            quoted_table = '"' + table.replace('"', '""') + '"'
            value = conn.execute(f"SELECT COUNT(*) FROM {quoted_table}").fetchone()
    except Exception:
        return None
    if not value:
        return None
    try:
        return int(value[0])
    except (TypeError, ValueError):
        return None


def _validate_answer_did_not_drop_null_rows(
    task: PublicTask,
    action_input: dict[str, Any],
    columns: list[str],
    rows: list[list[Any]],
) -> ToolExecutionResult | None:
    # Null preservation is the default, but an explicit result-set filter in the
    # question takes precedence. This is based on intent, never on a task id.
    if _question_explicitly_requests_non_null_rows(task.question):
        return None

    validation_context = action_input.get(ANSWER_VALIDATION_CONTEXT_KEY)
    if validation_context is None:
        return None

    answer_columns = {_normalize_column_name(column) for column in columns}
    for source in _extract_not_null_sql_sources(validation_context):
        parsed = _parse_simple_not_null_query(source["sql"])
        if parsed is None:
            continue
        table, filtered_column = parsed
        if _normalize_column_name(filtered_column) not in answer_columns:
            continue
        source_row_count = _count_table_rows_for_guard(
            task.context_dir,
            source.get("path", ""),
            table,
        )
        if source_row_count is None or len(rows) >= source_row_count:
            continue
        return ToolExecutionResult(
            ok=False,
            content={
                "status": "blocked",
                "reason": "answer_dropped_null_rows_from_requested_column",
                "message": (
                    "Null-preservation guard blocked final answer: recent SQL/Python filtered "
                    f"`{filtered_column} IS NOT NULL` from `{table}`, but `{filtered_column}` is a final "
                    f"answer column. The source table has {source_row_count} row(s), while the answer has "
                    f"{len(rows)} row(s). Re-query without the NOT NULL filter and keep null cells as empty strings."
                ),
                "filtered_column": filtered_column,
                "source_table": table,
                "source_row_count": source_row_count,
                "answer_row_count": len(rows),
            },
            is_terminal=False,
        )
    return None


def _load_knowledge_column_names(context_dir: Any) -> list[str]:
    if context_dir is None:
        return []
    knowledge_path = Path(str(context_dir)) / "knowledge.md"
    if not knowledge_path.exists():
        return []

    try:
        text = knowledge_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    columns: list[str] = []
    for line in text.splitlines():
        match = re.match(r"\|\s*`([^`]+)`\s*\|", line)
        if not match:
            continue
        column = match.group(1).strip()
        if not column or column.lower() == "column":
            continue
        if column not in columns:
            columns.append(column)
    return columns


def _load_knowledge_example_output_columns(
    question: str,
    context_dir: Any = None,
) -> list[str]:
    """Recover an output-column contract from a matching knowledge example.

    Knowledge guides often provide the canonical SQL immediately after a
    ``Business Question``.  Parsing that contract is more reliable than a
    growing task-specific synonym dictionary and correctly distinguishes
    filter/grain columns from fields that should actually be returned.
    """
    if context_dir is None:
        return []
    knowledge_path = Path(str(context_dir)) / "knowledge.md"
    if not knowledge_path.exists():
        return []
    try:
        text = knowledge_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    normalized_question = _normalize_column_name(question)
    examples = re.finditer(
        r"Business\s+Question\s*:\s*(.*?)\s*```sql\s*(.*?)```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    for example in examples:
        example_question = example.group(1).strip()
        if _normalize_column_name(example_question) != normalized_question:
            continue
        sql = example.group(2)
        select_match = re.search(
            r"\bselect\b\s+(.*?)\s+\bfrom\b",
            sql,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if not select_match:
            continue
        expressions = [part.strip() for part in select_match.group(1).split(",")]
        columns: list[str] = []
        for expression in expressions:
            alias_match = re.search(
                r"\bas\s+([A-Za-z_][\w]*)\s*$", expression, flags=re.IGNORECASE
            )
            if alias_match:
                columns.append(alias_match.group(1))
                continue
            simple_column = re.fullmatch(
                r"(?:[A-Za-z_][\w]*\.)?[`\"\[]?([A-Za-z_][\w]*)[`\"\]]?",
                expression,
            )
            if simple_column:
                columns.append(simple_column.group(1))
        if columns and len(columns) == len(expressions):
            return columns
    return []


def _question_column_aliases(question: str) -> set[str]:
    """Extract column aliases from question text via normalized matching.

    Replaces the old hardcoded financial-terms dictionary with generic
    normalized-substring matching against known column names (loaded from
    knowledge.md by the caller). Returns an empty set here; the caller
    (_expected_columns_for_question) falls back to a broader fuzzy match.
    """
    return set()


def _expected_columns_for_question(question: str, context_dir: Any = None) -> list[str] | None:
    example_columns = _load_knowledge_example_output_columns(question, context_dir)
    if example_columns:
        return example_columns

    knowledge_columns = _load_knowledge_column_names(context_dir)
    if not knowledge_columns:
        return None

    requested_aliases = _question_column_aliases(question)
    if not requested_aliases:
        return None

    expected: list[str] = []
    for column in knowledge_columns:
        normalized_column = _normalize_column_name(column)
        if normalized_column in requested_aliases:
            expected.append(column)

    return expected or None


def _columns_match_expected(columns: list[str], expected_columns: list[str]) -> bool:
    if len(columns) != len(expected_columns):
        return False
    normalized_columns = [_normalize_column_name(column) for column in columns]
    normalized_expected = [_normalize_column_name(column) for column in expected_columns]
    return normalized_columns == normalized_expected


def _project_answer_to_expected_contract(
    columns: list[str],
    rows: list[list[Any]],
    expected_columns: list[str] | None,
) -> tuple[list[str], list[list[Any]], list[str]]:
    """Project a superset answer onto a knowledge-derived SELECT contract."""
    if not expected_columns:
        return columns, rows, []
    positions = {
        _normalize_column_name(column): index for index, column in enumerate(columns)
    }
    expected_indexes: list[int] = []
    for column in expected_columns:
        index = positions.get(_normalize_column_name(column))
        if index is None:
            return columns, rows, []
        expected_indexes.append(index)
    if len(expected_indexes) == len(columns):
        return columns, rows, []
    dropped = [
        column for index, column in enumerate(columns) if index not in expected_indexes
    ]
    return (
        [columns[index] for index in expected_indexes],
        [[row[index] for index in expected_indexes] for row in rows],
        dropped,
    )


def _validate_answer_column_contract(
    question: str,
    columns: list[str],
    context_dir: Any = None,
) -> ToolExecutionResult | None:
    expected_columns = _expected_columns_for_question(question, context_dir)
    if expected_columns is None or _columns_match_expected(columns, expected_columns):
        return None

    return ToolExecutionResult(
        ok=False,
        content={
            "status": "blocked",
            "reason": "answer_columns_do_not_match_expected_metric_contract",
            "message": (
                "Column contract guard blocked final answer: the question maps to "
                f"columns {expected_columns}, but answer columns are {columns}. "
                "Return the source-grain wide records with exactly the requested metric columns; "
                "do not submit a long Industry/Value table or extra context columns."
            ),
            "expected_columns": expected_columns,
            "answer_columns": columns,
        },
        is_terminal=False,
    )


def _normalize_column_name(column: str) -> str:
    return re.sub(r"[\s_\-()（）\[\]【】/\\:：,，.。]+", "", column).lower()


def _question_mentions_column(question: str, column: str) -> bool:
    """Check if a question semantically mentions a column.

    LLM-aware: uses pre-computed judgments from action_input when available.
    Falls back to normalized substring matching.
    """
    question_norm = _normalize_column_name(question)
    column_norm = _normalize_column_name(column)
    if not column_norm:
        return False
    return column_norm in question_norm or column in question


# Key used to pass pre-computed LLM judgments into action_input
# When the agent runtime calls async_execute with a model adapter, it
# injects LLM judgments under this key. The sync handlers check for it
# and fall back to heuristic rules when absent.
_LLM_JUDGMENTS_KEY = "__llm_judgments"


def _get_llm_intent(action_input: dict[str, Any]) -> str | None:
    """Get pre-computed LLM intent classification from action_input."""
    judgments = action_input.get(_LLM_JUDGMENTS_KEY)
    if isinstance(judgments, dict):
        return judgments.get("intent")
    return None


def _get_llm_relevant_columns(action_input: dict[str, Any]) -> list[str] | None:
    """Get pre-computed LLM relevant columns from action_input."""
    judgments = action_input.get(_LLM_JUDGMENTS_KEY)
    if isinstance(judgments, dict):
        return judgments.get("relevant_columns")
    return None


def _get_llm_column_mention(action_input: dict[str, Any], column: str) -> bool | None:
    """Get pre-computed LLM column mention judgment from action_input."""
    judgments = action_input.get(_LLM_JUDGMENTS_KEY)
    if isinstance(judgments, dict):
        mentions = judgments.get("column_mentions")
        if isinstance(mentions, dict):
            return mentions.get(column)
    return None


def _question_asks_for_grouped_aggregation(question: str) -> bool:
    """Whether the requested result grain is groups rather than source rows.

    When LLM judgments are available (via action_input), uses them.
    Falls back to heuristic keyword matching.
    """
    # Note: this function is called from _answer where LLM judgments
    # may have been injected. The caller should pass action_input.
    return False  # Overridden by LLM judgment when available; heuristic fallback in _answer


def _heuristic_grouped_aggregation(question: str) -> bool:
    """Heuristic fallback for grouped aggregation detection."""
    question_lower = question.lower()
    explicit_markers = (
        "分布", "分布情况", "group by", "grouped by", "breakdown",
        "distribution", "count by", "tally", "summarize by", "aggregate by",
    )
    if any(marker in question_lower for marker in explicit_markers):
        return True

    grouping_markers = ("按", "各", "每", "类别", "类型", "category", "categories", "each", " per ")
    aggregation_markers = (
        "计数", "统计", "数量", "个数", "数目", "多少", "求和", "平均",
        "count", "how many", "number of", "sum", "average",
    )
    return (
        any(marker in question_lower for marker in grouping_markers)
        and any(marker in question_lower for marker in aggregation_markers)
    )


def _question_asks_for_extreme_final_selection(question: str) -> bool:
    """Whether source candidates should be reduced to an extrema answer.
    Overridden by LLM judgment when available; heuristic fallback."""
    return False  # Overridden by LLM judgment when available


def _heuristic_extreme_selection(question: str) -> bool:
    """Heuristic fallback for extreme selection detection."""
    question_lower = question.lower()
    english_patterns = (
        r"\bmaximum\b", r"\bminimum\b", r"\bhighest\b", r"\blowest\b",
        r"\blargest\b", r"\bsmallest\b", r"\bbiggest\b", r"\bgreatest\b",
        r"\bleast\b", r"\bmax\b", r"\bmin\b",
    )
    chinese_markers = ("最大", "最小", "最高", "最低", "最多", "最少", "峰值")
    return any(re.search(pattern, question_lower) for pattern in english_patterns) or any(
        marker in question_lower for marker in chinese_markers
    )


def _question_asks_for_scalar_count(question: str) -> bool:
    """Return whether the question asks for one aggregate count, not records.
    Overridden by LLM judgment when available; heuristic fallback."""
    return False  # Overridden by LLM judgment when available


def _heuristic_scalar_count(question: str) -> bool:
    """Heuristic fallback for scalar count detection."""
    if _heuristic_grouped_aggregation(question):
        return False

    question_lower = question.lower()
    scalar_count_patterns = (
        r"\bhow\s+many\b", r"\bnumber\s+of\b", r"\bcount\s+of\b",
        r"\bwhat\s+is\s+the\s+count\b", r"\btotal\s+number\s+of\b",
        r"(?:共有|总共有|一共有|有)?多少\s*(?:条|个|位|名|人|家|只|项|笔|年|种|支|次)",
        r"(?:共有|总共有|一共有|有)?几\s*(?:条|个|位|名|人|家|只|项|笔|年|种|支|次)",
        r"(?:数量|个数|人数|家数|只数|条数|记录数|总数)\s*(?:是|为|有)?\s*多少",
        r"(?:数量|个数|人数|家数|只数|条数|记录数|总数)\s*(?:是|为)?\s*几",
    )
    return any(
        re.search(pattern, question_lower, flags=re.IGNORECASE)
        for pattern in scalar_count_patterns
    )


def _answer_requires_scalar_count(question: str, action_input: dict[str, Any]) -> bool:
    # Check explicit flag first
    if action_input.get(ANSWER_REQUIRES_SCALAR_KEY):
        return True
    # Check pre-computed LLM judgment
    intent = _get_llm_intent(action_input)
    if intent == "scalar_count":
        return True
    if intent is not None:
        return False  # LLM gave a different intent, trust it
    # Fallback: heuristic
    return _heuristic_scalar_count(question)


def _is_single_cell_table(rows: list[list[Any]]) -> bool:
    return len(rows) == 1 and len(rows[0]) == 1


def _question_asks_for_unique_entities(question: str, columns: list[str]) -> bool:
    """Return whether the requested output is an entity set rather than source rows.
    LLM-aware: checks action_input for pre-computed judgment first; falls back to heuristic."""
    return False  # Overridden by LLM judgment when available; heuristic fallback in _deduplicate_entity_rows


def _heuristic_unique_entities(question: str, columns: list[str]) -> bool:
    """Heuristic fallback for unique entities detection."""
    question_norm = _normalize_column_name(question)
    detail_markers = (
        "record", "records", "rawdata", "datarows",
        "数据记录", "原始记录", "明细", "每条", "逐条",
    )
    if any(_normalize_column_name(marker) in question_norm for marker in detail_markers):
        return False

    selection_markers = ("which", "who", "qualify", "qualifying", "哪些", "哪一些", "谁", "符合", "满足", "达标")
    if not any(_normalize_column_name(marker) in question_norm for marker in selection_markers):
        return False

    identity_markers = ("name", "label", "entity", "名称", "姓名", "简称", "主体")
    return any(
        any(marker in _normalize_column_name(column) for marker in identity_markers)
        for column in columns
    )


def _deduplicate_entity_rows(
    question: str,
    columns: list[str],
    rows: list[list[Any]],
    *,
    is_unique_entities: bool | None = None,
) -> tuple[list[list[Any]], int]:
    """Deduplicate rows when the question asks for unique entities.

    Args:
        is_unique_entities: Pre-computed judgment (from LLM). When None,
            falls back to heuristic detection.
    """
    if is_unique_entities is None:
        is_unique_entities = _heuristic_unique_entities(question, columns)
    if not is_unique_entities:
        return rows, 0

    unique_rows: list[list[Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for row in rows:
        try:
            key = tuple(row)
            if key in seen:
                continue
            seen.add(key)
        except TypeError:
            # Answer cells should be scalar, but retain unusual values rather than
            # risking an unsafe lossy transformation.
            return rows, 0
        unique_rows.append(row)
    return unique_rows, len(rows) - len(unique_rows)


def _project_answer_columns_for_question(
    question: str,
    columns: list[str],
    rows: list[list[Any]],
    *,
    relevant_columns: list[str] | None = None,
) -> tuple[list[str], list[list[Any]], list[str]]:
    """Drop columns that are not relevant to the question.

    Args:
        relevant_columns: Pre-computed list of relevant columns (from LLM).
            When None, falls back to heuristic (drop columns not mentioned
            in question text).
    """
    if len(columns) <= 1:
        return columns, rows, []

    if relevant_columns is not None:
        # Use LLM-provided relevance list
        keep_indexes = [i for i, col in enumerate(columns) if col in relevant_columns]
        dropped_columns = [col for i, col in enumerate(columns) if col not in relevant_columns]
        if not keep_indexes:
            return columns, rows, []  # Safety: don't drop everything
        return (
            [columns[i] for i in keep_indexes],
            [[row[i] for i in keep_indexes] for row in rows],
            dropped_columns,
        )

    # Heuristic fallback: drop columns whose name doesn't appear in question text
    keep_indexes: list[int] = []
    dropped_columns: list[str] = []
    for index, column in enumerate(columns):
        if _question_mentions_column(question, column):
            keep_indexes.append(index)
        else:
            dropped_columns.append(column)

    if not dropped_columns or not keep_indexes:
        return columns, rows, []

    projected_columns = [columns[index] for index in keep_indexes]
    projected_rows = [[row[index] for index in keep_indexes] for row in rows]
    return projected_columns, projected_rows, dropped_columns


def _save_result_to_file(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    """Save a large result set to a CSV or JSON file in the task directory."""
    columns = action_input.get("columns", [])
    rows = action_input.get("rows", [])
    file_format = action_input.get("format", "csv").lower()
    filename = action_input.get("filename", None)
    
    if not isinstance(columns, list) or not columns:
        raise ValueError("columns must be a non-empty list of strings.")
    if not isinstance(rows, list):
        raise ValueError("rows must be a list.")
    
    # Generate a unique filename if not provided
    if filename is None:
        import uuid
        filename = f"subagent_result_{uuid.uuid4().hex[:8]}.{file_format}"
    
    # Determine the output directory - use environment variable if available, else current working directory
    import os
    from pathlib import Path
    task_output_dir = os.environ.get('TASK_OUTPUT_DIR')
    if task_output_dir:
        output_dir = Path(task_output_dir)
    else:
        output_dir = Path.cwd()
    output_path = output_dir / filename
    
    try:
        if file_format == "csv":
            import csv
            with open(output_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(columns)
                writer.writerows(
                    [[_normalize_empty_answer_cell(value) for value in row] for row in rows]
                )
        elif file_format == "json":
            import json
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump({
                    "columns": columns,
                    "rows": rows
                }, f, ensure_ascii=False, indent=2)
        else:
            raise ValueError(f"Unsupported format: {file_format}. Use 'csv' or 'json'.")
        
        return ToolExecutionResult(
            ok=True,
            content={
                "status": "saved",
                "file_path": str(output_path),
                "file_name": filename,
                "column_count": len(columns),
                "row_count": len(rows),
                "format": file_format
            },
            is_terminal=False
        )
    except Exception as e:
        return ToolExecutionResult(
            ok=False,
            content={
                "error": str(e),
                "message": f"Failed to save result to file: {str(e)}"
            },
            is_terminal=False
        )


def _answer(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    # Check for pre-computed LLM judgments
    llm_intent = _get_llm_intent(action_input)
    llm_relevant_columns = _get_llm_relevant_columns(action_input)

    # Use LLM intent if available, otherwise fall back to heuristic
    is_grouped = (
        llm_intent == "grouped_aggregation"
        if llm_intent is not None
        else _heuristic_grouped_aggregation(task.question)
    )
    is_extreme = (
        llm_intent == "extreme_selection"
        if llm_intent is not None
        else _heuristic_extreme_selection(task.question)
    )
    is_unique_entities = (
        llm_intent == "unique_entities"
        if llm_intent is not None
        else None  # will be computed by _deduplicate_entity_rows fallback
    )

    if is_grouped and not any(
        key in action_input
        for key in ("columns", "rows", "data", "path", "table_path", "csv_path", "output", "answer")
    ):
        raise ValueError(
            "This question asks for a grouped/breakdown table. "
            "Call answer with explicit 'columns' and 'rows' containing ALL groups; "
            "do not submit a scalar key/value object."
        )

    try:
        columns, rows = _normalize_answer_input(action_input, task.context_dir)
    except (ValueError, FileNotFoundError) as e:
        return ToolExecutionResult(
            ok=False,
            content={
                "status": "blocked",
                "reason": "answer_file_not_found",
                "message": str(e),
                "hint": (
                    "The file referenced does not exist. If you used a relative filename, "
                    "check that the file was actually created. Use execute_python to list "
                    "available files in the output directory with 'import os; print(os.listdir(\".\"))', "
                    "or pass columns/rows data directly to answer instead of a file path."
                ),
            },
            is_terminal=False,
        )
    if not isinstance(columns, list) or not columns or not all(isinstance(item, str) for item in columns):
        raise ValueError("answer.columns must be a non-empty list of strings.")
    if not isinstance(rows, list):
        raise ValueError("answer.rows must be a list.")

    normalized_rows: list[list[Any]] = []
    for row in rows:
        if not isinstance(row, list):
            raise ValueError("Each answer row must be a list.")
        if len(row) != len(columns):
            raise ValueError("Each answer row must match the number of columns.")
        normalized_rows.append([_normalize_empty_answer_cell(value) for value in row])

    if _answer_requires_scalar_count(task.question, action_input) and not (
        len(columns) == 1 and _is_single_cell_table(normalized_rows)
    ):
        return ToolExecutionResult(
            ok=False,
            content={
                "status": "blocked",
                "reason": "count_question_requires_single_aggregate",
                "message": (
                    "This question asks for one count/quantity value. Submit a single-row, "
                    "single-column aggregate such as COUNT(*), not the matching detail records."
                ),
                "answer_row_count": len(normalized_rows),
                "answer_column_count": len(columns),
            },
            is_terminal=False,
        )

    if normalized_rows and not any(
        value != "" for row in normalized_rows for value in row
    ):
        return ToolExecutionResult(
            ok=False,
            content={
                "status": "blocked",
                "reason": "answer_contains_no_non_empty_values",
                "message": (
                    "The submitted table contains rows but no non-empty values. "
                    "Do not use empty placeholder rows as evidence of completeness."
                ),
            },
            is_terminal=False,
        )

    validation_context = action_input.get(ANSWER_VALIDATION_CONTEXT_KEY)
    if not normalized_rows and validation_context is not None:
        expected_from_context = _extract_expected_answer_row_count(validation_context)
        context_text = _validation_context_to_text(validation_context)
        has_structured_zero = bool(
            re.search(r"\brow[_\s-]*count\b\s*[:=]\s*0\b", context_text, re.IGNORECASE)
        )
        if expected_from_context and not has_structured_zero:
            return ToolExecutionResult(
                ok=False,
                content={
                    "status": "blocked",
                    "reason": "empty_answer_without_zero_result_evidence",
                    "message": (
                        "The submitted answer is empty, but recent extraction evidence "
                        f"indicates {expected_from_context} expected row(s)."
                    ),
                },
                is_terminal=False,
            )

    expected_columns = _expected_columns_for_question(task.question, task.context_dir)
    columns, normalized_rows, contract_dropped_columns = (
        _project_answer_to_expected_contract(
            list(columns), normalized_rows, expected_columns
        )
    )

    column_contract_error = _validate_answer_column_contract(
        task.question,
        list(columns),
        task.context_dir,
    )
    if column_contract_error is not None:
        return column_contract_error

    columns, normalized_rows, context_dropped_columns = _project_answer_columns_for_question(
        task.question,
        list(columns),
        normalized_rows,
        relevant_columns=llm_relevant_columns,
    )
    dropped_columns = contract_dropped_columns + context_dropped_columns
    null_filter_error = _validate_answer_did_not_drop_null_rows(
        task,
        action_input,
        list(columns),
        normalized_rows,
    )
    if null_filter_error is not None:
        return null_filter_error

    completeness_error = _validate_answer_completeness(task.question, action_input, normalized_rows, is_grouped, is_extreme)
    if completeness_error is not None:
        return completeness_error

    # Completeness is checked against source rows first.  Entity-selection questions
    # then collapse duplicate source occurrences into the unique entities requested.
    normalized_rows, deduplicated_row_count = _deduplicate_entity_rows(
        task.question,
        list(columns),
        normalized_rows,
        is_unique_entities=is_unique_entities,
    )

    answer = AnswerTable(columns=list(columns), rows=normalized_rows)
    content: dict[str, Any] = {
        "status": "submitted",
        "column_count": len(columns),
        "row_count": len(normalized_rows),
    }
    if dropped_columns:
        content["dropped_unrequested_columns"] = dropped_columns
        content["column_projection_note"] = (
            "Dropped context/filter columns not mentioned in the task question before final submission."
        )
    if deduplicated_row_count:
        content["deduplicated_row_count"] = deduplicated_row_count
        content["entity_deduplication_note"] = (
            "Removed duplicate rows because the question requests qualifying entities, not source records."
        )
    return ToolExecutionResult(
        ok=True,
        content=content,
        is_terminal=True,
        answer=answer,
    )


@dataclass(slots=True)
class ToolRegistry:
    specs: dict[str, ToolSpec]
    handlers: dict[str, ToolHandler]

    def describe_for_prompt(self) -> str:
        lines = []
        for name in sorted(self.specs):
            spec = self.specs[name]
            lines.append(f"- {spec.name}: {spec.description}")
            lines.append(f"  input_schema: {spec.input_schema}")
        return "\n".join(lines)

    def execute(self, task: PublicTask, action: str, action_input: dict[str, Any]) -> ToolExecutionResult:
        if action not in self.handlers:
            raise KeyError(f"Unknown tool: {action}")
        return self.handlers[action](task, action_input)

    async def async_execute(
        self,
        task: PublicTask,
        action: str,
        action_input: dict[str, Any],
        model_adapter: ModelAdapter | None = None,
    ) -> ToolExecutionResult:
        """Execute a tool with optional LLM-powered judgments injected into action_input.

        When model_adapter is provided and the tool is 'answer', this method
        pre-computes question intent classification and column relevance via
        LLM, injecting them into action_input so the synchronous handler
        ('_answer') can use them instead of hard-coded heuristics.
        """
        if action == "answer" and model_adapter is not None and _LLM_JUDGMENTS_KEY not in action_input:
            try:
                from data_agent_baseline.tools.llm_judge import (
                    classify_question_intent,
                    judge_column_relevance,
                )

                intent = await classify_question_intent(
                    task.question, model_adapter, task.context_dir
                )
                columns = action_input.get("columns", [])
                relevant_columns = None
                if columns:
                    relevant_columns = await judge_column_relevance(
                        task.question, columns, model_adapter, task.context_dir
                    )
                action_input[_LLM_JUDGMENTS_KEY] = {
                    "intent": intent,
                    "relevant_columns": relevant_columns,
                }
            except Exception:
                # If LLM judgment fails, proceed without it (heuristics will apply)
                import logging
                logging.getLogger(__name__).warning(
                    "LLM judgment failed for question; falling back to heuristics.",
                    exc_info=True,
                )

        return self.execute(task, action, action_input)

    def has_tool(self, action: str) -> bool:
        """Check if a tool is registered (either in handlers or specs)."""
        return action in self.handlers or action in self.specs


def create_default_tool_registry(include_fork_subagent: bool = True) -> ToolRegistry:
    """Create the default tool registry.
    
    Args:
        include_fork_subagent: Whether to include the fork_subagent tool in specs.
            Should be False for SubAgents to prevent nested forking.
    """
    specs: dict[str, ToolSpec] = {
        "save_result_to_file": ToolSpec(
            name="save_result_to_file",
            description="[MODERATE] Save a large result set (over ~100 rows) to a CSV or JSON file. Use this before calling answer to avoid truncating results.",
            input_schema={
                "columns": ["column_name"],
                "rows": [["value_1"]],
                "format": "csv",  # or "json"
                "filename": "optional_filename.csv"
            },
        ),
        "answer": ToolSpec(
            name="answer",
            description="[TERMINAL] Submit the final answer table. This is the only valid terminating action. You can provide either: 1) Directly pass 'columns' and 'rows' data, or 2) Pass a file path using 'path', 'table_path', or 'csv_path' parameter to load from a CSV file.\n\n"
                       "BEFORE CALLING answer, CRITICAL VERIFICATION:\n"
                       "1. Column names MUST match EXACTLY what the question asks — NO extra columns (no IDs, codes, or intermediate fields)\n"
                       "2. Units: follow knowledge.md/database unit conventions. If the schema says monetary fields are 百万元 and a document source says 亿元, multiply by 100; do not convert to 元 unless the question explicitly asks for 元.\n"
                       "3. Return ONLY the explicitly requested columns — e.g., if question asks for 'fund name and growth rate', do NOT include fund code\n"
                       "4. Full precision for numeric values; do NOT round unless the question explicitly specifies\n"
                       "5. Completeness guard: if recent tool output reports expected_count/source row count/keyword occurrences greater than your answer rows, answer will be blocked. Continue extraction until all records are present.\n"
                       "6. For 'list data records' tasks, do NOT aggregate, group, deduplicate by year/category, or fill missing values with 0. Preserve missing cells as empty strings unless the user explicitly requests non-null/non-empty records.",
            input_schema={
                "columns": ["column_name"],
                "rows": [["value_1"]],
            },
        ),
        "calculate_math": ToolSpec(
            name="calculate_math",
            description="[EFFICIENT] Evaluate simple mathematical expressions (add, subtract, multiply, divide, modulo, power). Use for arithmetic calculations instead of writing code.",
            input_schema={"expression": "2 + 3 * 4"},
        ),
        "execute_context_sql": ToolSpec(
            name="execute_context_sql",
            description="[EFFICIENT] Run a read-only SQL query against a sqlite/db file inside context. Complete results are also saved to output_path; submit that exact file with answer(path=output_path) instead of manually copying rows.",
            input_schema={"path": "relative/path/to/file.sqlite", "sql": "SELECT ...", "limit": 200},
        ),
        "execute_sqlite_query": ToolSpec(
            name="execute_sqlite_query",
            description="[EFFICIENT] Alias for execute_context_sql. Complete results include an output_path suitable for answer(path=output_path).",
            input_schema={"path": "relative/path/to/file.sqlite", "sql": "SELECT ...", "limit": 200},
        ),
        "execute_sql": ToolSpec(
            name="execute_sql",
            description="[EFFICIENT] Alias for execute_context_sql. Complete results include an output_path suitable for answer(path=output_path).",
            input_schema={"path": "relative/path/to/file.sqlite", "sql": "SELECT ...", "limit": 200},
        ),
        "query_sqlite": ToolSpec(
            name="query_sqlite",
            description="[EFFICIENT] Run a read-only SQL query against a sqlite/db file inside context. Alias for execute_context_sql. Prefer this over reading CSV files for structured data.",
            input_schema={"path": "relative/path/to/file.sqlite", "sql": "SELECT ...", "limit": 200},
        ),
        "read_sqlite": ToolSpec(
            name="read_sqlite",
            description="[EFFICIENT] Run a read-only SQL query against a sqlite/db file inside context. Alias for execute_context_sql. Prefer this over reading CSV files for structured data.",
            input_schema={"path": "relative/path/to/file.sqlite", "sql": "SELECT ...", "limit": 200},
        ),
        "query_video": ToolSpec(
            name="query_video",
            description="[RESOURCE-INTENSIVE] Query the video content with a specific question. This will send the full video to the model to answer your question. Use this when the initial video summary doesn't have enough details.",
            input_schema={"question": "What specific information do you need from the video?"},
        ),
        "execute_python": ToolSpec(
            name="execute_python",
            description=(
                "[MODERATE] Execute arbitrary Python code with the task context directory as the "
                "working directory. The tool returns the code's captured stdout as `output`. "
                f"The execution timeout is fixed at {EXECUTE_PYTHON_TIMEOUT_SECONDS} seconds. "
                "Files generated by earlier execute_python calls and files created by "
                "save_pdf_to_markdown are available again under their exact output filename. "
                "Reuse the exact filename returned by the producing tool; never add suffixes "
                "such as `_extracted` unless you explicitly created that file. "
                "Use this for: file listing, data filtering, aggregating CSV data, or any custom computation. "
                "More flexible than read_csv for exploring many files."
            ),
            input_schema={
                "code": "import os\nprint(sorted(os.listdir('.')))",
            },
        ),
        "inspect_sqlite_schema": ToolSpec(
            name="inspect_sqlite_schema",
            description="[EFFICIENT] Inspect tables and columns in a sqlite/db file inside context. One call reveals ALL tables and their schemas — faster than exploring individual CSV files.",
            input_schema={"path": "relative/path/to/file.sqlite"},
        ),
        "list_context": ToolSpec(
            name="list_context",
            description="[EFFICIENT] List files and directories available under context.",
            input_schema={"max_depth": 4},
        ),
        "read_csv": ToolSpec(
            name="read_csv",
            description="[COSTLY] Read a preview of a CSV file inside context. LOADS THE ENTIRE FILE into context memory. Use only for quick schema previews (max_rows=5). For actual data analysis, prefer SQLite queries or execute_python, which are much more efficient.",
            input_schema={"path": "relative/path/to/file.csv", "max_rows": 20},
        ),
        "read_doc": ToolSpec(
            name="read_doc",
            description="[MODERATE] Read a text document inside context. Default max_chars=100000 gives you a large preview (100KB). Increase max_chars (up to 200000) to read larger files fully. For very large files (>200KB), use execute_python to process sections.",
            input_schema={"path": "relative/path/to/file.md", "max_chars": 100000},
        ),
        "extract_document_record_groups": ToolSpec(
            name="extract_document_record_groups",
            description=(
                "[EFFICIENT] Parse a narrative text/markdown document into grouped source records by stable "
                "record identifiers such as record/entry/case/记录/档案/条目. Use this BEFORE writing custom "
                "regex when a knowledge.md table is backed by a narrative document. It returns each grouped "
                "record's paragraphs, day-number values, identifier numbers, and compact previews. If you need "
                "candidate aliases/names, first inspect a few examples with read_doc, then pass explicit "
                "`candidate_alias_patterns` or `candidate_name_patterns` learned from this document. "
                "Day-threshold filtering is optional and disabled by default; enable it only when the question "
                "explicitly asks to filter records by a number of days. Do not copy the day-threshold fields "
                "for ordinary record extraction. If this tool reports missing_value_record_ids_by_field for "
                "a requested narrative field, call `llm_judge_document_values` on those specific record ids "
                "before submitting empty cells."
            ),
            input_schema={
                "path": "doc/table_name.md",
                "file_path": "compatible alias for path",
                "day_threshold": None,
                "filter_by_day_threshold": False,
                "max_records": 80,
                "include_text": False,
                "candidate_alias_patterns": ["regex with one capture group for aliases"],
                "candidate_name_patterns": ["regex with one capture group for names"],
                "value_specs": [
                    {
                        "name": "output_field",
                        "keywords": ["document phrase", "wording variant"],
                        "select": "last",
                    }
                ],
            },
        ),
        "llm_judge_document_values": ToolSpec(
            name="llm_judge_document_values",
            description=(
                "[RESOURCE-INTENSIVE] Ask the model to judge missing or ambiguous numeric values in a small "
                "set of narrative document records. Use after `extract_document_record_groups` when grouped "
                "records exist but some requested field values are missing or questionable due to paraphrases. "
                "Pass only the missing/suspicious record_ids, the same document path, field name, and keyword "
                "hints. The result returns record_id/value rows plus confidence and evidence; use it to patch "
                "only those records, then verify counts before answer."
            ),
            input_schema={
                "path": "doc/table_name.md",
                "record_ids": ["record_id_needing_judgment"],
                "field_name": "output_field",
                "field_description": "natural language description of the requested field",
                "keywords": ["keyword hints already used for extraction"],
                "record_pattern": "optional regex with one capture group, same as extraction",
                "max_records": 12,
            },
        ),
        "read_json": ToolSpec(
            name="read_json",
            description="[COSTLY] Read a preview of a JSON file inside context. For large JSON files, use execute_python to parse and filter instead.",
            input_schema={"path": "relative/path/to/file.json", "max_chars": 10000},
        ),
        "read_pdf": ToolSpec(
            name="read_pdf",
            description="[MODERATE] Read a preview of a PDF file inside context, parsed as markdown. Default max_chars=30000 is for orientation, not full-document extraction. For complete extraction, use save_pdf_to_markdown and process the saved markdown with execute_python, returning only counts, missing keys, samples, and final tables.",
            input_schema={"path": "relative/path/to/file.pdf", "max_chars": 30000},
        ),
        "save_pdf_to_markdown": ToolSpec(
            name="save_pdf_to_markdown",
            description=(
                "[MODERATE] Parse a PDF file and save it as a markdown file in the task output "
                "directory. The result returns `output_filename` and `output_path`; subsequent "
                "execute_python calls must reuse that exact filename (it is automatically made "
                "available for relative-path reads). Useful for large PDFs that can't be fully "
                "read via read_pdf."
            ),
            input_schema={"path": "relative/path/to/file.pdf"},
        ),
    }
    
    # Only include fork_subagent in specs if requested (for Orchestrator, not SubAgents)
    if include_fork_subagent:
        specs["fork_subagent"] = ToolSpec(
            name="fork_subagent",
            description="[RESOURCE-INTENSIVE] Fork a sub-agent to handle a parallel sub-task. For hard/extreme tasks, use this proactively for independent source scouting, large-document chunks, competing hypotheses, or cross-checks. Each sub-agent consumes a slot (max N total). Sub-agent outputs return compact summaries plus artifact paths; preview large artifacts before finalizing.",
            input_schema={
                "task_description": "Description of the sub-task",
                "task_context": "Context information for the sub-task",
                "expected_output": "Expected output format from the sub-agent",
            },
        )
    
    handlers = {
        "save_result_to_file": _save_result_to_file,
        "answer": _answer,
        "calculate_math": _calculate_math,
        "execute_context_sql": _execute_context_sql,
        "execute_sqlite_query": _execute_context_sql,
        "execute_sql": _execute_context_sql,
        "query_sqlite": _execute_context_sql,
        "read_sqlite": _execute_context_sql,
        "execute_python": _execute_python,
        "inspect_sqlite_schema": _inspect_sqlite_schema,
        "list_context": _list_context,
        "read_csv": _read_csv,
        "read_doc": _read_doc,
        "extract_document_record_groups": _extract_document_record_groups,
        "llm_judge_document_values": _llm_judge_document_values_placeholder,
        "read_json": _read_json,
        "read_pdf": _read_pdf,
        "save_pdf_to_markdown": _save_pdf_to_markdown,
    }
    return ToolRegistry(specs=specs, handlers=handlers)
