from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
from pathlib import Path
from typing import Any, Callable

from data_agent_baseline.benchmark.schema import AnswerTable, PublicTask
from data_agent_baseline.tools.filesystem import (
    list_context_tree,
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

CONTEXT_ONLY_ANSWER_COLUMNS = {
    "province",
    "provincename",
    "province_name",
    "省份",
    "地区",
    "region",
    "area",
    "enddate",
    "end_date",
    "date",
    "日期",
    "year",
    "年份",
    "month",
    "月份",
    "period",
    "id",
    "code",
    "编号",
    "代码",
}

ANSWER_VALIDATION_CONTEXT_KEY = "__validation_context"

# Context columns often use terse English schema names while questions are written
# in another language.  Literal substring matching alone is therefore not enough
# to decide whether projecting one of these columns away is safe.  Keep these
# aliases about concepts (not task-specific values) so the projection guard remains
# useful across datasets and languages.
QUESTION_ALIASES_BY_COLUMN_CONCEPT: dict[str, tuple[str, ...]] = {
    "year": ("year", "whichyear", "whatyear", "年份", "年度", "哪年", "哪一年", "何年"),
    "month": ("month", "whichmonth", "whatmonth", "月份", "哪月", "哪个月", "何月"),
    "date": ("date", "whichdate", "whatdate", "日期", "哪天", "哪一天", "何日"),
    "province": ("province", "whichprovince", "省份", "哪个省", "哪一省"),
    "region": ("region", "area", "whichregion", "地区", "区域", "哪个地区", "哪个区域"),
    "identifier": ("identifier", "whichid", "编号", "标识符"),
    "code": ("code", "whichcode", "代码", "编码"),
}

COLUMN_CONCEPTS: dict[str, str] = {
    "year": "year",
    "年份": "year",
    "month": "month",
    "月份": "month",
    "date": "date",
    "日期": "date",
    "enddate": "date",
    "province": "province",
    "provincename": "province",
    "省份": "province",
    "region": "region",
    "area": "region",
    "地区": "region",
    "id": "identifier",
    "编号": "identifier",
    "code": "code",
    "代码": "code",
}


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


def _extract_document_record_groups(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    document_path = resolve_context_path(task, path)
    text = document_path.read_text(encoding="utf-8", errors="replace")

    record_pattern = str(
        action_input.get("record_pattern")
        or (
            r"(?:"
            r"record|entry|case|"
            r"registered\s+(?:as|under)|identified\s+as|"
            r"(?:strategic\s+)?(?:unit|asset|portfolio\s+asset)\s+identified\s+as|"
            r"\b(?:unit|asset)\s+(?=\d)|"
            r"strategic\s+unit\s+registered\s+as|"
            r"记录|档案|条目"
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
        match = record_re.search(paragraph)
        if not match:
            continue
        record_id = str(next((group for group in match.groups() if group), match.group(0))).strip()
        grouped.setdefault(record_id, []).append(paragraph)

    day_threshold_raw = action_input.get("day_threshold")
    day_threshold = int(day_threshold_raw) if day_threshold_raw not in (None, "") else None
    filter_by_day_threshold = bool(action_input.get("filter_by_day_threshold", False))
    max_records = int(action_input.get("max_records", 80))
    text_chars = int(action_input.get("text_chars", 240))
    include_text = bool(action_input.get("include_text", False))
    candidate_alias_patterns = _coerce_pattern_list(action_input.get("candidate_alias_patterns"))
    candidate_name_patterns = _coerce_pattern_list(action_input.get("candidate_name_patterns"))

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
        record = {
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
        }
        if include_text:
            record["text"] = grouped_text
        records.append(record)

    def _record_sort_key(record: dict[str, Any]) -> tuple[int, Any]:
        record_id = str(record["record_id"])
        return (0, int(record_id)) if record_id.isdigit() else (1, record_id)

    records.sort(key=_record_sort_key)
    selected_records = [
        record
        for record in records
        if not filter_by_day_threshold or record.get("over_day_threshold") is True
    ]

    content = {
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
    return ToolExecutionResult(ok=True, content=content)


def _read_pdf(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    max_chars = int(action_input.get("max_chars", 30000))
    return ToolExecutionResult(ok=True, content=read_pdf_preview(task, path, max_chars=max_chars))


def _save_pdf_to_markdown(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    return ToolExecutionResult(ok=True, content=save_parsed_pdf(task, path))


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
        return ToolExecutionResult(ok=True, content=content)
    except Exception:
        return ToolExecutionResult(ok=True, content=execute_read_only_sql(path, sql, limit=limit))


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
                logger.error(f"Could not find file at path: {file_path}, tried: {possible_paths}")
                raise FileNotFoundError(f"Could not find file at path: {file_path}, tried: {possible_paths}")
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
        and key != ANSWER_VALIDATION_CONTEXT_KEY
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


def _validate_answer_completeness(
    action_input: dict[str, Any],
    rows: list[list[Any]],
) -> ToolExecutionResult | None:
    expected_count = _extract_expected_answer_row_count(
        action_input.get(ANSWER_VALIDATION_CONTEXT_KEY)
    )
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


def _question_column_aliases(question: str) -> set[str]:
    question_lower = question.lower()
    aliases: set[str] = set()
    phrase_aliases = {
        "国内生产总值": {"gdp"},
        "gdp": {"gdp"},
        "第一产业": {"primaryindustrygdp"},
        "第二产业": {"secondindustrygdp"},
        "第三产业": {"thirdindustrygdp"},
        "准备金存款": {"depositswithcentralbank"},
        "央行存款": {"depositswithcentralbank"},
        "存放中央银行": {"depositswithcentralbank"},
        "depositswithcentralbank": {"depositswithcentralbank"},
        "deposits with central bank": {"depositswithcentralbank"},
    }
    for phrase, mapped_aliases in phrase_aliases.items():
        if phrase in question_lower or phrase in question:
            aliases.update(mapped_aliases)
    if "第一二三产业" in question or "一二三产业" in question:
        aliases.update({"primaryindustrygdp", "secondindustrygdp", "thirdindustrygdp"})
    return aliases


def _expected_columns_for_question(question: str, context_dir: Any = None) -> list[str] | None:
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
    question_norm = _normalize_column_name(question)
    column_norm = _normalize_column_name(column)
    if not column_norm:
        return False
    if column_norm in question_norm or column in question:
        return True

    concept = COLUMN_CONCEPTS.get(column_norm)
    if concept is None:
        return False
    return any(
        _normalize_column_name(alias) in question_norm
        for alias in QUESTION_ALIASES_BY_COLUMN_CONCEPT[concept]
    )


def _question_asks_for_breakdown(question: str) -> bool:
    question_lower = question.lower()
    breakdown_markers = (
        "分布",
        "分布情况",
        "按",
        "各",
        "每",
        "group by",
        "breakdown",
        "distribution",
        "count by",
        "tally",
        "summarize by",
    )
    return any(marker in question_lower for marker in breakdown_markers)


def _question_asks_for_unique_entities(question: str, columns: list[str]) -> bool:
    """Return whether the requested output is an entity set rather than source rows."""
    question_norm = _normalize_column_name(question)
    detail_markers = (
        "record",
        "records",
        "rawdata",
        "datarows",
        "数据记录",
        "原始记录",
        "明细",
        "每条",
        "逐条",
    )
    if any(_normalize_column_name(marker) in question_norm for marker in detail_markers):
        return False

    selection_markers = (
        "which",
        "who",
        "qualify",
        "qualifying",
        "哪些",
        "哪一些",
        "谁",
        "符合",
        "满足",
        "达标",
    )
    if not any(_normalize_column_name(marker) in question_norm for marker in selection_markers):
        return False

    identity_markers = (
        "name",
        "label",
        "entity",
        "名称",
        "姓名",
        "简称",
        "主体",
    )
    return any(
        any(marker in _normalize_column_name(column) for marker in identity_markers)
        for column in columns
    )


def _deduplicate_entity_rows(
    question: str,
    columns: list[str],
    rows: list[list[Any]],
) -> tuple[list[list[Any]], int]:
    if not _question_asks_for_unique_entities(question, columns):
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
) -> tuple[list[str], list[list[Any]], list[str]]:
    """Drop obvious context-only columns that the task question did not request."""
    if len(columns) <= 1:
        return columns, rows, []

    keep_indexes: list[int] = []
    dropped_columns: list[str] = []
    for index, column in enumerate(columns):
        normalized = _normalize_column_name(column)
        if (
            normalized in CONTEXT_ONLY_ANSWER_COLUMNS
            and not _question_mentions_column(question, column)
        ):
            dropped_columns.append(column)
            continue
        keep_indexes.append(index)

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
    if _question_asks_for_breakdown(task.question) and not any(
        key in action_input
        for key in ("columns", "rows", "data", "path", "table_path", "csv_path", "output", "answer")
    ):
        raise ValueError(
            "This question asks for a grouped/breakdown table. "
            "Call answer with explicit 'columns' and 'rows' containing ALL groups; "
            "do not submit a scalar key/value object."
        )

    columns, rows = _normalize_answer_input(action_input, task.context_dir)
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

    column_contract_error = _validate_answer_column_contract(
        task.question,
        list(columns),
        task.context_dir,
    )
    if column_contract_error is not None:
        return column_contract_error

    columns, normalized_rows, dropped_columns = _project_answer_columns_for_question(
        task.question,
        list(columns),
        normalized_rows,
    )
    null_filter_error = _validate_answer_did_not_drop_null_rows(
        task,
        action_input,
        list(columns),
        normalized_rows,
    )
    if null_filter_error is not None:
        return null_filter_error

    completeness_error = _validate_answer_completeness(action_input, normalized_rows)
    if completeness_error is not None:
        return completeness_error

    # Completeness is checked against source rows first.  Entity-selection questions
    # then collapse duplicate source occurrences into the unique entities requested.
    normalized_rows, deduplicated_row_count = _deduplicate_entity_rows(
        task.question,
        list(columns),
        normalized_rows,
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
                       "6. For 'list data records' tasks, do NOT aggregate, group, deduplicate by year/category, or fill missing values with 0; preserve missing cells as empty strings.",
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
            description="[EFFICIENT] Run a read-only SQL query against a sqlite/db file inside context. SQLite is the PREFERRED way to explore and filter structured data — much faster than reading CSV files.",
            input_schema={"path": "relative/path/to/file.sqlite", "sql": "SELECT ...", "limit": 200},
        ),
        "execute_sqlite_query": ToolSpec(
            name="execute_sqlite_query",
            description="[EFFICIENT] Run a read-only SQL query against a sqlite/db file inside context. Alias for execute_context_sql. Prefer this over reading CSV files for structured data.",
            input_schema={"path": "relative/path/to/file.sqlite", "sql": "SELECT ...", "limit": 200},
        ),
        "execute_sql": ToolSpec(
            name="execute_sql",
            description="[EFFICIENT] Run a read-only SQL query against a sqlite/db file inside context. Alias for execute_context_sql. Prefer this over reading CSV files for structured data.",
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
                "`candidate_alias_patterns` or `candidate_name_patterns` learned from this document."
            ),
            input_schema={
                "path": "doc/table_name.md",
                "day_threshold": 1000,
                "filter_by_day_threshold": True,
                "max_records": 80,
                "include_text": False,
                "candidate_alias_patterns": ["regex with one capture group for aliases"],
                "candidate_name_patterns": ["regex with one capture group for names"],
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
            description="[MODERATE] Parse a PDF file and save it as a markdown file in the task output directory. Useful for large PDFs that can't be fully read via read_pdf.",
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
        "read_json": _read_json,
        "read_pdf": _read_pdf,
        "save_pdf_to_markdown": _save_pdf_to_markdown,
    }
    return ToolRegistry(specs=specs, handlers=handlers)
