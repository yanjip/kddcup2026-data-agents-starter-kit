from __future__ import annotations

from dataclasses import dataclass
import math
import re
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
                if columns and rows:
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
        and _is_scalar_answer_value(value)
    ]
    if scalar_items:
        return [key for key, _ in scalar_items], [[value for _, value in scalar_items]]

    raise ValueError("answer.columns must be a non-empty list of strings.")


def _normalize_column_name(column: str) -> str:
    return re.sub(r"[\s_\-()（）\[\]【】/\\:：,，.。]+", "", column).lower()


def _question_mentions_column(question: str, column: str) -> bool:
    question_norm = _normalize_column_name(question)
    column_norm = _normalize_column_name(column)
    if not column_norm:
        return False
    return column_norm in question_norm or column in question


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

    columns, normalized_rows, dropped_columns = _project_answer_columns_for_question(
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
                       "2. Units: if source data is in 亿元 but the expected answer is in 元, multiply all values by 10^8 (100,000,000)\n"
                       "3. Return ONLY the explicitly requested columns — e.g., if question asks for 'fund name and growth rate', do NOT include fund code\n"
                       "4. Full precision for numeric values; do NOT round unless the question explicitly specifies",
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
            description="[RESOURCE-INTENSIVE] Fork a sub-agent to handle a parallel sub-task. Use this ONLY when you have identified CLEARLY INDEPENDENT work streams. Each sub-agent consumes a slot (max N total). If sub-agents fail, use other tools instead of retrying fork_subagent.",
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
        "read_json": _read_json,
        "read_pdf": _read_pdf,
        "save_pdf_to_markdown": _save_pdf_to_markdown,
    }
    return ToolRegistry(specs=specs, handlers=handlers)
