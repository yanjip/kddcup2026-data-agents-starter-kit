from __future__ import annotations

from dataclasses import dataclass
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
    max_chars = int(action_input.get("max_chars", 10000))
    return ToolExecutionResult(ok=True, content=read_doc_preview(task, path, max_chars=max_chars))


def _read_pdf(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    max_chars = int(action_input.get("max_chars", 10000))
    return ToolExecutionResult(ok=True, content=read_pdf_preview(task, path, max_chars=max_chars))


def _save_pdf_to_markdown(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    return ToolExecutionResult(ok=True, content=save_parsed_pdf(task, path))


def _inspect_sqlite_schema(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = resolve_context_path(task, str(action_input["path"]))
    db_rel_path = str(action_input["path"])

    # Try to augment the database with CSV/JSON context files
    try:
        augmented_path = augment_sqlite_db(task.context_dir, db_rel_path, path)
        return ToolExecutionResult(ok=True, content=inspect_sqlite_schema(augmented_path))
    except Exception:
        return ToolExecutionResult(ok=True, content=inspect_sqlite_schema(path))


def _execute_context_sql(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = resolve_context_path(task, str(action_input["path"]))
    db_rel_path = str(action_input["path"])
    sql = str(action_input["sql"])
    limit = int(action_input.get("limit", 10000))

    # Try to augment the database with CSV/JSON context files
    try:
        augmented_path = augment_sqlite_db(task.context_dir, db_rel_path, path)
        return ToolExecutionResult(ok=True, content=execute_read_only_sql(augmented_path, sql, limit=limit))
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
    content = execute_python_code(
        context_root=task.context_dir,
        code=code,
        timeout_seconds=EXECUTE_PYTHON_TIMEOUT_SECONDS,
    )
    return ToolExecutionResult(ok=bool(content.get("success")), content=content)


def _calculate_math(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    expression = str(action_input["expression"])
    return ToolExecutionResult(ok=True, content=math_calculate(expression))


def _is_scalar_answer_value(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _normalize_answer_input(action_input: dict[str, Any]) -> tuple[list[str], list[list[Any]]]:
    normalized = dict(action_input)

    if "rows" not in normalized and "data" in normalized:
        normalized["rows"] = normalized["data"]

    columns = normalized.get("columns")
    rows = normalized.get("rows")
    if isinstance(columns, list) and isinstance(rows, list):
        return list(columns), list(rows)

    for wrapper_key in ("output", "answer"):
        wrapped = normalized.get(wrapper_key)
        if isinstance(wrapped, dict):
            return _normalize_answer_input(wrapped)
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


def _answer(_: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    columns, rows = _normalize_answer_input(action_input)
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
        normalized_rows.append(list(row))

    answer = AnswerTable(columns=list(columns), rows=normalized_rows)
    return ToolExecutionResult(
        ok=True,
        content={
            "status": "submitted",
            "column_count": len(columns),
            "row_count": len(normalized_rows),
        },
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
        "answer": ToolSpec(
            name="answer",
            description="Submit the final answer table. This is the only valid terminating action.",
            input_schema={
                "columns": ["column_name"],
                "rows": [["value_1"]],
            },
        ),
        "calculate_math": ToolSpec(
            name="calculate_math",
            description="Evaluate simple mathematical expressions (add, subtract, multiply, divide, modulo, power). Use for arithmetic calculations instead of writing code.",
            input_schema={"expression": "2 + 3 * 4"},
        ),
        "execute_context_sql": ToolSpec(
            name="execute_context_sql",
            description="Run a read-only SQL query against a sqlite/db file inside context.",
            input_schema={"path": "relative/path/to/file.sqlite", "sql": "SELECT ...", "limit": 200},
        ),
        "execute_sqlite_query": ToolSpec(
            name="execute_sqlite_query",
            description="Run a read-only SQL query against a sqlite/db file inside context. Alias for execute_context_sql.",
            input_schema={"path": "relative/path/to/file.sqlite", "sql": "SELECT ...", "limit": 200},
        ),
        "execute_sql": ToolSpec(
            name="execute_sql",
            description="Run a read-only SQL query against a sqlite/db file inside context. Alias for execute_context_sql.",
            input_schema={"path": "relative/path/to/file.sqlite", "sql": "SELECT ...", "limit": 200},
        ),
        "query_sqlite": ToolSpec(
            name="query_sqlite",
            description="Run a read-only SQL query against a sqlite/db file inside context. Alias for execute_context_sql.",
            input_schema={"path": "relative/path/to/file.sqlite", "sql": "SELECT ...", "limit": 200},
        ),
        "read_sqlite": ToolSpec(
            name="read_sqlite",
            description="Run a read-only SQL query against a sqlite/db file inside context. Alias for execute_context_sql.",
            input_schema={"path": "relative/path/to/file.sqlite", "sql": "SELECT ...", "limit": 200},
        ),
        "query_video": ToolSpec(
            name="query_video",
            description="Query the video content with a specific question. This will send the full video to the model to answer your question. Use this when the initial video summary doesn't have enough details.",
            input_schema={"question": "What specific information do you need from the video?"},
        ),
        "execute_python": ToolSpec(
            name="execute_python",
            description=(
                "Execute arbitrary Python code with the task context directory as the "
                "working directory. The tool returns the code's captured stdout as `output`. "
                f"The execution timeout is fixed at {EXECUTE_PYTHON_TIMEOUT_SECONDS} seconds."
            ),
            input_schema={
                "code": "import os\nprint(sorted(os.listdir('.')))",
            },
        ),
        "inspect_sqlite_schema": ToolSpec(
            name="inspect_sqlite_schema",
            description="Inspect tables and columns in a sqlite/db file inside context.",
            input_schema={"path": "relative/path/to/file.sqlite"},
        ),
        "list_context": ToolSpec(
            name="list_context",
            description="List files and directories available under context.",
            input_schema={"max_depth": 4},
        ),
        "read_csv": ToolSpec(
            name="read_csv",
            description="Read a preview of a CSV file inside context.",
            input_schema={"path": "relative/path/to/file.csv", "max_rows": 20},
        ),
        "read_doc": ToolSpec(
            name="read_doc",
            description="Read a text-like document inside context.",
            input_schema={"path": "relative/path/to/file.md", "max_chars": 10000},
        ),
        "read_json": ToolSpec(
            name="read_json",
            description="Read a preview of a JSON file inside context.",
            input_schema={"path": "relative/path/to/file.json", "max_chars": 10000},
        ),
        "read_pdf": ToolSpec(
            name="read_pdf",
            description="Read a preview of a PDF file inside context, parsed as markdown.",
            input_schema={"path": "relative/path/to/file.pdf", "max_chars": 10000},
        ),
        "save_pdf_to_markdown": ToolSpec(
            name="save_pdf_to_markdown",
            description="Parse a PDF file and save it as a markdown file in the same directory.",
            input_schema={"path": "relative/path/to/file.pdf"},
        ),
    }
    
    # Only include fork_subagent in specs if requested (for Orchestrator, not SubAgents)
    if include_fork_subagent:
        specs["fork_subagent"] = ToolSpec(
            name="fork_subagent",
            description="Fork a sub-agent to handle a parallel sub-task. Use this when you identify independent work streams that can be executed in parallel. The sub-agent will inherit your context and work independently.",
            input_schema={
                "task_description": "Description of the sub-task",
                "task_context": "Context information for the sub-task",
                "expected_output": "Expected output format from the sub-agent",
            },
        )
    
    handlers = {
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
