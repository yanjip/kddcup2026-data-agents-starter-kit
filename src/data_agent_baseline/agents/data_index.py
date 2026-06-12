"""Pre-compute a structured Task Data Index before the agent starts thinking.

This module scans the task context directory, augments the SQLite database with
CSV/JSON data, inspects schemas, collects row counts and samples, reads
knowledge.md content, and formats everything into a structured prompt.

The data index replaces the need for the agent to spend ReAct steps on:
  - list_context (discovering files)
  - inspect_sqlite_schema (discovering tables)
  - read_csv/read_json (previewing data)
  - read_doc knowledge.md (reading task documentation)

By pre-computing all of this in pure Python (zero model steps), the agent can
start solving the task from step 1 with full knowledge of all data sources.
"""

from __future__ import annotations

import logging
from pathlib import Path

from data_agent_baseline.benchmark.schema import PublicTask

logger = logging.getLogger(__name__)

# Module-level cache: task_id -> formatted data index string
_data_index_cache: dict[str, str] = {}

SQLITE_EXTENSIONS = frozenset({".db", ".sqlite", ".sqlite3"})


def _get_sqlite_file(context_dir: Path) -> Path | None:
    """Find the first SQLite database file in the context directory."""
    for ext in SQLITE_EXTENSIONS:
        files = list(context_dir.rglob(f"*{ext}"))
        if files:
            return files[0]
    return None


def _get_knowledge_content(context_dir: Path) -> str | None:
    """Read knowledge.md content, truncated if too large."""
    knowledge_path = context_dir / "knowledge.md"
    if knowledge_path.exists():
        content = knowledge_path.read_text(encoding="utf-8", errors="replace")
        if len(content) > 15_000:
            content = content[:15_000] + "\n\n... (truncated)"
        return content
    return None


def _check_has_video(context_dir: Path) -> bool:
    """Check if any video file exists in the context directory."""
    video_extensions = frozenset({".mp4", ".avi", ".mov", ".wmv", ".flv", ".webm"})
    return any(
        f.suffix.lower() in video_extensions
        for f in context_dir.rglob("*")
        if f.is_file()
    )


def _format_file_listing(context_dir: Path) -> list[str]:
    """List all files in the context directory with tags and sizes."""
    lines: list[str] = []
    for f in sorted(context_dir.rglob("*")):
        if not f.is_file():
            continue
        rel = str(f.relative_to(context_dir))
        size = f.stat().st_size
        suffix = f.suffix.lower()
        if suffix in SQLITE_EXTENSIONS:
            tag = "[DB]"
        elif suffix == ".csv":
            tag = "[CSV]"
        elif suffix == ".json":
            tag = "[JSON]"
        elif suffix in (".md", ".markdown"):
            tag = "[DOC]"
        elif suffix == ".pdf":
            tag = "[PDF]"
        elif suffix in (".mp4", ".avi", ".mov", ".wmv", ".flv", ".webm"):
            tag = "[VIDEO]"
        else:
            tag = "[FILE]"
        lines.append(f"  {tag} `{rel}` ({size} bytes)")
    return lines


def _collect_table_info(db_path: Path) -> list[dict[str, object]]:
    """Collect schema, row counts, and sample rows for all tables in a SQLite DB."""
    import sqlite3

    from data_agent_baseline.tools.sqlite import inspect_sqlite_schema

    try:
        schema = inspect_sqlite_schema(db_path)
    except Exception as exc:
        logger.warning("Failed to inspect SQLite schema: %s", exc)
        return []

    tables_info: list[dict[str, object]] = []
    conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        for tbl in schema.get("tables", []):
            name: str = tbl["name"]
            create_sql: str = tbl.get("create_sql", "") or ""

            # Row count
            try:
                count = conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
            except Exception:
                count = -1

            # Sample 3 rows
            try:
                cursor = conn.execute(f'SELECT * FROM "{name}" LIMIT 3')
                sample_cols = [desc[0] for desc in (cursor.description or [])]
                sample_rows = [list(row) for row in cursor.fetchall()]
            except Exception:
                sample_cols = []
                sample_rows = []

            tables_info.append({
                "name": name,
                "create_sql": create_sql,
                "row_count": count,
                "columns": sample_cols,
                "sample_rows": sample_rows,
            })
    finally:
        conn.close()

    return tables_info


def build_data_index(task: PublicTask) -> str:
    """Pre-compute a complete data inventory for the task.

    Scans the context directory, augments the SQLite database (if any) with
    CSV/JSON data, inspects schemas, collects row counts and samples, reads
    knowledge.md, and formats everything into a structured prompt block.

    The result is cached per task_id so repeated calls are cheap.
    """
    if task.task_id in _data_index_cache:
        return _data_index_cache[task.task_id]

    context_dir = task.context_dir
    parts: list[str] = [
        "## Unified Data Index (Pre-computed)",
        "",
    ]

    # ------------------------------------------------------------------
    # 1. SQLite database analysis (augmented with CSV/JSON)
    # ------------------------------------------------------------------
    db_path = _get_sqlite_file(context_dir)
    has_augmented = False

    if db_path:
        db_rel_path = str(db_path.relative_to(context_dir))
        try:
            from data_agent_baseline.tools.sqlite import augment_sqlite_db

            augmented_path = augment_sqlite_db(context_dir, db_rel_path, db_path)
            has_augmented = True
        except Exception as exc:
            logger.warning("Failed to augment SQLite DB: %s", exc)
            augmented_path = db_path

        tables_info = _collect_table_info(augmented_path)

        if tables_info:
            parts.append(
                "**ALL data has been loaded into the SQLite database.** "
                "Use `execute_context_sql` to query — do NOT use `read_csv` or `read_json` "
                "for data exploration."
            )
            parts.append("")

            for t in tables_info:
                name = t["name"]
                count = t["row_count"]
                cols = t["columns"]
                sample = t["sample_rows"]

                parts.append(f"### `{name}`")
                parts.append(f"- **Row count**: {count}")
                if cols:
                    parts.append(f"- **Columns**: {', '.join(cols)}")
                if sample:
                    sample_str = ", ".join(str(v) for v in sample[0])
                    parts.append(f"- **Sample row**: [{sample_str}]")
                parts.append("")

            if has_augmented:
                parts.append(
                    "> All CSV and JSON files have been automatically loaded as tables "
                    "in the SQLite database. Query them directly with SQL.\n"
                )
    else:
        parts.append("No SQLite database found. Data is in CSV/JSON/document files.\n")

    # ------------------------------------------------------------------
    # 2. Context file listing
    # ------------------------------------------------------------------
    file_lines = _format_file_listing(context_dir)
    if file_lines:
        parts.append("### Context Files")
        parts.extend(file_lines)
        parts.append("")

    # ------------------------------------------------------------------
    # 3. knowledge.md content (pre-loaded)
    # ------------------------------------------------------------------
    knowledge_content = _get_knowledge_content(context_dir)
    if knowledge_content:
        parts.append("### knowledge.md (Pre-loaded)")
        parts.append("")
        parts.append(knowledge_content)
        parts.append("")

    # ------------------------------------------------------------------
    # 4. Video indicator
    # ------------------------------------------------------------------
    if _check_has_video(context_dir):
        parts.append("### Video")
        parts.append(
            "A video file is present. Use `query_video` if you need to "
            "ask questions about its content."
        )
        parts.append("")

    result = "\n".join(parts)
    _data_index_cache[task.task_id] = result
    return result