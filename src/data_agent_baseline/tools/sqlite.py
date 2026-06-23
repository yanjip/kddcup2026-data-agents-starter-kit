from __future__ import annotations

import csv
import json
import re
import sqlite3
import tempfile
from pathlib import Path


def _connect_read_only(path: Path) -> sqlite3.Connection:
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def inspect_sqlite_schema(path: Path) -> dict[str, object]:
    with _connect_read_only(path) as conn:
        rows = conn.execute(
            """
            SELECT name, sql, type
            FROM sqlite_master
            WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'
            ORDER BY type, name
            """
        ).fetchall()
        existing_tables = {row[0] for row in rows if row[2] == 'table'}
        tables: list[dict[str, object]] = []
        broken_foreign_keys: list[str] = []

        for name, create_sql, obj_type in rows:
            tables.append(
                {
                    "name": name,
                    "create_sql": create_sql,
                    "type": obj_type,
                }
            )
            # Detect foreign keys referencing non-existent tables
            if create_sql and obj_type == 'table':
                import re
                fk_refs = re.findall(r'REFERENCES\s+(\w+)\s*\(', str(create_sql), re.IGNORECASE)
                for ref_table in fk_refs:
                    if ref_table not in existing_tables:
                        broken_foreign_keys.append(
                            f"{name} references non-existent table '{ref_table}'"
                        )

    result: dict[str, object] = {
        "path": str(path),
        "tables": tables,
    }

    if broken_foreign_keys:
        result["warning"] = (
            "Some tables reference non-existent tables via foreign keys. "
            "DO NOT query these referenced tables as they do not exist. "
            "Broken references: " + "; ".join(broken_foreign_keys)
        )
    return result


def _check_not_null_filter(sql: str) -> str | None:
    """检测 SQL 中的 IS NOT NULL 过滤，返回警告信息或 None。"""
    pattern = re.compile(r'\bIS\s+NOT\s+NULL\b', re.IGNORECASE)
    if not pattern.search(sql):
        return None

    # 提取被过滤的列名
    col_match = re.search(r'(\w+)\s+IS\s+NOT\s+NULL', sql, re.IGNORECASE)
    col_name = col_match.group(1) if col_match else "unknown column"
    return (
        f"WARNING: Query uses `{col_name} IS NOT NULL` which filters out rows with null/empty values. "
        "This is correct only when the user's question explicitly requests non-null/non-empty records. "
        "Otherwise, preserve null records as empty strings in the final answer."
    )


def execute_read_only_sql(path: Path, sql: str, *, limit: int = 10000) -> dict[str, object]:
    normalized_sql = sql.lstrip().lower()
    if not normalized_sql.startswith(("select", "with", "pragma")):
        raise ValueError("Only read-only SQL statements are allowed.")

    with _connect_read_only(path) as conn:
        cursor = conn.execute(sql)
        column_names = [item[0] for item in cursor.description or []]
        rows = cursor.fetchmany(limit + 1)

    truncated = len(rows) > limit
    limited_rows = rows[:limit]

    result: dict[str, object] = {
        "path": str(path),
        "columns": column_names,
        "rows": [list(row) for row in limited_rows],
        "row_count": len(limited_rows),
        "truncated": truncated,
    }

    warning = _check_not_null_filter(sql)
    if warning:
        result["warning"] = warning

    return result


# ---------------------------------------------------------------------------
# In-memory database augmentation from context CSV/JSON files
# ---------------------------------------------------------------------------

_AUGMENTED_DB_CACHE: dict[str, Path] = {}


def _cleanup_old_augmented_dbs(max_age_hours: float = 24) -> None:
    """Clean up augmented database directories older than max_age_hours."""
    import time
    import shutil

    project_root = Path(__file__).parent.parent.parent
    augmented_dir = project_root / "db"
    if not augmented_dir.exists():
        return

    cutoff = time.time() - max_age_hours * 3600
    for entry in augmented_dir.iterdir():
        if entry.is_dir() and entry.name.startswith("dabench_augmented_"):
            try:
                if entry.stat().st_mtime < cutoff:
                    shutil.rmtree(entry, ignore_errors=True)
            except Exception:
                pass


def _infer_type_from_values(values: list) -> str:
    """Infer the most appropriate SQLite type from a list of values."""
    types_found = set()
    for v in values:
        if v is None or v == "":
            continue
        if isinstance(v, bool):
            types_found.add("INTEGER")
        elif isinstance(v, int):
            types_found.add("INTEGER")
        elif isinstance(v, float):
            types_found.add("REAL")
        else:
            types_found.add("TEXT")
    if not types_found:
        return "TEXT"
    if "TEXT" in types_found:
        return "TEXT"
    if "REAL" in types_found:
        return "REAL"
    return "INTEGER"


def _detect_sqlite_tables(context_dir: Path) -> list[tuple[str, str, str]]:
    """Scan context dir for SQLite/DB files and return list of (rel_path, abs_path, table_name) tuples."""
    results: list[tuple[str, str, str]] = []
    for f in context_dir.rglob("*"):
        if not f.is_file():
            continue
        suffix = f.suffix.lower()
        if suffix not in (".db", ".sqlite", ".sqlite3"):
            continue
        try:
            conn = sqlite3.connect(str(f))
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            conn.close()
            for (tname,) in tables:
                rel = str(f.relative_to(context_dir))
                results.append((rel, str(f), tname))
        except Exception:
            pass
    return results


def _load_csv_to_table(conn: sqlite3.Connection, csv_path: Path, table_name: str) -> int:
    """Load a CSV file into a SQLite table. Returns number of rows loaded."""
    with csv_path.open(newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)
    if not rows:
        return 0
    header = rows[0]
    data_rows = rows[1:]
    if not data_rows:
        return 0

    # Infer types per column
    columns = []
    for col_idx, col_name in enumerate(header):
        safe_name = col_name.replace(" ", "_").replace(".", "_").replace("-", "_")
        col_values = [row[col_idx] if col_idx < len(row) else "" for row in data_rows]
        col_type = _infer_type_from_values(col_values)
        columns.append((safe_name, col_name, col_type))

    col_defs = ", ".join(f'"{name}" {typ}' for name, _, typ in columns)
    conn.execute(f'CREATE TABLE "{table_name}" ({col_defs})')

    placeholders = ", ".join("?" for _ in columns)
    for row in data_rows:
        typed_row = []
        for col_idx, (safe_name, orig_name, typ) in enumerate(columns):
            val = row[col_idx] if col_idx < len(row) else None
            if val == "" or val is None:
                typed_row.append(None)
            elif typ == "INTEGER":
                try:
                    typed_row.append(int(float(val)))
                except (ValueError, TypeError):
                    typed_row.append(None)
            elif typ == "REAL":
                try:
                    typed_row.append(float(val))
                except (ValueError, TypeError):
                    typed_row.append(None)
            else:
                typed_row.append(str(val))
        conn.execute(f'INSERT INTO "{table_name}" VALUES ({placeholders})', typed_row)
    conn.commit()
    return len(data_rows)


def _load_json_to_table(conn: sqlite3.Connection, json_path: Path) -> str | None:
    """Load a JSON file (with 'table' and 'records' fields) into a SQLite table.
    Returns the table name, or None if loading failed.
    """
    payload = json.loads(json_path.read_text())
    table_name = payload.get("table")
    records = payload.get("records")
    if not table_name or not records:
        return None

    if not records:
        return table_name

    # Collect all column names from all records
    all_keys: list[str] = []
    seen = set()
    for rec in records:
        for key in rec:
            if key not in seen:
                all_keys.append(key)
                seen.add(key)

    # Infer types per column
    columns = []
    for key in all_keys:
        col_values = [rec.get(key) for rec in records]
        col_type = _infer_type_from_values(col_values)
        columns.append((key, col_type))

    col_defs = ", ".join(f'"{name}" {typ}' for name, typ in columns)
    conn.execute(f'CREATE TABLE IF NOT EXISTS "{table_name}" ({col_defs})')

    placeholders = ", ".join("?" for _ in columns)
    for rec in records:
        typed_row = []
        for name, typ in columns:
            val = rec.get(name)
            if val is None:
                typed_row.append(None)
            elif typ == "INTEGER":
                try:
                    typed_row.append(int(val))
                except (ValueError, TypeError):
                    typed_row.append(None)
            elif typ == "REAL":
                try:
                    typed_row.append(float(val))
                except (ValueError, TypeError):
                    typed_row.append(None)
            else:
                typed_row.append(str(val))
        conn.execute(f'INSERT INTO "{table_name}" VALUES ({placeholders})', typed_row)
    conn.commit()
    return table_name


def augment_sqlite_db(context_dir: Path, db_rel_path: str, db_abs_path: Path) -> Path:
    """Create an augmented copy of a SQLite database, adding missing tables
    from CSV and JSON files found in the context directory.

    Args:
        context_dir: The task's context directory.
        db_rel_path: The relative path used to reference the DB (e.g. 'db/sub_db.sqlite').
        db_abs_path: The absolute path to the original DB file.

    Returns:
        Path to the augmented database copy.

    The augmented copy is cached. Subsequent calls with the same parameters
    return the same cached copy.
    """
    cache_key = str(db_abs_path.resolve())
    if cache_key in _AUGMENTED_DB_CACHE:
        return _AUGMENTED_DB_CACHE[cache_key]

    # 清理超过24小时的旧临时数据库
    _cleanup_old_augmented_dbs()

    # 在项目根目录创建 db 文件夹，用于统一存放临时数据库文件
    project_root = Path(__file__).parent.parent.parent
    augmented_dir = project_root / "db"
    augmented_dir.mkdir(parents=True, exist_ok=True)
    
    # 使用临时文件夹名称的一部分来避免冲突
    import uuid
    temp_name = f"dabench_augmented_{uuid.uuid4().hex[:8]}"
    augmented_path = augmented_dir / temp_name / db_rel_path
    augmented_path.parent.mkdir(parents=True, exist_ok=True)

    # Copy original DB to augmented location
    original_bytes = db_abs_path.read_bytes()
    augmented_path.write_bytes(original_bytes)

    # Connect to the augmented copy (read-write)
    conn = sqlite3.connect(str(augmented_path))

    try:
        # Get existing tables in the DB
        existing_tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }

        loaded_tables: list[str] = []

        # Scan context for JSON files
        for f in sorted(context_dir.rglob("*.json")):
            try:
                payload = json.loads(f.read_text())
                table_name = payload.get("table")
                if table_name and table_name not in existing_tables:
                    result = _load_json_to_table(conn, f)
                    if result:
                        loaded_tables.append(result)
                        existing_tables.add(result)
            except Exception:
                pass

        # Scan context for CSV files
        for f in sorted(context_dir.rglob("*.csv")):
            try:
                table_name = f.stem
                if table_name not in existing_tables:
                    count = _load_csv_to_table(conn, f, table_name)
                    if count > 0:
                        loaded_tables.append(f"{table_name} ({count} rows)")
                        existing_tables.add(table_name)
            except Exception:
                pass

    finally:
        conn.close()

    _AUGMENTED_DB_CACHE[cache_key] = augmented_path
    return augmented_path


def get_augmented_db_path(context_dir: Path, db_path: Path, db_rel_path: str = "db/sub_db.sqlite") -> Path:
    """Get the augmented path for a database, creating it if needed.

    This is the main entry point used by registry handlers.
    """
    return augment_sqlite_db(context_dir, db_rel_path, db_path)
