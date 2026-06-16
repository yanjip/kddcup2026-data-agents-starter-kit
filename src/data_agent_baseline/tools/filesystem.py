from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import fitz

from data_agent_baseline.benchmark.schema import PublicTask


def resolve_context_path(task: PublicTask, relative_path: str) -> Path:
    # LLM 有时会在路径前错误地加上 "context/" 前缀（因为 list_context 返回的 root 包含 context）
    # 自动去除这个冗余前缀以提高容错性
    cleaned_path = relative_path
    while cleaned_path.startswith("context/"):
        cleaned_path = cleaned_path[len("context/"):]

    context_root = task.context_dir.resolve()
    candidate = (task.context_dir / cleaned_path).resolve()
    if context_root in candidate.parents or candidate == context_root:
        if candidate.exists():
            return candidate

    output_dir_value = os.environ.get("TASK_OUTPUT_DIR")
    if output_dir_value:
        output_root = Path(output_dir_value).resolve()
        output_candidates = [
            (output_root / cleaned_path).resolve(),
        ]
        raw_path = Path(cleaned_path)
        if raw_path.is_absolute():
            output_candidates.append(raw_path.resolve())

        for output_candidate in output_candidates:
            if (
                (output_root in output_candidate.parents or output_candidate == output_root)
                and output_candidate.exists()
            ):
                return output_candidate

    if context_root not in candidate.parents and candidate != context_root:
        raise ValueError(f"Path escapes context dir: {relative_path}")
    raise FileNotFoundError(f"Missing context asset: {relative_path}")


def list_context_tree(task: PublicTask, *, max_depth: int = 4) -> dict[str, object]:
    entries: list[dict[str, object]] = []

    def walk(path: Path, depth: int) -> None:
        if depth > max_depth:
            return
        for child in sorted(path.iterdir(), key=lambda item: (item.is_file(), item.name)):
            rel_path = child.relative_to(task.context_dir).as_posix()
            entries.append(
                {
                    "path": rel_path,
                    "kind": "dir" if child.is_dir() else "file",
                    "size": child.stat().st_size if child.is_file() else None,
                }
            )
            if child.is_dir():
                walk(child, depth + 1)

    walk(task.context_dir, 1)
    return {
        "root": str(task.context_dir),
        "entries": entries,
    }


def read_csv_preview(task: PublicTask, relative_path: str, *, max_rows: int = 20) -> dict[str, object]:
    path = resolve_context_path(task, relative_path)
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        rows = list(reader)

    if not rows:
        return {
            "path": relative_path,
            "columns": [],
            "rows": [],
            "row_count": 0,
        }

    header = rows[0]
    data_rows = rows[1:]
    return {
        "path": relative_path,
        "columns": header,
        "rows": data_rows[:max_rows],
        "row_count": len(data_rows),
    }


def read_json_preview(task: PublicTask, relative_path: str, *, max_chars: int = 10000) -> dict[str, object]:
    path = resolve_context_path(task, relative_path)
    payload = json.loads(path.read_text())
    preview = json.dumps(payload, ensure_ascii=False, indent=2)
    total_chars = len(preview)
    is_truncated = total_chars > max_chars
    result: dict[str, object] = {
        "path": relative_path,
        "preview": preview[:max_chars],
        "total_chars": total_chars,
        "max_chars": max_chars,
        "truncated": is_truncated,
    }
    if is_truncated:
        result["truncated_chars"] = total_chars - max_chars
        result["truncation_warning"] = (
            f"PREVIEW TRUNCATED: showing only first {max_chars} of {total_chars} total characters "
            f"({total_chars - max_chars} characters omitted). "
            "The data is incomplete — use execute_python to read the full file if needed, "
            "or increase max_chars."
        )
    return result


def read_doc_preview(task: PublicTask, relative_path: str, *, max_chars: int = 100000) -> dict[str, object]:
    path = resolve_context_path(task, relative_path)
    text = path.read_text(errors="replace")
    return {
        "path": relative_path,
        "preview": text[:max_chars],
        "truncated": len(text) > max_chars,
    }


def parse_pdf_to_markdown(path: Path) -> str:
    doc = fitz.open(path)
    markdown_parts = []
    for page_num, page in enumerate(doc, 1):
        text = page.get_text()
        markdown_parts.append(f"## Page {page_num}\n\n{text}")
    doc.close()
    return "\n\n".join(markdown_parts)


def save_parsed_pdf(task: PublicTask, relative_path: str) -> dict[str, object]:
    import os
    path = resolve_context_path(task, relative_path)
    markdown_content = parse_pdf_to_markdown(path)
    
    # 确定输出目录
    task_output_dir = os.environ.get('TASK_OUTPUT_DIR')
    if task_output_dir:
        output_dir = Path(task_output_dir)
    else:
        output_dir = Path.cwd()
    
    # 创建输出文件名
    output_filename = Path(relative_path).with_suffix(".md").name
    output_path = output_dir / output_filename
    
    # 确保输出目录存在
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path.write_text(markdown_content, encoding="utf-8")
    
    return {
        "original_path": relative_path,
        "output_path": str(output_path),
        "output_filename": output_filename,
        "page_count": len(fitz.open(path)),
    }


def read_pdf_preview(task: PublicTask, relative_path: str, *, max_chars: int = 30000) -> dict[str, object]:
    path = resolve_context_path(task, relative_path)
    markdown_content = parse_pdf_to_markdown(path)
    return {
        "path": relative_path,
        "preview": markdown_content[:max_chars],
        "truncated": len(markdown_content) > max_chars,
        "page_count": len(fitz.open(path)),
    }
