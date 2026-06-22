from __future__ import annotations

import contextlib
import io
import shutil
import multiprocessing
import os
import re
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any


def _strip_code_fence(code: str) -> str:
    stripped = code.strip()
    if not stripped.startswith("```"):
        return code

    lines = stripped.splitlines()
    if len(lines) >= 2 and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return code


def _syntax_error_payload(exc: SyntaxError) -> dict[str, Any]:
    line = (exc.text or "").rstrip("\n")
    pointer = ""
    if exc.offset and exc.offset > 0:
        pointer = " " * (exc.offset - 1) + "^"

    details = [
        f"{exc.__class__.__name__}: {exc.msg}",
        f"line {exc.lineno}, column {exc.offset or 0}",
    ]
    if line:
        details.append(line)
    if pointer:
        details.append(pointer)

    return {
        "success": False,
        "output": "",
        "stderr": "",
        "error": "\n".join(details),
        "error_type": exc.__class__.__name__,
        "syntax_error": {
            "message": exc.msg,
            "lineno": exc.lineno,
            "offset": exc.offset,
            "line": line,
        },
        "hint": (
            "Python code failed syntax validation before execution. Fix the exact line above. "
            "Pass only raw Python code in the `code` field, without markdown fences."
        ),
    }


def _validate_python_syntax(code: str) -> dict[str, Any] | None:
    truncated_placeholder = re.search(
        r"(?im)^\s*(?:\.\.\.\s*)?\[(?:omitted|truncated)\b[^\]]*\](?:\s*\.\.\.)?\s*$",
        code,
    )
    if truncated_placeholder is not None:
        line_number = code.count("\n", 0, truncated_placeholder.start()) + 1
        return {
            "success": False,
            "output": "",
            "stderr": "",
            "error": f"Generated Python code contains a truncation placeholder at line {line_number}.",
            "error_type": "TruncatedCodeError",
            "code_truncated": True,
            "hint": (
                "Rewrite a shorter, complete Python program. Do not execute text containing "
                "'[omitted ...]' or '[truncated ...]' placeholders."
            ),
        }
    try:
        compile(code, "<execute_python>", "exec")
    except SyntaxError as exc:
        return _syntax_error_payload(exc)
    return None


@contextlib.contextmanager
def _capture_process_streams(stdout_path: Path, stderr_path: Path):
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    saved_stdout_fd = os.dup(1)
    saved_stderr_fd = os.dup(2)

    with stdout_path.open("w+b") as stdout_file, stderr_path.open("w+b") as stderr_file:
        try:
            if original_stdout is not None:
                original_stdout.flush()
            if original_stderr is not None:
                original_stderr.flush()

            os.dup2(stdout_file.fileno(), 1)
            os.dup2(stderr_file.fileno(), 2)

            stdout_encoding = getattr(original_stdout, "encoding", None) or "utf-8"
            stderr_encoding = getattr(original_stderr, "encoding", None) or "utf-8"

            sys.stdout = io.TextIOWrapper(
                os.fdopen(os.dup(1), "wb"),
                encoding=stdout_encoding,
                errors="replace",
                line_buffering=True,
                write_through=True,
            )
            sys.stderr = io.TextIOWrapper(
                os.fdopen(os.dup(2), "wb"),
                encoding=stderr_encoding,
                errors="replace",
                line_buffering=True,
                write_through=True,
            )
            yield
        finally:
            if sys.stdout is not None:
                sys.stdout.flush()
            if sys.stderr is not None:
                sys.stderr.flush()

            if sys.stdout is not original_stdout:
                sys.stdout.close()
            if sys.stderr is not original_stderr:
                sys.stderr.close()

            sys.stdout = original_stdout
            sys.stderr = original_stderr
            os.dup2(saved_stdout_fd, 1)
            os.dup2(saved_stderr_fd, 2)
            os.close(saved_stdout_fd)
            os.close(saved_stderr_fd)


def _read_captured_stream(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _snapshot_files(root: Path) -> dict[Path, tuple[int, int]]:
    snapshot: dict[Path, tuple[int, int]] = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        snapshot[path] = (stat.st_mtime_ns, stat.st_size)
    return snapshot


def _restore_previous_output_files(context_root: Path, output_dir: Path) -> list[Path]:
    """Make artifacts from earlier Python calls readable by relative path.

    Python-generated files are moved out of the immutable task context after each
    call.  Copy them back for the duration of the next call so a multi-step
    workflow can keep using the same relative path.  Existing context assets
    always win and are never overwritten.
    """
    if output_dir == context_root or context_root in output_dir.parents:
        return []

    restored: list[Path] = []
    if not output_dir.exists():
        return restored

    for source in output_dir.rglob("*"):
        if not source.is_file():
            continue
        relative_path = source.relative_to(output_dir)
        target = context_root / relative_path
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        restored.append(target)
    return restored


def _remove_restored_output_files(context_root: Path, restored: list[Path]) -> None:
    for path in reversed(restored):
        try:
            if path.exists():
                path.unlink()
        except OSError:
            continue

        parent = path.parent
        while parent != context_root:
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent


def _move_generated_context_files(
    context_root: Path,
    output_dir: Path,
    before: dict[Path, tuple[int, int]],
) -> list[str]:
    moved: list[str] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in context_root.rglob("*"):
        if not path.is_file():
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        previous = before.get(path)
        if previous is not None and previous == (stat.st_mtime_ns, stat.st_size):
            continue

        rel_path = path.relative_to(context_root)
        target = output_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        actual_name = rel_path.as_posix()
        # 如果目标已存在，直接覆盖（新生成的文件是最新版本，应优先使用）
        if target.exists():
            target.unlink()
        shutil.move(path.as_posix(), target.as_posix())
        moved.append(actual_name)
    return moved


def _run_python_code(
    context_root: str,
    output_dir: str,
    code: str,
    stdout_path: str,
    stderr_path: str,
    queue: multiprocessing.Queue[Any],
) -> None:
    namespace: dict[str, Any] = {
        "__builtins__": __builtins__,
        "__name__": "__main__",
        "context_root": context_root,
        "output_dir": output_dir,
        "Path": Path,
    }
    resolved_stdout_path = Path(stdout_path)
    resolved_stderr_path = Path(stderr_path)

    try:
        # 在 context_root 中运行代码，使得相对路径能读取任务数据目录。
        # 执行结束后会把新生成/修改的文件迁移到 output_dir，避免污染输入 context。
        resolved_context_root = Path(context_root).resolve()
        resolved_output_dir = Path(output_dir).resolve()
        restored_files = _restore_previous_output_files(
            resolved_context_root,
            resolved_output_dir,
        )
        before_files = _snapshot_files(resolved_context_root)
        os.chdir(resolved_context_root)
        with _capture_process_streams(resolved_stdout_path, resolved_stderr_path):
            exec(code, namespace, namespace)
        moved_files = _move_generated_context_files(
            resolved_context_root,
            resolved_output_dir,
            before_files,
        )
        _remove_restored_output_files(resolved_context_root, restored_files)
        queue.put(
            {
                "success": True,
                "moved_generated_files": moved_files,
                "restored_previous_output_files": [
                    path.relative_to(resolved_context_root).as_posix()
                    for path in restored_files
                ],
            }
        )
    except BaseException as exc:  # noqa: BLE001
        restored_files = locals().get("restored_files", [])
        resolved_context_root = Path(context_root).resolve()
        _remove_restored_output_files(resolved_context_root, restored_files)
        available_output_files: list[str] = []
        resolved_output_dir = Path(output_dir).resolve()
        if isinstance(exc, FileNotFoundError) and resolved_output_dir.exists():
            available_output_files = [
                path.relative_to(resolved_output_dir).as_posix()
                for path in resolved_output_dir.rglob("*")
                if path.is_file()
            ][:100]
        queue.put(
            {
                "success": False,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "available_output_files": available_output_files,
                "hint": (
                    "The requested relative path does not exist. Reuse an exact path from "
                    "available_output_files or from the producing tool's output_path; do not "
                    "invent a new filename."
                    if isinstance(exc, FileNotFoundError)
                    else None
                ),
            }
        )


def execute_python_code(context_root: Path, code: str, *, timeout_seconds: int = 30, output_dir: Path | None = None) -> dict[str, Any]:
    code = _strip_code_fence(code)
    syntax_error = _validate_python_syntax(code)
    if syntax_error is not None:
        return syntax_error

    resolved_context_root = context_root.resolve()
    with tempfile.TemporaryDirectory() as temp_dir:
        stdout_path = Path(temp_dir) / "stdout.txt"
        stderr_path = Path(temp_dir) / "stderr.txt"
        stdout_path.write_text("")
        stderr_path.write_text("")

        # 如果没有提供 output_dir，使用临时目录
        if output_dir is None:
            resolved_output_dir = Path(temp_dir)
        else:
            resolved_output_dir = output_dir.resolve()
            resolved_output_dir.mkdir(parents=True, exist_ok=True)

        queue: multiprocessing.Queue[Any] = multiprocessing.Queue()
        process = multiprocessing.Process(
            target=_run_python_code,
            args=(
                resolved_context_root.as_posix(),
                resolved_output_dir.as_posix(),
                code,
                stdout_path.as_posix(),
                stderr_path.as_posix(),
                queue,
            ),
        )
        process.start()
        process.join(timeout_seconds)

        if process.is_alive():
            process.terminate()
            process.join()
            return {
                "success": False,
                "output": _read_captured_stream(stdout_path),
                "stderr": _read_captured_stream(stderr_path),
                "error": f"Python execution timed out after {timeout_seconds} seconds.",
            }

        if queue.empty():
            return {
                "success": False,
                "output": _read_captured_stream(stdout_path),
                "stderr": _read_captured_stream(stderr_path),
                "error": "Python execution exited without returning a result.",
            }

        result = queue.get()
        result["output"] = _read_captured_stream(stdout_path)
        result["stderr"] = _read_captured_stream(stderr_path)
        return result
