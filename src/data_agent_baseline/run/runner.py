from __future__ import annotations

import asyncio
import csv
import json
import logging
import math
import multiprocessing
import queue as queue_lib
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from data_agent_baseline.agents.model import OpenAIModelAdapter
from data_agent_baseline.agents.orchestrator import OrchestratorAgent, OrchestratorAgentConfig
from data_agent_baseline.benchmark.dataset import DABenchPublicDataset
from data_agent_baseline.config import AppConfig
from data_agent_baseline.tools.registry import ToolRegistry, create_default_tool_registry

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TaskRunArtifacts:
    task_id: str
    task_output_dir: Path
    prediction_csv_path: Path | None
    trace_path: Path
    succeeded: bool
    failure_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_output_dir": str(self.task_output_dir),
            "prediction_csv_path": str(self.prediction_csv_path) if self.prediction_csv_path else None,
            "trace_path": str(self.trace_path),
            "succeeded": self.succeeded,
            "failure_reason": self.failure_reason,
        }


def create_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def resolve_run_id(run_id: str | None = None) -> str:
    if run_id is None:
        return create_run_id()

    normalized = run_id.strip()
    if not normalized:
        raise ValueError("run_id must not be empty.")
    if normalized in {".", ".."} or "/" in normalized or "\\" in normalized:
        raise ValueError("run_id must be a single directory name, not a path.")
    return normalized


def create_run_output_dir(output_root: Path, *, run_id: str | None = None) -> tuple[str, Path]:
    # Docker 提交环境：如果输出到 /output 且未指定 run_id，直接输出到 /output 根目录
    if run_id is None and str(output_root) == "/output":
        output_root.mkdir(parents=True, exist_ok=True)
        return "output", output_root

    effective_run_id = resolve_run_id(run_id)
    run_output_dir = output_root / effective_run_id

    if run_output_dir.exists():
        base_run_id = effective_run_id
        match = re.match(r"^(.+_)(\d+)$", base_run_id)
        if match:
            prefix, num_str = match.groups()
            start_num = int(num_str)
        else:
            prefix = base_run_id + "_"
            start_num = 0

        while True:
            effective_run_id = f"{prefix}{start_num + 1}"
            run_output_dir = output_root / effective_run_id
            if not run_output_dir.exists():
                break
            start_num += 1

    run_output_dir.mkdir(parents=True, exist_ok=False)
    return effective_run_id, run_output_dir


def build_model_adapter(config: AppConfig):
    return OpenAIModelAdapter(
        model=config.agent.model,
        api_base=config.agent.api_base,
        api_key=config.agent.api_key,
        temperature=config.agent.temperature,
        max_input_length=getattr(config.agent, 'max_input_length', None),
    )


def _json_default(obj: object) -> object:
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    return str(obj)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default) + "\n")


def _write_csv(path: Path, columns: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_normalize_csv_cell(value) for value in row])


def _normalize_csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, str) and value.strip().lower() in {"null", "none", "nan", "na", "n/a"}:
        return ""
    return value


def _failure_run_result_payload(task_id: str, failure_reason: str) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "answer": None,
        "steps": [],
        "failure_reason": failure_reason,
        "succeeded": False,
    }


def _partial_trace_path(task_output_dir: Path | None) -> Path | None:
    if task_output_dir is None:
        return None
    return task_output_dir / ".trace.partial.json"


def _subprocess_result_path(task_output_dir: Path | None) -> Path | None:
    if task_output_dir is None:
        return None
    return task_output_dir / ".run_result.json"


def _latest_successful_answer_from_steps(payload: dict[str, Any]) -> dict[str, Any] | None:
    steps = payload.get("steps")
    if not isinstance(steps, list):
        return None

    for step in reversed(steps):
        if not isinstance(step, dict):
            continue
        if step.get("action") != "answer" or not step.get("ok"):
            continue
        action_input = step.get("action_input")
        if not isinstance(action_input, dict):
            continue
        columns = action_input.get("columns")
        rows = action_input.get("rows")
        if isinstance(columns, list) and isinstance(rows, list):
            return {"columns": list(columns), "rows": list(rows)}
    return None


def _failure_run_result_from_partial_trace(
    *,
    task_id: str,
    failure_reason: str,
    task_output_dir: Path | None,
) -> dict[str, Any]:
    partial_trace_path = _partial_trace_path(task_output_dir)
    if partial_trace_path is None or not partial_trace_path.exists():
        return _failure_run_result_payload(task_id, failure_reason)

    try:
        payload = json.loads(partial_trace_path.read_text())
    except Exception:
        return _failure_run_result_payload(task_id, failure_reason)

    if not isinstance(payload, dict):
        return _failure_run_result_payload(task_id, failure_reason)

    payload["task_id"] = task_id
    latest_answer = _latest_successful_answer_from_steps(payload)
    if latest_answer is not None:
        payload["answer"] = latest_answer
    payload["failure_reason"] = failure_reason
    payload["succeeded"] = False
    return payload


async def _close_model_adapter_safely(model_adapter: Any, *, timeout_seconds: float = 5) -> None:
    if not hasattr(model_adapter, "close"):
        return
    try:
        await asyncio.wait_for(model_adapter.close(), timeout=timeout_seconds)
    except asyncio.TimeoutError:
        logger.warning("Timed out while closing model adapter; preserving completed task result.")


async def _run_single_task_core_async(
    *,
    task_id: str,
    config: AppConfig,
    model=None,
    tools: ToolRegistry | None = None,
    task_output_dir: Path | None = None,
) -> dict[str, Any]:
    public_dataset = DABenchPublicDataset(config.dataset.root_path)
    task = public_dataset.get_task(task_id)

    # 创建 model adapter（如果未提供）
    model_adapter = model or build_model_adapter(config)

    agent = OrchestratorAgent(
        model=model_adapter,
        tools=tools or create_default_tool_registry(),
        config=OrchestratorAgentConfig(
            max_main_steps=config.agent.max_main_steps,
            max_subagent_steps=config.agent.max_subagent_steps,
            max_subagents=config.agent.max_subagents,
            answer_verification_max_steps=config.agent.answer_verification_max_steps,
        ),
        trace_snapshot_path=_partial_trace_path(task_output_dir),
    )
    try:
        run_result = await agent.run(task)
        return run_result.to_dict()
    finally:
        # 关闭 model adapter 以防止 'Event loop is closed' 警告
        await _close_model_adapter_safely(model_adapter)


def _run_single_task_core(
    *,
    task_id: str,
    config: AppConfig,
    model=None,
    tools: ToolRegistry | None = None,
    task_output_dir: Path | None = None,
) -> dict[str, Any]:
    """同步包装器，用于运行异步代码"""
    import os
    original_cwd = os.getcwd()
    original_env = os.environ.copy()
    try:
        if task_output_dir is not None:
            task_output_dir.mkdir(parents=True, exist_ok=True)
            os.chdir(str(task_output_dir))
            # 设置环境变量，让工具知道当前的输出目录
            os.environ['TASK_OUTPUT_DIR'] = str(task_output_dir)
        return asyncio.run(_run_single_task_core_async(
            task_id=task_id,
            config=config,
            model=model,
            tools=tools,
            task_output_dir=task_output_dir,
        ))
    finally:
        os.chdir(original_cwd)
        # 恢复原始环境变量
        os.environ.clear()
        os.environ.update(original_env)


def _run_single_task_in_subprocess(task_id: str, config: AppConfig, queue: multiprocessing.Queue[Any], task_output_dir: Path | None = None) -> None:
    import traceback
    try:
        result = _run_single_task_core(task_id=task_id, config=config, task_output_dir=task_output_dir)
        result_path = _subprocess_result_path(task_output_dir)
        if result_path is not None:
            result_path.parent.mkdir(parents=True, exist_ok=True)
            _write_json(result_path, result)
            queue.put(
                {
                    "ok": True,
                    "result_path": result_path.as_posix(),
                }
            )
            queue.close()
            return
        queue.put(
            {
                "ok": True,
                "run_result": result,
            }
        )
    except BaseException as exc:  # noqa: BLE001
        error_msg = f"{str(exc)}\n{traceback.format_exc()}"
        queue.put(
            {
                "ok": False,
                "error": error_msg,
            }
        )
    finally:
        try:
            queue.close()
        except Exception:
            pass


def _read_subprocess_run_result(result: dict[str, Any], task_id: str, task_output_dir: Path | None) -> dict[str, Any]:
    if result.get("ok"):
        if isinstance(result.get("run_result"), dict):
            return dict(result["run_result"])

        result_path = result.get("result_path")
        if isinstance(result_path, str):
            try:
                payload = json.loads(Path(result_path).read_text())
                if isinstance(payload, dict):
                    return payload
            except Exception as exc:
                logger.warning("Failed to read subprocess result sidecar: %s", exc)

        return _failure_run_result_from_partial_trace(
            task_id=task_id,
            failure_reason="Task completed but the subprocess result sidecar could not be read.",
            task_output_dir=task_output_dir,
        )

    return _failure_run_result_payload(task_id, f"Task failed with uncaught error: {result['error']}")


def _run_single_task_with_timeout(*, task_id: str, config: AppConfig, task_output_dir: Path | None = None) -> dict[str, Any]:
    timeout_seconds = config.run.task_timeout_seconds
    if timeout_seconds <= 0:
        return _run_single_task_core(task_id=task_id, config=config, task_output_dir=task_output_dir)

    queue: multiprocessing.Queue[Any] = multiprocessing.Queue()
    process = multiprocessing.Process(
        target=_run_single_task_in_subprocess,
        args=(task_id, config, queue, task_output_dir),
    )
    process.start()
    process.join(timeout_seconds)

    if process.is_alive():
        process.terminate()
        process.join(timeout=1.0)
        if process.is_alive():
            process.kill()
            process.join()
        return _failure_run_result_from_partial_trace(
            task_id=task_id,
            failure_reason=f"Task timed out after {timeout_seconds} seconds.",
            task_output_dir=task_output_dir,
        )

    try:
        result = queue.get(timeout=1.0)
    except queue_lib.Empty:
        exit_code = process.exitcode
        if exit_code not in (None, 0):
            return _failure_run_result_payload(
                task_id,
                f"Task exited unexpectedly with exit code {exit_code}.",
            )
        return _failure_run_result_from_partial_trace(
            task_id=task_id,
            failure_reason="Task exited without returning a result.",
            task_output_dir=task_output_dir,
        )

    return _read_subprocess_run_result(result, task_id, task_output_dir)


def _write_task_outputs(task_id: str, run_output_dir: Path, run_result: dict[str, Any]) -> TaskRunArtifacts:
    task_output_dir = run_output_dir / task_id
    task_output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = task_output_dir / "trace.json"
    _write_json(trace_path, run_result)
    partial_trace_path = _partial_trace_path(task_output_dir)
    if partial_trace_path is not None:
        partial_trace_path.unlink(missing_ok=True)
    subprocess_result_path = _subprocess_result_path(task_output_dir)
    if subprocess_result_path is not None:
        subprocess_result_path.unlink(missing_ok=True)

    prediction_csv_path: Path | None = None
    answer = run_result.get("answer")
    if isinstance(answer, dict):
        prediction_csv_path = task_output_dir / "prediction.csv"
        _write_csv(
            prediction_csv_path,
            list(answer.get("columns", [])),
            [list(row) for row in answer.get("rows", [])],
        )

    return TaskRunArtifacts(
        task_id=task_id,
        task_output_dir=task_output_dir,
        prediction_csv_path=prediction_csv_path,
        trace_path=trace_path,
        succeeded=bool(run_result.get("succeeded")),
        failure_reason=run_result.get("failure_reason"),
    )


def run_single_task(
    *,
    task_id: str,
    config: AppConfig,
    run_output_dir: Path,
    model=None,
    tools: ToolRegistry | None = None,
) -> TaskRunArtifacts:
    started_at = perf_counter()
    try:
        task_output_dir = run_output_dir / task_id
        if model is not None or tools is not None:
            # 传入了自定义 model/tools 时，直接在主进程中运行（不使用子进程），便于调试和查看日志
            run_result = _run_single_task_core(
                task_id=task_id, 
                config=config, 
                model=model, 
                tools=tools,
                task_output_dir=task_output_dir
            )
        else:
            run_result = _run_single_task_with_timeout(
                task_id=task_id,
                config=config,
                task_output_dir=task_output_dir,
            )
        run_result["e2e_elapsed_seconds"] = round(perf_counter() - started_at, 3)
    except Exception:
        import traceback
        run_result = _failure_run_result_payload(task_id, traceback.format_exc())
        run_result["e2e_elapsed_seconds"] = round(perf_counter() - started_at, 3)
    return _write_task_outputs(task_id, run_output_dir, run_result)


def run_benchmark(
    *,
    config: AppConfig,
    model=None,
    tools: ToolRegistry | None = None,
    limit: int | None = None,
    progress_callback: Callable[[TaskRunArtifacts], None] | None = None,
) -> tuple[Path, list[TaskRunArtifacts]]:
    effective_run_id, run_output_dir = create_run_output_dir(config.run.output_dir, run_id=config.run.run_id)

    dataset = DABenchPublicDataset(config.dataset.root_path)
    tasks = dataset.iter_tasks()
    if limit is not None:
        tasks = tasks[:limit]

    effective_workers = config.run.max_workers
    if effective_workers < 1:
        raise ValueError("max_workers must be at least 1.")
    if model is not None or tools is not None:
        effective_workers = 1

    task_ids = [task.task_id for task in tasks]

    task_artifacts: list[TaskRunArtifacts]
    if effective_workers == 1:
        shared_model = model or build_model_adapter(config)
        shared_tools = tools or create_default_tool_registry()
        task_artifacts = []
        for task_id in task_ids:
            artifact = run_single_task(
                task_id=task_id,
                config=config,
                run_output_dir=run_output_dir,
                model=shared_model,
                tools=shared_tools,
            )
            task_artifacts.append(artifact)
            if progress_callback is not None:
                progress_callback(artifact)
    else:
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            future_to_index = {
                executor.submit(
                    run_single_task,
                    task_id=task_id,
                    config=config,
                    run_output_dir=run_output_dir,
                ): index
                for index, task_id in enumerate(task_ids)
            }
            indexed_artifacts: list[TaskRunArtifacts | None] = [None] * len(task_ids)
            for future in as_completed(future_to_index):
                try:
                    artifact = future.result()
                except Exception:
                    import traceback
                    task_index = future_to_index[future]
                    failed_task_id = task_ids[task_index]
                    artifact = _write_task_outputs(
                        failed_task_id,
                        run_output_dir,
                        _failure_run_result_payload(failed_task_id, traceback.format_exc()),
                    )
                indexed_artifacts[future_to_index[future]] = artifact
                if progress_callback is not None:
                    progress_callback(artifact)
            task_artifacts = [artifact for artifact in indexed_artifacts if artifact is not None]

    summary_path = run_output_dir / "summary.json"
    _write_json(
        summary_path,
        {
            "run_id": effective_run_id,
            "task_count": len(task_artifacts),
            "succeeded_task_count": sum(1 for artifact in task_artifacts if artifact.succeeded),
            "max_workers": effective_workers,
            "tasks": [artifact.to_dict() for artifact in task_artifacts],
        },
    )
    return run_output_dir, task_artifacts
