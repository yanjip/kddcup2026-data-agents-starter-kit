"""
Trace 分析工具：分析 KDDCup 2026 starter-kit 生成的 trace.json。

常用：
    uv run python3 _analyze_trace.py artifacts/runs/<run_id>/task_<n>/trace.json
    uv run python3 _analyze_trace.py artifacts/runs/<run_id>/task_*/trace.json --summary-only
    uv run python3 _analyze_trace.py artifacts/runs/<run_id>/task_*/trace.json --json --output trace_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


OK = "✅"
FAIL = "❌"
WARN = "⚠️"
INFO = "ℹ️"


@dataclass
class StepIssue:
    step_index: Any
    action: str
    message: str
    raw_response: str = ""


@dataclass
class RunSignal:
    level: str
    title: str
    detail: str
    step_index: Any = None


@dataclass
class TraceReport:
    path: str
    task_id: str
    succeeded: bool
    failure_reason: str | None
    e2e_elapsed_seconds: float | None
    step_count: int
    answer_columns: list[str] = field(default_factory=list)
    answer_row_count: int = 0
    answer_first_row: Any = None
    answer_last_row: Any = None
    action_counts: Counter = field(default_factory=Counter)
    error_steps: list[StepIssue] = field(default_factory=list)
    signals: list[RunSignal] = field(default_factory=list)
    repeated_action_runs: list[dict[str, Any]] = field(default_factory=list)
    repeated_thoughts: list[dict[str, Any]] = field(default_factory=list)
    repeated_code: list[dict[str, Any]] = field(default_factory=list)
    subagent_results: list[dict[str, Any]] = field(default_factory=list)
    timeline: list[dict[str, Any]] = field(default_factory=list)


def shorten(value: Any, limit: int = 160) -> str:
    text = "" if value is None else str(value)
    text = " ".join(text.replace("\r", "\n").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def safe_get_observation(step: dict[str, Any]) -> dict[str, Any]:
    observation = step.get("observation")
    return observation if isinstance(observation, dict) else {}


def observation_ok(step: dict[str, Any]) -> bool | None:
    observation = safe_get_observation(step)
    if "ok" in observation:
        return bool(observation.get("ok"))
    if "ok" in step:
        return bool(step.get("ok"))
    return None


def observation_error(step: dict[str, Any]) -> str:
    observation = safe_get_observation(step)
    direct_error = observation.get("error")
    if direct_error:
        return str(direct_error)

    content = observation.get("content")
    if isinstance(content, dict):
        if content.get("error"):
            return str(content["error"])
        if content.get("traceback"):
            return shorten(content["traceback"], 500)
    return ""


def answer_shape(answer: Any) -> tuple[list[str], int, Any, Any]:
    if not isinstance(answer, dict):
        return [], 0, None, None
    columns = answer.get("columns") or []
    rows = answer.get("rows") or []
    if not isinstance(columns, list):
        columns = []
    if not isinstance(rows, list):
        rows = []
    return [str(column) for column in columns], len(rows), rows[0] if rows else None, rows[-1] if rows else None


def collect_subagent_results(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for step in steps:
        observation = safe_get_observation(step)
        step_results = observation.get("results")
        if isinstance(step_results, list):
            for result in step_results:
                if isinstance(result, dict):
                    results.append(result)
    return results


def step_actor(step: dict[str, Any]) -> str:
    return str(step.get("subagent_name") or "orchestrator")


def detect_action_runs(steps: list[dict[str, Any]], minimum: int = 3) -> list[dict[str, Any]]:
    if not steps:
        return []

    runs: list[dict[str, Any]] = []
    grouped_steps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for step in steps:
        grouped_steps[step_actor(step)].append(step)

    for actor, actor_steps in grouped_steps.items():
        start = 0
        current_action = actor_steps[0].get("action", "?")
        for index in range(1, len(actor_steps) + 1):
            action = actor_steps[index].get("action", "?") if index < len(actor_steps) else None
            if action == current_action:
                continue
            length = index - start
            if length >= minimum:
                runs.append(
                    {
                        "actor": actor,
                        "action": current_action,
                        "count": length,
                        "start_step": actor_steps[start].get("step_index", start + 1),
                        "end_step": actor_steps[index - 1].get("step_index", index),
                    }
                )
            start = index
            current_action = action
    runs.sort(key=lambda item: item["count"], reverse=True)
    return runs


def detect_repeated_thoughts(steps: list[dict[str, Any]], minimum: int = 3) -> list[dict[str, Any]]:
    buckets: dict[str, list[Any]] = defaultdict(list)
    for step in steps:
        thought = shorten(step.get("thought", ""), 100).strip()
        if len(thought) >= 30:
            buckets[thought].append(step.get("step_index"))
    return [
        {"thought": thought, "count": len(indices), "steps": indices[:12]}
        for thought, indices in sorted(buckets.items(), key=lambda item: len(item[1]), reverse=True)
        if len(indices) >= minimum
    ]


def detect_repeated_code(steps: list[dict[str, Any]], minimum: int = 2) -> list[dict[str, Any]]:
    buckets: dict[str, dict[str, Any]] = {}
    for step in steps:
        action_input = step.get("action_input")
        if not isinstance(action_input, dict):
            continue
        code = action_input.get("code")
        if not isinstance(code, str) or len(code.strip()) < 80:
            continue
        digest = hashlib.sha1(code.encode("utf-8")).hexdigest()[:10]
        bucket = buckets.setdefault(
            digest,
            {"hash": digest, "count": 0, "steps": [], "preview": shorten(code, 140)},
        )
        bucket["count"] += 1
        bucket["steps"].append(step.get("step_index"))
    return sorted(
        [bucket for bucket in buckets.values() if bucket["count"] >= minimum],
        key=lambda item: item["count"],
        reverse=True,
    )


def build_timeline(steps: list[dict[str, Any]], max_detail: int) -> list[dict[str, Any]]:
    timeline = []
    for step in steps:
        action = str(step.get("action", "?"))
        observation = safe_get_observation(step)
        ok = observation_ok(step)
        detail = ""

        if action == "fork_subagent":
            action_input = step.get("action_input")
            if isinstance(action_input, dict):
                detail = shorten(action_input.get("task_description", ""), max_detail)
        elif action == "parallel_subagents_completed":
            subagent_count = observation.get("subagent_count", 0)
            successful_count = observation.get("successful_count", 0)
            partial_count = observation.get("partial_count", 0)
            detail = f"{successful_count}/{subagent_count} success, {partial_count} partial"
        elif action == "answer":
            detail = "提交最终答案"
        elif ok is False or action == "__error__":
            detail = shorten(observation_error(step) or step.get("thought", ""), max_detail)
        else:
            detail = shorten(step.get("thought", ""), max_detail)

        timeline.append(
            {
                "step": step.get("step_index"),
                "actor": step_actor(step),
                "action": action,
                "ok": ok,
                "detail": detail,
            }
        )
    return timeline


def analyze_trace(path: Path, max_detail: int = 160) -> TraceReport:
    with path.open(encoding="utf-8") as file:
        trace = json.load(file)

    steps = trace.get("steps") or []
    if not isinstance(steps, list):
        steps = []

    columns, row_count, first_row, last_row = answer_shape(trace.get("answer"))
    report = TraceReport(
        path=str(path),
        task_id=str(trace.get("task_id", "?")),
        succeeded=bool(trace.get("succeeded", False)),
        failure_reason=trace.get("failure_reason"),
        e2e_elapsed_seconds=trace.get("e2e_elapsed_seconds"),
        step_count=len(steps),
        answer_columns=columns,
        answer_row_count=row_count,
        answer_first_row=first_row,
        answer_last_row=last_row,
    )

    action_sequence = [str(step.get("action", "?")) for step in steps]
    report.action_counts = Counter(action_sequence)
    report.timeline = build_timeline(steps, max_detail=max_detail)
    report.repeated_action_runs = detect_action_runs(steps)
    report.repeated_thoughts = detect_repeated_thoughts(steps)
    report.repeated_code = detect_repeated_code(steps)
    report.subagent_results = collect_subagent_results(steps)

    for step in steps:
        action = str(step.get("action", "?"))
        ok = observation_ok(step)
        error = observation_error(step)
        if ok is False or action == "__error__":
            report.error_steps.append(
                StepIssue(
                    step_index=step.get("step_index"),
                    action=action,
                    message=shorten(error or step.get("thought", ""), 500),
                    raw_response=shorten(step.get("raw_response", ""), 500),
                )
            )

    add_signals(report, action_sequence)
    return report


def add_signals(report: TraceReport, action_sequence: list[str]) -> None:
    if not report.succeeded:
        detail = report.failure_reason or "trace 标记为失败"
        report.signals.append(RunSignal("error", "任务失败", detail))

    if action_sequence and action_sequence[-1] != "answer" and not report.succeeded:
        report.signals.append(
            RunSignal("error", "未提交最终答案", f"最后动作是 {action_sequence[-1]}")
        )

    if not report.answer_columns:
        report.signals.append(RunSignal("warn", "答案列为空", "answer.columns 缺失或为空"))
    if report.succeeded and report.answer_row_count == 0:
        report.signals.append(RunSignal("warn", "成功但答案无行", "answer.rows 为空"))

    for run in report.repeated_action_runs[:3]:
        report.signals.append(
            RunSignal(
                "warn",
                "连续重复动作",
                f"{run['actor']} 的 {run['action']} 连续 {run['count']} 次，步骤 {run['start_step']}~{run['end_step']}",
                run["start_step"],
            )
        )

    execute_python_count = report.action_counts.get("execute_python", 0)
    if execute_python_count >= 10:
        report.signals.append(
            RunSignal("warn", "execute_python 偏多", f"共 {execute_python_count} 次，可能在反复试探解析逻辑")
        )

    if report.repeated_thoughts:
        top = report.repeated_thoughts[0]
        report.signals.append(
            RunSignal("warn", "重复思考模板", f"同一 thought 出现 {top['count']} 次：{top['thought']}")
        )

    if report.repeated_code:
        top = report.repeated_code[0]
        report.signals.append(
            RunSignal("warn", "重复执行相同代码", f"hash={top['hash']} 出现 {top['count']} 次，步骤 {top['steps']}")
        )

    partial_subagents = [result for result in report.subagent_results if result.get("is_partial")]
    failed_subagents = [
        result
        for result in report.subagent_results
        if result.get("success") is False and not result.get("is_partial")
    ]
    if partial_subagents:
        report.signals.append(RunSignal("warn", "SubAgent 部分完成", f"{len(partial_subagents)} 个 partial"))
    if failed_subagents:
        report.signals.append(RunSignal("error", "SubAgent 失败", f"{len(failed_subagents)} 个失败"))

    if len(report.error_steps) >= 3:
        report.signals.append(RunSignal("warn", "错误步骤较多", f"共 {len(report.error_steps)} 处"))


def print_trace_report(report: TraceReport, *, summary_only: bool, max_errors: int) -> None:
    print(f"\n{'=' * 72}")
    print(f"  Trace: {report.path}")
    print(f"  任务: {report.task_id}")
    print(f"  结果: {OK if report.succeeded else FAIL} {'成功' if report.succeeded else '失败'}")
    if report.failure_reason:
        print(f"  失败原因: {report.failure_reason}")
    if report.e2e_elapsed_seconds is not None:
        print(f"  E2E耗时: {report.e2e_elapsed_seconds:.2f}s")
    print(f"  总步数: {report.step_count}")
    print(f"  Answer: columns={report.answer_columns}, rows={report.answer_row_count}")
    if report.answer_first_row is not None:
        print(f"  首行: {shorten(report.answer_first_row, 220)}")
        print(f"  末行: {shorten(report.answer_last_row, 220)}")
    print(f"{'=' * 72}")

    if report.signals:
        print("\n🧭 诊断信号:")
        for signal in report.signals:
            icon = FAIL if signal.level == "error" else WARN if signal.level == "warn" else INFO
            step = f" Step {signal.step_index}:" if signal.step_index is not None else ""
            print(f"  {icon}{step} {signal.title} — {signal.detail}")

    if summary_only:
        return

    print(f"\n📋 步骤摘要（{report.step_count} steps）:")
    print(f"  {'#':>4}  {'Actor':<18}  {'Action':<30}  {'OK':<4}  Detail")
    print(f"  {'-' * 4}  {'-' * 18}  {'-' * 30}  {'-' * 4}  {'-' * 50}")
    for item in report.timeline:
        ok = item["ok"]
        ok_mark = OK if ok is True else FAIL if ok is False else "?"
        action = "*** answer ***" if item["action"] == "answer" else item["action"]
        actor = shorten(item["actor"], 18)
        print(f"  {str(item['step']):>4}  {actor:<18}  {action:<30}  {ok_mark:<4}  {item['detail']}")

    print(f"\n📊 动作频率 Top {min(10, len(report.action_counts))}:")
    for action, count in report.action_counts.most_common(10):
        print(f"  {action:<30}  {count:>3} 次")

    if report.repeated_action_runs:
        print("\n🔁 连续重复动作:")
        for run in report.repeated_action_runs[:8]:
            print(
                f"  {WARN} {run['actor']}::{run['action']}: {run['count']} 次，"
                f"步骤 {run['start_step']}~{run['end_step']}"
            )

    if report.repeated_thoughts:
        print("\n🌀 重复 thought:")
        for item in report.repeated_thoughts[:5]:
            print(f"  {WARN} {item['count']} 次 @ {item['steps']}: {item['thought']}")

    if report.repeated_code:
        print("\n🐍 重复 execute_python 代码:")
        for item in report.repeated_code[:5]:
            print(f"  {WARN} hash={item['hash']} {item['count']} 次 @ {item['steps']}: {item['preview']}")

    if report.subagent_results:
        print(f"\n🤖 SubAgent 结果 ({len(report.subagent_results)}):")
        for index, result in enumerate(report.subagent_results):
            name = result.get("subagent_name", f"#{index + 1}")
            success = bool(result.get("success"))
            is_partial = bool(result.get("is_partial"))
            error = result.get("error", "")
            details = result.get("result_details") if isinstance(result.get("result_details"), dict) else {}
            status = OK if success and not is_partial else WARN if is_partial else FAIL
            columns = details.get("column_count", "?")
            rows = details.get("row_count", "?")
            print(f"  {status} {name}: success={success}, partial={is_partial}, columns={columns}, rows={rows}")
            if error:
                print(f"     错误: {shorten(error, 240)}")

    if report.error_steps:
        print(f"\n❌ 错误步骤 ({len(report.error_steps)}):")
        for issue in report.error_steps[:max_errors]:
            print(f"  Step {issue.step_index} [{issue.action}]: {issue.message}")
            if issue.raw_response:
                print(f"    raw_response: {issue.raw_response}")
        if len(report.error_steps) > max_errors:
            print(f"  ... 还有 {len(report.error_steps) - max_errors} 处，使用 --max-errors 调大")

    print(f"\n{'=' * 72}")
    if report.succeeded:
        print("  结论: ✅ 任务成功完成")
    else:
        print(f"  结论: ❌ 失败 — {report.failure_reason or '未知原因'}")
        if report.signals:
            print("  优先排查: " + "；".join(signal.title for signal in report.signals[:4]))
    print(f"{'=' * 72}\n")


def report_to_jsonable(report: TraceReport) -> dict[str, Any]:
    return {
        "path": report.path,
        "task_id": report.task_id,
        "succeeded": report.succeeded,
        "failure_reason": report.failure_reason,
        "e2e_elapsed_seconds": report.e2e_elapsed_seconds,
        "step_count": report.step_count,
        "answer": {
            "columns": report.answer_columns,
            "row_count": report.answer_row_count,
            "first_row": report.answer_first_row,
            "last_row": report.answer_last_row,
        },
        "action_counts": dict(report.action_counts),
        "signals": [signal.__dict__ for signal in report.signals],
        "error_steps": [issue.__dict__ for issue in report.error_steps],
        "repeated_action_runs": report.repeated_action_runs,
        "repeated_thoughts": report.repeated_thoughts,
        "repeated_code": report.repeated_code,
        "subagent_results": report.subagent_results,
        "timeline": report.timeline,
    }


def print_aggregate(reports: list[TraceReport]) -> None:
    if len(reports) <= 1:
        return

    succeeded = sum(1 for report in reports if report.succeeded)
    failures = len(reports) - succeeded
    action_counts = Counter()
    failure_reasons = Counter()
    signal_titles = Counter()

    for report in reports:
        action_counts.update(report.action_counts)
        if report.failure_reason:
            failure_reasons[report.failure_reason] += 1
        for signal in report.signals:
            signal_titles[signal.title] += 1

    print(f"\n{'#' * 72}")
    print("  多 Trace 汇总")
    print(f"  总数: {len(reports)} | 成功: {succeeded} | 失败: {failures} | 成功率: {succeeded / len(reports):.1%}")
    print(f"  平均步数: {sum(report.step_count for report in reports) / len(reports):.1f}")
    elapsed = [report.e2e_elapsed_seconds for report in reports if report.e2e_elapsed_seconds is not None]
    if elapsed:
        print(f"  平均E2E耗时: {sum(elapsed) / len(elapsed):.2f}s")

    if failure_reasons:
        print("\n  失败原因 Top:")
        for reason, count in failure_reasons.most_common(8):
            print(f"    {count:>3}  {reason}")

    if signal_titles:
        print("\n  诊断信号 Top:")
        for title, count in signal_titles.most_common(8):
            print(f"    {count:>3}  {title}")

    print("\n  动作频率 Top:")
    for action, count in action_counts.most_common(10):
        print(f"    {count:>3}  {action}")
    print(f"{'#' * 72}\n")


def expand_paths(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(Path().glob(pattern)) if any(char in pattern for char in "*?[") else [Path(pattern)]
        paths.extend(matches)
    return paths


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="分析 KDDCup 2026 trace.json，输出步骤摘要、错误、循环和 SubAgent 诊断。",
    )
    parser.add_argument("paths", nargs="+", help="trace.json 路径或 glob，例如 artifacts/runs/run/task_*/trace.json")
    parser.add_argument("--summary-only", action="store_true", help="只输出基本信息、诊断信号和多 trace 汇总")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    parser.add_argument("--output", "-o", help="将报告写入文件；未指定时打印到 stdout")
    parser.add_argument("--max-errors", type=int, default=10, help="最多展示多少个错误步骤")
    parser.add_argument("--max-detail", type=int, default=160, help="步骤详情最大字符数")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    paths = expand_paths(args.paths)
    if not paths:
        print("未找到任何 trace.json", file=sys.stderr)
        return 2

    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        print("以下路径不存在：", file=sys.stderr)
        for path in missing:
            print(f"  {path}", file=sys.stderr)
        return 2

    reports = [analyze_trace(path, max_detail=args.max_detail) for path in paths]

    if args.json:
        payload = {
            "count": len(reports),
            "reports": [report_to_jsonable(report) for report in reports],
        }
        output = json.dumps(payload, ensure_ascii=False, indent=2)
    else:
        from io import StringIO
        from contextlib import redirect_stdout

        buffer = StringIO()
        with redirect_stdout(buffer):
            for report in reports:
                print_trace_report(report, summary_only=args.summary_only, max_errors=args.max_errors)
            print_aggregate(reports)
        output = buffer.getvalue()

    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
        print(f"报告已写入: {args.output}")
    else:
        print(output, end="" if output.endswith("\n") else "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
