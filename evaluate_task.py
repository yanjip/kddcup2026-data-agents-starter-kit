#!/usr/bin/env python3
"""
评估单个 task 的预测结果。

从 task 目录读取 prediction.csv 和 trace.json，
结合 gold 标准答案计算评分（列内容签名匹配）。

用法:
    uv run python evaluate_task.py /path/to/task_dir
    uv run python evaluate_task.py /path/to/task_dir --gold-dir demo_samples/output
    uv run python evaluate_task.py /path/to/task_dir --gold-dir /absolute/path/to/gold
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


def load_prediction(task_dir: Path) -> tuple[Optional[list[str]], Optional[list[list[str]]]]:
    """从 task 目录加载 prediction.csv。

    Returns:
        (columns, rows)，如果文件不存在或无法解析则返回 (None, None)
    """
    pred_path = task_dir / "prediction.csv"
    if not pred_path.exists():
        return None, None

    with pred_path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            headers = next(reader)
        except StopIteration:
            return None, None
        rows = [row for row in reader]

    return headers, rows


def load_trace(task_dir: Path) -> Optional[dict]:
    """从 task 目录加载 trace.json。"""
    trace_path = task_dir / "trace.json"
    if not trace_path.exists():
        return None
    return json.loads(trace_path.read_text(encoding="utf-8", errors="replace"))


def load_gold(gold_dir: Path, task_id: str) -> tuple[Optional[list[str]], Optional[list[list[str]]]]:
    """从 gold 目录加载对应 task 的标准答案 CSV。

    Returns:
        (columns, rows)，如果文件不存在则返回 (None, None)
    """
    gold_path = gold_dir / task_id / "gold.csv"
    if not gold_path.exists():
        return None, None

    with gold_path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            headers = next(reader)
        except StopIteration:
            return None, None
        rows = [row for row in reader]

    return headers, rows


def _normalize_value(val: str) -> str:
    """Normalize a value for comparison.

    Numeric values are rounded to 2 decimal places.
    Non-numeric values are kept as-is.
    """
    try:
        num = float(val)
        return str(round(num, 2))
    except (ValueError, TypeError):
        return val


def compute_column_signatures(headers: list[str], rows: list[list[str]]):
    """计算列签名（排序后的列值元组）和签名计数。

    与 evaluate.py 的官方评分规则一致。
    数值会先标准化到小数点后两位再比较。

    Returns:
        (signatures: dict[列名, 签名], signature_counts: dict[签名, 出现次数])
    """
    col_values = {col: [] for col in headers}
    for row in rows:
        for col_idx, col in enumerate(headers):
            raw_val = row[col_idx] if col_idx < len(row) else ""
            normalized_val = _normalize_value(raw_val)
            col_values[col].append(normalized_val)

    signatures = {}
    signature_counts = {}
    for col in headers:
        sig = tuple(sorted(col_values[col]))
        signatures[col] = sig
        signature_counts[sig] = signature_counts.get(sig, 0) + 1

    return signatures, signature_counts


def match_columns_by_content(
    gold_sigs: dict,
    gold_counts: dict,
    pred_sigs: dict,
    pred_counts: dict,
) -> tuple[int, int]:
    """基于列内容签名匹配 gold 和 prediction 的列（官方规则版本）。

    匹配逻辑：
    - 忽略列名，只比较列签名（排序后的值）
    - 支持重复列（相同签名需匹配相同次数）

    Returns:
        (matched_columns, extra_columns)
    """
    matched = 0
    extra = 0

    all_signatures = set(pred_sigs.values()) | set(gold_sigs.values())

    for sig in all_signatures:
        gold_count = gold_counts.get(sig, 0)
        pred_count = pred_counts.get(sig, 0)
        match_count = min(gold_count, pred_count)
        matched += match_count
        extra += max(0, pred_count - gold_count)

    return matched, extra


def compute_score(
    gold_headers: list[str],
    gold_rows: list[list[str]],
    pred_headers: list[str],
    pred_rows: list[list[str]],
    lambda_penalty: float = 0.1,
) -> dict:
    """计算单个 task 的评分。

    Returns:
        {
            "gold_columns": int,
            "predicted_columns": int,
            "matched_columns": int,
            "extra_columns": int,
            "recall": float,
            "penalty": float,
            "score": float,
        }
    """
    gold_sigs, gold_counts = compute_column_signatures(gold_headers, gold_rows)
    pred_sigs, pred_counts = compute_column_signatures(pred_headers, pred_rows)

    gold_columns = len(gold_sigs)
    predicted_columns = len(pred_sigs)

    if gold_columns == 0:
        return {
            "gold_columns": 0,
            "predicted_columns": predicted_columns,
            "matched_columns": 0,
            "extra_columns": predicted_columns,
            "recall": 0.0,
            "penalty": 0.0,
            "score": 0.0,
        }

    matched_columns, extra_columns = match_columns_by_content(
        gold_sigs, gold_counts, pred_sigs, pred_counts
    )

    recall = matched_columns / gold_columns
    penalty = lambda_penalty * (extra_columns / predicted_columns) if predicted_columns > 0 else 0.0
    score = max(0.0, recall - penalty)

    return {
        "gold_columns": gold_columns,
        "predicted_columns": predicted_columns,
        "matched_columns": matched_columns,
        "extra_columns": extra_columns,
        "recall": recall,
        "penalty": penalty,
        "score": score,
    }


def _pretty_bytes(n: int) -> str:
    """将字节数格式化为可读形式。"""
    if n < 1024:
        return f"{n} B"
    elif n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    else:
        return f"{n / 1024 / 1024:.1f} MB"


def _diff_list(gold: list[str], pred: list[str]) -> str:
    """列出 gold 和 pred 之间的列差异。"""
    gset = set(gold)
    pset = set(pred)
    missing = gset - pset
    extra = pset - gset
    parts = []
    if missing:
        parts.append(f"  missing: {', '.join(sorted(missing))}")
    if extra:
        parts.append(f"  extra:   {', '.join(sorted(extra))}")
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="评估单个 task 的预测结果（列内容签名匹配）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
示例:
  %(prog)s artifacts/runs/aaliyun_run_id_116/task_26
  %(prog)s artifacts/runs/aaliyun_run_id_116/task_26 --gold-dir demo_samples/output
  %(prog)s artifacts/runs/aaliyun_run_id_116/task_26 --lambda 0.2 --verbose
        """,
    )
    parser.add_argument("task_dir", type=str, help="task 目录路径（包含 prediction.csv 和 trace.json）")
    parser.add_argument(
        "--gold-dir",
        type=str,
        default="demo_samples/output",
        help="gold 标准答案根目录（默认: demo_samples/output），会查找 {gold_dir}/{task_id}/gold.csv",
    )
    parser.add_argument(
        "--lambda",
        type=float,
        dest="lambda_penalty",
        default=0.1,
        help="惩罚项权重 λ（默认: 0.1）",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="显示详细列对比信息",
    )

    args = parser.parse_args()

    task_dir = Path(args.task_dir)
    if not task_dir.is_dir():
        print(f"错误: task 目录不存在: {task_dir}")
        return 1

    task_id = task_dir.name

    # ── 加载 prediction ────────────────────────────────────────────────
    pred_headers, pred_rows = load_prediction(task_dir)
    if pred_headers is None:
        print(f"⚠  {task_dir / 'prediction.csv'} 不存在或为空")
        pred_headers = []
        pred_rows = []

    # ── 加载 trace ─────────────────────────────────────────────────────
    trace = load_trace(task_dir)
    if trace is not None:
        answer = trace.get("answer")
        failure_reason = trace.get("failure_reason")
        succeeded = trace.get("succeeded", False)
        steps = trace.get("steps", [])
        step_count = len(steps)
    else:
        answer = None
        failure_reason = None
        succeeded = False
        step_count = 0

    # ── 加载 gold ──────────────────────────────────────────────────────
    gold_dir = Path(args.gold_dir)
    gold_headers, gold_rows = load_gold(gold_dir, task_id)

    # ── 计算评分 ───────────────────────────────────────────────────────
    if gold_headers is not None and pred_headers:
        score_info = compute_score(
            gold_headers, gold_rows,
            pred_headers, pred_rows,
            args.lambda_penalty,
        )
    else:
        score_info = None

    # ── 输出 ───────────────────────────────────────────────────────────
    SEP = "=" * 72

    print()
    print(SEP)
    print(f"  单 Task 评估 — {task_id}")
    print(SEP)
    print()

    # trace 信息
    print(f"  trace.json:   {'✓ 存在' if trace is not None else '✗ 不存在'}")
    print(f"  执行步骤数:    {step_count}")
    print(f"  执行成功:      {'✓ 是' if succeeded else '✗ 否'}")
    if failure_reason:
        reason = failure_reason[:200]
        print(f"  失败原因:      {reason}")
    if answer is not None:
        ans_cols = answer.get("columns", [])
        ans_rows = answer.get("rows", [])
        print(f"  提交列:        {ans_cols}")
        print(f"  提交行数:      {len(ans_rows)}")
    print()

    # prediction 信息
    print(f"  prediction.csv: {'✓ 存在' if pred_headers else '✗ 不存在'}")
    if pred_headers:
        print(f"  预测列:        {pred_headers}")
        print(f"  预测行数:      {len(pred_rows)}")
    print()

    # gold 信息
    print(f"  gold.csv:       {'✓ 存在' if gold_headers else '✗ 不存在'}")
    if gold_headers is None:
        # 尝试给出建议路径
        suggested = gold_dir / task_id / "gold.csv"
        print(f"  期望路径:      {suggested}")
        print(f"  提示: 使用 --gold-dir 指定正确的 gold 目录")
    else:
        print(f"  gold 列:        {gold_headers}")
        print(f"  gold 行数:      {len(gold_rows)}")
    print()

    # 评分结果
    if score_info is not None:
        print(SEP)
        print(f"  评分结果 (λ={args.lambda_penalty})")
        print(SEP)
        print(f"    Gold 列数:      {score_info['gold_columns']}")
        print(f"    预测列数:      {score_info['predicted_columns']}")
        print(f"    匹配列数:      {score_info['matched_columns']}")
        print(f"    多余列数:      {score_info['extra_columns']}")
        print(f"    Recall:         {score_info['recall']:.4f}")
        print(f"    Penalty:        {score_info['penalty']:.4f}")
        print(f"    Score:          {score_info['score']:.4f}")
        print()

        if args.verbose and gold_headers and pred_headers:
            diff = _diff_list(gold_headers, pred_headers)
            if diff:
                print(f"  列对比:")
                print(diff)
                print()
    elif gold_headers is None and pred_headers:
        print("  ⚠ 缺少 gold.csv，无法计算评分")
    elif gold_headers is not None and not pred_headers:
        print("  ⚠ 缺少 prediction.csv，得分为 0")
    else:
        print("  ⚠ 同时缺少 gold.csv 和 prediction.csv")

    print(SEP)
    print(f"  评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(SEP)
    print()

    return 0


if __name__ == "__main__":
    exit(main())