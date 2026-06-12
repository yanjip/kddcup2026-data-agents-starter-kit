#!/usr/bin/env python3
"""
评分脚本：对比预测结果与标准答案，计算 KDD Cup 2026 DataAgent-Bench 的评分

评分规则：
- Recall = Matched Columns / Gold Columns
- Score = Recall - λ · (Extra Columns / Predicted Columns)
- 最终分数下限为 0
"""

import os
import json
import csv
import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional
from dataclasses import dataclass


@dataclass
class TaskScore:
    """单个任务的评分结果"""
    task_id: str
    gold_columns: int
    predicted_columns: int
    matched_columns: int
    extra_columns: int
    recall: float
    penalty: float
    score: float
    succeeded: bool
    failure_reason: Optional[str] = None


def load_csv_columns(filepath: str) -> set:
    """加载 CSV 文件的列名（表头）"""
    if not os.path.exists(filepath):
        return set()
    
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        try:
            headers = next(reader)
            return set(headers)
        except StopIteration:
            return set()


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


def compute_column_signatures(filepath: str) -> dict:
    """
    计算 CSV 文件的列签名（官方规则版本）
    
    列签名 = 该列所有值的排序后的元组（忽略行顺序）
    数值会先标准化到小数点后两位再比较
    返回: {列名: 列签名} 和 列签名计数（支持重复列）
    """
    if not os.path.exists(filepath):
        return {}, {}
    
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        
        # 收集每列的所有值（数值标准化到2位小数）
        column_values = {col: [] for col in headers}
        for row in reader:
            for col in headers:
                raw_val = row.get(col, '')
                normalized_val = _normalize_value(raw_val)
                column_values[col].append(normalized_val)
        
        # 计算列签名：排序后的值元组
        signatures = {}
        signature_counts = {}
        for col in headers:
            # 排序所有值，转换为元组作为签名
            sorted_values = tuple(sorted(column_values[col]))
            signatures[col] = sorted_values
            signature_counts[sorted_values] = signature_counts.get(sorted_values, 0) + 1
        
        return signatures, signature_counts


def match_columns_by_content(
    gold_sigs: dict, 
    gold_counts: dict,
    pred_sigs: dict,
    pred_counts: dict
) -> tuple:
    """
    基于列内容签名匹配 gold 和 prediction 的列（官方规则版本）
    
    匹配逻辑：
    - 忽略列名，只比较列签名（排序后的值）
    - 支持重复列（相同签名需匹配相同次数）
    - 按签名出现次数进行匹配
    
    返回: (matched_columns, extra_columns)
    - matched_columns: 成功匹配的列数
    - extra_columns: prediction 中未匹配的列数
    """
    # 计算每个签名可以匹配的次数
    matched = 0
    extra = 0
    
    # 统计 prediction 中每个签名需要匹配的次数
    pred_signature_list = list(pred_sigs.values())
    gold_signature_list = list(gold_sigs.values())
    
    # 使用贪心匹配：对于每个唯一的签名，计算匹配次数
    all_signatures = set(pred_signature_list) | set(gold_signature_list)
    
    for sig in all_signatures:
        gold_count = gold_counts.get(sig, 0)
        pred_count = pred_counts.get(sig, 0)
        
        # 匹配次数 = min(gold中出现次数, pred中出现次数)
        match_count = min(gold_count, pred_count)
        matched += match_count
        
        # 多余的列
        extra += max(0, pred_count - gold_count)
    
    return matched, extra


def calculate_task_score(
    gold_path: str,
    prediction_path: str,
    lambda_penalty: float = 0.1
) -> Optional[TaskScore]:
    """
    计算单个任务的评分（官方规则版本）
    
    Args:
        gold_path: 标准答案 CSV 路径
        prediction_path: 预测结果 CSV 路径
        lambda_penalty: 惩罚项权重 λ
    
    Returns:
        TaskScore 对象，如果无法计算则返回 None
    """
    # 加载列签名和计数
    gold_sigs, gold_counts = compute_column_signatures(gold_path)
    pred_sigs, pred_counts = compute_column_signatures(prediction_path)
    
    if not gold_sigs:
        return None
    
    gold_columns = len(gold_sigs)
    predicted_columns = len(pred_sigs)
    
    if predicted_columns == 0:
        # 没有预测结果
        return TaskScore(
            task_id="",
            gold_columns=gold_columns,
            predicted_columns=0,
            matched_columns=0,
            extra_columns=0,
            recall=0.0,
            penalty=0.0,
            score=0.0,
            succeeded=False,
            failure_reason="No prediction file"
        )
    
    # 基于内容签名匹配列
    matched_columns, extra_columns = match_columns_by_content(
        gold_sigs, gold_counts, pred_sigs, pred_counts
    )
    
    # 计算 Recall
    recall = matched_columns / gold_columns if gold_columns > 0 else 0.0
    
    # 计算惩罚项
    penalty = lambda_penalty * (extra_columns / predicted_columns) if predicted_columns > 0 else 0.0
    
    # 计算最终分数
    score = max(0.0, recall - penalty)
    
    return TaskScore(
        task_id="",
        gold_columns=gold_columns,
        predicted_columns=predicted_columns,
        matched_columns=matched_columns,
        extra_columns=extra_columns,
        recall=recall,
        penalty=penalty,
        score=score,
        succeeded=True
    )


def _discover_tasks(gold_dir: str, prediction_dir: str) -> list[dict]:
    """自动发现 prediction 目录中的所有 task。

    扫描 prediction_dir 中的所有 task 子目录，
    然后去 gold_dir 中查找对应的 gold.csv。

    Returns:
        [{"task_id": str, "gold_path": str | None, "prediction_path": str | None}, ...]
    """
    pred_p = Path(prediction_dir)
    gold_p = Path(gold_dir)

    if not pred_p.exists():
        return []

    # 扫描所有 task 子目录
    task_ids = [d.name for d in pred_p.iterdir() if d.is_dir()]

    def _sort_key(x: str) -> tuple:
        parts = x.split('_')
        num = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        return (parts[0], num)

    tasks = []
    for task_id in sorted(task_ids, key=_sort_key):
        gold_path = str(gold_p / task_id / 'gold.csv')
        pred_path = pred_p / task_id / 'prediction.csv'
        tasks.append({
            'task_id': task_id,
            'gold_path': gold_path if os.path.exists(gold_path) else None,
            'prediction_path': str(pred_path) if pred_path.exists() else None,
        })

    return tasks


def evaluate_run(
    gold_dir: str,
    prediction_dir: str,
    summary_path: Optional[str] = None,
    lambda_penalty: float = 0.1
) -> dict:
    """
    评估整个运行结果。

    如果提供了 summary_path 且文件存在，则按 summary.json 中的任务列表评估；
    否则自动扫描 gold_dir 和 prediction_dir 中的 task 子目录。

    Args:
        gold_dir: 标准答案目录（如 public/output）
        prediction_dir: 预测结果目录（如 artifacts/runs/example_run_id）
        summary_path: summary.json 路径（可选）
        lambda_penalty: 惩罚项权重 λ

    Returns:
        包含所有任务评分的字典
    """
    # 尝试使用 summary.json，如果不可用则自动发现
    summary = None
    if summary_path and os.path.exists(summary_path):
        with open(summary_path, 'r', encoding='utf-8') as f:
            summary = json.load(f)

    results = []
    total_score = 0.0
    scored_tasks = 0
    succeeded_count = 0

    if summary is not None:
        # 使用 summary.json 中的任务列表
        for task_info in summary.get('tasks', []):
            task_id = task_info['task_id']
            succeeded = task_info['succeeded']
            failure_reason = task_info.get('failure_reason')

            gold_path = os.path.join(gold_dir, task_id, 'gold.csv')
            prediction_path = task_info.get('prediction_csv_path')

            if not succeeded or not prediction_path:
                gold_sigs, _ = compute_column_signatures(gold_path)
                gold_columns = len(gold_sigs)

                task_score = TaskScore(
                    task_id=task_id,
                    gold_columns=gold_columns,
                    predicted_columns=0,
                    matched_columns=0,
                    extra_columns=0,
                    recall=0.0,
                    penalty=0.0,
                    score=0.0,
                    succeeded=False,
                    failure_reason=failure_reason or "No prediction"
                )
            else:
                task_score = calculate_task_score(gold_path, prediction_path, lambda_penalty)
                if task_score is None:
                    continue
                task_score.task_id = task_id

            results.append(task_score)
            total_score += task_score.score
            scored_tasks += 1
            if task_score.succeeded:
                succeeded_count += 1

        task_count = summary.get('task_count', len(results))
        run_id = summary.get('run_id', Path(prediction_dir).name)
    else:
        # 自动发现模式：扫描目录
        tasks = _discover_tasks(gold_dir, prediction_dir)

        for task_info in tasks:
            task_id = task_info['task_id']
            gold_path = task_info['gold_path']
            prediction_path = task_info['prediction_path']

            if not gold_path:
                # 没有 gold 文件，跳过该 task
                continue
            elif not prediction_path:
                # 没有预测结果，得分为 0
                gold_sigs, _ = compute_column_signatures(gold_path)
                gold_columns = len(gold_sigs)

                task_score = TaskScore(
                    task_id=task_id,
                    gold_columns=gold_columns,
                    predicted_columns=0,
                    matched_columns=0,
                    extra_columns=0,
                    recall=0.0,
                    penalty=0.0,
                    score=0.0,
                    succeeded=False,
                    failure_reason="No prediction.csv"
                )
            else:
                task_score = calculate_task_score(gold_path, prediction_path, lambda_penalty)
                if task_score is None:
                    continue
                task_score.task_id = task_id

            results.append(task_score)
            total_score += task_score.score
            scored_tasks += 1
            if task_score.succeeded:
                succeeded_count += 1

        task_count = len(tasks)
        run_id = Path(prediction_dir).name

    average_score = total_score / scored_tasks if scored_tasks > 0 else 0.0

    return {
        'run_id': run_id,
        'task_count': task_count,
        'succeeded_task_count': succeeded_count,
        'scored_tasks': scored_tasks,
        'total_score': total_score,
        'average_score': average_score,
        'lambda_penalty': lambda_penalty,
        'task_scores': results
    }


def print_results(results: dict):
    """打印评分结果"""
    print(get_results_text(results))

def save_results_txt(results: dict, output_path: str):
    """保存评分结果到TXT文件"""
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(get_results_text(results))
    print(f"\n评分结果已保存到: {output_path}")

def get_results_text(results: dict) -> str:
    """生成评分结果的文本格式"""
    text = []
    text.append("=" * 80)
    text.append(f"评分结果 - Run ID: {results['run_id']}")
    text.append("=" * 80)
    text.append(f"\n总体统计:")
    text.append(f"  - 总任务数: {results['task_count']}")
    text.append(f"  - 成功任务数: {results['succeeded_task_count']}")
    text.append(f"  - 已评分任务数: {results['scored_tasks']}")
    text.append(f"  - 惩罚项权重 λ: {results['lambda_penalty']}")
    text.append(f"  - 总分: {results['total_score']:.4f}")
    text.append(f"  - 平均分: {results['average_score']:.4f}")
    
    text.append(f"\n{'=' * 80}")
    text.append("各任务详细评分:")
    text.append(f"{'=' * 80}")
    text.append(f"{'Task ID':<15} {'Gold':>6} {'Pred':>6} {'Match':>6} {'Extra':>6} {'Recall':>8} {'Penalty':>8} {'Score':>8} {'Status':<20}")
    text.append("-" * 100)
    
    for task in results['task_scores']:
        status = "✓" if task.succeeded else f"✗ ({task.failure_reason[:15]}...)" if task.failure_reason else "✗"
        text.append(f"{task.task_id:<15} {task.gold_columns:>6} {task.predicted_columns:>6} "
                    f"{task.matched_columns:>6} {task.extra_columns:>6} "
                    f"{task.recall:>8.4f} {task.penalty:>8.4f} {task.score:>8.4f} {status:<20}")
    
    text.append("=" * 100)
    text.append(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return '\n'.join(text)


def save_results(results: dict, output_path: str):
    """保存评分结果到 JSON 文件"""
    # 将 TaskScore 对象转换为字典
    results_dict = {
        'run_id': results['run_id'],
        'task_count': results['task_count'],
        'succeeded_task_count': results['succeeded_task_count'],
        'scored_tasks': results['scored_tasks'],
        'total_score': results['total_score'],
        'average_score': results['average_score'],
        'lambda_penalty': results['lambda_penalty'],
        'task_scores': [
            {
                'task_id': t.task_id,
                'gold_columns': t.gold_columns,
                'predicted_columns': t.predicted_columns,
                'matched_columns': t.matched_columns,
                'extra_columns': t.extra_columns,
                'recall': t.recall,
                'penalty': t.penalty,
                'score': t.score,
                'succeeded': t.succeeded,
                'failure_reason': t.failure_reason
            }
            for t in results['task_scores']
        ]
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results_dict, f, indent=2, ensure_ascii=False)
    
    print(f"\n评分结果已保存到: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='KDD Cup 2026 DataAgent-Bench 评分脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python evaluate.py --gold-dir public/output --prediction-dir artifacts/runs/example_run_id
  python evaluate.py --gold-dir public/output --prediction-dir artifacts/runs/example_run_id --lambda 0.2
  uv run python evaluate.py --gold-dir demo_samples/output --prediction-dir artifacts/runs/aliyun_run_id_14
        """
    )
    
    parser.add_argument(
        '--gold-dir',
        type=str,
        default='public/output',
        help='标准答案目录路径 (默认: public/output)'
    )
    
    parser.add_argument(
        '--prediction-dir',
        type=str,
        default='artifacts/runs/example_run_id',
        help='预测结果目录路径 (默认: artifacts/runs/example_run_id)'
    )
    
    parser.add_argument(
        '--lambda',
        type=float,
        dest='lambda_penalty',
        default=0.1,
        help='惩罚项权重 λ (默认: 0.1)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default="score",
        help='输出结果保存路径 (JSON 格式)'
    )
    
    args = parser.parse_args()
    
    # 检查路径
    gold_dir = Path(args.gold_dir)
    prediction_dir = Path(args.prediction_dir)
    summary_path = prediction_dir / 'summary.json'
    
    if not gold_dir.exists():
        print(f"错误: 标准答案目录不存在: {gold_dir}")
        return 1
    
    if not prediction_dir.exists():
        print(f"错误: 预测结果目录不存在: {prediction_dir}")
        return 1
    
    # summary.json 是可选的，存在则使用，不存在则自动扫描目录
    summary_path_str = str(summary_path) if summary_path.exists() else None
    
    # 执行评分
    results = evaluate_run(
        str(gold_dir),
        str(prediction_dir),
        summary_path_str,
        args.lambda_penalty
    )
    
    # 打印结果
    print_results(results)
    
    # 保存结果
    if args.output:
        # 如果output是目录，则使用run_id作为文件名
        output_path = Path(args.output)
        if output_path.is_dir():
            run_id = results['run_id']
            output_file = output_path / f"{run_id}_results.json"
            save_results(results, str(output_file))
            # 保存txt格式结果
            txt_output_file = output_path / f"{run_id}_results.txt"
            save_results_txt(results, str(txt_output_file))
        else:
            save_results(results, args.output)
            # 保存txt格式结果
            txt_output_path = Path(args.output).with_suffix('.txt')
            save_results_txt(results, str(txt_output_path))
    
    return 0


if __name__ == '__main__':
    exit(main())