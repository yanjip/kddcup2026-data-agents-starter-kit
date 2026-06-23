"""LLM-based judgment functions for replacing hardcoded classification rules.

All functions in this module are async and require a ModelAdapter instance.
They provide generic, language-agnostic judgment that works across datasets
and domains without hardcoded dictionaries / keyword lists.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from data_agent_baseline.agents.model import ModelAdapter, ModelMessage

logger = logging.getLogger(__name__)

_INTENT_CLASSIFICATION_PROMPT = """You are a data-analysis question classifier. Given a user's question, classify its intent into exactly ONE of the following categories:

- grouped_aggregation: The question asks to group data by categories and compute counts/sums/averages (e.g. "count by region", "distribution by category", "how many per year", "按类别统计", "各地区的数量")
- extreme_selection: The question asks for the maximum/minimum/highest/lowest/top/best/worst entity or value (e.g. "which has the highest value", "top 5", "最大值", "最低")
- scalar_count: The question asks for a single aggregate count or number, not a table of records (e.g. "how many records", "number of items", "total count", "共有多少条", "总数是多少")
- unique_entities: The question asks for which unique entities meet certain criteria (e.g. "which funds qualify", "哪些公司满足条件", "找出符合条件的")
- general: None of the above — the question asks for raw data records or a simple table

Reply with exactly one word from: grouped_aggregation, extreme_selection, scalar_count, unique_entities, general
"""

_COLUMN_RELEVANCE_PROMPT = """You are a data-analysis assistant. Given a user question and a list of columns from a data table, determine which columns are relevant to answering the question.

Consider:
- Columns explicitly mentioned in the question (e.g. "province", "year", "GDP")
- Columns needed for filtering or grouping
- Columns that are the main subject of the question

Exclude:
- Internal identifier columns (id, code, 编号) unless the question explicitly asks about them
- Context-only columns (province, date, region) if the question doesn't mention them

Return a JSON array of column names that should be kept. Example: ["column1", "column3"]
"""

_COLUMN_MENTION_PROMPT = """You are a classifier. Given a user question and a column name, determine if the question semantically mentions or refers to that column concept.

For example:
- Question: "Which province has the highest GDP?" → column "province" → YES
- Question: "2023年的数据" → column "year" → YES
- Question: "List all records" → column "province" → NO (not specifically mentioned)
- Question: "各省份的GDP" → column "省份" (province) → YES

Reply with exactly one word: YES or NO
"""

_AGGREGATION_WARNING_PROMPT = """You are a SQL query analyzer. Given a user question and a SQL query, determine if the SQL query performs an implicit aggregation (SUM, AVG, COUNT) that changes the metric grain without being authorized by the question.

The question should explicitly request aggregation for it to be authorized. If the question asks for "records" or "details" or "list" but the SQL uses SUM/AVG/COUNT, that is unauthorized.

Reply with exactly one word: WARNING or OK

If WARNING, also provide a brief explanation after a pipe character, e.g. "WARNING|Question asks for records but SQL uses aggregation"
"""


async def classify_question_intent(
    question: str,
    model_adapter: ModelAdapter | None,
    context_dir: Path | None = None,
) -> str:
    """Classify question intent using LLM.

    Returns one of: grouped_aggregation, extreme_selection, scalar_count, unique_entities, general
    Falls back to heuristic keyword matching when no model adapter is available.
    """
    if model_adapter is None:
        return _fallback_classify_intent(question)

    try:
        messages = [
            ModelMessage(role="system", content=_INTENT_CLASSIFICATION_PROMPT),
            ModelMessage(role="user", content=f"Question: {question}"),
        ]
        response = await model_adapter.complete(messages, context_dir)
        response = response.strip().lower().rstrip(".")
        valid_categories = {
            "grouped_aggregation", "extreme_selection", "scalar_count",
            "unique_entities", "general",
        }
        for category in valid_categories:
            if category in response:
                return category
        logger.warning(f"LLM intent classification returned unexpected value: {response}, falling back")
        return _fallback_classify_intent(question)
    except Exception as e:
        logger.warning(f"LLM intent classification failed: {e}, falling back to heuristic")
        return _fallback_classify_intent(question)


async def judge_column_relevance(
    question: str,
    columns: list[str],
    model_adapter: ModelAdapter | None,
    context_dir: Path | None = None,
) -> list[str]:
    """Determine which columns are relevant to the question using LLM.

    Returns a subset of columns that are semantically relevant.
    Falls back to heuristic (keep columns mentioned in question) when no model is available.
    """
    if not columns:
        return columns

    if model_adapter is None:
        return _fallback_relevant_columns(question, columns)

    try:
        messages = [
            ModelMessage(role="system", content=_COLUMN_RELEVANCE_PROMPT),
            ModelMessage(
                role="user",
                content=f"Question: {question}\nColumns: {json.dumps(columns)}",
            ),
        ]
        response = await model_adapter.complete(messages, context_dir)
        try:
            result = json.loads(response)
            if isinstance(result, list):
                # Filter to only valid columns from the original list
                column_set = set(columns)
                return [col for col in result if col in column_set] or columns
        except json.JSONDecodeError:
            # Try to parse array from text response
            import re as re_m
            match = re_m.search(r'\[.*?\]', response, re_m.DOTALL)
            if match:
                try:
                    result = json.loads(match.group(0))
                    if isinstance(result, list):
                        column_set = set(columns)
                        return [col for col in result if col in column_set] or columns
                except json.JSONDecodeError:
                    pass
        return columns
    except Exception as e:
        logger.warning(f"LLM column relevance judgment failed: {e}, falling back")
        return _fallback_relevant_columns(question, columns)


async def judge_question_mentions_column(
    question: str,
    column: str,
    model_adapter: ModelAdapter | None,
    context_dir: Path | None = None,
) -> bool:
    """Determine if the question semantically mentions a column using LLM.

    Falls back to substring matching when no model adapter is available.
    """
    if model_adapter is None:
        return _fallback_mentions_column(question, column)

    try:
        messages = [
            ModelMessage(role="system", content=_COLUMN_MENTION_PROMPT),
            ModelMessage(
                role="user",
                content=f"Question: {question}\nColumn name: {column}",
            ),
        ]
        response = await model_adapter.complete(messages, context_dir)
        return response.strip().upper().startswith("YES")
    except Exception as e:
        logger.warning(f"LLM column mention judgment failed: {e}, falling back")
        return _fallback_mentions_column(question, column)


async def judge_unsupported_aggregation(
    question: str,
    sql: str,
    model_adapter: ModelAdapter | None,
    context_dir: Path | None = None,
) -> str | None:
    """Judge if SQL performs implicit aggregation not authorized by the question.

    Returns a warning string or None.
    Falls back to heuristic regex matching when no model adapter is available.
    """
    if model_adapter is None:
        return _fallback_aggregation_warning(question, sql)

    # Fast path: no aggregation functions in SQL
    if not _has_aggregation_functions(sql):
        return None

    try:
        messages = [
            ModelMessage(role="system", content=_AGGREGATION_WARNING_PROMPT),
            ModelMessage(
                role="user",
                content=f"Question: {question}\nSQL: {sql}",
            ),
        ]
        response = await model_adapter.complete(messages, context_dir)
        response = response.strip().upper()
        if response.startswith("WARNING"):
            parts = response.split("|", 1)
            detail = parts[1].strip() if len(parts) > 1 else "SQL aggregation may not match question intent"
            return f"LLM judgment: {detail}"
        return None
    except Exception as e:
        logger.warning(f"LLM aggregation judgment failed: {e}, falling back")
        return _fallback_aggregation_warning(question, sql)


# ---------------------------------------------------------------------------
# Fallback heuristic functions (used when no model adapter is available)
# ---------------------------------------------------------------------------


def _fallback_classify_intent(question: str) -> str:
    """Heuristic keyword-based intent classification fallback."""
    q = question.lower()

    # scalar_count markers
    scalar_patterns = [
        "how many", "number of", "count of", "what is the count", "total number of",
        "共有多少", "总共有多少", "一共有多少", "多少条", "多少个", "多少位",
        "数量是", "个数是", "总数是", "记录数",
    ]
    if any(p in q for p in scalar_patterns):
        if not any(gp in q for gp in ["each", " per ", "按", "各", "每", "by "]):
            return "scalar_count"

    # grouped_aggregation markers
    if any(marker in q for marker in ["分布", "分布情况", "group by", "grouped by", "breakdown", "count by", "tally", "summarize by", "aggregate by"]):
        return "grouped_aggregation"

    grouping = ["按", "各", "每", "类别", "类型", "category", "categories", "each", " per "]
    aggregation = ["计数", "统计", "数量", "个数", "数目", "多少", "求和", "平均", "count", "how many", "number of", "sum", "average"]
    if any(g in q for g in grouping) and any(a in q for a in aggregation):
        return "grouped_aggregation"

    # extreme_selection markers
    if any(regex in q for regex in ["maximum", "minimum", "highest", "lowest", "largest", "smallest", "biggest", "greatest", "least", "max", "min", "最大", "最小", "最高", "最低", "最多", "最少", "峰值"]):
        return "extreme_selection"

    # unique_entities markers
    selection = ["which", "who", "qualify", "qualifying", "哪些", "哪一些", "谁", "符合", "满足", "达标"]
    if any(s in q for s in selection):
        return "unique_entities"

    return "general"


def _fallback_relevant_columns(question: str, columns: list[str]) -> list[str]:
    """Heuristic: keep columns whose name appears in the question text."""
    qn = _normalize_text(question)
    relevant = []
    for col in columns:
        cn = _normalize_text(col)
        if cn and cn in qn:
            relevant.append(col)
    return relevant if relevant else columns


def _fallback_mentions_column(question: str, column: str) -> bool:
    """Heuristic: check if column name or its normalized form appears in question."""
    qn = _normalize_text(question)
    cn = _normalize_text(column)
    if cn and cn in qn:
        return True
    # Also check if column appears as-is
    return column.lower() in question.lower()


def _fallback_aggregation_warning(question: str, sql: str) -> str | None:
    """Heuristic: warn when SQL aggregates but question doesn't ask for it."""
    import re as re_m
    if not re_m.search(r"\b(?:sum|avg|count)\s*\(", sql, flags=re_m.IGNORECASE):
        return None
    # Check if question explicitly asks for aggregation
    q = question.lower()
    if any(p in q for p in ["sum", "total", "average", "count", "how many", "number of", "求和", "平均", "总计", "统计"]):
        return None
    return (
        "SQL query contains aggregation (SUM/AVG/COUNT) but the question does not "
        "explicitly request aggregated results. Verify the aggregation is intentional."
    )


def _has_aggregation_functions(sql: str) -> bool:
    import re as re_m
    return bool(re_m.search(r"\b(?:sum|avg|count)\s*\(", sql, flags=re_m.IGNORECASE))


def _normalize_text(text: str) -> str:
    import re as re_m
    return re_m.sub(r"[\s_\-()（）\[\]【】/\\:：，,。.；;]+", "", text).lower()