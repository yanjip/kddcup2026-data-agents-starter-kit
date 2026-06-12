from __future__ import annotations

import json
import logging
from typing import Any

from data_agent_baseline.agents.model import ModelMessage, estimate_tokens
from data_agent_baseline.agents.prompt import build_observation_prompt

logger = logging.getLogger(__name__)

CONTEXT_COMPRESS_TRIGGER_TOKENS = 180_000
CONTEXT_COMPRESS_HARD_TRIGGER_TOKENS = 220_000
CONTEXT_COMPRESS_TARGET_TOKENS = 130_000
RECENT_STEPS_TO_KEEP = 6
HARD_RECENT_STEPS_TO_KEEP = 4

MAX_THOUGHT_CHARS = 1_500
MAX_ACTION_INPUT_CHARS = 5_000
MAX_OBSERVATION_VALUE_CHARS = 8_000
LARGE_OBSERVATION_TOKENS = 30_000
MAX_ROWS_TO_KEEP = 20
MAX_ENTRIES_TO_KEEP = 60


def build_messages_with_compressed_steps(
    base_messages: list[ModelMessage],
    steps: list[Any],
    *,
    trigger_tokens: int = CONTEXT_COMPRESS_TRIGGER_TOKENS,
    hard_trigger_tokens: int = CONTEXT_COMPRESS_HARD_TRIGGER_TOKENS,
    target_tokens: int = CONTEXT_COMPRESS_TARGET_TOKENS,
) -> list[ModelMessage]:
    full_messages = _append_full_step_messages(
        base_messages,
        steps,
        compress_large_observations=True,
    )
    total_tokens = _message_tokens(full_messages)
    if total_tokens <= trigger_tokens:
        return full_messages

    desired_recent_count = (
        HARD_RECENT_STEPS_TO_KEEP if total_tokens >= hard_trigger_tokens else RECENT_STEPS_TO_KEEP
    )
    recent_count = min(len(steps), desired_recent_count)
    old_steps = steps[:-recent_count]
    recent_steps = steps[-recent_count:]

    compact_content = _build_compact_history(old_steps, recent_count)
    compact_message = ModelMessage(role="user", content=compact_content)
    compact_messages = [*base_messages, compact_message]
    compact_messages = _append_full_step_messages(
        compact_messages,
        recent_steps,
        compress_large_observations=True,
    )

    compact_tokens = _message_tokens(compact_messages)
    if compact_tokens > target_tokens:
        non_summary_tokens = _message_tokens(
            [
                *base_messages,
                *_steps_to_messages(recent_steps, compress_large_observations=True),
            ]
        )
        summary_budget = max(4_000, target_tokens - non_summary_tokens)
        compact_message = ModelMessage(
            role="user",
            content=_truncate_middle_by_tokens(compact_content, summary_budget),
        )
        compact_messages = [*base_messages, compact_message]
        compact_messages = _append_full_step_messages(
            compact_messages,
            recent_steps,
            compress_large_observations=True,
        )
        compact_tokens = _message_tokens(compact_messages)

    logger.warning(
        "Compressed context history from %.0f to %.0f estimated tokens "
        "(compressed %d old steps, kept %d recent steps).",
        total_tokens,
        compact_tokens,
        len(old_steps),
        len(recent_steps),
    )
    return compact_messages


def _append_full_step_messages(
    messages: list[ModelMessage],
    steps: list[Any],
    *,
    compress_large_observations: bool = False,
) -> list[ModelMessage]:
    result = list(messages)
    result.extend(
        _steps_to_messages(steps, compress_large_observations=compress_large_observations)
    )
    return result


def _steps_to_messages(
    steps: list[Any],
    *,
    compress_large_observations: bool = False,
) -> list[ModelMessage]:
    messages: list[ModelMessage] = []
    for step in steps:
        raw_response = _clip_text(str(step.raw_response), MAX_ACTION_INPUT_CHARS)
        messages.append(ModelMessage(role="assistant", content=raw_response))
        observation = step.observation
        if compress_large_observations and _should_compress_observation(observation):
            observation = _compress_observation(observation)
        observation_prompt = build_observation_prompt(observation)
        messages.append(ModelMessage(role="user", content=observation_prompt))
    return messages


def _message_tokens(messages: list[ModelMessage]) -> float:
    return sum(estimate_tokens(message.content) for message in messages)


def _build_compact_history(steps: list[Any], recent_count: int) -> str:
    first_step = steps[0].step_index if steps else None
    last_step = steps[-1].step_index if steps else None
    payload = {
        "purpose": (
            "Compressed prior context. Treat this as authoritative state; "
            "the latest steps remain verbatim after this block."
        ),
        "threshold_policy": {
            "trigger_tokens": CONTEXT_COMPRESS_TRIGGER_TOKENS,
            "hard_trigger_tokens": CONTEXT_COMPRESS_HARD_TRIGGER_TOKENS,
            "target_tokens": CONTEXT_COMPRESS_TARGET_TOKENS,
            "recent_steps_kept_verbatim": recent_count,
        },
        "compressed_step_range": [first_step, last_step],
        "step_count": len(steps),
        "ledger": [_summarize_step(step) for step in steps],
        "rules": [
            (
                "Preserve exact paths, field names, filters, joins, numbers, "
                "and final rows from this ledger."
            ),
            "Do not repeat failed attempts listed here.",
            "Use the verbatim recent steps below for the current working state.",
        ],
    }
    return "## Compressed Prior Context\n" + _json_dumps(payload)


def _summarize_step(step: Any) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "step_index": step.step_index,
        "action": step.action,
        "ok": step.ok,
    }
    subagent_name = getattr(step, "subagent_name", None)
    if subagent_name:
        summary["subagent_name"] = subagent_name

    thought = _clip_text(str(step.thought or ""), MAX_THOUGHT_CHARS)
    if thought:
        summary["thought"] = thought

    if step.action_input:
        summary["action_input"] = _summarize_value(step.action_input, MAX_ACTION_INPUT_CHARS)

    summary["observation"] = _summarize_observation(step.observation)
    return summary


def _summarize_observation(observation: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key in ("ok", "tool", "status", "message", "error"):
        if key in observation:
            summary[key] = _summarize_value(observation[key], MAX_OBSERVATION_VALUE_CHARS)

    content = observation.get("content")
    if isinstance(content, dict):
        summary["content"] = _summarize_tool_content(content)
    elif content is not None:
        summary["content"] = _summarize_value(content, MAX_OBSERVATION_VALUE_CHARS)

    for key in ("subagent_count", "successful_count", "subagent_summary", "results"):
        if key in observation:
            summary[key] = _summarize_value(observation[key], MAX_OBSERVATION_VALUE_CHARS)

    return summary


def _should_compress_observation(observation: dict[str, Any]) -> bool:
    content = observation.get("content")
    if isinstance(content, dict):
        rows = content.get("rows")
        entries = content.get("entries")
        if isinstance(rows, list) and len(rows) > MAX_ROWS_TO_KEEP:
            return True
        if isinstance(entries, list) and len(entries) > MAX_ENTRIES_TO_KEEP:
            return True
        for key in ("preview", "output", "stderr", "traceback", "error", "create_sql"):
            value = content.get(key)
            if isinstance(value, str) and len(value) > MAX_OBSERVATION_VALUE_CHARS:
                return True
    elif isinstance(content, str) and len(content) > MAX_OBSERVATION_VALUE_CHARS:
        return True
    return estimate_tokens(build_observation_prompt(observation)) > LARGE_OBSERVATION_TOKENS


def _compress_observation(observation: dict[str, Any]) -> dict[str, Any]:
    content = observation.get("content")
    if isinstance(content, dict):
        compressed_content = _summarize_tool_content(content)
    else:
        compressed_content = _summarize_value(content, MAX_OBSERVATION_VALUE_CHARS)
    return {
        "ok": observation.get("ok"),
        "tool": observation.get("tool"),
        "content": compressed_content,
        "compression_note": (
            "Large observation compressed for context budget. "
            "Use exact rows and values shown here; rerun the tool if more detail is needed."
        ),
    }


def _summarize_tool_content(content: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key, value in content.items():
        if key == "rows" and isinstance(value, list):
            summary[key] = _summarize_rows(value)
        elif key == "entries" and isinstance(value, list):
            summary[key] = _summarize_entries(value)
        elif key in {"preview", "output", "stderr", "traceback", "error", "create_sql"}:
            summary[key] = _clip_text(str(value), MAX_OBSERVATION_VALUE_CHARS)
        else:
            summary[key] = _summarize_value(value, MAX_OBSERVATION_VALUE_CHARS)
    return summary


def _summarize_rows(rows: list[Any]) -> dict[str, Any]:
    if len(rows) <= MAX_ROWS_TO_KEEP:
        return {"row_count": len(rows), "rows": rows}
    head_count = MAX_ROWS_TO_KEEP // 2
    tail_count = MAX_ROWS_TO_KEEP - head_count
    return {
        "row_count": len(rows),
        "head_rows": rows[:head_count],
        "tail_rows": rows[-tail_count:],
        "omitted_rows": len(rows) - MAX_ROWS_TO_KEEP,
    }


def _summarize_entries(entries: list[Any]) -> dict[str, Any]:
    if len(entries) <= MAX_ENTRIES_TO_KEEP:
        return {"entry_count": len(entries), "entries": entries}
    return {
        "entry_count": len(entries),
        "entries": entries[:MAX_ENTRIES_TO_KEEP],
        "omitted_entries": len(entries) - MAX_ENTRIES_TO_KEEP,
    }


def _summarize_value(value: Any, max_chars: int) -> Any:
    if isinstance(value, str):
        return _clip_text(value, max_chars)
    if isinstance(value, dict):
        return {str(key): _summarize_value(item, max_chars) for key, item in value.items()}
    if isinstance(value, list):
        summarized = [_summarize_value(item, max_chars) for item in value[:MAX_ROWS_TO_KEEP]]
        if len(value) > MAX_ROWS_TO_KEEP:
            summarized.append({"omitted_items": len(value) - MAX_ROWS_TO_KEEP})
        return summarized
    return value


def _clip_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head_chars = max_chars // 2
    tail_chars = max_chars - head_chars
    return (
        text[:head_chars]
        + f"\n... [omitted {len(text) - max_chars} chars] ...\n"
        + text[-tail_chars:]
    )


def _truncate_middle_by_tokens(text: str, max_tokens: float) -> str:
    if estimate_tokens(text) <= max_tokens:
        return text

    head_budget = max_tokens * 0.55
    tail_budget = max_tokens * 0.35
    head = _take_head_by_tokens(text, head_budget)
    tail = _take_tail_by_tokens(text, tail_budget)
    return (
        head
        + "\n... [compressed ledger middle omitted to fit context target] ...\n"
        + tail
    )


def _take_head_by_tokens(text: str, max_tokens: float) -> str:
    tokens = 0.0
    for index, ch in enumerate(text):
        tokens += 0.6 if "\u4e00" <= ch <= "\u9fff" else 0.3
        if tokens > max_tokens:
            return text[:index]
    return text


def _take_tail_by_tokens(text: str, max_tokens: float) -> str:
    tokens = 0.0
    for index in range(len(text) - 1, -1, -1):
        ch = text[index]
        tokens += 0.6 if "\u4e00" <= ch <= "\u9fff" else 0.3
        if tokens > max_tokens:
            return text[index + 1 :]
    return text


def _json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str)
