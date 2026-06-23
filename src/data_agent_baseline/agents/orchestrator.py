from __future__ import annotations

import asyncio
import csv
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_agent_baseline.agents.context_compression import build_messages_with_compressed_steps
from data_agent_baseline.agents.answer_review import AnswerReview
from data_agent_baseline.agents.model import ModelAdapter, ModelMessage
from data_agent_baseline.agents.parser import parse_model_step
from data_agent_baseline.agents.prompt import (
    ORCHESTRATOR_RESPONSE_EXAMPLES,
    build_orchestrator_system_prompt,
    build_task_prompt,
)
from data_agent_baseline.agents.subagent import ForkRequest, ForkResult, SubAgent, SubAgentConfig
from data_agent_baseline.tools.filesystem import parse_pdf_to_markdown, resolve_context_path
from data_agent_baseline.tools.registry import (
    ANSWER_VALIDATION_CONTEXT_KEY,
    ToolExecutionResult,
    ToolRegistry,
    create_default_tool_registry,
)
from data_agent_baseline.benchmark.schema import AnswerTable, PublicTask

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class OrchestratorConfig:
    max_main_steps: int = 8
    max_subagents: int = 3


@dataclass(frozen=True, slots=True)
class OrchestratorAgentConfig:
    max_main_steps: int
    max_subagent_steps: int
    max_subagents: int
    answer_verification_max_steps: int = 5


@dataclass(frozen=True, slots=True)
class OrchestratorStepRecord:
    step_index: int
    thought: str
    action: str
    action_input: dict[str, Any]
    raw_response: str
    observation: dict[str, Any]
    ok: bool
    subagent_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "step_index": self.step_index,
            "thought": self.thought,
            "action": self.action,
            "action_input": self.action_input,
            "raw_response": self.raw_response,
            "observation": self.observation,
            "ok": self.ok,
        }
        if self.subagent_name:
            result["subagent_name"] = self.subagent_name
        return result


@dataclass(slots=True)
class OrchestratorRuntimeState:
    steps: list[OrchestratorStepRecord] | None = None
    answer: AnswerTable | None = None
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        if self.steps is None:
            self.steps = []


@dataclass(frozen=True, slots=True)
class OrchestratorRunResult:
    task_id: str
    answer: AnswerTable | None
    steps: list[OrchestratorStepRecord]
    failure_reason: str | None
    subagent_count: int

    @property
    def succeeded(self) -> bool:
        return self.answer is not None and self.failure_reason is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "answer": self.answer.to_dict() if self.answer is not None else None,
            "steps": [step.to_dict() for step in self.steps],
            "failure_reason": self.failure_reason,
            "succeeded": self.succeeded,
            "subagent_count": self.subagent_count,
        }


class OrchestratorAgent:
    def __init__(
        self,
        *,
        model: ModelAdapter,
        tools: ToolRegistry,
        config: OrchestratorAgentConfig,
        trace_snapshot_path: Path | None = None,
    ) -> None:
        self.model = model
        self.tools = tools
        self.config = config
        self.trace_snapshot_path = trace_snapshot_path
        self._subagents: list[SubAgent] = []
        self._state = OrchestratorRuntimeState()
        self._current_task_id: str | None = None
        self._pending_subagent_requests: list[ForkRequest] = []  # 待执行的 subagent 请求
        self._subagent_results: dict[str, ForkResult] = {}  # subagent 执行结果
        self._consecutive_errors: list[dict[str, Any]] = []  # 连续错误追踪
        self._repeat_action_counts: dict[str, int] = {}
        self._pending_runtime_hints: list[str] = []
        self._answer_review = AnswerReview(max_checks=1)
        self._answer_reviewed = False
        self._verification_active = False
        self._verification_tool_checks = 0
        self._verification_turns = 0
        self._valid_answer_attempts = 0
        self._candidate_answer: AnswerTable | None = None

    async def _review_answer(
        self,
        task: PublicTask,
        answer: dict[str, Any],
        evidence: list[dict[str, Any]],
    ) -> dict[str, Any]:
        messages = [
            ModelMessage(role="system", content="You are a concise answer verifier."),
            ModelMessage(role="user", content=self._answer_review.prompt(task.question, answer, evidence)),
        ]
        try:
            raw = await self.model.complete(messages, task.context_dir)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Candidate answer review unavailable: %s", exc)
            return self._answer_review.unavailable(str(exc))
        return self._answer_review.parse(raw)

    @staticmethod
    def _parse_json_object(raw: str) -> dict[str, Any]:
        match = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, re.I | re.S)
        text = match.group(1) if match else raw.strip()
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise ValueError("model response is not a JSON object")
        return payload

    @staticmethod
    def _group_document_records_for_llm(text: str, record_pattern: str) -> dict[str, str]:
        record_re = re.compile(record_pattern, flags=re.IGNORECASE)
        text = re.sub(r"(?<!\n)\n(?!\n)", "", text)
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", text) if part.strip()]
        grouped: dict[str, list[str]] = {}
        for paragraph in paragraphs:
            matches = list(record_re.finditer(paragraph))
            if not matches:
                continue
            if len(matches) == 1:
                match = matches[0]
                record_id = str(next((group for group in match.groups() if group), match.group(0))).strip()
                grouped.setdefault(record_id, []).append(paragraph)
                continue
            for index, match in enumerate(matches):
                record_id = str(next((group for group in match.groups() if group), match.group(0))).strip()
                start = match.start()
                end = matches[index + 1].start() if index + 1 < len(matches) else len(paragraph)
                grouped.setdefault(record_id, []).append(paragraph[start:end].strip())
        return {record_id: "\n".join(parts) for record_id, parts in grouped.items()}

    async def _llm_judge_document_values(
        self,
        task: PublicTask,
        action_input: dict[str, Any],
    ) -> ToolExecutionResult:
        path_value = action_input.get("path") or action_input.get("file_path")
        if not path_value:
            return ToolExecutionResult(
                ok=False,
                content={
                    "status": "blocked",
                    "reason": "missing_document_path",
                    "message": "Provide path or file_path for the source document.",
                },
            )

        raw_record_ids = action_input.get("record_ids") or action_input.get("records") or []
        record_ids = [str(item) for item in raw_record_ids if str(item).strip()]
        if not record_ids:
            return ToolExecutionResult(
                ok=False,
                content={
                    "status": "blocked",
                    "reason": "missing_record_ids",
                    "message": "Provide the specific record_ids that need LLM value judgment.",
                },
            )

        field_name = str(action_input.get("field_name") or action_input.get("name") or "value")
        keywords = action_input.get("keywords") or []
        if not isinstance(keywords, list):
            keywords = [str(keywords)]
        field_description = str(action_input.get("field_description") or field_name)
        max_record_chars = int(action_input.get("max_record_chars", 1800))
        max_records = int(action_input.get("max_records", 12))
        record_ids = record_ids[:max_records]
        default_record_pattern = (
            r"(?:"
            r"record|entry|case|"
            r"registered\s+(?:as|under)|identified\s+as|"
            r"(?:strategic\s+)?(?:unit|asset|portfolio\s+asset)\s+identified\s+as|"
            r"\b(?:unit|asset)\s+(?=\d)|"
            r"strategic\s+unit\s+registered\s+as|"
            r"tracking\s+code|"
            r"记录|档案|条目"
            r")\s*([A-Za-z0-9_-]+)"
        )
        record_pattern = str(action_input.get("record_pattern") or default_record_pattern)

        try:
            document_path = resolve_context_path(task, str(path_value))
            text = (
                parse_pdf_to_markdown(document_path)
                if str(document_path).lower().endswith(".pdf")
                else document_path.read_text(encoding="utf-8", errors="replace")
            )
            grouped = self._group_document_records_for_llm(text, record_pattern)
        except Exception as exc:  # noqa: BLE001
            return ToolExecutionResult(
                ok=False,
                content={
                    "status": "blocked",
                    "reason": "document_grouping_failed",
                    "message": str(exc),
                },
            )

        cases = [
            {
                "record_id": record_id,
                "text": grouped.get(record_id, "")[:max_record_chars],
            }
            for record_id in record_ids
        ]
        missing_cases = [case["record_id"] for case in cases if not case["text"]]
        prompt = (
            "You judge numeric field values in narrative source records. "
            "Use only the provided record text. Do not infer from other records. "
            "For each record, decide whether the requested field is explicitly present, "
            "including paraphrases and unit/classifier variants. Return JSON only.\n\n"
            f"Question:\n{task.question}\n\n"
            f"Requested field: {field_name}\n"
            f"Field description: {field_description}\n"
            f"Keyword hints: {json.dumps(keywords, ensure_ascii=False)}\n\n"
            f"Records:\n{json.dumps(cases, ensure_ascii=False)}\n\n"
            "Return an object with key 'judgments'. Each judgment must contain: "
            "record_id, present (boolean), value (number or empty string), raw_text, "
            "confidence (0..1), evidence (short quote or paraphrase), reason."
        )
        try:
            raw = await self.model.complete(
                [
                    ModelMessage(role="system", content="You are a careful information extraction judge."),
                    ModelMessage(role="user", content=prompt),
                ],
                task.context_dir,
            )
            payload = self._parse_json_object(raw)
        except Exception as exc:  # noqa: BLE001
            return ToolExecutionResult(
                ok=False,
                content={
                    "status": "unavailable",
                    "reason": "llm_judgment_failed",
                    "message": str(exc),
                },
            )

        raw_judgments = payload.get("judgments", [])
        judgments = raw_judgments if isinstance(raw_judgments, list) else []
        accepted: list[dict[str, Any]] = []
        rows: list[list[Any]] = []
        for item in judgments:
            if not isinstance(item, dict):
                continue
            present = bool(item.get("present"))
            value = item.get("value", "")
            try:
                confidence = float(item.get("confidence", 0))
            except (TypeError, ValueError):
                confidence = 0.0
            if present and value not in ("", None) and confidence >= 0.5:
                record_id = str(item.get("record_id", ""))
                accepted.append(item)
                rows.append([record_id, value])

        return ToolExecutionResult(
            ok=True,
            content={
                "status": "judged",
                "field_name": field_name,
                "columns": ["record_id", field_name],
                "rows": rows,
                "judgments": judgments,
                "accepted_count": len(accepted),
                "missing_record_text_ids": missing_cases,
                "message": (
                    "Use high-confidence rows to patch only the specified missing values, "
                    "then re-run answer/extraction checks."
                ),
            },
        )

    def _answer_review_evidence(self) -> list[dict[str, Any]]:
        return self._build_answer_validation_context().get("recent_observations", [])

    def _verification_replacement_is_supported(self, replacement: AnswerTable | None) -> bool:
        """Prevent an advisory review from discarding rows without exact tool evidence."""
        candidate = self._candidate_answer
        if candidate is None or replacement is None:
            return True
        if len(replacement.rows) >= len(candidate.rows):
            return True

        for step in reversed(self._state.steps):
            if not step.ok or step.action not in {
                "execute_python",
                "execute_sql",
                "execute_context_sql",
                "execute_sqlite_query",
                "query_sqlite",
                "read_sqlite",
            }:
                continue
            content = step.observation.get("content") if isinstance(step.observation, dict) else None
            if not isinstance(content, dict) or content.get("truncated") is True:
                continue
            if content.get("columns") == replacement.columns and content.get("rows") == replacement.rows:
                return True
        return False

    def _combined_steps(self) -> list[OrchestratorStepRecord]:
        all_steps: list[OrchestratorStepRecord] = list(self._state.steps)
        for subagent in self._subagents:
            for step in subagent.state.steps:
                all_steps.append(
                    OrchestratorStepRecord(
                        step_index=step.step_index,
                        thought=step.thought,
                        action=step.action,
                        action_input=step.action_input,
                        raw_response=step.raw_response,
                        observation=step.observation,
                        ok=step.ok,
                        subagent_name=subagent.name,
                    )
                )
        return all_steps

    def _write_trace_snapshot(self) -> None:
        if self.trace_snapshot_path is None or self._current_task_id is None:
            return

        payload = {
            "task_id": self._current_task_id,
            "answer": self._state.answer.to_dict() if self._state.answer is not None else None,
            "steps": [step.to_dict() for step in self._combined_steps()],
            "failure_reason": self._state.failure_reason,
            "succeeded": self._state.answer is not None and self._state.failure_reason is None,
            "subagent_count": len(self._subagents),
            "partial_trace": True,
        }
        tmp_path = self.trace_snapshot_path.with_suffix(self.trace_snapshot_path.suffix + ".tmp")
        try:
            self.trace_snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")
            tmp_path.replace(self.trace_snapshot_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to write trace snapshot: %s", exc)

    def _record_step(self, step: OrchestratorStepRecord) -> None:
        self._state.steps.append(step)
        self._write_trace_snapshot()

    def _filter_tool_descriptions(self, descriptions: str, remaining_slots: int) -> str:
        """当 subagent 槽位已满时，过滤掉 fork_subagent 工具描述"""
        if remaining_slots > 0:
            return descriptions

        lines = descriptions.split("\n")
        filtered = []
        skip = False
        for line in lines:
            if "fork_subagent" in line and line.strip().startswith("-"):
                skip = True
                continue
            if skip and line.strip().startswith("-") and "fork_subagent" not in line:
                skip = False
            if not skip:
                filtered.append(line)
        return "\n".join(filtered)

    def _build_system_prompt(self, task: PublicTask) -> str:
        remaining_slots = self.config.max_subagents - len(self._subagents) - len(self._pending_subagent_requests)
        tool_descriptions = self._filter_tool_descriptions(self.tools.describe_for_prompt(), remaining_slots)
        system_prompt = build_orchestrator_system_prompt(self.config.max_subagents, task.difficulty)

        if remaining_slots <= 0:
            system_prompt += f"\n\n⚠️ IMPORTANT: You have used all {self.config.max_subagents} subagents. fork_subagent is NO LONGER AVAILABLE."

        return (
            f"{system_prompt}\n\n"
            "Available tools:\n"
            f"{tool_descriptions}\n\n"
            f"{ORCHESTRATOR_RESPONSE_EXAMPLES}\n\n"
            "You must always return a single ```json fenced block containing one JSON object "
            "with keys `thought`, `action`, and `action_input`, and no extra text."
        )

    def _build_messages(self, task: PublicTask) -> list[ModelMessage]:
        system_content = self._build_system_prompt(task)
        messages = [ModelMessage(role="system", content=system_content)]
        
        # 构建任务提示
        task_prompt = build_task_prompt(task)
        
        # 如果有视频摘要，加进去
        if hasattr(task, "_video_summary") and task._video_summary:
            video_summary_section = f"""

## Video Content Summary (IMPORTANT - READ THIS FIRST)
{task._video_summary}

CRITICAL REMINDER:
- The video may show EXAMPLE CASES (boundary examples) to demonstrate the threshold/rule
- DO NOT just return the example cases directly as your final answer
- You MUST:
  1. Extract the THRESHOLD/RULE from the video
  2. Use available tools (list_context, read_csv, read_sqlite, etc.) to explore the provided data files
  3. Apply the threshold/rule to the ACTUAL DATA in the files to find all matching records
  4. Return the complete results from the actual data as your final answer
- The video examples are NOT the complete answer - they are just for demonstration!

Use the information above from the video to help answer the question.
"""
            task_prompt += video_summary_section
        
        messages.append(ModelMessage(role="user", content=task_prompt))

        messages = build_messages_with_compressed_steps(messages, self._state.steps)

        if self._subagents:
            subagent_context = "\n\n## SubAgent Results:\n"
            for subagent in self._subagents:
                result = self._subagent_results.get(subagent.name)
                subagent_context += f"\n### {subagent.name}\n"
                subagent_context += f"Steps taken: {len(subagent.state.steps)}\n"
                if result and result.success and not result.is_partial and result.result:
                    result_summary = self._summarize_fork_result(task, result)
                    subagent_context += "Status: SUCCESS\n"
                    subagent_context += f"Result summary: {json.dumps(result_summary, ensure_ascii=False, default=str)}\n"
                elif result and result.is_partial:
                    subagent_context += "Status: PARTIAL - diagnostic only, not an answer\n"
                    if result.error:
                        subagent_context += f"Error: {result.error}\n"
                    if result.summary:
                        subagent_context += f"Summary:\n{result.summary[:2000]}\n"
                elif result and not result.success:
                    subagent_context += f"Status: FAILED - {result.error or 'unknown error'}\n"
                elif subagent.state.answer:
                    result_summary = self._summarize_answer_table(subagent.state.answer)
                    subagent_context += "Status: SUCCESS\n"
                    subagent_context += f"Result summary: {json.dumps(result_summary, ensure_ascii=False, default=str)}\n"
                elif subagent.state.failure_reason:
                    subagent_context += f"Status: FAILED - {subagent.state.failure_reason}\n"
                else:
                    subagent_context += "Status: INCOMPLETE\n"
            subagent_context += (
                "\nIMPORTANT: Only SUCCESS SubAgent results are authoritative. "
                "PARTIAL/FAILED SubAgents are diagnostics only; do not treat their output as a final dataset. "
                "For large SUCCESS results, use the provided file path with `answer`, or preview the file "
                "with `execute_python` before finalizing. Do not ask the model to ingest every row inline.\n"
            )
            messages.append(ModelMessage(role="user", content=subagent_context))

        if self._pending_runtime_hints:
            messages.append(
                ModelMessage(
                    role="user",
                    content="\n\n".join(self._pending_runtime_hints[-3:]),
                )
            )
            self._pending_runtime_hints.clear()

        return messages

    def _build_clean_subagent_question(
        self,
        task: PublicTask,
        fork_request: ForkRequest,
        subagent_name: str,
    ) -> str:
        """Build a fresh, focused sub-task prompt with no orchestrator history."""
        video_summary = getattr(task, "_video_summary", None)
        video_section = (
            f"\n\n## Video Summary\n{video_summary}"
            if video_summary
            else ""
        )
        return (
            "You are working in a clean sub-agent context. Solve only the assigned sub-task; "
            "do not infer progress from any prior orchestrator conversation.\n\n"
            f"## Original Task ID\n{task.task_id}\n\n"
            f"## Original Question\n{task.question}"
            f"{video_section}\n\n"
            f"## Assigned Sub-Task ({subagent_name})\n{fork_request.task_description}\n\n"
            f"## Sub-Task Context\n{fork_request.task_context or 'No extra context provided.'}\n\n"
            f"## Expected Output\n{fork_request.expected_output or 'Submit the final table for this sub-task using answer.'}\n\n"
            "Return a complete result with the `answer` tool only when the sub-task is fully solved. "
            "If extraction is incomplete, continue debugging rather than submitting a partial table."
        )

    async def _create_subagent(self, task: PublicTask, fork_request: ForkRequest, subagent_name: str) -> ForkResult:
        """创建并运行单个 subagent（异步执行）"""
        # SubAgent 不应该能 fork 其他 subagent，创建不包含 fork_subagent 的工具注册表
        subagent_tools = create_default_tool_registry(include_fork_subagent=False)

        subagent = SubAgent(
            name=subagent_name,
            model=self.model,
            tools=subagent_tools,
            config=SubAgentConfig(max_steps=self.config.max_subagent_steps, name=subagent_name),
            inherited_messages=[],
        )
        self._subagents.append(subagent)

        # 使用 SimpleNamespace 创建轻量级任务对象
        from types import SimpleNamespace
        sub_task = SimpleNamespace(
            task_id=f"{task.task_id}_{subagent_name}",
            question=self._build_clean_subagent_question(task, fork_request, subagent_name),
            context_dir=task.context_dir,
            difficulty=task.difficulty,
            _video_summary=getattr(task, "_video_summary", None),
        )
        return await subagent.run(sub_task)

    def _action_repeat_key(self, actor: str, action: str, action_input: dict[str, Any]) -> str:
        payload = json.dumps(action_input, ensure_ascii=False, sort_keys=True, default=str)
        return f"{actor}:{action}:{payload}"

    def _record_repeated_action(self, action: str, action_input: dict[str, Any]) -> None:
        if action not in {"execute_python", "execute_sql", "execute_context_sql", "execute_sqlite_query"}:
            return

        key = self._action_repeat_key("orchestrator", action, action_input)
        count = self._repeat_action_counts.get(key, 0) + 1
        self._repeat_action_counts[key] = count
        if count == 3:
            hint = (
                "\n\nCRITICAL LOOP GUARD: You have run the same "
                f"`{action}` input 3 times. The next step MUST change strategy or submit `answer` "
                "if the latest successful output already contains the needed result. Do not run "
                "the same code/query again."
            )
            if action == "execute_python":
                code_text = str(action_input.get("code", "")).lower()
                if any(token in code_text for token in (".md", ".txt", "record", "paragraph", "记录", "档案", "条目")):
                    hint += (
                        "\nFor narrative document extraction with stable record markers, use "
                        "`extract_document_record_groups` to group the source rows before filtering "
                        "instead of retrying custom regex."
                    )
            self._pending_runtime_hints.append(hint)

    def _has_recent_candidate_output(self, lookback: int = 6) -> bool:
        for step in reversed(self._state.steps[-lookback:]):
            if not step.ok or step.action not in {
                "execute_python",
                "execute_sql",
                "execute_context_sql",
                "execute_sqlite_query",
                "read_doc",
                "read_pdf",
            }:
                continue
            content = step.observation.get("content") if isinstance(step.observation, dict) else None
            if isinstance(content, dict):
                rows = content.get("rows")
                output = str(content.get("output", "")).strip()
                preview = str(content.get("preview", "")).strip()
                if (isinstance(rows, list) and rows) or output or preview:
                    return True
            elif content:
                return True
        return False

    def _build_answer_validation_context(self, lookback: int = 20) -> dict[str, Any]:
        recent_observations: list[dict[str, Any]] = []
        for step in self._state.steps[-lookback:]:
            if step.action in {"answer", "__error__", "fork_subagent"}:
                continue
            content = step.observation.get("content") if isinstance(step.observation, dict) else None
            if content is None:
                content = step.observation
            recent_observations.append(
                {
                    "step_index": step.step_index,
                    "action": step.action,
                    "action_input": json.dumps(step.action_input, ensure_ascii=False, sort_keys=True, default=str)[:4000],
                    "ok": step.ok,
                    "thought": str(step.thought)[:2000],
                    "content": str(content)[:4000],
                }
            )

        return {
            "recent_observations": recent_observations,
        }

    def _has_repeated_tool_attempt(self) -> bool:
        return any(count >= 2 for count in self._repeat_action_counts.values())

    def _queue_mandatory_audit_subagent(self, task: PublicTask, step_index: int) -> bool:
        """Queue a bounded audit subagent only after the main agent appears stuck."""
        if task.difficulty.lower() not in {"hard", "extreme"}:
            return False
        if self.config.max_subagents <= 0:
            return False
        if self._subagents or self._pending_subagent_requests:
            return False

        earliest_step = max(5, int(self.config.max_main_steps * 0.35))
        if step_index < earliest_step:
            return False

        has_errors = bool(self._consecutive_errors)
        has_repeats = self._has_repeated_tool_attempt()
        has_candidate = self._has_recent_candidate_output()
        remaining_steps = self.config.max_main_steps - step_index + 1
        finalization_window = min(8, max(3, int(self.config.max_main_steps * 0.2)))
        if has_candidate and remaining_steps <= finalization_window:
            self._pending_runtime_hints.append(
                "\n\nFINALIZATION OVER AUDIT: Recent successful tool output appears to contain "
                "candidate result data, and only a few main steps remain. Do not start or wait for "
                "another audit sub-agent. Use the verified candidate data, project only the requested "
                "columns, and call `answer` now unless a concrete schema blocker remains."
            )
            return False
        if has_candidate and not has_errors and not has_repeats:
            return False

        self._pending_subagent_requests.append(
            ForkRequest(
                task_description=(
                    "Independently audit the original task because the main agent may be stuck. "
                    "Verify the exact data source, field mapping, entity grain, and aggregation. "
                    "Prefer sources explicitly named by knowledge.md, but also check canonical "
                    "CSV/JSON/document alternatives when the exact SQLite table is missing."
                ),
                task_context=(
                    "Keep this audit bounded: list the exact source/table/file, the required fields, "
                    "the qualifying entity set, and the final grouping. If full extraction becomes "
                    "fragile or requires repeated regex attempts, stop and return diagnostics only."
                ),
                expected_output=(
                    "Either a fully verified final answer table, or concise diagnostics naming the "
                    "correct source, rejected sources, filters, grouping grain, and missing evidence."
                ),
            )
        )
        self._record_step(
            OrchestratorStepRecord(
                step_index=step_index,
                thought="[RUNTIME] Queue bounded audit SubAgent after stuck-signal trigger.",
                action="fork_subagent",
                action_input={
                    "task_description": self._pending_subagent_requests[-1].task_description,
                    "task_context": self._pending_subagent_requests[-1].task_context,
                    "expected_output": self._pending_subagent_requests[-1].expected_output,
                },
                raw_response=(
                    '```json\n{"thought": "Runtime queued a bounded audit subagent after stuck signals.", '
                    '"action": "fork_subagent", "action_input": {}}\n```'
                ),
                observation={
                    "ok": True,
                    "tool": "fork_subagent",
                    "status": "queued_by_runtime",
                    "trigger": {
                        "earliest_step": earliest_step,
                        "has_errors": has_errors,
                        "has_repeats": has_repeats,
                        "has_recent_candidate_output": has_candidate,
                    },
                    "message": "Runtime queued one bounded audit subagent after stuck-signal trigger.",
                },
                ok=True,
            )
        )
        return True

    def _resolve_process_file_path(self, task: PublicTask, raw_path: str) -> Path | None:
        if not raw_path:
            return None

        candidate = Path(raw_path)
        candidates: list[Path] = []
        if candidate.is_absolute():
            candidates.append(candidate)
        task_output_dir = os.environ.get("TASK_OUTPUT_DIR")
        if task_output_dir:
            candidates.append(Path(task_output_dir) / raw_path)
        candidates.append(Path(str(task.context_dir)) / raw_path)
        candidates.append(candidate)

        for path in candidates:
            try:
                if path.exists() and path.is_file():
                    return path
            except OSError:
                continue
        return None

    def _preview_process_file(self, path: Path, *, max_rows: int = 5, max_chars: int = 1200) -> dict[str, Any]:
        suffix = path.suffix.lower()
        preview: dict[str, Any] = {"path": str(path), "size_bytes": None}
        try:
            preview["size_bytes"] = path.stat().st_size
        except OSError:
            pass

        try:
            if suffix in {".csv", ".tsv"}:
                delimiter = "\t" if suffix == ".tsv" else ","
                with path.open(newline="", encoding="utf-8", errors="replace") as handle:
                    reader = csv.reader(handle, delimiter=delimiter)
                    rows = []
                    for index, row in enumerate(reader):
                        rows.append(row)
                        if index >= max_rows:
                            break
                preview["format"] = suffix.lstrip(".")
                preview["header"] = rows[0] if rows else []
                preview["sample_rows"] = rows[1:]
                return preview

            if suffix == ".json":
                text = path.read_text(encoding="utf-8", errors="replace")
                parsed = json.loads(text)
                preview["format"] = "json"
                if isinstance(parsed, dict):
                    preview["keys"] = list(parsed.keys())[:20]
                    columns = parsed.get("columns")
                    rows = parsed.get("rows")
                    if isinstance(columns, list):
                        preview["columns"] = columns
                    if isinstance(rows, list):
                        preview["sample_rows"] = rows[:max_rows]
                        preview["row_count_hint"] = len(rows)
                elif isinstance(parsed, list):
                    preview["sample_items"] = parsed[:max_rows]
                    preview["row_count_hint"] = len(parsed)
                return preview

            preview["format"] = suffix.lstrip(".") or "text"
            preview["text_preview"] = path.read_text(encoding="utf-8", errors="replace")[:max_chars]
            return preview
        except Exception as exc:  # noqa: BLE001
            preview["preview_error"] = str(exc)
            return preview

    def _extract_subagent_artifacts(self, task: PublicTask, result: ForkResult) -> list[dict[str, Any]]:
        artifacts: list[dict[str, Any]] = []
        seen: set[str] = set()

        def add_artifact(source: str, raw_path: str, metadata: dict[str, Any] | None = None) -> None:
            if not raw_path:
                return
            key = f"{source}:{raw_path}"
            if key in seen:
                return
            seen.add(key)
            resolved_path = self._resolve_process_file_path(task, raw_path)
            artifact: dict[str, Any] = {
                "source": source,
                "path": raw_path,
                "resolved_path": str(resolved_path) if resolved_path else None,
            }
            if metadata:
                artifact.update(metadata)
            if resolved_path:
                artifact["preview"] = self._preview_process_file(resolved_path)
            artifacts.append(artifact)

        for step in result.steps:
            action_input = step.action_input if isinstance(step.action_input, dict) else {}
            observation = step.observation if isinstance(step.observation, dict) else {}
            content = observation.get("content") if isinstance(observation.get("content"), dict) else {}

            if step.action == "answer":
                for key in ("path", "table_path", "csv_path"):
                    raw_path = action_input.get(key)
                    if isinstance(raw_path, str):
                        add_artifact(
                            "answer_input",
                            raw_path,
                            {"path_key": key, "usage": "Can be passed to the main `answer` tool after verification."},
                        )

            if step.action == "save_result_to_file" and isinstance(content, dict):
                raw_path = content.get("file_path") or content.get("file_name")
                if isinstance(raw_path, str):
                    add_artifact(
                        "save_result_to_file",
                        raw_path,
                        {
                            "file_name": content.get("file_name"),
                            "format": content.get("format"),
                            "column_count": content.get("column_count"),
                            "row_count": content.get("row_count"),
                            "usage": "Preview with `execute_python`, then pass this path to `answer` if complete.",
                        },
                    )

            if step.action == "execute_python" and isinstance(content, dict):
                moved_files = content.get("moved_generated_files")
                if isinstance(moved_files, list):
                    for moved_file in moved_files:
                        if isinstance(moved_file, str):
                            add_artifact(
                                "execute_python_generated_file",
                                moved_file,
                                {"usage": "Generated process file; inspect before using as final evidence."},
                            )

        return artifacts

    def _summarize_answer_table(self, answer: AnswerTable | None, *, max_rows: int = 5) -> dict[str, Any] | None:
        if answer is None:
            return None
        return {
            "columns": list(answer.columns),
            "column_count": len(answer.columns),
            "row_count": len(answer.rows),
            "sample_rows": answer.rows[:max_rows],
            "truncated": len(answer.rows) > max_rows,
        }

    def _summarize_fork_result(self, task: PublicTask, result: ForkResult) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "subagent_name": result.subagent_name,
            "success": result.success,
            "is_partial": result.is_partial,
            "answer": self._summarize_answer_table(result.result),
            "artifacts": self._extract_subagent_artifacts(task, result),
        }
        if result.summary:
            summary["diagnostic_summary"] = result.summary[:2000]
        if result.error:
            summary["error"] = result.error
        return summary

    async def _execute_pending_subagents_parallel(self, task: PublicTask) -> list[ForkResult]:
        """并行执行所有待处理的 subagent 请求（使用 asyncio）"""
        if not self._pending_subagent_requests:
            return []

        remaining_slots = self.config.max_subagents - len(self._subagents)

        if remaining_slots <= 0:
            logger.warning("No remaining subagent slots available")
            return [
                ForkResult(
                    subagent_name="",
                    success=False,
                    result=None,
                    steps=[],
                    error=f"Maximum number of subagents ({self.config.max_subagents}) reached.",
                )
                for _ in self._pending_subagent_requests
            ]

        # 限制并发数量
        requests_to_process = self._pending_subagent_requests[:remaining_slots]
        self._pending_subagent_requests = self._pending_subagent_requests[remaining_slots:]

        logger.info(f"Executing {len(requests_to_process)} subagents in parallel")

        # 使用 asyncio.gather 并行执行
        tasks = []
        for i, fork_request in enumerate(requests_to_process):
            subagent_name = f"subagent_{len(self._subagents) + i + 1}"
            task_coro = self._create_subagent(task, fork_request, subagent_name)
            tasks.append(task_coro)

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # 处理结果
        processed_results = []
        for i, result in enumerate(results):
            subagent_name = f"subagent_{len(self._subagents) - len(results) + i + 1}"
            if isinstance(result, Exception):
                logger.error(f"Subagent {subagent_name} failed with exception: {result}")
                error_result = ForkResult(
                    subagent_name=subagent_name,
                    success=False,
                    result=None,
                    steps=[],
                    error=str(result),
                )
                processed_results.append(error_result)
                self._subagent_results[subagent_name] = error_result
            else:
                processed_results.append(result)
                self._subagent_results[subagent_name] = result
                logger.info(f"Subagent {subagent_name} completed: success={result.success}, is_partial={result.is_partial}")

                # A SubAgent answers its delegated question, which may only be
                # source discovery or an audit.  Keep that table as evidence for
                # the orchestrator; only a terminal main-agent `answer` call may
                # mutate the run's final answer.

        return processed_results

    def _record_parallel_subagent_results(
        self,
        task: PublicTask,
        step_index: int,
        parallel_results: list[ForkResult],
    ) -> dict[str, Any]:
        subagent_observation = {
            "ok": all(r.success for r in parallel_results),
            "tool": "parallel_subagents_completed",
            "subagent_count": len(parallel_results),
            "successful_count": sum(
                1 for r in parallel_results if r.success and not r.is_partial
            ),
            "partial_count": sum(1 for r in parallel_results if getattr(r, 'is_partial', False)),
            "results": [
                {
                    "subagent_name": r.subagent_name,
                    "success": r.success,
                    "is_partial": getattr(r, 'is_partial', False),
                    "summary": getattr(r, "summary", None),
                    "result_summary": self._summarize_fork_result(task, r)
                    if (r.success and not r.is_partial)
                    else None,
                    "result_details": {
                        "is_answer_table": hasattr(r.result, 'columns') and hasattr(r.result, 'rows'),
                        "column_count": len(r.result.columns) if (hasattr(r.result, 'columns')) else None,
                        "row_count": len(r.result.rows) if (hasattr(r.result, 'rows')) else None
                    } if r.success and not r.is_partial and r.result else None,
                    "error": r.error,
                }
                for r in parallel_results
            ],
        }
        self._record_step(
            OrchestratorStepRecord(
                step_index=step_index,
                thought=f"[PARALLEL SUBAGENTS] Executed {len(parallel_results)} subagents in parallel",
                action="parallel_subagents_completed",
                action_input={},
                raw_response=(
                    '```json\n{"thought": "Parallel subagents completed execution.", '
                    '"action": "parallel_subagents_completed", "action_input": {}}\n```'
                ),
                observation=subagent_observation,
                ok=subagent_observation["ok"],
            )
        )

        partial_count = subagent_observation.get("partial_count", 0)
        if partial_count > 0:
            partial_details = []
            for r in parallel_results:
                if getattr(r, 'is_partial', False):
                    partial_details.append(
                        f"{r.subagent_name}: {r.error or 'partial result'}"
                    )
            if partial_details:
                re_plan_message = (
                    f"\n\nSome SubAgents only partially completed:\n"
                    + "\n".join(partial_details) +
                    f"\n\nYou have {self.config.max_subagents - len(self._subagents)} subagent slot(s) remaining."
                    f"\nTreat partial SubAgent summaries as diagnostics only, not final data."
                    f"\nUse these diagnostics to choose a different strategy; do not repeat the same delegated work."
                )
                self._pending_runtime_hints.append(re_plan_message)
        elif not subagent_observation["ok"]:
            failure_details = []
            failure_types = set()
            for r in parallel_results:
                if not r.success and r.error:
                    failure_details.append(f"{r.subagent_name}: {r.error}")
                    error_lower = r.error.lower()
                    if "missing context asset" in error_lower:
                        failure_types.add("missing_file")
                    elif "unknown tool" in error_lower:
                        failure_types.add("unknown_tool")
                    elif "timeout" in error_lower or "timed out" in error_lower:
                        failure_types.add("timeout")
                    elif "no such table" in error_lower or "sqlite" in error_lower:
                        failure_types.add("sql_error")
                    else:
                        failure_types.add("other")
            if failure_details:
                suggestions = []
                if "missing_file" in failure_types:
                    suggestions.append(
                        "- The file path used by subagent does not exist. Use `execute_python` to list actual files, or query SQLite/JSON/CSV alternatives."
                    )
                if "unknown_tool" in failure_types:
                    suggestions.append("- Subagent tried an invalid tool. Use available tools only.")
                if "sql_error" in failure_types:
                    suggestions.append("- Inspect SQLite schema first, then query with correct table/column names.")
                if "timeout" in failure_types:
                    suggestions.append("- The sub-task was too complex. Break it into smaller queries.")
                if not suggestions:
                    suggestions.append("- Use direct tools or a smaller SubAgent task instead of repeating the same delegation.")
                failure_message = (
                    f"\n\nSubAgent failures detected:\n"
                    + "\n".join(failure_details) +
                    f"\n\nSuggested alternatives:\n"
                    + "\n".join(suggestions)
                )
                self._pending_runtime_hints.append(failure_message)

        return subagent_observation

    async def run(self, task: PublicTask) -> OrchestratorRunResult:
        self._state = OrchestratorRuntimeState()
        self._subagents = []
        self._current_task_id = task.task_id
        self._consecutive_errors = []
        self._pending_subagent_requests = []
        self._subagent_results = {}
        self._repeat_action_counts = {}
        self._pending_runtime_hints = []
        self._answer_reviewed = False
        self._verification_active = False
        self._verification_tool_checks = 0
        self._verification_turns = 0
        self._valid_answer_attempts = 0
        self._candidate_answer = None
        fork_subagent_used = False
        fork_reminder_count = 0

        # 先获取视频摘要
        video_summary = None
        try:
            video_summary = await self.model.summarize_video(task.context_dir, task.question)
            if video_summary:
                logger.info("Video summary obtained successfully")
        except Exception as exc:
            logger.warning(f"Failed to get video summary: {exc}")
            video_summary = None

        # 创建增强的任务对象，把视频摘要加进去
        from types import SimpleNamespace
        enhanced_task = SimpleNamespace(
            task_id=task.task_id,
            question=task.question,
            context_dir=task.context_dir,
            difficulty=task.difficulty,
            _video_summary=video_summary,
        )

        # 如果有视频摘要，先记录为第一个 step 的 observation
        current_step_index = 1
        if video_summary:
            logger.info("Recording video summary as first observation")
            video_observation = {
                "ok": True,
                "tool": "video_summary",
                "content": video_summary,
            }
            video_step_record = OrchestratorStepRecord(
                step_index=current_step_index,
                thought="Automatically obtained video summary from task context.",
                action="video_summary",
                action_input={},
                raw_response=video_summary,
                observation=video_observation,
                ok=True,
            )
            self._record_step(video_step_record)
            current_step_index += 1

        # 从 current_step_index 开始后续步骤
        # Verification turns are a separate, bounded tail budget. They are only
        # usable after the first valid candidate answer, so normal solving cannot
        # silently consume more than max_main_steps.
        last_possible_step = (
            self.config.max_main_steps
            + self.config.answer_verification_max_steps
            + (1 if self.config.answer_verification_max_steps > 0 else 0)
        )
        for step_index in range(current_step_index, last_possible_step + 1):
            if step_index > self.config.max_main_steps and not self._verification_active:
                break
            if self._verification_active:
                # Keep one final submission turn after the bounded review/check
                # budget. Without it, a blocked extra check could consume the last
                # slot and prevent the model from returning the corrected answer.
                if self._verification_turns > self.config.answer_verification_max_steps:
                    break
                self._verification_turns += 1
            if self._pending_subagent_requests:
                logger.info(
                    "Executing %d pending subagents before the main agent continues",
                    len(self._pending_subagent_requests),
                )
                parallel_results = await self._execute_pending_subagents_parallel(enhanced_task)
                self._record_parallel_subagent_results(enhanced_task, step_index, parallel_results)
                continue

            if self._queue_mandatory_audit_subagent(enhanced_task, step_index):
                continue

            # Add urgency reminder when approaching max steps (last 8 steps)
            if self._verification_active:
                verification_used = max(0, step_index - self.config.max_main_steps - 1)
                remaining_steps = max(
                    1,
                    self.config.answer_verification_max_steps - verification_used,
                )
            else:
                remaining_steps = self.config.max_main_steps - step_index + 1
            if remaining_steps <= 8:
                candidate_hint = ""
                has_candidate_output = self._has_recent_candidate_output()
                has_repeated_attempts = self._has_repeated_tool_attempt()
                if has_candidate_output or has_repeated_attempts:
                    candidate_hint = (
                        "\n\nFINALIZATION GUARD: You are in the last 8 steps and recent history "
                        "shows candidate data or repeated tool attempts. Do not run another broad "
                        "search, do not repeat fragile extraction code, and do not wait for more "
                        "perfect evidence. Use the best verified candidate table, project only the "
                        "requested columns, preserve empty cells as empty strings, and call `answer` "
                        "now unless a concrete schema blocker remains."
                    )
                if remaining_steps <= 3 and has_candidate_output:
                    candidate_hint = (
                        "\n\nFINALIZATION GUARD: Recent successful tool output appears to contain "
                        "candidate data. You are in the last 3 steps. Unless a column contract is "
                        "still impossible to satisfy, call `answer` now with the best verified table. "
                        "Do not run another broad search or repeat previous code. The next action "
                        "should be `answer` unless no columns or rows can be formed at all."
                    )
                urgency_message = (
                    f"\n\n URGENT: You have only {remaining_steps} step(s) remaining out of {self.config.max_main_steps} total steps. "
                    f"You MUST submit your final answer using the 'answer' tool in the next step(s). "
                    f"If you do not submit an answer within the remaining steps, the task will fail.\n\n"
                    f"## FINAL CHECK - Original Question:\n{task.question}\n\n"
                    f"Before calling 'answer', VERIFY:\n"
                    f"1. Columns match EXACTLY what the question asks for — no extra columns, no missing columns\n"
                    f"2. Units are correct: follow knowledge.md/database unit conventions. If the schema says "
                    f"monetary fields are 百万元 and a document source says 亿元, multiply by 100; "
                    f"do not convert to 元 unless the question explicitly asks for 元.\n"
                    f"3. NO extra identifier/id/code columns beyond what the question explicitly requests\n"
                    f"4. Numeric values use full precision (no rounding unless the question specifies)\n"
                    f"5. Column names use the exact terminology from the question or source schema"
                    f"{candidate_hint}"
                )
                messages = self._build_messages(enhanced_task)
                messages.append(ModelMessage(role="user", content=urgency_message))
            else:
                messages = self._build_messages(enhanced_task)

            # 调用模型
            try:
                raw_response = await self.model.complete(messages, task.context_dir)
            except Exception as model_exc:
                logger.error(f"Model request failed at step {step_index}: {model_exc}")
                error_observation = {
                    "ok": False,
                    "error": f"Model request failed: {model_exc}",
                    "message": "The model service is currently unavailable. Please try again or submit an answer with available information.",
                }
                step_record = OrchestratorStepRecord(
                    step_index=step_index,
                    thought="",
                    action="error",
                    action_input={},
                    raw_response="",
                    observation=error_observation,
                    ok=False,
                )
                self._record_step(step_record)
                # 如果是最后一步，返回失败结果
                if step_index >= self.config.max_main_steps:
                    return OrchestratorRunResult(
                        task_id=task.task_id,
                        answer=None,
                        steps=list(self._state.steps),
                        failure_reason=f"Model request failed: {model_exc}",
                        subagent_count=len(self._subagents),
                    )
                # 否则继续下一步
                continue

            try:
                model_step = parse_model_step(raw_response)

                if self._verification_active and model_step.action == "fork_subagent":
                    self._record_step(
                        OrchestratorStepRecord(
                            step_index=step_index,
                            thought=model_step.thought,
                            action=model_step.action,
                            action_input=model_step.action_input,
                            raw_response=raw_response,
                            observation={
                                "ok": False,
                                "tool": "fork_subagent",
                                "content": {
                                    "status": "blocked",
                                    "reason": "verification_must_be_bounded",
                                    "message": "Do not delegate during the one-shot answer check; submit the answer.",
                                },
                            },
                            ok=False,
                        )
                    )
                    continue

                if (
                    self._verification_active
                    and model_step.action == "query_video"
                    and self._verification_tool_checks >= 1
                ):
                    self._record_step(
                        OrchestratorStepRecord(
                            step_index=step_index,
                            thought=model_step.thought,
                            action=model_step.action,
                            action_input=model_step.action_input,
                            raw_response=raw_response,
                            observation={
                                "ok": False,
                                "tool": "query_video",
                                "content": {
                                    "status": "blocked",
                                    "reason": "verification_check_budget_exhausted",
                                    "message": "The single verification check was already used; submit the answer.",
                                },
                            },
                            ok=False,
                        )
                    )
                    continue

                # Handle fork_subagent action internally (not through tool registry)
                if model_step.action == "fork_subagent":
                    fork_subagent_used = True
                    task_desc = model_step.action_input.get("task_description", "")
                    task_ctx = model_step.action_input.get("task_context", "")
                    expected_out = model_step.action_input.get("expected_output", "")

                    # 检查是否还有剩余的 subagent 槽位（含排队中的请求）
                    remaining_slots = self.config.max_subagents - len(self._subagents) - len(self._pending_subagent_requests)

                    if remaining_slots <= 0:
                        # 槽位已满，无法创建新 subagent
                        observation = {
                            "ok": False,
                            "tool": "fork_subagent",
                            "status": "failed",
                            "message": f"Maximum number of subagents ({self.config.max_subagents}) reached. Cannot create more subagents.",
                        }
                        step_record = OrchestratorStepRecord(
                            step_index=step_index,
                            thought=model_step.thought,
                            action=model_step.action,
                            action_input=model_step.action_input,
                            raw_response=raw_response,
                            observation=observation,
                            ok=False,
                        )
                        self._record_step(step_record)

                        # 将失败提示作为 runtime hint 传递，在下一次 model.complete 时被 _build_messages 正确注入
                        failure_message = (
                            f"⚠️ SubAgent limit reached: You have used all {self.config.max_subagents} subagents. "
                            f"You CANNOT fork more subagents. Please use other tools (execute_python, execute_sql, "
                            f"read_doc, save_pdf_to_markdown, etc.) to complete the task or submit your answer with "
                            f"current information."
                        )
                        self._pending_runtime_hints.append(failure_message)
                        continue

                    # 收集 subagent 请求，稍后批量并行执行
                    fork_request = ForkRequest(
                        task_description=task_desc,
                        task_context=task_ctx,
                        expected_output=expected_out
                    )
                    self._pending_subagent_requests.append(fork_request)
                    logger.info(f"Queued subagent request: {task_desc[:50]}...")

                    # 返回排队状态，让 LLM 可以继续 fork 更多 subagent
                    observation = {
                        "ok": True,
                        "tool": "fork_subagent",
                        "status": "queued",
                        "message": f"Subagent request queued. Total pending: {len(self._pending_subagent_requests)}. Used {len(self._subagents) + len(self._pending_subagent_requests)}/{self.config.max_subagents} subagent slots.",
                    }

                    step_record = OrchestratorStepRecord(
                        step_index=step_index,
                        thought=model_step.thought,
                        action=model_step.action,
                        action_input=model_step.action_input,
                        raw_response=raw_response,
                        observation=observation,
                        ok=True,
                    )
                    self._record_step(step_record)
                    continue
                
                # Handle query_video action internally
                elif model_step.action == "query_video":
                    question = model_step.action_input.get("question", "")
                    if not question:
                        observation = {
                            "ok": False,
                            "tool": "query_video",
                            "error": "Missing 'question' parameter"
                        }
                    else:
                        try:
                            result = await self.model.query_video(question, task.context_dir)
                            if result:
                                observation = {
                                    "ok": True,
                                    "tool": "query_video",
                                    "content": result
                                }
                            else:
                                observation = {
                                    "ok": False,
                                    "tool": "query_video",
                                    "error": "No video found or query failed"
                                }
                        except Exception as exc:
                            logger.error(f"Query video failed: {exc}")
                            observation = {
                                "ok": False,
                                "tool": "query_video",
                                "error": f"Query failed: {exc}"
                            }
                    
                    step_record = OrchestratorStepRecord(
                        step_index=step_index,
                        thought=model_step.thought,
                        action=model_step.action,
                        action_input=model_step.action_input,
                        raw_response=raw_response,
                        observation=observation,
                        ok=observation.get("ok", False),
                    )
                    self._record_step(step_record)
                    if self._verification_active and observation.get("ok", False):
                        self._verification_tool_checks += 1
                    continue

                # Runtime enforcement: hard/extreme tasks MUST use fork_subagent (最多提醒1次)
                is_hard_or_extreme = task.difficulty.lower() in {"hard", "extreme"}
                # if is_hard_or_extreme and not fork_subagent_used and fork_reminder_count < 2 and step_index >= 3:
                #     fork_reminder_count += 1
                #     logger.warning(f"Hard/extreme task not using fork_subagent at step {step_index}. Injecting mandatory reminder.")
                #     if fork_reminder_count == 0:
                #         forced_reminder = (
                #             "\n\n⚠️ CRITICAL REMINDER: This is a HARD/EXTREME difficulty task. "
                #             "You MUST use fork_subagent to delegate sub-tasks. "
                #             "You have NOT used any subagent yet. "
                #             "Please fork at least one subagent NOW to proceed with parallel processing. "
                #             "Do NOT attempt to solve this entirely by yourself."
                #         )
                #     else:
                #         forced_reminder = (
                #             "\n\n⚠️ CRITICAL REMINDER: This is a HARD/EXTREME difficulty task. "
                #             "You may use fork_subagent to delegate sub-tasks. "
                #             "You have used subagent(s) before. "
                #             "Please fork more subagent to proceed with parallel processing. "
                #             "Do NOT attempt to solve this entirely by yourself."
                #         )
                #     messages.append(ModelMessage(role="user", content=forced_reminder))

                #     # Re-generate response with the reminder
                #     raw_response = await self.model.complete(messages, task.context_dir)
                #     try:
                #         model_step = parse_model_step(raw_response)
                #         if model_step.action == "fork_subagent":
                #             fork_subagent_used = True
                #             task_desc = model_step.action_input.get("task_description", "")
                #             task_ctx = model_step.action_input.get("task_context", "")
                #             expected_out = model_step.action_input.get("expected_output", "")

                #             fork_request = ForkRequest(
                #                 task_description=task_desc,
                #                 task_context=task_ctx,
                #                 expected_output=expected_out
                #             )
                #             self._pending_subagent_requests.append(fork_request)
                #             logger.info(f"Queued subagent request after reminder: {task_desc[:50]}...")

                #             observation = {
                #                 "ok": True,
                #                 "tool": "fork_subagent",
                #                 "status": "queued",
                #                 "message": f"Subagent request queued. Total pending: {len(self._pending_subagent_requests)}",
                #             }

                #             step_record = OrchestratorStepRecord(
                #                 step_index=step_index,
                #                 thought=model_step.thought,
                #                 action=model_step.action,
                #                 action_input=model_step.action_input,
                #                 raw_response=raw_response,
                #                 observation=observation,
                #                 ok=True,
                #             )
                #             self._record_step(step_record)
                #             continue
                #     except Exception as e:
                #         logger.error(f"Failed to parse model response after reminder: {e}")

                # 如果有待执行的 subagent 请求，先并行执行它们
                if self._pending_subagent_requests and model_step.action != "fork_subagent":
                    logger.info(f"Executing {len(self._pending_subagent_requests)} pending subagents before {model_step.action}")
                    parallel_results = await self._execute_pending_subagents_parallel(enhanced_task)
                    self._record_parallel_subagent_results(enhanced_task, step_index, parallel_results)

                    # 关键修复：如果模型试图在 subagent 结果返回前提交 answer，拦截此操作
                    # 仅当有完整成功的 subagent 结果时才拦截；partial 不应阻止主 agent 提交。
                    has_authoritative_subagent_result = any(
                        r.success and not r.is_partial and r.result for r in parallel_results
                    )
                    if model_step.action == "answer" and has_authoritative_subagent_result:
                        logger.info("Intercepted premature answer while pending subagents just completed. Providing subagent results instead.")
                        intercepted_observation = {
                            "ok": True,
                            "tool": "answer_intercepted",
                            "message": "Your answer was intercepted because subagent results just became available. "
                                       "Review the subagent results above and submit your final answer.",
                            "subagent_summary": {
                                "total": len(parallel_results),
                                "successful": sum(1 for r in parallel_results if r.success and not r.is_partial),
                                "failed_or_partial": sum(1 for r in parallel_results if not r.success or r.is_partial),
                            }
                        }
                        step_record = OrchestratorStepRecord(
                            step_index=step_index,
                            thought=model_step.thought,
                            action="answer_intercepted",
                            action_input=model_step.action_input,
                            raw_response=raw_response,
                            observation=intercepted_observation,
                            ok=True,
                        )
                        self._record_step(step_record)
                        continue

                tool_action_input = dict(model_step.action_input)
                if model_step.action == "answer":
                    tool_action_input[ANSWER_VALIDATION_CONTEXT_KEY] = self._build_answer_validation_context()

                # One-shot means one *executed* verification check. Further tool
                # calls are surfaced as blocked observations and do not touch data.
                if (
                    self._verification_active
                    and model_step.action != "answer"
                    and model_step.action != "fork_subagent"
                    and self._verification_tool_checks >= 1
                ):
                    observation = {
                        "ok": False,
                        "tool": model_step.action,
                        "content": {
                            "status": "blocked",
                            "reason": "verification_check_budget_exhausted",
                            "message": "The single answer-verification tool check was already used. Submit the corrected or confirmed answer now.",
                        },
                    }
                    self._record_step(
                        OrchestratorStepRecord(
                            step_index=step_index,
                            thought=model_step.thought,
                            action=model_step.action,
                            action_input=model_step.action_input,
                            raw_response=raw_response,
                            observation=observation,
                            ok=False,
                        )
                    )
                    self._pending_runtime_hints.append(
                        "ANSWER VERIFICATION BUDGET EXHAUSTED: do not call another tool; submit `answer` now."
                    )
                    continue

                self._record_repeated_action(model_step.action, model_step.action_input)
                if model_step.action == "llm_judge_document_values":
                    tool_result = await self._llm_judge_document_values(task, tool_action_input)
                    if self._verification_active and tool_result.ok:
                        self._verification_tool_checks += 1
                else:
                    tool_result = await self.tools.async_execute(
                        task, model_step.action, tool_action_input,
                        model_adapter=self.model,
                    )
                observation = {
                    "ok": tool_result.ok,
                    "tool": model_step.action,
                    "content": tool_result.content,
                }

                if (
                    tool_result.is_terminal
                    and self._answer_reviewed
                    and not self._verification_replacement_is_supported(tool_result.answer)
                ):
                    observation = {
                        "ok": False,
                        "tool": model_step.action,
                        "content": {
                            "status": "blocked",
                            "reason": "verification_answer_regressed_without_exact_evidence",
                            "message": (
                                "The reviewed answer drops rows from the validated candidate, but no "
                                "successful complete tool result exactly supports the smaller table. "
                                "Keep the original candidate or run one exact query that returns the "
                                "complete corrected answer. Video examples are not a database row count."
                            ),
                        },
                    }
                    self._record_step(
                        OrchestratorStepRecord(
                            step_index=step_index,
                            thought=model_step.thought,
                            action=model_step.action,
                            action_input=model_step.action_input,
                            raw_response=raw_response,
                            observation=observation,
                            ok=False,
                        )
                    )
                    self._pending_runtime_hints.append(
                        "ANSWER REGRESSION GUARD: the smaller reviewed answer lacked exact tool evidence. "
                        "Submit the original complete candidate; do not use the video example count."
                    )
                    continue

                # The first structurally valid terminal answer becomes a candidate.
                # Review happens exactly once; it never recursively reviews the
                # corrected answer. A zero budget keeps legacy immediate-submit behavior.
                if tool_result.is_terminal:
                    self._valid_answer_attempts += 1
                    if (
                        self.config.answer_verification_max_steps > 0
                        and not self._answer_reviewed
                    ):
                        self._candidate_answer = tool_result.answer
                        candidate = (
                            tool_result.answer.to_dict()
                            if tool_result.answer is not None
                            else {"columns": [], "rows": []}
                        )
                        verification = await self._review_answer(
                            task,
                            candidate,
                            self._answer_review_evidence(),
                        )
                        self._answer_reviewed = True
                        self._verification_active = True
                        self._repeat_action_counts = {}
                        self._record_step(
                            OrchestratorStepRecord(
                                step_index=step_index,
                                thought="[RUNTIME] Review the first valid answer candidate once.",
                                action="answer_check",
                                action_input={"candidate": candidate},
                                raw_response=json.dumps(verification, ensure_ascii=False),
                                observation={
                                    "ok": verification["verdict"] != "unavailable",
                                    "tool": "answer_check",
                                    "content": {
                                        **verification,
                                        "valid_answer_attempt": self._valid_answer_attempts,
                                        "max_tool_checks": 1,
                                    },
                                },
                                ok=verification["verdict"] != "unavailable",
                            )
                        )
                        check = verification["checks"][0] if verification["checks"] else None
                        self._pending_runtime_hints.append(
                            "ONE-SHOT ANSWER VERIFICATION: The candidate has been reviewed once. "
                            + (f"Run at most this one cheap check: {json.dumps(check, ensure_ascii=False)}. " if check else "No tool check is required. ")
                            + f"Insight: {verification['insight']} Feedback: {verification['feedback']} "
                            "Then submit `answer`; the next answer will terminate without another review."
                        )
                        continue

                step_record = OrchestratorStepRecord(
                    step_index=step_index,
                    thought=model_step.thought,
                    action=model_step.action,
                    action_input=model_step.action_input,
                    raw_response=raw_response,
                    observation=observation,
                    ok=tool_result.ok,
                )
                if tool_result.is_terminal:
                    self._state.answer = tool_result.answer
                    self._verification_active = False
                self._record_step(step_record)

                # 工具执行成功（非 __error__），重置连续错误计数器
                if tool_result.ok:
                    self._consecutive_errors.clear()
                elif (
                    model_step.action == "answer"
                    and isinstance(tool_result.content, dict)
                    and tool_result.content.get("status") == "blocked"
                ):
                    reason = str(tool_result.content.get("reason", ""))
                    if reason == "answer_columns_do_not_match_expected_metric_contract":
                        self._pending_runtime_hints.append(
                            "\n\nFINAL ANSWER COLUMN CONTRACT GUARD: The last `answer` call was blocked "
                            "because its columns do not match the metric columns required by the question. "
                            "Return the exact source-grain wide table with the expected columns; do not "
                            "submit a long `Industry, Value` table, do not add context columns, and do not aggregate."
                        )
                    elif reason == "answer_row_count_does_not_match_requested_top_n":
                        self._pending_runtime_hints.append(
                            "\n\nFINAL ANSWER TOP-N GUARD: The requested result is ranked and truncated. "
                            "Return exactly the row count reported by the guard after applying the "
                            "required sort and limit. Do not return every pre-ranking candidate, and "
                            "do not repeat an unchanged blocked answer."
                        )
                    else:
                        self._pending_runtime_hints.append(
                            "\n\nFINAL ANSWER COMPLETENESS GUARD: The last `answer` call was blocked "
                            "because recent source evidence indicates more rows than the submitted table. "
                            "Continue extraction from the exact source, preserve empty cells as empty strings, "
                            "and submit only when the row count matches the source/keyword count."
                        )
                elif (
                    model_step.action == "execute_python"
                    and isinstance(tool_result.content, dict)
                    and tool_result.content.get("syntax_error")
                ):
                    syntax_error = tool_result.content.get("syntax_error", {})
                    line = syntax_error.get("lineno", "?") if isinstance(syntax_error, dict) else "?"
                    offset = syntax_error.get("offset", "?") if isinstance(syntax_error, dict) else "?"
                    self._pending_runtime_hints.append(
                        "\n\nPYTHON SYNTAX GUARD: The last `execute_python` call did not run because "
                        f"the code has a SyntaxError at line {line}, column {offset}. Fix that exact "
                        "line before retrying. Do not resend the same code, and do not include markdown "
                        "fences or JSON wrappers inside `action_input.code`."
                    )

                if tool_result.is_terminal:
                    break

                if self._verification_active and tool_result.ok:
                    self._verification_tool_checks += 1

            except Exception as exc:
                # ---- 错误重试熔断机制 ----
                # 提取错误特征 key（action + action_input 的摘要）
                _model_step = locals().get('model_step')
                if _model_step is not None:
                    current_action = _model_step.action
                    current_input = str(_model_step.action_input)[:200]
                else:
                    current_action = "parse_error"
                    current_input = str(exc)[:200]
                error_key = f"{current_action}:{current_input[:200]}"

                self._consecutive_errors.append({
                    "error_key": error_key,
                    "action": current_action,
                    "step_index": step_index,
                    "error": str(exc),
                })

                # 统计相同 error_key 的出现次数
                same_error_count = sum(1 for e in self._consecutive_errors if e["error_key"] == error_key)
                consecutive_total = len(self._consecutive_errors)

                observation = {
                    "ok": False,
                    "error": str(exc),
                }
                
                step_record = OrchestratorStepRecord(
                    step_index=step_index,
                    thought="",
                    action="__error__",
                    action_input={},
                    raw_response=raw_response,
                    observation=observation,
                    ok=False,
                )
                self._record_step(step_record)

                # 判断是否要注入策略切换信号
                if same_error_count >= 2:
                    # 超过 2 次相同错误 → 强制切换策略
                    force_switch_hint = (
                        f"\n\n🚫 CRITICAL: You have failed {same_error_count} times "
                        f"on `{current_action}` with the same input. "
                        f"This approach is NOT WORKING. You MUST try a completely different strategy.\n"
                        f"Alternative approaches to consider:\n"
                        f"- Use `execute_python` to list/scan files before reading them\n"
                        f"- Use `inspect_sqlite_schema` and `execute_sql` to query the SQLite database\n"
                        f"- Check `knowledge.md` for table definitions\n"
                        f"- If you have enough data, submit your answer now with the information you have"
                    )
                    self._pending_runtime_hints.append(force_switch_hint)

                # 连续 4+ 次错误说明可能存在系统性问题。相同错误也必须
                # 进入总量熔断，否则会在每一步重复同一个解析失败直到耗尽预算。
                if consecutive_total >= 4:
                    give_up_hint = (
                        f"\n\n⚠️ WARNING: You have encountered {consecutive_total} consecutive errors. "
                        f"The current approach may be fundamentally flawed. "
                        f"Consider submitting an answer with what you have, or try a radically different strategy."
                    )
                    if consecutive_total >= 5:
                        # 严重：自动结束，避免 infinite loop
                        self._state.failure_reason = f"Too many consecutive errors ({consecutive_total}). Last error: {exc}"
                        break
                    self._pending_runtime_hints.append(give_up_hint)

        if self._state.answer is None and self._state.failure_reason is None:
            if self._candidate_answer is not None:
                # A review is advisory and must not turn a valid answer into an
                # empty result merely because the model failed to resubmit in time.
                self._state.answer = self._candidate_answer
                self._verification_active = False
                self._write_trace_snapshot()
            else:
                self._state.failure_reason = "Orchestrator did not submit an answer within max_steps."
                self._write_trace_snapshot()

        return OrchestratorRunResult(
            task_id=task.task_id,
            answer=self._state.answer,
            steps=self._combined_steps(),
            failure_reason=self._state.failure_reason,
            subagent_count=len(self._subagents),
        )
