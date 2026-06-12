from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from data_agent_baseline.agents.context_compression import build_messages_with_compressed_steps
from data_agent_baseline.agents.model import ModelAdapter, ModelMessage
from data_agent_baseline.agents.parser import parse_model_step
from data_agent_baseline.agents.prompt import (
    ORCHESTRATOR_RESPONSE_EXAMPLES,
    build_orchestrator_system_prompt,
    build_task_prompt,
)
from data_agent_baseline.agents.subagent import ForkRequest, ForkResult, SubAgent, SubAgentConfig
from data_agent_baseline.tools.registry import ToolRegistry, create_default_tool_registry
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
    ) -> None:
        self.model = model
        self.tools = tools
        self.config = config
        self._subagents: list[SubAgent] = []
        self._state = OrchestratorRuntimeState()
        self._pending_subagent_requests: list[ForkRequest] = []  # 待执行的 subagent 请求
        self._subagent_results: dict[str, ForkResult] = {}  # subagent 执行结果
        self._consecutive_errors: list[dict[str, Any]] = []  # 连续错误追踪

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
            subagent_context = "\n\n## SubAgent Results (USE THESE for your final answer):\n"
            for subagent in self._subagents:
                subagent_context += f"\n### {subagent.name}\n"
                subagent_context += f"Steps taken: {len(subagent.state.steps)}\n"
                if subagent.state.answer:
                    # 结构化展示 answer，方便 LLM 提取
                    answer_dict = subagent.state.answer.to_dict()
                    subagent_context += f"Status: SUCCESS\n"
                    subagent_context += f"Result columns: {answer_dict.get('columns', [])}\n"
                    subagent_context += f"Result rows: {answer_dict.get('rows', [])}\n"
                elif subagent.state.failure_reason:
                    subagent_context += f"Status: FAILED - {subagent.state.failure_reason}\n"
                    # 尝试从失败 sub-agent 的最后成功步骤中抢救部分结果
                    partial_outputs = []
                    for step in reversed(subagent.state.steps):
                        if step.action == "__error__":
                            continue
                        if step.action == "execute_python" and step.ok:
                            obs = step.observation
                            if isinstance(obs, dict) and isinstance(obs.get("content"), dict):
                                output = obs["content"].get("output", "")
                                if output.strip():
                                    partial_outputs.append(f"  Step {step.step_index} ({step.action}) output:\n{output[:3000]}")
                                    break  # 只取最后一个成功步骤
                    if partial_outputs:
                        subagent_context += "Partial results salvaged:\n" + "\n".join(partial_outputs) + "\n"
                else:
                    subagent_context += f"Status: INCOMPLETE\n"
            subagent_context += "\nIMPORTANT: Use the successful SubAgent results above to compose your final answer. Do NOT ignore them.\n"
            messages.append(ModelMessage(role="user", content=subagent_context))

        return messages

    def _filter_messages_for_subagent(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        """过滤消息列表，移除会让 SubAgent 误认自己是主 agent 的内容。

        具体移除：
        1. Orchestrator 的 system prompt（SubAgent 有自己的 system prompt）
        2. 所有包含 fork_subagent 调用的历史记录（assistant + 对应 observation）
        """
        filtered: list[ModelMessage] = []
        i = 0
        while i < len(messages):
            msg = messages[i]
            # 跳过 Orchestrator 的 system prompt
            if msg.role == "system":
                i += 1
                continue

            # 如果 assistant 消息包含 fork_subagent，跳过它及对应的 user observation
            if msg.role == "assistant" and "fork_subagent" in msg.content:
                i += 1
                # 跳过对应的 observation（下一个 user 消息）
                if i < len(messages) and messages[i].role == "user":
                    i += 1
                continue

            filtered.append(msg)
            i += 1

        return filtered

    async def _create_subagent(self, task: PublicTask, fork_request: ForkRequest, subagent_name: str) -> ForkResult:
        """创建并运行单个 subagent（异步执行）"""
        inherited_messages = self._build_messages(task)
        inherited_messages = self._filter_messages_for_subagent(inherited_messages)

        # SubAgent 不应该能 fork 其他 subagent，创建不包含 fork_subagent 的工具注册表
        subagent_tools = create_default_tool_registry(include_fork_subagent=False)

        subagent = SubAgent(
            name=subagent_name,
            model=self.model,
            tools=subagent_tools,
            config=SubAgentConfig(max_steps=self.config.max_subagent_steps, name=subagent_name),
            inherited_messages=inherited_messages,
        )
        self._subagents.append(subagent)

        # 使用 SimpleNamespace 创建轻量级任务对象
        from types import SimpleNamespace
        sub_task_question = (
            f"{fork_request.task_description}\n\n"
            f"Context: {fork_request.task_context}\n\n"
            f"Expected output: {fork_request.expected_output}"
        )
        sub_task = SimpleNamespace(
            task_id=f"{task.task_id}_{subagent_name}",
            question=sub_task_question,
            context_dir=task.context_dir,
            difficulty=task.difficulty,
            _video_summary=getattr(task, "_video_summary", None),  # Pass along video summary
        )
        return await subagent.run(sub_task)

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
                
                # 检查子 agent 是否有有效的 answer，并且不是部分结果（部分结果不应该作为最终候选答案）
                if result.success and not result.is_partial and hasattr(result, 'result') and result.result:
                    result_obj = result.result
                    if hasattr(result_obj, 'columns') and hasattr(result_obj, 'rows'):
                        if self._state.answer is None:
                            logger.info(f"Using answer from subagent {subagent_name} as candidate final answer")
                            self._state.answer = result_obj

        return processed_results

    async def run(self, task: PublicTask) -> OrchestratorRunResult:
        self._state = OrchestratorRuntimeState()
        self._subagents = []
        self._consecutive_errors = []
        self._pending_subagent_requests = []

        # Track if fork_subagent has been used (for hard/extreme tasks)
        is_hard_or_extreme = task.difficulty.lower() in ("hard", "extreme")
        fork_subagent_used = False
        fork_reminder_count = 0  # 限制 fork_subagent 强制提醒次数，避免反复提醒浪费步骤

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
            self._state.steps.append(video_step_record)
            current_step_index += 1

        # 从 current_step_index 开始后续步骤
        for step_index in range(current_step_index, self.config.max_main_steps + 1):
            # Add urgency reminder when approaching max steps (last 8 steps)
            remaining_steps = self.config.max_main_steps - step_index + 1
            if remaining_steps <= 8:
                urgency_message = (
                    f"\n\n URGENT: You have only {remaining_steps} step(s) remaining out of {self.config.max_main_steps} total steps. "
                    f"You MUST submit your final answer using the 'answer' tool in the next step(s). "
                    f"If you do not submit an answer within the remaining steps, the task will fail.\n\n"
                    f"## FINAL CHECK - Original Question:\n{task.question}\n\n"
                    f"Before calling 'answer', VERIFY:\n"
                    f"1. Columns match EXACTLY what the question asks for — no extra columns, no missing columns\n"
                    f"2. Units are correct: if the source data uses 亿元 (100M CNY) but the expected answer unit is 元, "
                    f"convert by multiplying values by 10^8 (100,000,000)\n"
                    f"3. NO extra identifier/id/code columns beyond what the question explicitly requests\n"
                    f"4. Numeric values use full precision (no rounding unless the question specifies)\n"
                    f"5. Column names use the exact terminology from the question or source schema"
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
                self._state.steps.append(step_record)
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
                        self._state.steps.append(step_record)

                        # 向 LLM 发送明确的提示
                        failure_message = (
                            f"\n\n⚠️ SubAgent limit reached: You have used all {self.config.max_subagents} subagents. "
                            f"You CANNOT fork more subagents. Please use other tools (execute_python, execute_sql, etc.) "
                            f"to complete the task or submit your answer with current information."
                        )
                        messages.append(ModelMessage(role="user", content=failure_message))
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
                    self._state.steps.append(step_record)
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
                    self._state.steps.append(step_record)
                    
                    # Add observation to messages
                    obs_str = str(observation)
                    messages.append(ModelMessage(role="user", content=f"Observation: {obs_str}"))
                    continue

                # Runtime enforcement: hard/extreme tasks MUST use fork_subagent (最多提醒1次)
                if is_hard_or_extreme and not fork_subagent_used and fork_reminder_count < 1 and step_index >= 3:
                    fork_reminder_count += 1
                    logger.warning(f"Hard/extreme task not using fork_subagent at step {step_index}. Injecting mandatory reminder.")

                    forced_reminder = (
                        "\n\n⚠️ CRITICAL REMINDER: This is a HARD/EXTREME difficulty task. "
                        "You MUST use fork_subagent to delegate sub-tasks. "
                        "You have NOT used any subagent yet. "
                        "Please fork at least one subagent NOW to proceed with parallel processing. "
                        "Do NOT attempt to solve this entirely by yourself."
                    )
                    messages.append(ModelMessage(role="user", content=forced_reminder))

                    # Re-generate response with the reminder
                    raw_response = await self.model.complete(messages, task.context_dir)
                    try:
                        model_step = parse_model_step(raw_response)
                        if model_step.action == "fork_subagent":
                            fork_subagent_used = True
                            task_desc = model_step.action_input.get("task_description", "")
                            task_ctx = model_step.action_input.get("task_context", "")
                            expected_out = model_step.action_input.get("expected_output", "")

                            fork_request = ForkRequest(
                                task_description=task_desc,
                                task_context=task_ctx,
                                expected_output=expected_out
                            )
                            self._pending_subagent_requests.append(fork_request)
                            logger.info(f"Queued subagent request after reminder: {task_desc[:50]}...")

                            observation = {
                                "ok": True,
                                "tool": "fork_subagent",
                                "status": "queued",
                                "message": f"Subagent request queued. Total pending: {len(self._pending_subagent_requests)}",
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
                            self._state.steps.append(step_record)
                            continue
                    except Exception as e:
                        logger.error(f"Failed to parse model response after reminder: {e}")

                # 如果有待执行的 subagent 请求，先并行执行它们
                if self._pending_subagent_requests and model_step.action != "fork_subagent":
                    logger.info(f"Executing {len(self._pending_subagent_requests)} pending subagents before {model_step.action}")
                    parallel_results = await self._execute_pending_subagents_parallel(task)

                    # 添加 subagent 执行结果到观察
                    subagent_observation = {
                        "ok": all(r.success for r in parallel_results),
                        "tool": "parallel_subagents_completed",
                        "subagent_count": len(parallel_results),
                        "successful_count": sum(1 for r in parallel_results if r.success),
                        "partial_count": sum(1 for r in parallel_results if getattr(r, 'is_partial', False)),
                        "results": [
                            {
                                "subagent_name": r.subagent_name,
                                "success": r.success,
                                "result": r.result,
                                "is_partial": getattr(r, 'is_partial', False),
                                # 如果 result 是 AnswerTable，显示更多详细信息
                                "result_details": {
                                    "is_answer_table": hasattr(r.result, 'columns') and hasattr(r.result, 'rows'),
                                    "column_count": len(r.result.columns) if (hasattr(r.result, 'columns')) else None,
                                    "row_count": len(r.result.rows) if (hasattr(r.result, 'rows')) else None
                                } if hasattr(r, 'result') and r.result else None,
                                "error": r.error,
                            }
                            for r in parallel_results
                        ],
                    }
                    self._state.steps.append(
                        OrchestratorStepRecord(
                            step_index=step_index,
                            thought=f"[PARALLEL SUBAGENTS] Executed {len(parallel_results)} subagents in parallel",
                            action="parallel_subagents_completed",
                            action_input={},
                            raw_response=f'```json\n{{"thought": "Parallel subagents completed execution.", "action": "parallel_subagents_completed", "action_input": {{}}}}\n```',
                            observation=subagent_observation,
                            ok=subagent_observation["ok"],
                        )
                    )

                    # 如果 subagent 执行失败或只有部分完成，给出明确提示，让主 agent 可以重新规划
                    partial_count = subagent_observation.get("partial_count", 0)
                    if partial_count > 0:
                        partial_details = []
                        for r in parallel_results:
                            if getattr(r, 'is_partial', False):
                                partial_details.append(f"{r.subagent_name}: reached max steps — partial summary available in result")
                        if partial_details:
                            re_plan_message = (
                                f"\n\n⚠️ Some SubAgents ran out of steps and only partially completed:\n"
                                + "\n".join(partial_details) +
                                f"\n\nYou have {self.config.max_subagents - len(self._subagents)} subagent slot(s) remaining."
                                f"\nYou can re-fork these sub-tasks with smaller scope, or use other tools to complete what's missing."
                                f"\nReview the partial results above and re-plan as needed."
                            )
                            messages.append(ModelMessage(role="user", content=re_plan_message))
                    elif not subagent_observation["ok"]:
                        failure_details = []
                        failure_types = set()  # 收集失败类型
                        for r in parallel_results:
                            if not r.success and r.error:
                                failure_details.append(f"{r.subagent_name}: {r.error}")
                                # 分类失败类型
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
                            # 根据失败类型生成具体建议
                            suggestions = []
                            if "missing_file" in failure_types:
                                suggestions.append(
                                    "- The file path used by subagent does not exist. Try using `execute_python` to list actual files, "
                                    "or query the SQLite database instead (rows from CSV may have been loaded into SQLite tables)."
                                )
                            if "unknown_tool" in failure_types:
                                suggestions.append(
                                    "- Subagent tried an invalid tool. Check the tool name and use available tools only."
                                )
                            if "sql_error" in failure_types:
                                suggestions.append(
                                    "- Check available SQLite tables with `inspect_sqlite_schema` first, then query with correct table/column names."
                                )
                            if "timeout" in failure_types:
                                suggestions.append(
                                    "- The sub-task was too complex for a subagent. Try breaking it into simpler queries yourself."
                                )
                            if not suggestions:
                                suggestions.append(
                                    "- Try using `execute_python` or `inspect_sqlite_schema` + `execute_sql` directly instead of subagents."
                                )
                            failure_message = (
                                f"\n\n⚠️ SubAgent failures detected:\n"
                                + "\n".join(failure_details) +
                                f"\n\nSuggested alternative approaches:\n"
                                + "\n".join(suggestions) +
                                f"\n\nYou have used {len(self._subagents)}/{self.config.max_subagents} subagents. "
                                f"Please use other tools to complete the task or submit your answer with current information."
                            )
                            messages.append(ModelMessage(role="user", content=failure_message))

                    # 关键修复：如果模型试图在 subagent 结果返回前提交 answer，拦截此操作
                    # 让模型看到 subagent 结果后再决定是否提交
                    if model_step.action == "answer":
                        logger.info("Intercepted premature answer while pending subagents just completed. Providing subagent results instead.")
                        intercepted_observation = {
                            "ok": True,
                            "tool": "answer_intercepted",
                            "message": "Your answer was intercepted because subagent results just became available. "
                                       "Review the subagent results above and submit your final answer.",
                            "subagent_summary": {
                                "total": len(parallel_results),
                                "successful": sum(1 for r in parallel_results if r.success),
                                "failed": sum(1 for r in parallel_results if not r.success),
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
                        self._state.steps.append(step_record)
                        continue

                tool_result = self.tools.execute(task, model_step.action, model_step.action_input)
                observation = {
                    "ok": tool_result.ok,
                    "tool": model_step.action,
                    "content": tool_result.content,
                }

                step_record = OrchestratorStepRecord(
                    step_index=step_index,
                    thought=model_step.thought,
                    action=model_step.action,
                    action_input=model_step.action_input,
                    raw_response=raw_response,
                    observation=observation,
                    ok=tool_result.ok,
                )
                self._state.steps.append(step_record)

                # 工具执行成功（非 __error__），重置连续错误计数器
                if tool_result.ok:
                    self._consecutive_errors.clear()

                if tool_result.is_terminal:
                    self._state.answer = tool_result.answer
                    break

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
                self._state.steps.append(step_record)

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
                    messages.append(ModelMessage(role="user", content=force_switch_hint))

                # 连续 4+ 次不同错误 → 可能是系统性问题，建议提交
                if consecutive_total >= 4 and same_error_count < 2:
                    give_up_hint = (
                        f"\n\n⚠️ WARNING: You have encountered {consecutive_total} consecutive errors. "
                        f"The current approach may be fundamentally flawed. "
                        f"Consider submitting an answer with what you have, or try a radically different strategy."
                    )
                    if consecutive_total >= 5:
                        # 严重：自动结束，避免 infinite loop
                        self._state.failure_reason = f"Too many consecutive errors ({consecutive_total}). Last error: {exc}"
                        break
                    messages.append(ModelMessage(role="user", content=give_up_hint))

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

        if self._state.answer is None and self._state.failure_reason is None:
            self._state.failure_reason = "Orchestrator did not submit an answer within max_steps."

        return OrchestratorRunResult(
            task_id=task.task_id,
            answer=self._state.answer,
            steps=all_steps,
            failure_reason=self._state.failure_reason,
            subagent_count=len(self._subagents),
        )
