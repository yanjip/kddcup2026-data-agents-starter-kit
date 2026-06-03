from __future__ import annotations
import base64
import os
from pathlib import Path
import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Protocol

from openai import APIError, AsyncOpenAI, BadRequestError, RateLimitError

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ModelMessage:
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class ModelStep:
    thought: str
    action: str
    action_input: dict[str, Any]
    raw_response: str


def estimate_tokens(text: str) -> float:
    """Estimate token count from text length with a CJK-aware heuristic."""
    tokens = 0.0
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            tokens += 0.6
        else:
            tokens += 0.3
    return tokens


def truncate_text_from_start(text: str, max_tokens: float) -> str:
    """Trim text from the start, preserving the most recent tail."""
    tokens = 0.0
    start = len(text)
    for i in range(len(text) - 1, -1, -1):
        ch = text[i]
        if "\u4e00" <= ch <= "\u9fff":
            tokens += 0.6
        else:
            tokens += 0.3
        if tokens > max_tokens:
            start = i + 1
            break
    return text[start:]


class ModelAdapter(Protocol):
    async def complete(self, messages: list[ModelMessage], context_dir: Path | None = None) -> str:
        raise NotImplementedError
    
    async def summarize_video(self, context_dir: Path) -> str | None:
        """获取视频摘要，重点关注数值信息"""
        raise NotImplementedError
    
    async def query_video(self, question: str, context_dir: Path) -> str | None:
        """发送完整视频+问题，获取模型回答"""
        raise NotImplementedError


class OpenAIModelAdapter:
    def __init__(
        self,
        *,
        model: str,
        api_base: str,
        api_key: str,
        temperature: float,
        max_input_length: int | None = None,
    ) -> None:
        self.model = model
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.max_input_length = max_input_length
        self._client: AsyncOpenAI | None = None

    @property
    def client(self) -> AsyncOpenAI:
        if self._client is None:
            if not self.api_key:
                raise RuntimeError("Missing model API key in config.agent.api_key.")
            self._client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.api_base,
            )
        return self._client
    
    async def close(self) -> None:
        """Close the async client to prevent 'Event loop is closed' warnings."""
        if self._client is not None:
            await self._client.close()
            self._client = None

    def _find_and_encode_video(self, context_dir: Path) -> str | None:
        """查找并编码视频文件"""
        video_dir = context_dir / "video"
        if not video_dir.exists() or not video_dir.is_dir():
            return None
        
        video_extensions = [".mp4", ".avi", ".mov", ".mkv", ".webm"]
        for ext in video_extensions:
            video_files = list(video_dir.glob(f"*{ext}"))
            if video_files:
                video_path = video_files[0]
                logger.info(f"Found video file: {video_path}")
                video_b64 = base64.b64encode(video_path.read_bytes()).decode("utf-8")
                logger.info(f"Video encoded, size: {len(video_b64)} chars")
                return video_b64
        return None

    async def summarize_video(self, context_dir: Path, task_question: str) -> str | None:
        """获取视频摘要，重点关注和任务相关的数值信息"""
        video_b64 = self._find_and_encode_video(context_dir)
        if not video_b64:
            logger.info("No video found to summarize")
            return None
        
        logger.info("Generating video summary...")
        
        # 构建只获取视频摘要的请求，加入任务问题
        summary_prompt = f"""请详细分析这个视频，重点关注与以下任务相关的信息：

任务问题：
{task_question}

请从视频中提取：
1. 视频的整体内容概述
2. 所有与任务相关的数值信息（包括数字、阈值、比例、准入条件等）
3. 关键时间点或年份
4. 重要的规则或条件

请用清晰的结构化格式输出，重点突出所有与任务相关的数值信息。"""

        max_retries = 5
        for attempt in range(1, max_retries + 1):
            try:
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "video_url",
                                "video_url": {
                                    "url": f"data:video/mp4;base64,{video_b64}",
                                },
                            },
                            {
                                "type": "text",
                                "text": summary_prompt,
                            },
                        ],
                    }
                ]
                
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    extra_body={"enable_thinking": True},
                    temperature=0.0
                )
                
                choices = response.choices or []
                if choices and choices[0].message.content:
                    summary = choices[0].message.content
                    logger.info(f"Video summary generated, length: {len(summary)} chars")
                    return summary
                
            except Exception as exc:
                logger.warning(f"Video summary failed (attempt {attempt}/{max_retries}): {exc}")
                if attempt < max_retries:
                    await asyncio.sleep(2 * attempt)
        
        logger.error("Failed to generate video summary after multiple attempts")
        return None

    async def query_video(self, question: str, context_dir: Path) -> str | None:
        """发送完整视频+问题，获取模型回答"""
        video_b64 = self._find_and_encode_video(context_dir)
        if not video_b64:
            logger.info("No video found to query")
            return None
        
        logger.info("Querying video with question...")
        
        max_retries = 5
        for attempt in range(1, max_retries + 1):
            try:
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "video_url",
                                "video_url": {
                                    "url": f"data:video/mp4;base64,{video_b64}",
                                },
                            },
                            {
                                "type": "text",
                                "text": question,
                            },
                        ],
                    }
                ]
                
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    extra_body={"enable_thinking": True},
                    temperature=0.0
                )
                
                choices = response.choices or []
                if choices and choices[0].message.content:
                    result = choices[0].message.content
                    logger.info(f"Video query result, length: {len(result)} chars")
                    return result
                
            except Exception as exc:
                logger.warning(f"Video query failed (attempt {attempt}/{max_retries}): {exc}")
                if attempt < max_retries:
                    await asyncio.sleep(2 * attempt)
        
        logger.error("Failed to query video after multiple attempts")
        return None

    async def complete(self, messages: list[ModelMessage], context_dir: Path | None = None) -> str:
        messages = self._truncate_messages(messages)
        max_retries = 8
        last_exception = None

        for attempt in range(1, max_retries + 1):
            try:
                # 简单构建消息列表
                api_messages = []
                for message in messages:
                    api_messages.append({"role": message.role, "content": message.content})

                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=api_messages,
                    extra_body={"enable_thinking": True},
                    temperature=self.temperature
                )

                choices = response.choices or []
                if not choices:
                    raise RuntimeError("Model response missing choices.")
                content = choices[0].message.content
                if not isinstance(content, str):
                    raise RuntimeError("Model response missing text content.")
                return content

            except BadRequestError as exc:
                # 400 永久错误（如 input 超长）：不重试，直接抛出
                logger.error(f"BadRequest 400 (permanent, no retry): {exc}")
                raise RuntimeError(f"Model request failed (400 BadRequest): {exc}") from exc
            except RateLimitError as exc:
                # 429 限流专用：长退避，给 API 配额恢复时间
                last_exception = exc
                if attempt < max_retries:
                    wait_time = 15 * attempt  # 15s, 30s, 45s...
                    logger.warning(f"Rate limit 429 (attempt {attempt}/{max_retries}). Waiting {wait_time}s...")
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(f"Rate limit persisted after {max_retries} attempts: {exc}")
                    raise RuntimeError(f"Model request failed after {max_retries} attempts: {exc}") from exc
            except APIError as exc:
                last_exception = exc
                if attempt < max_retries:
                    logger.warning(f"Model request failed (attempt {attempt}/{max_retries}): {exc}. Retrying...")
                    await asyncio.sleep(2 * attempt)
                else:
                    logger.error(f"Model request failed after {max_retries} attempts: {exc}")
                    raise RuntimeError(f"Model request failed after {max_retries} attempts: {exc}") from exc
            except Exception as exc:
                last_exception = exc
                if attempt < max_retries:
                    logger.warning(f"Model request failed (attempt {attempt}/{max_retries}): {exc}. Retrying...")
                    await asyncio.sleep(2 * attempt)
                else:
                    logger.error(f"Model request failed after {max_retries} attempts: {exc}")
                    raise RuntimeError(f"Model request failed after {max_retries} attempts: {exc}") from exc

    @staticmethod
    def _estimate_tokens(text: str) -> float:
        """基于字符数估算 token 数：中文字符≈0.6，其他字符≈0.3"""
        return estimate_tokens(text)

    @staticmethod
    def _truncate_text(text: str, max_tokens: float) -> str:
        """从文本开头截断，保留尾部，使估算 token 不超过限制"""
        return truncate_text_from_start(text, max_tokens)

    def _truncate_messages(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        """如果消息总长度超出限制，保留 system prompt 和最近的历史"""
        if not self.max_input_length or not messages:
            return messages

        total = sum(self._estimate_tokens(m.content) for m in messages)
        if total <= self.max_input_length:
            return messages

        logger.warning(
            f"Input length estimated {total:.0f} tokens exceeds limit {self.max_input_length}, "
            f"truncating from {len(messages)} messages..."
        )

        # 优先保留 system prompt
        if messages[0].role == "system":
            system_msg = messages[0]
            system_tokens = self._estimate_tokens(system_msg.content)

            if system_tokens > self.max_input_length:
                truncated = self._truncate_text(system_msg.content, self.max_input_length)
                return [ModelMessage(role="system", content=truncated)]

            remaining = self.max_input_length - system_tokens
            history = messages[1:]
            result = [system_msg]
        else:
            remaining = self.max_input_length
            history = messages
            result = []

        # 从后往前保留历史消息
        kept = []
        for msg in reversed(history):
            msg_tokens = self._estimate_tokens(msg.content)
            if msg_tokens <= remaining:
                kept.insert(0, msg)
                remaining -= msg_tokens
            else:
                # 尝试截断最近一条放不下的消息
                if not kept and remaining > 0:
                    truncated = self._truncate_text(msg.content, remaining)
                    if truncated:
                        kept.insert(0, ModelMessage(role=msg.role, content=truncated))
                break

        return result + kept


class ScriptedModelAdapter:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    async def complete(self, messages: list[ModelMessage], context_dir: Path | None = None) -> str:
        del messages, context_dir
        if not self._responses:
            raise RuntimeError("No scripted model responses remaining.")
        return self._responses.pop(0)
    
    async def summarize_video(self, context_dir: Path, task_question: str) -> str | None:
        del context_dir, task_question
        return None
    
    async def query_video(self, question: str, context_dir: Path) -> str | None:
        del question, context_dir
        return None
