from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _default_dataset_root() -> Path:
    return PROJECT_ROOT / "data" / "public" / "input"


def _default_run_output_dir() -> Path:
    return PROJECT_ROOT / "artifacts" / "runs"


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    root_path: Path = field(default_factory=_default_dataset_root)


@dataclass(frozen=True, slots=True)
class AgentConfig:
    model: str = "gpt-4.1-mini"
    api_base: str = "https://api.openai.com/v1"
    api_key: str = ""
    max_steps: int = 16
    temperature: float = 0.0
    # Orchestrator agent specific config
    max_main_steps: int = 10
    max_subagent_steps: int = 12
    max_subagents: int = 6
    max_input_length: int = 250000  # 模型最大输入长度限制（按字符估算 token）
    # Extra model turns allowed after the first valid candidate answer. A value of
    # zero disables answer verification. Regardless of this value, only one tool
    # check may be executed and a candidate is reviewed at most once.
    answer_verification_max_steps: int = 5


@dataclass(frozen=True, slots=True)
class RunConfig:
    output_dir: Path = field(default_factory=_default_run_output_dir)
    run_id: str | None = None
    max_workers: int = 4
    task_timeout_seconds: int = 600


@dataclass(frozen=True, slots=True)
class AppConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    run: RunConfig = field(default_factory=RunConfig)


def _path_value(raw_value: str | None, default_value: Path) -> Path:
    if not raw_value:
        return default_value
    candidate = Path(raw_value)
    if candidate.is_absolute():
        return candidate
    return (PROJECT_ROOT / candidate).resolve()


def load_app_config(config_path: Path) -> AppConfig:
    payload = yaml.safe_load(config_path.read_text()) or {}
    dataset_defaults = DatasetConfig()
    agent_defaults = AgentConfig()
    run_defaults = RunConfig()

    dataset_payload = payload.get("dataset", {})
    agent_payload = payload.get("agent", {})
    run_payload = payload.get("run", {})

    dataset_config = DatasetConfig(
        root_path=_path_value(dataset_payload.get("root_path"), dataset_defaults.root_path),
    )
    agent_config = AgentConfig(
        model=str(os.environ.get("MODEL_NAME", agent_payload.get("model", agent_defaults.model))),
        api_base=str(os.environ.get("MODEL_API_URL", agent_payload.get("api_base", agent_defaults.api_base))),
        api_key=str(os.environ.get("MODEL_API_KEY", agent_payload.get("api_key", agent_defaults.api_key))),
        max_steps=int(agent_payload.get("max_steps", agent_defaults.max_steps)),
        temperature=float(agent_payload.get("temperature", agent_defaults.temperature)),
        max_main_steps=int(agent_payload.get("max_main_steps", agent_defaults.max_main_steps)),
        max_subagent_steps=int(agent_payload.get("max_subagent_steps", agent_defaults.max_subagent_steps)),
        max_subagents=int(agent_payload.get("max_subagents", agent_defaults.max_subagents)),
        max_input_length=int(agent_payload.get("max_input_length", agent_defaults.max_input_length)),
        answer_verification_max_steps=max(
            0,
            int(agent_payload.get(
                "answer_verification_max_steps",
                agent_defaults.answer_verification_max_steps,
            )),
        ),
    )
    raw_run_id = run_payload.get("run_id")
    run_id = run_defaults.run_id
    if raw_run_id is not None:
        normalized_run_id = str(raw_run_id).strip()
        run_id = normalized_run_id or None

    run_config = RunConfig(
        output_dir=_path_value(run_payload.get("output_dir"), run_defaults.output_dir),
        run_id=run_id,
        max_workers=int(run_payload.get("max_workers", run_defaults.max_workers)),
        task_timeout_seconds=int(run_payload.get("task_timeout_seconds", run_defaults.task_timeout_seconds)),
    )
    return AppConfig(dataset=dataset_config, agent=agent_config, run=run_config)
