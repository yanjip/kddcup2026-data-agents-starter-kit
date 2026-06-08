# DataAgent-Bench Agent

## Overview

This is the baseline ReAct-style agent for the KDD Cup 2026 DataAgent-Bench challenge. The agent reads data tasks, performs reasoning and tool use in a loop, and outputs predictions.

## Architecture

The agent follows a ReAct (Reasoning + Acting) pattern with the following components:

- **Orchestrator**: Main agent that coordinates task execution, can fork subagents for parallel work
- **SubAgent**: Worker agents that handle specific subtasks delegated by the orchestrator
- **Tools**: Available actions the agent can take during execution

## Available Tools

| Tool | Description |
|------|-------------|
| `read_file` | Read file contents from the task context directory |
| `write_file` | Write content to a file |
| `list_files` | List files in a directory |
| `execute_python` | Execute Python code for computation |
| `execute_sql` | Execute SQL queries against SQLite databases |
| `answer` | Submit the final answer |

## Configuration

Agent behavior is controlled via YAML config files in `configs/`:

```yaml
agent:
  model: <model_name>           # LLM model to use
  api_base: <api_url>           # API endpoint
  api_key: <api_key>            # API authentication key
  max_main_steps: 30            # Max steps for orchestrator
  max_subagent_steps: 20        # Max steps per subagent
  max_subagents: 3              # Max concurrent subagents
  temperature: 0.25             # Sampling temperature
```

## Usage

```bash
# Run the baseline agent
uv run dabench run-benchmark --config configs/react_baseline.example.yaml

# Run a single task
uv run dabench run-task --config configs/react_baseline.example.yaml --task-id <id>
```

## Output

Results are written to `artifacts/runs/<run_id>/` with:
- `trace.json` - Full execution trace with all steps
- `prediction.csv` - Final answer submission

## Key Principles

1. **All computation via tools**: Never do arithmetic or data processing mentally - always use `execute_python`
2. **Inspect before assuming**: Always check available files before making assumptions about data sources
3. **Handle errors**: If a tool fails, read the error and adjust the approach
4. **Avoid double-counting**: Use `DISTINCT` or `set()` for relationship counts
5. **Preserve nulls**: Keep empty/null values as-is, don't substitute with other data
