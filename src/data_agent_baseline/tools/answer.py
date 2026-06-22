"""Answer-related constants and utilities for the data agent baseline.

These constants control answer validation behavior and are used to pass
metadata through the tool action_input dictionary.
"""

from data_agent_baseline.tools.registry import (
    ANSWER_EXPECTED_FINAL_ROWS_KEY,
    ANSWER_KEEP_COLUMNS_KEY,
    ANSWER_REQUIRES_SCALAR_KEY,
    ANSWER_VALIDATION_CONTEXT_KEY,
)

__all__ = [
    "ANSWER_EXPECTED_FINAL_ROWS_KEY",
    "ANSWER_KEEP_COLUMNS_KEY",
    "ANSWER_REQUIRES_SCALAR_KEY",
    "ANSWER_VALIDATION_CONTEXT_KEY",
]