from __future__ import annotations

import json
from collections import Counter
from typing import Any


class RetryPolicy:
    """Small loop guard shared by normal work and the bounded verification phase."""

    DATA_ACTIONS = {"execute_python", "execute_sql", "execute_context_sql", "execute_sqlite_query"}

    def __init__(self) -> None:
        self._exact: Counter[str] = Counter()
        self.data_action_streak = 0
        self._stalled_method: str | None = None
        self._last_data_action: str | None = None

    def start_verification_phase(self) -> None:
        self._exact.clear()
        self.data_action_streak = 0
        self._stalled_method = None
        self._last_data_action = None

    def _key(self, action: str, action_input: dict[str, Any]) -> str:
        return f"{action}:{json.dumps(action_input, sort_keys=True, default=str)}"

    def record_action(self, action: str, action_input: dict[str, Any]) -> str | None:
        if action not in self.DATA_ACTIONS:
            self.data_action_streak = 0
            self._last_data_action = None
            return None
        if action == self._last_data_action:
            self.data_action_streak += 1
        else:
            self.data_action_streak = 1
            self._last_data_action = action
        self._exact[self._key(action, action_input)] += 1
        if self.data_action_streak >= 7:
            self._stalled_method = action
            return "METHOD STALL WARNING: this data-access method is no longer making progress; change strategy."
        return None

    def should_block_action(self, action: str, action_input: dict[str, Any]) -> bool:
        return self._exact[self._key(action, action_input)] >= 3 or self._stalled_method == action
