from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class AnswerReview:
    """Parse and bound the model's one-shot review of a candidate answer."""

    max_checks: int = 1

    def prompt(self, question: str, answer: dict[str, Any], evidence: list[dict[str, Any]]) -> str:
        return (
            "Treat this table as a candidate answer, not as a conclusion. Review it once using "
            "the original question and the available evidence. Prefer a cheap reverse check that "
            "could falsify the result (row count, boundary/tie, recomputation, units, or schema). "
            "Do not solve the task again and do not propose more than one tool check. "
            "Evidence hierarchy is strict: the video establishes the rule, threshold, and possibly "
            "examples; a successful query applies that rule to the full task data. Never treat the "
            "number of entities shown in a video example as the expected database result count. "
            "Only reject a complete structured query result when the query itself demonstrably uses "
            "the wrong rule, scope, fields, or grain. Preserve source grain: a bare superlative such "
            "as 'highest fee' ranks native metric rows and does not authorize SUM/AVG/COUNT across "
            "periods or records. Require explicit total, sum, overall, combined, cumulative, average, "
            "count, or an authoritative metric definition before accepting such aggregation. If a "
            "direct metric ranking and an unsupported aggregation disagree, prefer the direct ranking.\n\n"
            f"Question:\n{question}\n\n"
            f"Candidate answer:\n{json.dumps(answer, ensure_ascii=False, default=str)}\n\n"
            f"Recent evidence:\n{json.dumps(evidence[-8:], ensure_ascii=False, default=str)}\n\n"
            "Return JSON only with: verdict (supported|questionable|incorrect), checks (array), "
            "insight (string), feedback (string). Each check has goal, method, expected_signal."
        )

    def parse(self, raw: str) -> dict[str, Any]:
        match = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, re.I | re.S)
        text = match.group(1) if match else raw.strip()
        try:
            payload = json.loads(text)
            if not isinstance(payload, dict):
                raise ValueError("review is not an object")
        except (json.JSONDecodeError, ValueError):
            return self.unavailable("Review response was not valid JSON.")

        verdict = str(payload.get("verdict", "questionable")).lower()
        if verdict not in {"supported", "questionable", "incorrect"}:
            verdict = "questionable"
        raw_checks = payload.get("checks", [])
        checks = []
        if isinstance(raw_checks, list):
            for item in raw_checks[: max(0, self.max_checks)]:
                if isinstance(item, dict):
                    checks.append({
                        "goal": str(item.get("goal", "")),
                        "method": str(item.get("method", "")),
                        "expected_signal": str(item.get("expected_signal", "")),
                    })
        return {
            "verdict": verdict,
            "checks": checks,
            "insight": str(payload.get("insight", "")),
            "feedback": str(payload.get("feedback", "")) or "Review the candidate once, then finalize.",
        }

    @staticmethod
    def unavailable(reason: str) -> dict[str, Any]:
        return {
            "verdict": "unavailable",
            "checks": [],
            "insight": "",
            "feedback": reason + " Keep the validated candidate and finalize without another review.",
        }
