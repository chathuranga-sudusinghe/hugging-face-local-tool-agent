"""Rule-based tool routing with a local-model fallback."""

from __future__ import annotations

import re
from collections.abc import Sequence

from llm import InferenceError
from tools import calculator, get_current_time, get_project_info, is_arithmetic_expression


EMPTY_INPUT_MESSAGE = "Please enter a message."
INFERENCE_ERROR_MESSAGE = "The local model could not generate a response. Please try again."

_TIME_PATTERN = re.compile(r"\b(?:time|date)\b", re.IGNORECASE)
_PROJECT_PATTERN = re.compile(r"\bproject\b|\bagent\s+info\b", re.IGNORECASE)


def route_message(message: str) -> str:
    """Choose a tool using whole-word intents and full-expression calculations."""
    normalized = message.strip()
    if is_arithmetic_expression(normalized):
        return "calculator"
    if _TIME_PATTERN.search(normalized):
        return "get_current_time"
    if _PROJECT_PATTERN.search(normalized):
        return "get_project_info"
    return "model"


class SimpleChatAgent:
    """A deliberately small tool agent with bounded in-memory conversation history."""

    def __init__(self, llm, max_history_turns: int = 3):
        if max_history_turns < 0:
            raise ValueError("max_history_turns must be non-negative")
        self.llm = llm
        self.max_history_messages = max_history_turns * 2
        self._history: list[dict[str, str]] = []

    @property
    def history(self) -> Sequence[dict[str, str]]:
        """Return a copy so callers cannot mutate internal history."""
        return tuple(message.copy() for message in self._history)

    def _remember(self, user_message: str, assistant_message: str) -> None:
        if self.max_history_messages == 0:
            return
        self._history.extend(
            [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": assistant_message},
            ]
        )
        self._history = self._history[-self.max_history_messages :]

    def run(self, user_message: str) -> str:
        message = user_message.strip()
        if not message:
            return EMPTY_INPUT_MESSAGE

        route = route_message(message)
        if route == "calculator":
            response = f"Tool used: calculator\nAnswer: {calculator(message)}"
        elif route == "get_current_time":
            response = f"Tool used: get_current_time\nAnswer: {get_current_time()}"
        elif route == "get_project_info":
            response = f"Tool used: get_project_info\nAnswer: {get_project_info()}"
        else:
            try:
                response = self.llm.generate(message, history=self.history)
            except InferenceError:
                return INFERENCE_ERROR_MESSAGE

        self._remember(message, response)
        return response
