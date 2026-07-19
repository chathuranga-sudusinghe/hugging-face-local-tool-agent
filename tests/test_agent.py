import pytest

from agent import (
    EMPTY_INPUT_MESSAGE,
    INFERENCE_ERROR_MESSAGE,
    SimpleChatAgent,
    route_message,
)
from llm import InferenceError


class FakeLLM:
    def __init__(self, responses=None):
        self.responses = iter(responses or ["model response"])
        self.calls = []

    def generate(self, message, *, history=()):
        self.calls.append((message, list(history)))
        return next(self.responses)


class FailingLLM:
    def generate(self, message, *, history=()):
        raise InferenceError("fake failure")


@pytest.mark.parametrize(
    ("message", "route"),
    [
        ("2 * (3 + 4)", "calculator"),
        ("what is the time?", "get_current_time"),
        ("show agent info", "get_project_info"),
        ("tell me about the project", "get_project_info"),
        ("runtime behaviour", "model"),
        ("update this text", "model"),
        ("hello-world", "model"),
        ("what is 2 + 2?", "model"),
    ],
)
def test_route_message_uses_strict_whole_word_rules(message, route):
    assert route_message(message) == route


def test_agent_uses_model_as_fallback():
    llm = FakeLLM(["Hello locally"])
    agent = SimpleChatAgent(llm)

    assert agent.run("hello") == "Hello locally"
    assert llm.calls == [("hello", [])]


def test_agent_rejects_empty_input_without_calling_model():
    llm = FakeLLM()
    agent = SimpleChatAgent(llm)

    assert agent.run("  \t ") == EMPTY_INPUT_MESSAGE
    assert llm.calls == []


def test_agent_returns_friendly_inference_error_and_does_not_remember_it():
    agent = SimpleChatAgent(FailingLLM())

    assert agent.run("hello") == INFERENCE_ERROR_MESSAGE
    assert agent.history == ()


def test_agent_passes_bounded_history_to_model():
    llm = FakeLLM(["one", "two", "three"])
    agent = SimpleChatAgent(llm, max_history_turns=2)

    agent.run("first")
    agent.run("second")
    agent.run("third")

    assert llm.calls[1][1] == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "one"},
    ]
    assert agent.history == (
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "two"},
        {"role": "user", "content": "third"},
        {"role": "assistant", "content": "three"},
    )


def test_tool_response_is_remembered_without_calling_model():
    llm = FakeLLM()
    agent = SimpleChatAgent(llm)

    response = agent.run("2 + 2")

    assert response.endswith("Answer: 4")
    assert agent.history[-1]["content"] == response
    assert llm.calls == []
