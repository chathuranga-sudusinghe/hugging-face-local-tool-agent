import builtins

import pytest

from app import main
from llm import ModelLoadingError


class FakeLLM:
    def generate(self, message, *, history=()):
        return "fake response"


@pytest.mark.parametrize("terminal_error", [KeyboardInterrupt, EOFError])
def test_terminal_interrupts_exit_cleanly(monkeypatch, capsys, terminal_error):
    def stop(_prompt):
        raise terminal_error

    monkeypatch.setattr(builtins, "input", stop)

    assert main(lambda: FakeLLM()) == 0
    assert "Goodbye!" in capsys.readouterr().out


def test_model_loading_error_is_reported(capsys):
    def fail_to_load():
        raise ModelLoadingError("fake load failure")

    assert main(fail_to_load) == 1
    assert "Model loading error: fake load failure" in capsys.readouterr().out
