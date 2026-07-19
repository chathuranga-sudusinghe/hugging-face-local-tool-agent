import pytest

from llm import HuggingFaceLLM, InferenceError, ModelLoadingError


class FakeTensor:
    shape = (1, 3)


class FakeBatch(dict):
    def __init__(self):
        super().__init__(input_ids=FakeTensor(), attention_mask=FakeTensor())
        self.device = None

    def to(self, device):
        self.device = device
        return self


class FakeTokenizer:
    eos_token_id = 2
    pad_token_id = 2
    eos_token = "</s>"
    pad_token = "</s>"

    def __init__(self):
        self.template_call = None
        self.decoded = None

    def apply_chat_template(self, messages, **kwargs):
        self.template_call = (messages, kwargs)
        return FakeBatch()

    def decode(self, tokens, *, skip_special_tokens):
        self.decoded = (tokens, skip_special_tokens)
        return " generated answer "


class FakeOutputs:
    def __getitem__(self, key):
        assert key == (0, slice(3, None))
        return [8, 9]


class FakeModel:
    def __init__(self, fail=False):
        self.fail = fail
        self.device = None
        self.eval_called = False
        self.generation_kwargs = None

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        self.eval_called = True
        return self

    def generate(self, **kwargs):
        if self.fail:
            raise RuntimeError("fake inference failure")
        self.generation_kwargs = kwargs
        return FakeOutputs()


def test_generate_uses_chat_template_history_and_explicit_settings():
    tokenizer = FakeTokenizer()
    model = FakeModel()
    local_llm = HuggingFaceLLM(tokenizer=tokenizer, model=model)

    answer = local_llm.generate(
        "new question",
        history=[
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "old answer"},
        ],
    )

    messages, template_kwargs = tokenizer.template_call
    assert [message["role"] for message in messages] == ["system", "user", "assistant", "user"]
    assert messages[-1]["content"] == "new question"
    assert template_kwargs == {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_tensors": "pt",
        "return_dict": True,
    }
    assert answer == "generated answer"
    assert tokenizer.decoded == ([8, 9], True)
    assert model.device == "cpu"
    assert model.eval_called is True
    assert model.generation_kwargs["max_new_tokens"] == 150
    assert model.generation_kwargs["do_sample"] is True
    assert model.generation_kwargs["temperature"] == 0.7
    assert model.generation_kwargs["top_p"] == 0.9
    assert model.generation_kwargs["repetition_penalty"] == 1.05


def test_model_loading_errors_are_wrapped(monkeypatch):
    def fail(_model_name):
        raise OSError("not cached")

    monkeypatch.setattr(HuggingFaceLLM, "_load_components", staticmethod(fail))

    with pytest.raises(ModelLoadingError, match="Could not load"):
        HuggingFaceLLM()


def test_inference_errors_are_wrapped():
    local_llm = HuggingFaceLLM(tokenizer=FakeTokenizer(), model=FakeModel(fail=True))

    with pytest.raises(InferenceError, match="inference failed"):
        local_llm.generate("hello")
