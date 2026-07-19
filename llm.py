"""CPU-friendly TinyLlama text generation."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
SYSTEM_PROMPT = (
    "You are a helpful, beginner-friendly assistant. "
    "Answer clearly and concisely."
)


class ModelLoadingError(RuntimeError):
    """Raised when the local tokenizer or model cannot be loaded."""


class InferenceError(RuntimeError):
    """Raised when local generation fails."""


class HuggingFaceLLM:
    """Minimal TinyLlama adapter that always supports CPU execution."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        *,
        tokenizer=None,
        model=None,
    ) -> None:
        if (tokenizer is None) != (model is None):
            raise ValueError("tokenizer and model must be provided together")

        self.model_name = model_name
        self.device = "cpu"

        try:
            if tokenizer is None:
                tokenizer, model, inference_mode = self._load_components(model_name)
                self._inference_mode = inference_mode
            else:
                self._inference_mode = nullcontext
            self.tokenizer = tokenizer
            self.model = model
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model.to(self.device)
            self.model.eval()
        except Exception as exc:
            raise ModelLoadingError(f"Could not load {model_name} on CPU.") from exc

    @staticmethod
    def _load_components(model_name: str):
        """Import heavyweight runtime dependencies only when loading the real model."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float32,
        )
        return tokenizer, model, torch.inference_mode

    def generate(
        self,
        user_message: str,
        *,
        history: Sequence[dict[str, str]] = (),
    ) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *[dict(message) for message in history],
            {"role": "user", "content": user_message},
        ]

        try:
            inputs = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            ).to(self.device)

            with self._inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=150,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.05,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

            prompt_length = inputs["input_ids"].shape[-1]
            generated_tokens = outputs[0, prompt_length:]
            answer = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
            return answer or "I could not generate a response."
        except Exception as exc:
            raise InferenceError("TinyLlama inference failed.") from exc
