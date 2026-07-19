# Hugging Face Local Tool Agent

A small command-line learning project that combines deterministic local tools with a local
[`TinyLlama/TinyLlama-1.1B-Chat-v1.0`](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
fallback. It does not use external inference APIs or application frameworks.

## What it does

- Routes complete arithmetic expressions to a restricted AST evaluator.
- Routes whole-word `time`, `date`, `project`, and `agent info` intents to local tools.
- Sends unmatched messages to TinyLlama using its tokenizer chat template.
- Runs the model on CPU with explicit generation settings.
- Keeps only the latest three successful conversation turns in memory; nothing is persisted.
- Handles empty input, terminal interrupts, model-loading failures, and inference failures.

The router is intentionally narrow. For example, `2 + 2` uses the calculator, while
`what is 2 + 2?` falls back to the model because it is not purely an arithmetic expression.

## Setup

Python 3.12 is recommended. Create and activate a virtual environment, then install
the pinned runtime dependencies:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Run the agent:

```bash
python app.py
```

The first run downloads the TinyLlama tokenizer and model from Hugging Face. Later runs use
the local Hugging Face cache. CPU inference is supported but may be slow on modest hardware.

Example inputs:

```text
2 * (3 + 4)
What time is it?
Tell me about the project
Explain what a tokenizer does
```

## Tests

Install the pinned test dependencies and run Pytest:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests inject small fakes for the tokenizer, model, and fallback LLM. They do not download or
load TinyLlama.

## Safety and scope

The calculator parses expressions with Python's `ast` module and accepts only real numeric
literals, parentheses, unary `+`/`-`, and binary `+`, `-`, `*`, and `/`. It rejects calls,
names, attributes, indexing, powers, floor division, modulo, booleans, non-finite literals,
overlong input, and overly complex syntax. This is a focused local learning tool, not a
general sandbox or production service.

## License

MIT. See [LICENSE](LICENSE).
