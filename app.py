"""Command-line entry point for the Hugging Face Local Tool Agent."""

from __future__ import annotations

from agent import SimpleChatAgent
from llm import HuggingFaceLLM, ModelLoadingError


TITLE = "Hugging Face Local Tool Agent"


def main(llm_factory=HuggingFaceLLM) -> int:
    print(f"Starting {TITLE}...")
    print("Type 'exit' or 'quit' to stop.\n")

    try:
        llm = llm_factory()
    except ModelLoadingError as exc:
        print(f"Model loading error: {exc}")
        return 1

    agent = SimpleChatAgent(llm)

    while True:
        try:
            user_message = input("You: ")
            if user_message.lower().strip() in {"exit", "quit"}:
                print("Agent: Goodbye!")
                return 0

            response = agent.run(user_message)
            print(f"Agent: {response}\n")
        except (KeyboardInterrupt, EOFError):
            print("\nAgent: Goodbye!")
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
