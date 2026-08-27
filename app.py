"""Command-line interface for the Financial Data Analyst Agent."""

from src.agents import ask_agent


def main() -> None:
    """Run an interactive question-and-answer session."""
    print("Financial Data Analyst Agent")
    print("Ask a financial question, or type 'exit'/'quit' to finish.\n")

    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not question:
            continue

        try:
            print(f"\n{ask_agent(question)}\n")
        except (RuntimeError, ValueError) as exc:
            print(f"\nError: {exc}\n")


if __name__ == "__main__":
    main()
