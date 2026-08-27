"""Manual smoke test for Hugging Face chat completion and tool calling."""

import json
import os

from dotenv import load_dotenv
from huggingface_hub import InferenceClient

from src.agents import DEFAULT_MODEL


def add_numbers(a: int, b: int) -> int:
    """Small deterministic function used only by this integration smoke test."""
    return a + b


def main() -> None:
    """Verify .env loading, API access, model response, and one tool call."""
    load_dotenv()
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN was not found. Copy .env.example to .env and add your token."
        )

    client = InferenceClient(api_key=token)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "add_numbers",
                "description": "Add two integer numbers.",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                    "required": ["a", "b"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    response = client.chat_completion(
        model=DEFAULT_MODEL,
        messages=[
            {"role": "user", "content": "Use the available tool to add 17 and 25."}
        ],
        tools=tools,
        tool_choice="auto",
        max_tokens=200,
    )
    message = response.choices[0].message
    if not message.tool_calls:
        raise RuntimeError(f"Model responded without a tool call: {message.content}")

    tool_call = message.tool_calls[0]
    arguments = json.loads(tool_call.function.arguments)
    result = add_numbers(**arguments)
    if result != 42:
        raise RuntimeError(f"Unexpected tool result: {result}")

    print("Environment loaded: yes")
    print("HF_TOKEN found: yes")
    print(f"Model responded: yes ({DEFAULT_MODEL})")
    print(f"Tool call received: {tool_call.function.name}({arguments})")
    print(f"Tool result: {result}")


if __name__ == "__main__":
    main()
