"""
Business Employee Agent — CLI chat interface.
Usage: python main.py
"""

import uuid
from langchain_core.messages import HumanMessage
from agent import agent

THREAD_ID = str(uuid.uuid4())
CONFIG = {"configurable": {"thread_id": THREAD_ID}}


def chat(user_input: str) -> str:
    result = agent.invoke(
        {"messages": [HumanMessage(content=user_input)]},
        config=CONFIG,
    )
    return result["messages"][-1].content


def main():
    print("Business Employee Agent")
    print("Ask questions about company documents or request revenue calculations.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break

        response = chat(user_input)
        print(f"\nAgent: {response}\n")


if __name__ == "__main__":
    main()
