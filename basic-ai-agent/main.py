from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain.agents import create_agent
from dotenv import load_dotenv

load_dotenv()

@tool
def calculator(a: float, b: float) -> str:
    """Useful for performing basic arithmetic calculations with numbers"""
    print("calculator tool in use")
    return f"The sum of {a} and {b} is {a + b}"


def main():
    model = ChatOpenAI(temperature=0) # Temperature is related to randomness. Higher = more random

    tools = [calculator]

    # create_agent from langgraph is a pre-built AI agent that you can extend by giving
    # it a specific model to use and tools it has access to
    #
    # It will automatically manage how to utilize the model and tools when it needs to
    agent_executor = create_agent(model, tools)

    print("Welcome! I'm your AI assistant. Type 'quit' to exit.")
    print("You can ask me to perform calculations or chat with me.")

    while True:
        # Ask the user for some input
        user_input = input("\nYou: ").strip()

        if user_input == "quit":
            break

        print("\nAssistant: ", end="")
        # Send the user input to the agent
        for chunk in agent_executor.stream(
            {"messages": [HumanMessage(content=user_input)]}
        ):
            # Take the agent respone and stream it out to console (like it is typing rather than immediatelly displaying the full response)
            if "agent" in chunk and "messages" in chunk["agent"]:
                for message in chunk["agent"]["messages"]:
                    print(message.content, end="")

        print()

if __name__ == "__main__":
    main()
