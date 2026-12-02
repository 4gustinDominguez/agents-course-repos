"""[U2.4] ToolCallingAgent: the model emits JSON tool calls, the framework parses them.

Compare with 01_code_agent.py: same task shape, but the action is a JSON blob
instead of Python code.
"""

from smolagents import ToolCallingAgent, tool

from common import make_model


@tool
def add(a: float, b: float) -> float:
    """Add two numbers.

    Args:
        a: The first number.
        b: The second number.
    """
    return a + b


def build() -> ToolCallingAgent:
    return ToolCallingAgent(
        tools=[add],
        model=make_model(),
        max_steps=4,
        name="calculator",
        description="Adds numbers with the add tool.",
    )


if __name__ == "__main__":
    print(build().run("What is 17 plus 30? Use the add tool."))
