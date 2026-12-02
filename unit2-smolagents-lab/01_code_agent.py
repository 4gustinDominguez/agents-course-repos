"""[U2.2] CodeAgent: the model writes Python code and smolagents executes it.

The agent has no tools here on purpose: it solves the task by writing code.
"""

from smolagents import CodeAgent

from common import make_model


def build() -> CodeAgent:
    return CodeAgent(tools=[], model=make_model(), max_steps=4)


if __name__ == "__main__":
    print(build().run("What is 17 * 23? Compute it with Python."))
