"""[U2.3] Authorized imports: the code sandbox blocks imports unless allowed.

`math` is allowed here. Anything else (for example `os`) is rejected by the
interpreter, and the agent sees the error as an observation.
"""

from smolagents import CodeAgent

from common import make_model

ALLOWED_IMPORTS = ["math"]


def build() -> CodeAgent:
    return CodeAgent(
        tools=[],
        model=make_model(),
        max_steps=4,
        additional_authorized_imports=ALLOWED_IMPORTS,
    )


if __name__ == "__main__":
    print(build().run("Use the math module to compute the square root of 2."))
