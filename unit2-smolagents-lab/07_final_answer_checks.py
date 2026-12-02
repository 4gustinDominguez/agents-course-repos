"""[U2.8] final_answer_checks: validate the final answer before accepting it.

A check is a function (final_answer, agent_memory) -> bool that raises an
exception to reject the answer. Here the answer must mention a source.
"""

from smolagents import CodeAgent

from common import make_model


def must_mention_source(final_answer, agent_memory) -> bool:
    if "source" not in str(final_answer).lower():
        raise Exception("The final answer must mention its source.")
    return True


def build() -> CodeAgent:
    return CodeAgent(
        tools=[],
        model=make_model(),
        max_steps=4,
        final_answer_checks=[must_mention_source],
    )


if __name__ == "__main__":
    print(build().run("What is the boiling point of water? Mention your source."))
