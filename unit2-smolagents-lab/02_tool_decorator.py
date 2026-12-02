"""[U2.1] The @tool decorator builds the tool spec from the function itself.

The function name, type hints and the docstring (with an `Args:` section)
become what the model sees. A clear docstring is the interface.
"""

from smolagents import CodeAgent, tool

from common import make_model

GLOSSARY = {
    "agent": "A system that uses an LLM to decide which actions to take.",
    "tool": "A function an LLM can call to act on the world.",
    "observation": "The result of an action, fed back to the LLM.",
}


@tool
def define_term(term: str) -> str:
    """Return the definition of a term from the glossary.

    Args:
        term: The glossary term to look up, for example 'agent'.
    """
    return GLOSSARY.get(term.lower(), f"No definition found for '{term}'.")


def build() -> CodeAgent:
    return CodeAgent(tools=[define_term], model=make_model(), max_steps=4)


if __name__ == "__main__":
    print(build().run("What does the word 'observation' mean in this glossary?"))
