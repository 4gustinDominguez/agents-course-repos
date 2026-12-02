"""[U2.8] Multi-agent: a manager CodeAgent delegates to a web-style sub-agent.

The sub-agent keeps its own memory. The manager only sees its final output,
which keeps the manager's context small.

The web search tool here is a fake offline lookup so the lab does not need
the internet. Swap it for DuckDuckGoSearchTool to try the real version.
"""

from smolagents import CodeAgent, ToolCallingAgent, tool

from common import make_model

FAKE_INDEX = {
    "capital of germany": "Berlin",
    # "capital of france": "Paris",
    "capital of spain": "Madrid",
}


@tool
def search_index(query: str) -> str:
    """Search a small offline index of facts.

    Args:
        query: The fact to look for, for example 'capital of france'.
    """
    return FAKE_INDEX.get(query.lower(), "No result.")


def build() -> CodeAgent:
    model = make_model()
    web_agent = ToolCallingAgent(
        tools=[search_index],
        model=model,
        max_steps=4,
        name="web_agent",
        description="Finds facts with the search_index tool.",
    )
    return CodeAgent(
        tools=[],
        model=model,
        managed_agents=[web_agent],
        max_steps=6,
    )


if __name__ == "__main__":
    print(build().run("Ask the web agent for the capital of France and report it."))
