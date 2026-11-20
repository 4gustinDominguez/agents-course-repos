"""Built-in tools.

Importing this package registers every builtin tool in the registry.
Adding a tool = dropping a new module here with ``@tool`` functions.
"""

from tutor_agent.tool import REGISTRY, Tool, render_tool_specs, tool  # re-export
from tutor_agent.tools import dictionary, vocabulary  # noqa: F401  (registration side effects)

__all__ = ["REGISTRY", "Tool", "render_tool_specs", "tool"]
