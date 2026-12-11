# What I learned building cv-agent

A running log of what each part taught me, in the order I built it. Each entry is a
concept, the mistake or surprise behind it, and what I would do next time.

## 1. FunctionTool turns a plain function into a tool

- **Concept:** the function's name, type hints and docstring become the tool's interface.
  `FunctionTool.from_defaults(fn, name=...)` wraps it.
- **Surprise:** the model picks tools and writes arguments from the *name and description*,
  so vague docstrings cause wrong calls.
- **Next time:** write the docstring as if it were the only documentation the model will read.

## 2. An agent has no memory unless you pass a Context

- **Concept:** agents are stateless by default. `Context(workflow)` keeps the conversation,
  and each `run(user_msg, ctx=ctx)` call reuses it.
- **Surprise:** without `ctx`, follow-up questions like "and your most recent job?" lose
  their reference.

## 3. A system prompt is not a guarantee

- **Concept:** rules like "never invent" live in the prompt. The model follows them most of
  the time, not always.
- **Evidence:** with `llama3.2` (3B) it invented Kubernetes experience even though the CV
  didn't mention it. Tests cannot catch this, because they check the tools, not the answers.
- **Next time:** pick a stronger model, and add a check on the answer if the rule matters.

## 4. Multi-agent needs handoff in both directions

- **Concept:** `AgentWorkflow` with `root_agent` and `can_handoff_to`. A specialist that
  answers and stops keeps the conversation with itself.
- **Surprise:** `github_agent` could only answer, so the next CV question would have stayed
  with it. Giving it `can_handoff_to=["cv_agent"]` fixed the return path.
- **Next time:** check the return path first, before testing the happy path.

## 5. Source labels make answers checkable

- **Concept:** the prompt asks the agent to say "according to my CV" or "according to my
  GitHub". That is what showed the live run was routing correctly.

## 6. Mock the network, keep tests offline

- **Concept:** `GitHubTools` takes a `fetch` function. The tests pass a fake one, so they
  never call the GitHub API or depend on my real repos.
- **Next time:** the same pattern applies to any external API.

## 7. The model name must exist on the server you call

- **Surprise:** with the cloud API key set in `.env`, `llama3.2` returned 404 ("model not
  found") because it only exists locally. The cloud route needs a cloud model tag.
- **Next time:** print the server and the model at startup, so the mismatch shows up at once.

## 9. Some warnings are expected: know which one you can silence

- **Surprise:** `UnserializableKeyWarning` appeared in the chat. LlamaIndex tries to serialize
  the `Context` and skips its internal `memory` key.
- **Why it is safe to hide:** the warning only matters if the context is saved and reloaded.
  This chat never does that.
- **How:** I filtered that exact message in `chat.py`, not all warnings. A global filter would
  hide real problems later.
- **Next time:** before silencing a warning, check the library code that emits it.

## 8. Public APIs have rate limits

- **Concept:** GitHub allows about 60 unauthenticated requests per hour. The token is
  optional and only raises that limit.
- **Next time:** cache results or limit the tool calls per question, as the plan said.
