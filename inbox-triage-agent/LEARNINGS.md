# What I learned building inbox-triage-agent

A running log of what each part taught me. Each entry is a concept, the surprise behind it,
and what I would do next time.

## 1. Conditional edges only choose between the paths you declared

- **Concept:** `add_conditional_edges` takes a function that returns a node name. The graph
  is fixed; the model can only pick among the routes written in `build_graph()`.
- **Surprise:** `tools_condition` returns `"__end__"` when there are no tool calls. I wanted
  that to go to `draft`, not to the end, so I passed a mapping `{"tools": "tools", END: "draft"}`.
- **Next time:** draw the graph (`--show-graph`) before writing the mapping. The picture
  shows at once where an edge goes.

## 2. `interrupt()` re-runs its node from the top when resumed

- **Concept:** the paused node runs again on `Command(resume=...)`, and `interrupt()` returns
  the resume value instead of pausing. Work before the `interrupt()` call happens twice.
- **Decision:** the `approve` node contains only the `interrupt()` call and sets a flag. No
  side effects before it, so re-running it is harmless.
- **Next time:** keep nodes with `interrupt()` free of side effects like sending or writing.

## 3. Pick the safe default when a small model's output cannot be parsed

- **Surprise:** the classifier is a 7B model asked for JSON. The parser had to decide what
  happens when the JSON is missing.
- **Decision:** unparseable output counts as legitimate, so the email goes to a human. A
  silent discard would lose a real customer's message.
- **Next time:** ask "what is the cost of each wrong answer?" before choosing a fallback.

## 4. Tests can script the model and still check the path

- **Concept:** `ScriptedLLM` returns canned replies in order. A test that expects a discard
  also checks that the model was called exactly once, so an extra call fails the test.
- **Why it matters:** the tests check the graph's routing, which a live run cannot prove
  deterministically. The live run checks the model's behavior.

## 5. A tool result still has to reach the draft

- **Evidence:** with `qwen2.5:7b`, the Spanish order question called `lookup_customer` and
  `lookup_order`, and the draft quoted the real status, date and items from the tool result.
- **Surprise:** the draft asked for the order number again even when the order was found.
  The draft prompt says to ask only when something is missing, so a small model ignores
  that rule some of the time.
- **Next time:** a rule like "ask only if not found" needs a test on the answer, or a
  stronger model. Tests on the tools alone do not catch it.

## 6. Human approval is a route, not a button

- **Concept:** a rejected draft ends in `reject`, and nothing is sent. The approval answer
  is a plain bool that the route function reads.
- **Next time:** add a "revise" route that loops back to `draft` with the human's comment.
  That is the natural next step for this graph.
