"""Deterministic checks for the triage graph. No model, no network.

ScriptedLLM returns canned replies in order, so each test controls exactly which path
the graph takes. Every call the graph makes must have a scripted reply, or the test fails.
"""

import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from graph import (  # noqa: E402
    UNPARSEABLE_REASON,
    build_graph,
    load_data,
    make_tools,
    parse_classification,
)

DATA = load_data()
SPAM = {"sender": "winner@prize-center.example", "subject": "You won", "body": "Send bank details."}
LEGIT = {"sender": "ana.ruiz@example.com", "subject": "Order A-1001", "body": "It arrived broken."}


class ScriptedLLM:
    def __init__(self, replies: list):
        self.replies = list(replies)
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls += 1
        if not self.replies:
            raise AssertionError("the graph called the model more times than the test expected")
        return self.replies.pop(0)


def classify(spam: bool, reason: str = "test") -> AIMessage:
    return AIMessage(content=f'{{"spam": {str(spam).lower()}, "reason": "{reason}"}}')


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def config(thread: str = "t1") -> dict:
    return {"configurable": {"thread_id": thread}}


def tools_by_name() -> dict:
    return {tool.name: tool for tool in make_tools(DATA)}


# ---- Tools -----------------------------------------------------------------


def test_lookup_order_finds_known_order():
    result = tools_by_name()["lookup_order"].invoke({"order_id": "a-1001"})
    assert "status=damaged" in result and "customer_id=C-001" in result


def test_lookup_order_unknown_is_explicit():
    result = tools_by_name()["lookup_order"].invoke({"order_id": "A-9999"})
    assert result == "No order found with id A-9999."


def test_lookup_customer_matches_email_case_insensitively():
    result = tools_by_name()["lookup_customer"].invoke({"email": "ANA.RUIZ@example.com"})
    assert "id=C-001" in result


def test_refund_for_damaged_order_is_full_amount():
    result = tools_by_name()["refund_amount"].invoke({"order_id": "A-1001"})
    assert result == "Refund for A-1001: 49.9 EUR (status: damaged)."


def test_no_refund_for_delivered_order():
    result = tools_by_name()["refund_amount"].invoke({"order_id": "A-1003"})
    assert result == "No refund for A-1003: status is delivered."


# ---- Classification --------------------------------------------------------


def test_parse_spam_json():
    assert parse_classification('{"spam": true, "reason": "prize scam"}') == (True, "prize scam")


def test_parse_ignores_text_around_json():
    assert parse_classification('Sure! {"spam": false, "reason": "customer"} Done.') == (False, "customer")


def test_unparseable_output_goes_to_human_not_discard():
    assert parse_classification("I think it might be spam") == (False, UNPARSEABLE_REASON)


# ---- Graph paths -----------------------------------------------------------


def test_spam_is_discarded_without_calling_tools_or_draft():
    llm = ScriptedLLM([classify(True, "prize scam")])
    graph = build_graph(llm, data=DATA, checkpointer=InMemorySaver())
    result = graph.invoke({"email": SPAM}, config())
    assert result["outcome"] == "discarded"
    assert result["spam_reason"] == "prize scam"
    assert llm.calls == 1


def test_legitimate_email_uses_tool_then_waits_for_approval():
    llm = ScriptedLLM(
        [
            classify(False, "customer complaint"),
            tool_call("lookup_order", {"order_id": "A-1001"}),
            AIMessage(content="Order A-1001 is damaged, customer C-001."),
            AIMessage(content="Dear Ana, sorry about the mugs. We will refund you."),
        ]
    )
    graph = build_graph(llm, data=DATA, checkpointer=InMemorySaver())
    result = graph.invoke({"email": LEGIT}, config())

    assert "__interrupt__" in result
    assert result["__interrupt__"][0].value["draft"].startswith("Dear Ana")
    assert llm.calls == 4
    assert any(getattr(m, "tool_calls", None) for m in graph.get_state(config()).values["messages"])


def test_approval_sends_the_reply():
    llm = ScriptedLLM(
        [
            classify(False),
            AIMessage(content="Order A-1001 is damaged."),
            AIMessage(content="Reply text."),
        ]
    )
    graph = build_graph(llm, data=DATA, checkpointer=InMemorySaver())
    graph.invoke({"email": LEGIT}, config("approve"))
    result = graph.invoke(Command(resume=True), config("approve"))
    assert result["outcome"] == "sent"
    assert "__interrupt__" not in result


def test_rejection_does_not_send():
    llm = ScriptedLLM(
        [
            classify(False),
            AIMessage(content="Order A-1001 is damaged."),
            AIMessage(content="Reply text."),
        ]
    )
    graph = build_graph(llm, data=DATA, checkpointer=InMemorySaver())
    graph.invoke({"email": LEGIT}, config("reject"))
    result = graph.invoke(Command(resume=False), config("reject"))
    assert result["outcome"] == "rejected"


def test_email_without_body_is_rejected_early():
    llm = ScriptedLLM([])
    graph = build_graph(llm, data=DATA, checkpointer=InMemorySaver())
    with pytest.raises(ValueError, match="missing: body"):
        graph.invoke({"email": {"sender": "a@b.c", "subject": "hi"}}, config())
    assert llm.calls == 0


def test_graph_exposes_the_expected_nodes():
    graph = build_graph(ScriptedLLM([]), data=DATA, checkpointer=InMemorySaver())
    nodes = set(graph.get_graph().nodes)
    assert {"load", "classify", "discard", "assistant", "tools", "draft", "approve", "send", "reject"} <= nodes
