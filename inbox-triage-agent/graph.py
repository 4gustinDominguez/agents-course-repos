"""The inbox triage graph: classify an email, research it with tools, draft a reply, ask a human.

[U2.3.3] State, nodes and edges are explicit here: the possible paths are written in
build_graph(), and the model only chooses inside the paths that exist.

  START -> load -> classify --spam--> discard -> END
                           \\--legitimate--> assistant <-> tools
                                             assistant --no more tool calls--> draft
                                             draft -> approve --yes--> send -> END
                                                              \\--no--> reject -> END
"""

import json
import re
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt

DATA_PATH = Path(__file__).parent / "data.json"
REQUIRED_FIELDS = ("sender", "subject", "body")
REFUNDABLE_STATUSES = ("damaged", "late")
UNPARSEABLE_REASON = "classifier output was not valid JSON; sent to human review"

CLASSIFY_PROMPT = """You triage email for a small online shop. Decide whether the email is
spam (unsolicited advertising, prize scams, requests for bank details or fees) or legitimate
(a real customer or business message, even if it is a complaint).
Reply with only a JSON object and nothing else: {"spam": true or false, "reason": "short reason"}"""

ASSISTANT_PROMPT = """You are the support assistant for a small online shop. Before anything else,
use the tools to look up the customer and the order that the email mentions. Never invent
order data. When you have the facts, stop calling tools and list the facts you found in a
few short lines. Do not write the reply to the customer yet."""

DRAFT_PROMPT = """You write replies for a small online shop. Using only the facts gathered in
this conversation, write a short, polite reply to the customer's email. If an order or customer
was not found, say so and ask for the correct order number. Sign the reply as "Support Team".
Write in the same language as the customer's email. Output only the reply text."""


class TriageState(TypedDict, total=False):
    email: dict
    is_spam: bool
    spam_reason: str
    messages: Annotated[list[AnyMessage], add_messages]
    draft: str
    approved: bool
    outcome: str


def load_data(path: Path = DATA_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def format_email(email: dict) -> str:
    return f"From: {email['sender']}\nSubject: {email['subject']}\n\n{email['body']}"


def parse_classification(text: str) -> tuple[bool, str]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        data = json.loads(match.group(0))
        return bool(data["spam"]), str(data.get("reason", ""))
    except (AttributeError, KeyError, TypeError, ValueError):
        # Unsure means a human looks at it, never a silent discard.
        return False, UNPARSEABLE_REASON


def _find_order(orders: list[dict], order_id: str) -> dict | None:
    for order in orders:
        if order["id"] == order_id.strip().upper():
            return order
    return None


def make_tools(data: dict) -> list:
    customers = data["customers"]
    orders = data["orders"]

    @tool
    def lookup_customer(email: str) -> str:
        """Find a customer by email address. Returns the customer id, name and plan, or says none was found."""
        for customer in customers:
            if customer["email"].lower() == email.strip().lower():
                return f"id={customer['id']} name={customer['name']} plan={customer['plan']}"
        return f"No customer found with email {email}."

    @tool
    def lookup_order(order_id: str) -> str:
        """Find an order by its id, such as A-1001. Returns the customer id, status, amount, date and items, or says none was found."""
        order = _find_order(orders, order_id)
        if order is None:
            return f"No order found with id {order_id}."
        return (
            f"id={order['id']} customer_id={order['customer_id']} status={order['status']} "
            f"amount={order['amount']} EUR date={order['date']} items={order['items']}"
        )

    @tool
    def refund_amount(order_id: str) -> str:
        """Calculate the refund for an order. Damaged or late orders are refunded in full; other orders get nothing. This only calculates, it does not issue a refund."""
        order = _find_order(orders, order_id)
        if order is None:
            return f"No order found with id {order_id}."
        if order["status"] in REFUNDABLE_STATUSES:
            return f"Refund for {order['id']}: {order['amount']} EUR (status: {order['status']})."
        return f"No refund for {order['id']}: status is {order['status']}."

    return [lookup_customer, lookup_order, refund_amount]


def build_graph(llm, data: dict | None = None, checkpointer=None):
    data = data if data is not None else load_data()
    tools = make_tools(data)
    llm_with_tools = llm.bind_tools(tools)

    def load(state: TriageState) -> dict:
        email = state["email"]
        missing = [field for field in REQUIRED_FIELDS if not email.get(field)]
        if missing:
            raise ValueError(f"Email is missing: {', '.join(missing)}")
        return {"messages": [HumanMessage(content=format_email(email))]}

    def classify(state: TriageState) -> dict:
        reply = llm.invoke(
            [SystemMessage(content=CLASSIFY_PROMPT), HumanMessage(content=format_email(state["email"]))]
        )
        is_spam, reason = parse_classification(reply.content)
        return {"is_spam": is_spam, "spam_reason": reason}

    def route_email(state: TriageState) -> Literal["discard", "assistant"]:
        return "discard" if state["is_spam"] else "assistant"

    def discard(state: TriageState) -> dict:
        return {"outcome": "discarded"}

    def assistant(state: TriageState) -> dict:
        reply = llm_with_tools.invoke([SystemMessage(content=ASSISTANT_PROMPT)] + state["messages"])
        return {"messages": [reply]}

    def draft(state: TriageState) -> dict:
        reply = llm.invoke(
            [SystemMessage(content=DRAFT_PROMPT)]
            + state["messages"]
            + [HumanMessage(content="Write the reply to the customer now.")]
        )
        return {"draft": reply.content}

    def approve(state: TriageState) -> dict:
        answer = interrupt({"question": "Send this reply?", "draft": state["draft"]})
        return {"approved": bool(answer)}

    def route_approval(state: TriageState) -> Literal["send", "reject"]:
        return "send" if state["approved"] else "reject"

    def send(state: TriageState) -> dict:
        return {"outcome": "sent"}

    def reject(state: TriageState) -> dict:
        return {"outcome": "rejected"}

    builder = StateGraph(TriageState)
    builder.add_node("load", load)
    builder.add_node("classify", classify)
    builder.add_node("discard", discard)
    builder.add_node("assistant", assistant)
    builder.add_node("tools", ToolNode(tools))
    builder.add_node("draft", draft)
    builder.add_node("approve", approve)
    builder.add_node("send", send)
    builder.add_node("reject", reject)

    builder.add_edge(START, "load")
    builder.add_edge("load", "classify")
    builder.add_conditional_edges("classify", route_email)
    builder.add_edge("discard", END)
    builder.add_conditional_edges("assistant", tools_condition, {"tools": "tools", END: "draft"})
    builder.add_edge("tools", "assistant")
    builder.add_edge("draft", "approve")
    builder.add_conditional_edges("approve", route_approval)
    builder.add_edge("send", END)
    builder.add_edge("reject", END)

    return builder.compile(checkpointer=checkpointer or InMemorySaver())
