"""Minimal graph with a single reduced channel (`messages` + `add_messages`).

Nothing here matters except that `messages` is a reduced (add_messages) channel.
The bug reproduces regardless of node contents, so the node is a no-op.
"""

from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


class State(TypedDict):
    messages: Annotated[list, add_messages]


def noop(state: State) -> dict:
    return {}


builder = StateGraph(State)
builder.add_node("noop", noop)
builder.add_edge(START, "noop")
builder.add_edge("noop", END)

graph = builder.compile()
