"""Library-level control: the SAME update_state against PostgresSaver AND
InMemorySaver, using the core `Pregel.update_state` API directly (no server).

BOTH commit 2 messages -> proves the checkpointer and core update_state
semantics are correct, and isolates the lost write to the langgraph-api SERVER's
Postgres runtime (see repro_server.py).

Usage:
  python repro_library.py                                   # default DSN below
  python repro_library.py postgres://user:pw@host:5432/db
"""

import sys
import uuid
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

DSN = sys.argv[1] if len(sys.argv) > 1 else "postgres://postgres:postgres@localhost:5432/postgres"


class State(TypedDict):
    messages: Annotated[list, add_messages]


def noop(state: State) -> dict:
    return {}


builder = StateGraph(State)
builder.add_node("noop", noop)
builder.add_edge(START, "noop")
builder.add_edge("noop", END)

MSGS = [HumanMessage("remember daffodil", id="h1"), AIMessage("ok, daffodil", id="a1")]


def committed(app, thread_id: str) -> int:
    cfg = {"configurable": {"thread_id": thread_id}}
    app.update_state(cfg, {"messages": MSGS}, as_node="__start__")
    return len(app.get_state(cfg).values.get("messages", []))


app_mem = builder.compile(checkpointer=InMemorySaver())
print("InMemorySaver: committed messages =", committed(app_mem, str(uuid.uuid4())))

with PostgresSaver.from_conn_string(DSN) as saver:
    saver.setup()
    app_pg = builder.compile(checkpointer=saver)
    print("PostgresSaver: committed messages =", committed(app_pg, str(uuid.uuid4())))

print("--> both should print 2 (the checkpointer is fine)")
