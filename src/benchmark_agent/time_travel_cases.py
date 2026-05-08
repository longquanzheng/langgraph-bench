"""Deployable graph variants extracted from PR #7038's time travel test suite.

PR: https://github.com/langchain-ai/langgraph/pull/7038

Each top-level `*_graph` here mirrors a distinct graph **topology** exercised in
`libs/langgraph/tests/test_time_travel.py`. They are compiled WITHOUT a parent
checkpointer so the langgraph-server runtime can attach its own (mirroring how
real deployments work). Subgraph checkpointer behavior (`compile()` vs
`compile(checkpointer=True)`) IS preserved verbatim — that's the variable under
test.

How to use against a deployment:

    from langgraph_sdk import get_client
    from langgraph_sdk.schema import Command

    client = get_client(url=..., api_key=...)
    thread = await client.threads.create()
    tid = thread["thread_id"]

    # Drive the graph through its interrupts however the test scenario requires,
    # then time-travel via:
    #   history = await client.threads.get_history(tid, limit=20)
    #   target  = next(h for h in history if h["next"] == [...])
    #   await client.runs.wait(tid, "<graph_name>", command=Command(resume="x"),
    #                          checkpoint=target["checkpoint"])

Bug-spotting heuristic: each node appends a fixed string to `value` (a list with
`operator.add` reducer). After a time-travel + resume, count how many times each
marker shows up. Extra duplicates of pre-checkpoint markers = bug.
"""

from __future__ import annotations

import operator
from typing import Annotated

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from typing_extensions import TypedDict


class State(TypedDict, total=False):
    """Shared state used by most graphs in this module."""

    value: Annotated[list[str], operator.add]


# ---------------------------------------------------------------------------
# 1. Linear, no interrupts. Section 1 of the PR test file.
# ---------------------------------------------------------------------------


def _linear_node_a(state: State) -> dict:
    return {"value": ["a"]}


def _linear_node_b(state: State) -> dict:
    return {"value": ["b"]}


linear_no_interrupt_graph = (
    StateGraph(State)
    .add_node("node_a", _linear_node_a)
    .add_node("node_b", _linear_node_b)
    .add_edge(START, "node_a")
    .add_edge("node_a", "node_b")
    .add_edge("node_b", END)
    .compile(name="tt: linear no interrupt")
)


# ---------------------------------------------------------------------------
# 2. Single interrupt in the middle. Section 2 of the PR test file.
# ---------------------------------------------------------------------------


def _si_node_a(state: State) -> dict:
    return {"value": ["a"]}


def _si_ask_human(state: State) -> dict:
    answer = interrupt("What is your input?")
    return {"value": [f"human:{answer}"]}


def _si_node_b(state: State) -> dict:
    return {"value": ["b"]}


single_interrupt_graph = (
    StateGraph(State)
    .add_node("node_a", _si_node_a)
    .add_node("ask_human", _si_ask_human)
    .add_node("node_b", _si_node_b)
    .add_edge(START, "node_a")
    .add_edge("node_a", "ask_human")
    .add_edge("ask_human", "node_b")
    .add_edge("node_b", END)
    .compile(name="tt: single interrupt")
)


# ---------------------------------------------------------------------------
# 3. Two sequential interrupts in different nodes (section 3).
# ---------------------------------------------------------------------------


def _seq_node_a(state: State) -> dict:
    return {"value": ["a"]}


def _seq_interrupt_1(state: State) -> dict:
    answer = interrupt("First question?")
    return {"value": [f"i1:{answer}"]}


def _seq_interrupt_2(state: State) -> dict:
    answer = interrupt("Second question?")
    return {"value": [f"i2:{answer}"]}


def _seq_node_b(state: State) -> dict:
    return {"value": ["b"]}


sequential_interrupts_graph = (
    StateGraph(State)
    .add_node("node_a", _seq_node_a)
    .add_node("interrupt_1", _seq_interrupt_1)
    .add_node("interrupt_2", _seq_interrupt_2)
    .add_node("node_b", _seq_node_b)
    .add_edge(START, "node_a")
    .add_edge("node_a", "interrupt_1")
    .add_edge("interrupt_1", "interrupt_2")
    .add_edge("interrupt_2", "node_b")
    .add_edge("node_b", END)
    .compile(name="tt: sequential interrupts")
)


# ---------------------------------------------------------------------------
# 4. Two interrupts inside a single node (section 3).
# ---------------------------------------------------------------------------


def _multi_ask(state: State) -> dict:
    answer1 = interrupt("First question?")
    answer2 = interrupt("Second question?")
    return {"value": [f"a1:{answer1}", f"a2:{answer2}"]}


def _multi_after(state: State) -> dict:
    return {"value": ["done"]}


multi_interrupts_one_node_graph = (
    StateGraph(State)
    .add_node("ask", _multi_ask)
    .add_node("after", _multi_after)
    .add_edge(START, "ask")
    .add_edge("ask", "after")
    .add_edge("after", END)
    .compile(name="tt: 2 interrupts in one node")
)


# ---------------------------------------------------------------------------
# 5. Subgraph without interrupts, stateless (section 4).
# ---------------------------------------------------------------------------


def _sn_parent_node(state: State) -> dict:
    return {"value": ["parent"]}


def _sn_step_a(state: State) -> dict:
    return {"value": ["sub_a"]}


def _sn_step_b(state: State) -> dict:
    return {"value": ["sub_b"]}


def _sn_post_process(state: State) -> dict:
    return {"value": ["post"]}


_sn_subgraph = (
    StateGraph(State)
    .add_node("step_a", _sn_step_a)
    .add_node("step_b", _sn_step_b)
    .add_edge(START, "step_a")
    .add_edge("step_a", "step_b")
    .add_edge("step_b", END)
    .compile(name="tt: stateless subgraph")
)

subgraph_no_interrupt_graph = (
    StateGraph(State)
    .add_node("parent_node", _sn_parent_node)
    .add_node("subgraph", _sn_subgraph)
    .add_node("post_process", _sn_post_process)
    .add_edge(START, "parent_node")
    .add_edge("parent_node", "subgraph")
    .add_edge("subgraph", "post_process")
    .add_edge("post_process", END)
    .compile(name="tt: subgraph no interrupt")
)


# ---------------------------------------------------------------------------
# 6. Stateful subgraph WITH a single interrupt (section 5).
#    Subgraph compiled with checkpointer=True so it persists its own checkpoints.
# ---------------------------------------------------------------------------


def _swi_router(state: State) -> dict:
    return {"value": ["routed"]}


def _swi_step_a(state: State) -> dict:
    return {"value": ["sub_a"]}


def _swi_ask_human(state: State) -> dict:
    answer = interrupt("Provide input:")
    return {"value": [f"human:{answer}"]}


def _swi_step_b(state: State) -> dict:
    return {"value": ["sub_b"]}


def _swi_post_process(state: State) -> dict:
    return {"value": ["post"]}


_swi_subgraph = (
    StateGraph(State)
    .add_node("step_a", _swi_step_a)
    .add_node("ask_human", _swi_ask_human)
    .add_node("step_b", _swi_step_b)
    .add_edge(START, "step_a")
    .add_edge("step_a", "ask_human")
    .add_edge("ask_human", "step_b")
    .add_edge("step_b", END)
    .compile(checkpointer=True, name="tt: stateful subgraph w/ interrupt")
)

subgraph_with_interrupt_graph = (
    StateGraph(State)
    .add_node("router", _swi_router)
    .add_node("subgraph_node", _swi_subgraph)
    .add_node("post_process", _swi_post_process)
    .add_edge(START, "router")
    .add_edge("router", "subgraph_node")
    .add_edge("subgraph_node", "post_process")
    .add_edge("post_process", END)
    .compile(name="tt: subgraph with interrupt")
)


# ---------------------------------------------------------------------------
# 7. Stateful subgraph with TWO interrupts. From the
#    test_subgraph_time_travel_to_first/second_interrupt cases.
#    This is the topology Sydney's PR #7115 / #7498 fix targeted.
# ---------------------------------------------------------------------------


def _stwi_step_a(state: State) -> dict:
    return {"value": ["step_a_done"]}


def _stwi_ask_1(state: State) -> dict:
    answer = interrupt("Question 1?")
    return {"value": [f"ask_1:{answer}"]}


def _stwi_ask_2(state: State) -> dict:
    answer = interrupt("Question 2?")
    return {"value": [f"ask_2:{answer}"]}


_stwi_executor = (
    StateGraph(State)
    .add_node("step_a", _stwi_step_a)
    .add_node("ask_1", _stwi_ask_1)
    .add_node("ask_2", _stwi_ask_2)
    .add_edge(START, "step_a")
    .add_edge("step_a", "ask_1")
    .add_edge("ask_1", "ask_2")
    .add_edge("ask_2", END)
    .compile(checkpointer=True, name="tt: 2-interrupt executor")
)

subgraph_two_interrupts_graph = (
    StateGraph(State)
    .add_node("executor", _stwi_executor)
    .add_edge(START, "executor")
    .add_edge("executor", END)
    .compile(name="tt: subgraph with 2 interrupts")
)


# ---------------------------------------------------------------------------
# 8. 3-level nested subgraphs, innermost has 2 interrupts.
#    From test_3_levels_deep_time_travel_to_first/second_interrupt.
# ---------------------------------------------------------------------------


def _n3_step_a(state: State) -> dict:
    return {"value": ["step_a_done"]}


def _n3_ask_1(state: State) -> dict:
    answer = interrupt("Question 1?")
    return {"value": [f"ask_1:{answer}"]}


def _n3_ask_2(state: State) -> dict:
    answer = interrupt("Question 2?")
    return {"value": [f"ask_2:{answer}"]}


_n3_inner = (
    StateGraph(State)
    .add_node("step_a", _n3_step_a)
    .add_node("ask_1", _n3_ask_1)
    .add_node("ask_2", _n3_ask_2)
    .add_edge(START, "step_a")
    .add_edge("step_a", "ask_1")
    .add_edge("ask_1", "ask_2")
    .add_edge("ask_2", END)
    .compile(checkpointer=True, name="tt: nested inner")
)

_n3_middle = (
    StateGraph(State)
    .add_node("inner", _n3_inner)
    .add_edge(START, "inner")
    .add_edge("inner", END)
    .compile(checkpointer=True, name="tt: nested middle")
)

nested_3_levels_graph = (
    StateGraph(State)
    .add_node("outer", _n3_middle)
    .add_edge(START, "outer")
    .add_edge("outer", END)
    .compile(name="tt: nested 3 levels w/ interrupts")
)


# ---------------------------------------------------------------------------
# 9. Parent fans out to two parallel stateful subgraphs.
#    From test_parallel_subgraph_nodes_load_correct_state_on_replay.
# ---------------------------------------------------------------------------


class _ParallelSubAState(TypedDict, total=False):
    a_trail: Annotated[list[str], operator.add]


class _ParallelSubBState(TypedDict, total=False):
    b_trail: Annotated[list[str], operator.add]


class _ParallelParentState(TypedDict, total=False):
    results: Annotated[list[str], operator.add]


def _par_parent_step(state: _ParallelParentState) -> dict:
    return {"results": ["p"]}


def _par_sub_a_step(state: _ParallelSubAState) -> dict:
    return {"a_trail": ["a"]}


def _par_sub_b_step(state: _ParallelSubBState) -> dict:
    return {"b_trail": ["b"]}


_par_sub_a = (
    StateGraph(_ParallelSubAState)
    .add_node("sub_a_step", _par_sub_a_step)
    .add_edge(START, "sub_a_step")
    .add_edge("sub_a_step", END)
    .compile(checkpointer=True, name="tt: parallel sub_a")
)

_par_sub_b = (
    StateGraph(_ParallelSubBState)
    .add_node("sub_b_step", _par_sub_b_step)
    .add_edge(START, "sub_b_step")
    .add_edge("sub_b_step", END)
    .compile(checkpointer=True, name="tt: parallel sub_b")
)

parallel_subgraphs_graph = (
    StateGraph(_ParallelParentState)
    .add_node("parent_step", _par_parent_step)
    .add_node("sub_a_node", _par_sub_a)
    .add_node("sub_b_node", _par_sub_b)
    .add_edge(START, "parent_step")
    .add_edge("parent_step", "sub_a_node")
    .add_edge("parent_step", "sub_b_node")
    .add_edge("sub_a_node", END)
    .add_edge("sub_b_node", END)
    .compile(name="tt: parallel subgraphs")
)


# ---------------------------------------------------------------------------
# 10. Parent loops, calling a stateful subgraph every iteration.
#     From test_subgraph_called_in_loop_loads_state_on_replay.
# ---------------------------------------------------------------------------


class _LoopSubState(TypedDict, total=False):
    sub_trail: Annotated[list[str], operator.add]


class _LoopParentState(TypedDict, total=False):
    counter: int
    results: Annotated[list[str], operator.add]


def _loop_inc(state: _LoopParentState) -> dict:
    counter = state.get("counter", 0)
    return {"counter": counter + 1, "results": [f"inc:{counter}"]}


def _loop_sub_step(state: _LoopSubState) -> dict:
    return {"sub_trail": ["s"]}


def _loop_should_loop(state: _LoopParentState) -> str:
    return "inc" if state.get("counter", 0) < 2 else END


_loop_sub = (
    StateGraph(_LoopSubState)
    .add_node("sub_step", _loop_sub_step)
    .add_edge(START, "sub_step")
    .add_edge("sub_step", END)
    .compile(checkpointer=True, name="tt: loop sub")
)

subgraph_in_loop_graph = (
    StateGraph(_LoopParentState)
    .add_node("inc", _loop_inc)
    .add_node("sub_node", _loop_sub)
    .add_edge(START, "inc")
    .add_edge("inc", "sub_node")
    .add_conditional_edges("sub_node", _loop_should_loop, ["inc", END])
    .compile(name="tt: subgraph in loop")
)
