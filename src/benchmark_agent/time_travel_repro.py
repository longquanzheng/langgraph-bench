"""Reproducer for the time-travel + resume bug discussed in Slack thread
https://langchain.slack.com/archives/C089WA1UYR2/p1773147089548899

Expected (correct) behaviour:

    1. Run graph end-to-end resuming each interrupt: prepare -> ask_1 -> ask_2 -> ask_3 -> finalize.
       trace == ["prepare", "ask_1", "ask_2", "ask_3", "finalize"], visits all == 1.
    2. Time-travel back to the checkpoint right before ask_1's interrupt.
    3. Send Command(resume="x"). The run should *only* execute ask_1 (with the new resume
       value), then ask_2 (which interrupts again).

Buggy behaviour reported by jtamsen against deployed langgraph-server (LG 1.1.9):

    After step 3, the trace shows that prepare_node ran AGAIN ("prepare" appears twice and
    visits["prepare"] == 2), even though we asked to resume from after ask_1's interrupt.
    This works fine under `langgraph dev` locally but fails in the deployed runtime.

Each node logs to the standard logger so you can also confirm the bug from container logs.
"""

from __future__ import annotations

import logging
import operator
from typing import Annotated

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from typing_extensions import TypedDict

logger = logging.getLogger(__name__)


def _merge_visits(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    """Sum per-node visit counts from concurrent updates."""
    out = dict(left)
    for k, v in right.items():
        out[k] = out.get(k, 0) + v
    return out


class State(TypedDict, total=False):
    """Graph state.

    `trace` accumulates the name of every node that runs (via list concat reducer)
    so a deployed-side assertion can detect re-execution. `visits` counts per-node
    executions for an at-a-glance view. `answers` collects the resume values from
    each interrupt so we can verify the resume payload is threaded through correctly.
    """

    trace: Annotated[list[str], operator.add]
    visits: Annotated[dict[str, int], _merge_visits]
    answers: Annotated[list[str], operator.add]


def prepare_node(state: State) -> dict:
    """Pre-interrupt node. The bug manifests as this running again on resume-after-time-travel."""
    logger.info("[time_travel_repro] prepare_node executing")
    return {"trace": ["prepare"], "visits": {"prepare": 1}}


def ask_1(state: State) -> dict:
    """First interrupt node."""
    logger.info("[time_travel_repro] ask_1 executing (will interrupt)")
    answer = interrupt("Question 1?")
    logger.info("[time_travel_repro] ask_1 resumed with answer=%r", answer)
    return {
        "trace": ["ask_1"],
        "visits": {"ask_1": 1},
        "answers": [str(answer)],
    }


def ask_2(state: State) -> dict:
    """Second interrupt node."""
    logger.info("[time_travel_repro] ask_2 executing (will interrupt)")
    answer = interrupt("Question 2?")
    logger.info("[time_travel_repro] ask_2 resumed with answer=%r", answer)
    return {
        "trace": ["ask_2"],
        "visits": {"ask_2": 1},
        "answers": [str(answer)],
    }


def ask_3(state: State) -> dict:
    """Third interrupt node."""
    logger.info("[time_travel_repro] ask_3 executing (will interrupt)")
    answer = interrupt("Question 3?")
    logger.info("[time_travel_repro] ask_3 resumed with answer=%r", answer)
    return {
        "trace": ["ask_3"],
        "visits": {"ask_3": 1},
        "answers": [str(answer)],
    }


def finalize_node(state: State) -> dict:
    """Terminal post-interrupt node."""
    logger.info("[time_travel_repro] finalize_node executing")
    return {"trace": ["finalize"], "visits": {"finalize": 1}}


_builder = StateGraph(State)
_builder.add_node("prepare", prepare_node)
_builder.add_node("ask_1", ask_1)
_builder.add_node("ask_2", ask_2)
_builder.add_node("ask_3", ask_3)
_builder.add_node("finalize", finalize_node)
_builder.add_edge(START, "prepare")
_builder.add_edge("prepare", "ask_1")
_builder.add_edge("ask_1", "ask_2")
_builder.add_edge("ask_2", "ask_3")
_builder.add_edge("ask_3", "finalize")
_builder.add_edge("finalize", END)

graph = _builder.compile(name="Time Travel Repro")
