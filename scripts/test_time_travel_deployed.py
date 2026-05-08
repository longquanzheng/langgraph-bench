"""Drive the time-travel + interrupt + resume scenarios against a deployed
langgraph-server (LangGraph Platform / LangSmith Deployment).

Targets the graphs registered in this repo's `langgraph.json`:
  - time_travel_repro              (5-step linear, 3 interrupts, replay-from-start MRE)
  - tt_single_interrupt            (linear, 1 interrupt)
  - tt_sequential_interrupts       (linear, 2 interrupts in different nodes)
  - tt_multi_interrupts_one_node   (1 node containing 2 interrupts)
  - tt_subgraph_with_interrupt     (parent -> stateful subgraph with 1 interrupt)
  - tt_subgraph_two_interrupts     (parent -> stateful subgraph with 2 interrupts) [PR #7115/#7498 target]
  - tt_nested_3_levels             (parent -> outer -> inner with 2 interrupts)

Usage:

    # provide URL + key via CLI
    python scripts/test_time_travel_deployed.py --url https://my-deployment.us.langgraph.app

    # or via env vars (no CLI args needed)
    export LANGGRAPH_DEPLOYMENT_URL=https://...
    export LANGSMITH_API_KEY=lsv2_pt_...
    python scripts/test_time_travel_deployed.py

    # run a subset
    python scripts/test_time_travel_deployed.py --only time_travel_repro tt_subgraph_two_interrupts

    # bail on first failure
    python scripts/test_time_travel_deployed.py --fail-fast

The auth key is read from LANGSMITH_API_KEY (or --api-key). The script never
prints the key.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from dotenv import load_dotenv
from langgraph_sdk import get_client
from langgraph_sdk.client import LangGraphClient
from langgraph_sdk.schema import Checkpoint, Command


# ---------------------------------------------------------------------------
# Result + reporting helpers
# ---------------------------------------------------------------------------


@dataclass
class StepLog:
    name: str
    detail: str = ""


@dataclass
class CaseResult:
    name: str
    passed: bool = False
    skipped: bool = False
    reason: str = ""
    steps: list[StepLog] = field(default_factory=list)
    bug_evidence: str = ""

    def step(self, name: str, detail: str = "") -> None:
        self.steps.append(StepLog(name, detail))


def _short_cp(cp: Checkpoint | dict | None) -> str:
    if not cp:
        return "<none>"
    cid = cp.get("checkpoint_id") or ""
    ns = cp.get("checkpoint_ns") or ""
    return f"ns={ns!r} id=...{cid[-12:]}"


def _print_case(res: CaseResult) -> None:
    if res.skipped:
        flag = "SKIP"
    elif res.passed:
        flag = "PASS"
    else:
        flag = "FAIL"
    print(f"\n[{flag}] {res.name}")
    if res.skipped or not res.passed:
        if res.reason:
            print(f"       reason: {res.reason}")
    for s in res.steps:
        line = f"       - {s.name}"
        if s.detail:
            line += f": {s.detail}"
        print(line)
    if res.bug_evidence:
        print(f"       BUG EVIDENCE: {res.bug_evidence}")


# ---------------------------------------------------------------------------
# Small SDK helpers
# ---------------------------------------------------------------------------


async def _wait(
    client: LangGraphClient,
    thread_id: str,
    graph: str,
    *,
    input: dict | None = None,
    command: Command | None = None,
    checkpoint: Checkpoint | None = None,
) -> dict[str, Any]:
    """`client.runs.wait` returning the final state dict."""
    out = await client.runs.wait(
        thread_id=thread_id,
        assistant_id=graph,
        input=input,
        command=command,
        checkpoint=checkpoint,
    )
    if isinstance(out, list):
        return out[-1] if out else {}
    return out or {}


async def _new_thread(client: LangGraphClient) -> str:
    thread = await client.threads.create()
    return thread["thread_id"]


async def _history(client: LangGraphClient, thread_id: str, *, limit: int = 50):
    return await client.threads.get_history(thread_id, limit=limit)


def _next_eq(state: dict, expected: tuple[str, ...]) -> bool:
    return tuple(state.get("next") or ()) == expected


def _values(state: dict) -> dict:
    return state.get("values") or {}


def _pick_before(history: list[dict], next_node: tuple[str, ...]) -> dict | None:
    """Return the OLDEST checkpoint in history matching `next == next_node`.

    History is newest-first, so `[-1]` is the oldest. For TT scenarios we want
    the "before X first ran" checkpoint, not the "X interrupted, waiting" one.
    This mirrors the pattern in libs/langgraph/tests/test_time_travel.py:
        before_X = [s for s in history if s.next == ("X",)][-1]
    """
    matches = [s for s in history if _next_eq(s, next_node)]
    return matches[-1] if matches else None


def _interrupt_value(result: dict) -> Any:
    """Pull the first interrupt's value out of a `runs.wait` response."""
    interrupts = result.get("__interrupt__") or []
    if not interrupts:
        return None
    first = interrupts[0]
    if isinstance(first, dict):
        return first.get("value")
    return getattr(first, "value", None)


def _extract_subgraph_checkpoint(state: dict, *, depth: int) -> dict | None:
    """Walk `depth` levels of `tasks[0].state` to grab the deepest subgraph checkpoint.

    `depth=1` -> direct subgraph (parent.tasks[0].state.checkpoint)
    `depth=2` -> grandchild (parent.tasks[0].state.tasks[0].state.checkpoint)
    """
    cur: dict | None = state
    for _ in range(depth):
        if not cur or not cur.get("tasks"):
            return None
        task = cur["tasks"][0]
        cur = task.get("state")
    if not cur:
        return None
    cp = cur.get("checkpoint")
    if cp:
        return cp
    cfg = cur.get("config") or {}
    return cfg.get("configurable")


# ---------------------------------------------------------------------------
# Test cases (one per topology)
# ---------------------------------------------------------------------------


async def case_time_travel_repro(client: LangGraphClient) -> CaseResult:
    """Reproduce the 5/4 staging-only bug:
        prepare -> ask_1 -> ask_2 -> ask_3 -> finalize
        TT to next=("ask_1",), resume("NEW")
        Expected: visits[prepare] == 1 (no double-execution).
    """
    res = CaseResult(name="time_travel_repro")
    g = "time_travel_repro"
    tid = await _new_thread(client)
    res.step("create thread", tid)

    await _wait(client, tid, g, input={"trace": [], "visits": {}, "answers": []})
    await _wait(client, tid, g, command=Command(resume="a1"))
    await _wait(client, tid, g, command=Command(resume="a2"))
    final = await _wait(client, tid, g, command=Command(resume="a3"))
    res.step(
        "drove to END",
        f"trace={_values(final).get('trace')} visits={_values(final).get('visits')}",
    )

    history = await _history(client, tid)
    target = _pick_before(history, ("ask_1",))
    if target is None:
        res.reason = "no checkpoint with next=('ask_1',) in history"
        return res
    res.step("found target checkpoint (before ask_1)", _short_cp(target.get("checkpoint")))

    out = await _wait(client, tid, g, command=Command(resume="NEW"), checkpoint=target["checkpoint"])
    res.step("after TT resume (wait response)", f"value={out.get('trace')} visits={out.get('visits')} interrupt={_interrupt_value(out)!r}")

    visits = out.get("visits") or {}
    trace = out.get("trace") or []
    prepare_count = visits.get("prepare", 0)
    ask_1_count = visits.get("ask_1", 0)
    interrupt_after = _interrupt_value(out)

    ok_visits = prepare_count == 1 and ask_1_count == 1
    ok_interrupt = interrupt_after == "Question 2?"
    if ok_visits and ok_interrupt:
        res.passed = True
    else:
        msg = []
        if not ok_visits:
            msg.append(
                f"visits[prepare]={prepare_count} (want 1), "
                f"visits[ask_1]={ask_1_count} (want 1)"
            )
        if not ok_interrupt:
            msg.append(f"got next interrupt {interrupt_after!r}, want 'Question 2?'")
        res.bug_evidence = " | ".join(msg) + f" (trace={trace})"
    return res


async def case_single_interrupt(client: LangGraphClient) -> CaseResult:
    """node_a -> ask_human(interrupt) -> node_b
       Drive to END. Then TT to next=('ask_human',) and REPLAY (no command).
       Expected: 'What is your input?' interrupt re-fires, value still == ['a']
       (no extra entries from pre-TT nodes re-running).
    """
    res = CaseResult(name="tt_single_interrupt")
    g = "tt_single_interrupt"
    tid = await _new_thread(client)
    res.step("create thread", tid)

    r1 = await _wait(client, tid, g, input={"value": []})
    res.step("first run -> interrupt", f"interrupt={_interrupt_value(r1)!r}")
    final = await _wait(client, tid, g, command=Command(resume="orig"))
    res.step("resume to END", f"value={final.get('value')}")

    history = await _history(client, tid)
    target = _pick_before(history, ("ask_human",))
    if target is None:
        res.reason = "no checkpoint with next=('ask_human',) in history"
        return res
    target_value = (target.get("values") or {}).get("value")
    res.step(
        "target (next=ask_human)",
        f"{_short_cp(target.get('checkpoint'))} value={target_value}",
    )

    out = await _wait(client, tid, g, checkpoint=target["checkpoint"])
    value = out.get("value") or []
    iv = _interrupt_value(out)
    res.step("after TT replay (wait response)", f"value={value} interrupt={iv!r}")

    if iv == "What is your input?" and value == target_value:
        res.passed = True
    else:
        problems = []
        if iv != "What is your input?":
            problems.append(f"interrupt={iv!r}, want 'What is your input?'")
        if value != target_value:
            problems.append(f"value={value}, want {target_value} (no pre-TT nodes should re-run)")
        res.bug_evidence = " | ".join(problems)
    return res


async def case_sequential_interrupts(client: LangGraphClient) -> CaseResult:
    """node_a -> interrupt_1 -> interrupt_2 -> node_b
       Drive through both interrupts to END. Then TT to next=('interrupt_2',)
       and REPLAY. Expected: 'Second question?' re-fires; value reflects only
       up to the TT checkpoint (no pre-TT nodes re-run).
    """
    res = CaseResult(name="tt_sequential_interrupts")
    g = "tt_sequential_interrupts"
    tid = await _new_thread(client)
    res.step("create thread", tid)

    await _wait(client, tid, g, input={"value": []})
    await _wait(client, tid, g, command=Command(resume="ans1"))
    final = await _wait(client, tid, g, command=Command(resume="ans2"))
    res.step("drove to END", f"value={final.get('value')}")

    history = await _history(client, tid)
    target = _pick_before(history, ("interrupt_2",))
    if target is None:
        res.reason = "no checkpoint with next=('interrupt_2',) in history"
        return res
    target_value = (target.get("values") or {}).get("value")
    res.step(
        "target (next=interrupt_2)",
        f"{_short_cp(target.get('checkpoint'))} value={target_value}",
    )

    out = await _wait(client, tid, g, checkpoint=target["checkpoint"])
    value = out.get("value") or []
    iv = _interrupt_value(out)
    res.step("after TT replay (wait response)", f"value={value} interrupt={iv!r}")

    if iv == "Second question?" and value == target_value:
        res.passed = True
    else:
        problems = []
        if iv != "Second question?":
            problems.append(f"interrupt={iv!r}, want 'Second question?'")
        if value != target_value:
            problems.append(
                f"value={value}, want {target_value} (no node_a or interrupt_1 should re-run)"
            )
        res.bug_evidence = " | ".join(problems)
    return res


async def case_multi_interrupts_one_node(client: LangGraphClient) -> CaseResult:
    """ask(interrupt(); interrupt()) -> after
       Drive through both interrupts, TT to next=('ask',) BEFORE first run,
       and just REPLAY (no resume) -- the first interrupt should re-fire.
       (Mirror of test_multiple_interrupts_in_one_node in PR #7038.)
    """
    res = CaseResult(name="tt_multi_interrupts_one_node")
    g = "tt_multi_interrupts_one_node"
    tid = await _new_thread(client)
    res.step("create thread", tid)

    r = await _wait(client, tid, g, input={"value": []})
    res.step("hit Q1", f"interrupt={_interrupt_value(r)!r}")
    r = await _wait(client, tid, g, command=Command(resume="ans1"))
    res.step("hit Q2", f"interrupt={_interrupt_value(r)!r}")
    final = await _wait(client, tid, g, command=Command(resume="ans2"))
    res.step("done", f"value={final.get('value')}")

    history = await _history(client, tid)
    target = _pick_before(history, ("ask",))
    if target is None:
        res.reason = "no checkpoint with next=('ask',) in history"
        return res
    res.step("target (before ask)", _short_cp(target.get("checkpoint")))

    r = await _wait(client, tid, g, checkpoint=target["checkpoint"])
    iv = _interrupt_value(r)
    res.step("after TT replay", f"interrupt={iv!r}")
    if iv == "First question?":
        res.passed = True
    else:
        res.bug_evidence = f"after TT replay expected 'First question?', got {iv!r}"
    return res


async def case_subgraph_with_interrupt(client: LangGraphClient) -> CaseResult:
    """router -> stateful_subgraph(step_a -> ask_human -> step_b) -> post_process
       Drive to END. TT to parent next=('subgraph_node',) and REPLAY (no command).
       Expected: 'Provide input:' interrupt re-fires, parent value matches the TT
       checkpoint's value (no router re-run, etc.).
    """
    res = CaseResult(name="tt_subgraph_with_interrupt")
    g = "tt_subgraph_with_interrupt"
    tid = await _new_thread(client)
    res.step("create thread", tid)

    r = await _wait(client, tid, g, input={"value": []})
    res.step("first run -> interrupt", f"iv={_interrupt_value(r)!r}")
    final = await _wait(client, tid, g, command=Command(resume="orig"))
    res.step("resumed to END", f"value={final.get('value')}")

    history = await _history(client, tid)
    target = _pick_before(history, ("subgraph_node",))
    if target is None:
        res.reason = "no checkpoint with next=('subgraph_node',) in history"
        return res
    target_value = (target.get("values") or {}).get("value")
    res.step(
        "target (next=subgraph_node)",
        f"{_short_cp(target.get('checkpoint'))} value={target_value}",
    )

    out = await _wait(client, tid, g, checkpoint=target["checkpoint"])
    value = out.get("value") or []
    iv = _interrupt_value(out)
    res.step("after TT replay (wait response)", f"value={value} interrupt={iv!r}")

    if iv == "Provide input:" and value == target_value:
        res.passed = True
    else:
        problems = []
        if iv != "Provide input:":
            problems.append(f"interrupt={iv!r}, want 'Provide input:'")
        if value != target_value:
            problems.append(
                f"value={value}, want {target_value} (router etc. should not re-run)"
            )
        res.bug_evidence = " | ".join(problems)
    return res


async def case_subgraph_two_interrupts(client: LangGraphClient) -> CaseResult:
    """parent -> executor(step_a -> ask_1 -> ask_2)  (subgraph with checkpointer=True)
       This is the topology of the original PR #7115/#7498 fix.

       Drive through both interrupts. Then time-travel back to the SUBGRAPH
       checkpoint at the first interrupt and resume("NEW"). Expected: Q1 fires,
       step_a does NOT re-run. After resume Q2 should fire.
    """
    res = CaseResult(name="tt_subgraph_two_interrupts")
    g = "tt_subgraph_two_interrupts"
    tid = await _new_thread(client)
    res.step("create thread", tid)

    r = await _wait(client, tid, g, input={"value": []})
    res.step("first run -> Q1", f"iv={_interrupt_value(r)!r}")

    parent_state = await client.threads.get_state(tid, subgraphs=True)
    sub_cfg_at_q1 = _extract_subgraph_checkpoint(parent_state, depth=1)
    if not sub_cfg_at_q1:
        res.reason = "could not capture subgraph checkpoint at Q1 from parent state"
        res.step("parent_state.tasks", str(parent_state.get("tasks")))
        return res
    res.step("captured sub cp @ Q1", _short_cp(sub_cfg_at_q1))

    await _wait(client, tid, g, command=Command(resume="a1"))
    final = await _wait(client, tid, g, command=Command(resume="a2"))
    res.step("drove to END", f"value={_values(final).get('value')}")

    r = await _wait(client, tid, g, command=Command(resume="NEW"), checkpoint=sub_cfg_at_q1)
    iv = _interrupt_value(r)
    res.step("TT to sub cp @ Q1, resume('NEW')", f"interrupt={iv!r}")

    state = _values(await client.threads.get_state(tid))
    value = state.get("value") or []
    res.step("final parent value", f"{value}")

    if iv == "Question 2?":
        res.passed = True
    else:
        res.bug_evidence = (
            f"after TT+resume('NEW') expected next interrupt 'Question 2?', got {iv!r}\n"
            f"         parent value={value}"
        )
    return res


async def case_nested_3_levels(client: LangGraphClient) -> CaseResult:
    """parent -> outer (stateful) -> inner (stateful: step_a -> ask_1 -> ask_2)
       TT back to the innermost subgraph checkpoint at the first interrupt.
    """
    res = CaseResult(name="tt_nested_3_levels")
    g = "tt_nested_3_levels"
    tid = await _new_thread(client)
    res.step("create thread", tid)

    r = await _wait(client, tid, g, input={"value": []})
    res.step("first run -> Q1", f"iv={_interrupt_value(r)!r}")

    parent_state = await client.threads.get_state(tid, subgraphs=True)
    inner_cfg = _extract_subgraph_checkpoint(parent_state, depth=2)
    if not inner_cfg:
        res.reason = "could not capture innermost subgraph checkpoint at Q1"
        res.step("parent_state.tasks", str(parent_state.get("tasks")))
        return res
    res.step("captured inner cp @ Q1", _short_cp(inner_cfg))

    await _wait(client, tid, g, command=Command(resume="a1"))
    final = await _wait(client, tid, g, command=Command(resume="a2"))
    res.step("drove to END", f"value={_values(final).get('value')}")

    r = await _wait(client, tid, g, command=Command(resume="NEW"), checkpoint=inner_cfg)
    iv = _interrupt_value(r)
    res.step("TT to inner cp @ Q1, resume('NEW')", f"interrupt={iv!r}")

    state = _values(await client.threads.get_state(tid))
    value = state.get("value") or []
    res.step("final parent value", f"{value}")

    if iv == "Question 2?":
        res.passed = True
    else:
        res.bug_evidence = (
            f"after TT+resume expected next interrupt 'Question 2?', got {iv!r}\n"
            f"         parent value={value}"
        )
    return res


CASES: dict[str, Callable[[LangGraphClient], Awaitable[CaseResult]]] = {
    "time_travel_repro": case_time_travel_repro,
    "tt_single_interrupt": case_single_interrupt,
    "tt_sequential_interrupts": case_sequential_interrupts,
    "tt_multi_interrupts_one_node": case_multi_interrupts_one_node,
    "tt_subgraph_with_interrupt": case_subgraph_with_interrupt,
    "tt_subgraph_two_interrupts": case_subgraph_two_interrupts,
    "tt_nested_3_levels": case_nested_3_levels,
}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


async def run(args: argparse.Namespace) -> int:
    url = args.url or os.getenv("LANGGRAPH_DEPLOYMENT_URL")
    api_key = args.api_key or os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGGRAPH_API_KEY")
    if not url:
        print(
            "ERROR: deployment URL is required. Pass --url or set LANGGRAPH_DEPLOYMENT_URL.",
            file=sys.stderr,
        )
        return 2
    if not api_key:
        print(
            "WARNING: no API key found in env (LANGSMITH_API_KEY / LANGGRAPH_API_KEY) "
            "and --api-key not provided. Continuing without auth.",
            file=sys.stderr,
        )

    print(f"Target deployment: {url}")
    print(f"Auth: {'<api key set>' if api_key else '<none>'}")

    client = get_client(url=url, api_key=api_key)

    selected = args.only or list(CASES.keys())
    unknown = [n for n in selected if n not in CASES]
    if unknown:
        print(f"ERROR: unknown case(s): {unknown}", file=sys.stderr)
        print(f"available: {list(CASES.keys())}", file=sys.stderr)
        return 2

    results: list[CaseResult] = []
    for name in selected:
        try:
            res = await CASES[name](client)
        except Exception as e:
            res = CaseResult(name=name, reason=f"exception: {e!r}")
            res.step("traceback", traceback.format_exc().splitlines()[-3:][-1])
        results.append(res)
        _print_case(res)
        if args.fail_fast and not res.passed and not res.skipped:
            print("\n--fail-fast: stopping.")
            break

    print("\n" + "=" * 72)
    print("Summary:")
    width = max(len(r.name) for r in results) if results else 10
    n_pass = sum(1 for r in results if r.passed)
    n_fail = sum(1 for r in results if not r.passed and not r.skipped)
    n_skip = sum(1 for r in results if r.skipped)
    for r in results:
        if r.skipped:
            tag = "SKIP"
        elif r.passed:
            tag = "PASS"
        else:
            tag = "FAIL"
        print(f"  {tag:4s}  {r.name:<{width}}  {r.bug_evidence or r.reason}")
    print(f"\n  totals: {n_pass} passed, {n_fail} failed, {n_skip} skipped")

    return 0 if n_fail == 0 else 1


def main() -> None:
    load_dotenv()  # picks up .env in CWD
    parser = argparse.ArgumentParser(
        description="Drive time-travel + interrupt scenarios against a deployed langgraph-server."
    )
    parser.add_argument(
        "--url",
        help="LangGraph deployment URL (or env LANGGRAPH_DEPLOYMENT_URL).",
    )
    parser.add_argument(
        "--api-key",
        help="LangSmith API key (or env LANGSMITH_API_KEY / LANGGRAPH_API_KEY). Never logged.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="CASE",
        help=f"Run a subset. Available: {list(CASES.keys())}",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop on first failure.",
    )
    args = parser.parse_args()
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
