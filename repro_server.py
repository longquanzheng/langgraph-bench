"""Server-level repro: inject messages via update_state, read them back.

Point this at a running langgraph-api server and it prints how many messages
survive an out-of-band `update_state`. Run it against BOTH:

  * an in-memory server   ->  `langgraph dev`   (default port 2024)
  * a Postgres server      ->  `langgraph up`    (default port 8123)

and compare. Expected: 2. On the Postgres server runtime you get 0.

Usage:
  python repro_server.py http://localhost:2024     # in-memory  -> 2
  python repro_server.py http://localhost:8123     # postgres   -> 0  (bug)
"""

import asyncio
import sys

from langchain_core.messages import AIMessage, HumanMessage
from langgraph_sdk import get_client

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8123"


async def main() -> None:
    client = get_client(url=URL)

    thread = await client.threads.create(metadata={"graph_id": "repro"})
    tid = thread["thread_id"]

    # The documented way to inject state out of band. `as_node` is not the
    # trigger (omit it, or use a real node name, and it still reproduces).
    await client.threads.update_state(
        tid,
        values={
            "messages": [
                HumanMessage("remember daffodil", id="h1"),
                AIMessage("ok, daffodil", id="a1"),
            ]
        },
        as_node="__start__",
    )

    state = await client.threads.get_state(tid)
    messages = state["values"].get("messages", [])
    print(
        f"{URL}\n"
        f"  committed messages after update_state = {len(messages)}\n"
        f"  next = {state.get('next')}  source = {(state.get('metadata') or {}).get('source')}\n"
        f"  --> expected 2; the Postgres server runtime yields 0 (BUG)"
    )


if __name__ == "__main__":
    asyncio.run(main())
