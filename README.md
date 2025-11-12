# langgraph-benchmark-agent

To run the benchmark:

1) start the server:

```bash
pip install -U "langgraph-cli[inmem]"
python -m pip install -e .
langgraph dev
```

2) create the run:

```python
from langgraph_sdk import get_client
client = get_client()

config = {
    "n_parallel_agents": 5,
    "tool_sleep": 0.2,
    "n_tools": 10,
    "parallel_tool_calls": True
}
response = await client.runs.wait(
    input={"messages": "hi"},
    config=config,
    thread_id=None,
    assistant_id="agent"
)
```