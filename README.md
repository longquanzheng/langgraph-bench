# `update_state` writes to a reduced channel are dropped on the langgraph-api Postgres server runtime

## Summary

On the **`langgraph-api` server**, injecting state out of band via
`POST /threads/{id}/state` (SDK: `client.threads.update_state`) does **not**
persist writes to a reduced channel (e.g. `messages` with `add_messages`) when
the server runs on the **Postgres runtime**. The call returns `200` and a new
`source="update"` checkpoint is created, but `GET /threads/{id}/state` reports
`values.messages == []`.

The **identical** operation:

- **commits correctly on the server's in-memory runtime** (`langgraph dev`), and
- **commits correctly against `PostgresSaver` used directly** via core
  `graph.update_state(...)`.

So core `update_state` and the Postgres checkpointer are fine — the write is
lost in the **server's Postgres runtime state-update path**. Because the same
server behaves differently on inmem vs Postgres for a core, documented
operation, we believe this is a server-runtime bug (or, if intended, we'd like
to know the supported way to inject prior messages into committed state on
Postgres).

## Impact

`update_state` is the documented way to inject/rewrite thread state out of band.
Any feature relying on it against a Postgres-backed deployment silently loses the
written messages, while looking correct under local `langgraph dev` (inmem)
testing — so it is easy to ship unknowingly. (In our app this broke thread
clone, fork/branch, manual compaction, and cross-instance import.)

## Environment

| Package | Version |
|---|---|
| `langchain/langgraph-api` (image) | **0.11.0rc6-py3.11** (also repro'd on **0.11.0rc9-py3.11**) |
| `langgraph` | 1.2.7 |
| `langgraph-checkpoint` | 4.1.1 |
| `langgraph-checkpoint-postgres` | 3.1.0 |
| `langgraph-runtime-inmem` | 0.31.0rc6 |
| `langgraph-sdk` | 0.4.2 |
| Python / Postgres | 3.11 / 16 |

## Results (what this bundle demonstrates)

| Path | `update_state` → `get_state().values.messages` |
|---|---|
| Server, **Postgres** runtime (`langgraph up`) | **0** ❌ |
| Server, **in-memory** runtime (`langgraph dev`) | **2** ✅ |
| Core `update_state` + **`InMemorySaver`** | 2 ✅ |
| Core `update_state` + **`PostgresSaver`** (incl. `as_node="__start__"`) | 2 ✅ |

`as_node` is not the trigger (the library commits *with* `as_node="__start__"`;
the server drops it with none / `__start__` / a real node name). Message shape
(role/content dicts, typed dicts, SDK `BaseMessage`) and a leading
`RemoveMessage(REMOVE_ALL_MESSAGES)` make no difference.

---

## Files in this bundle

| File | Purpose |
|---|---|
| `graph.py` | Minimal 1-node graph whose only state is `messages: Annotated[list, add_messages]` |
| `langgraph.json` | Graph config for `langgraph dev` / `langgraph up` / LangGraph Cloud deploy |
| `pyproject.toml` | Package metadata required for `langgraph up` Docker build |
| `.env.example` | Template for `LANGSMITH_API_KEY` (copy to `.env` locally; never commit `.env`) |
| `repro_server.py` | Injects messages via the SDK against a server URL, prints the committed count |
| `repro_library.py` | Same `update_state` against `PostgresSaver` and `InMemorySaver` directly (control) |
| `requirements.txt` | Pinned versions for local repro scripts |
| `docker-compose.postgres.yml` | Throwaway Postgres for `repro_library.py` |

## How to reproduce

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For local `langgraph up`, copy the env template and set your LangSmith key:

```bash
cp .env.example .env
# edit .env and set LANGSMITH_API_KEY=...
```

### 1. Server, in-memory runtime — expect 2 ✅

```bash
langgraph dev            # serves graph "repro" in memory (default :2024)
python repro_server.py http://localhost:2024
# committed messages after update_state = 2
```

### 2. Server, Postgres runtime — expect 0 ❌ (the bug)

```bash
langgraph up --port 8123 --wait
# or pin the reported image:
# langgraph up --port 8123 --api-version 0.11.0rc6 --wait
python repro_server.py http://localhost:8123
# committed messages after update_state = 0
```

(`langgraph up` provisions its own Postgres. Requires `LANGSMITH_API_KEY` in
`.env` locally, or in the LangGraph Cloud deployment settings for remote deploy.)

### 3. Library control — both 2 ✅ (isolates the bug to the server)

```bash
docker compose -f docker-compose.postgres.yml up -d
python repro_library.py postgres://postgres:postgres@localhost:5432/postgres
# InMemorySaver: committed messages = 2
# PostgresSaver: committed messages = 2
```

## Deploy (GitHub → LangGraph Cloud)

This repo is a minimal LangGraph app with graph id `repro`. To deploy:

1. Push to GitHub (`longquanzheng/langgraph-bench`).
2. In LangGraph Cloud, create a deployment pointing at this repo/branch.
3. Set `LANGSMITH_API_KEY` (or license key) in the deployment environment.
4. After deploy, run the server repro against the deployment URL:

```bash
python repro_server.py https://<your-deployment-url>
```

Local Docker build prerequisites (handled by the files above):

- `pyproject.toml` — lets `langgraph up` install the project in the API image
- `langgraph.json` `"env": "./.env"` — loads local secrets for `langgraph up`
- `.dockerignore` — keeps `.venv` out of the Docker build context

## Likely area

The `messages`-channel write survives when it goes through core
`Pregel.update_state` → `PostgresSaver` directly (step 3), but is lost when it
goes through the **server's** Postgres runtime handler for
`POST /threads/{id}/state`. The checkpoint row is written (`source="update"`,
`next` advanced) but the reduced-channel write is not materialized into
`channel_values` on read — pointing at the server's Postgres runtime
state-update/serialization path rather than `langgraph-checkpoint-postgres` or
core `update_state`.

## Question for the team

Is out-of-band `update_state` to a reduced channel expected to persist on the
Postgres server runtime the way it does on the in-memory runtime and on
`PostgresSaver` directly? If so this is a server-runtime bug; if the divergence
is intended, what is the supported way to inject prior messages into a thread's
committed state on Postgres (short of copying a checkpoint or executing a run)?
