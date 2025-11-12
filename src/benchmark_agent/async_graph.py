import asyncio
from typing import Any, Callable, Optional
from uuid import uuid4

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import create_react_agent
from langgraph.pregel import Pregel

from benchmark_agent.configuration import Configuration


def make_react_agent(
    name: str, n_tools: int, tool_sleep: int = 0, parallel_tool_calls: bool = True
) -> Pregel:
    class FakeFuntionChatModel(FakeMessagesListChatModel):
        def bind_tools(self, functions: list):
            return self

        def _generate(
            self,
            messages: list[BaseMessage],
            stop: Optional[list[str]] = None,
            run_manager: Optional[CallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> ChatResult:
            response = self.responses[self.i].copy()
            if self.i < len(self.responses) - 1:
                self.i += 1
            else:
                self.i = 0
            generation = ChatGeneration(message=response)
            return ChatResult(generations=[generation])

    @tool
    async def fake_tool(query: str):
        """Fake tool."""
        await asyncio.sleep(tool_sleep)
        return f"result for query: {query}"

    if parallel_tool_calls:
        responses = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": str(uuid4()),
                        "name": fake_tool.name,
                        "args": {"query": str(uuid4())},
                    }
                    for _ in range(n_tools)
                ],
                id=str(uuid4()),
            )
        ]
    else:
        responses = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": str(uuid4()),
                        "name": fake_tool.name,
                        "args": {"query": str(uuid4())},
                    }
                ],
                id=str(uuid4()),
            )
            for _ in range(n_tools)
        ]

    responses.append(AIMessage(content="final answer", name=name, id=str(uuid4())))
    model = FakeFuntionChatModel(responses=responses)
    # v2 will run ToolNode in parallel using Send for multiple tool calls
    return create_react_agent(model, [fake_tool], version="v2", name=name)


def make_graph(config: RunnableConfig) -> Pregel:
    configuration = Configuration.from_runnable_config(config)
    # parent graph
    graph = StateGraph(MessagesState, config_schema=Configuration)

    def make_call_agent(agent: Pregel) -> Callable[[MessagesState], MessagesState]:
        async def call_react_agent(state: MessagesState) -> MessagesState:
            response = await agent.ainvoke(state)
            ai_message = response["messages"][-1]
            return {"messages": [ai_message]}

        return call_react_agent

    for i in range(1, configuration.n_parallel_agents + 1):
        react_agent = make_react_agent(
            f"agent_{i}",
            configuration.n_tools,
            tool_sleep=configuration.tool_sleep,
            parallel_tool_calls=configuration.parallel_tool_calls,
        )
        graph.add_edge(START, f"agent_{i}")
        graph.add_node(f"agent_{i}", make_call_agent(react_agent))

    return graph.compile()
