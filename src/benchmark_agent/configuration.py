"""Define the configurable parameters for the agent."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Optional

from langchain_core.runnables import RunnableConfig, ensure_config


@dataclass(kw_only=True)
class Configuration:
    """The configuration for the agent."""

    n_tools: int = field(
        default=100,
        metadata={"description": "The number of tools to use for the agent."},
    )

    tool_sleep: int = field(
        default=0,
        metadata={"description": "The number of seconds to sleep for each tool call."},
    )

    parallel_tool_calls: bool = field(
        default=True,
        metadata={"description": "Whether to use parallel tool calls in react agent."},
    )

    n_parallel_agents: int = field(
        default=10,
        metadata={"description": "The number of parallel agents to use."},
    )

    @classmethod
    def from_runnable_config(
        cls, config: Optional[RunnableConfig] = None
    ) -> Configuration:
        """Create a Configuration instance from a RunnableConfig object."""
        config = ensure_config(config)
        configurable = config.get("configurable") or {}
        _fields = {f.name for f in fields(cls) if f.init}
        return cls(**{k: v for k, v in configurable.items() if k in _fields})
