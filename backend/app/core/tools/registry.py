from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional, Set, Type
from pydantic import BaseModel

RiskTier = Literal["low", "medium", "high"]


@dataclass
class Tool:
    name: str
    description: str
    args_model: Type[BaseModel]
    handler: Callable[..., Awaitable[Any]]
    risk_tier: RiskTier
    flags: Set[str] = field(default_factory=set)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool with name '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def list_tools(self) -> List[Tool]:
        return list(self._tools.values())

    def clear(self) -> None:
        self._tools.clear()


# Global registry singleton
registry = ToolRegistry()

