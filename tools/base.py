"""Base architecture and registry for Jarvis Tool Calling system.

Provides:
- BaseTool abstract class with Pydantic parameter schemas.
- Automatic conversion to Ollama/OpenAI tool calling schemas.
- ToolRegistry for discovery, execution, and orchestration.
"""

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Type
from pydantic import BaseModel


class BaseTool(ABC):
    """Abstract base class for all tools executable by Jarvis."""

    name: str
    description: str
    parameters: Type[BaseModel]

    @abstractmethod
    def execute(self, **kwargs: Any) -> str:
        """Execute the tool with validated arguments and return a string result."""
        pass

    def to_ollama_schema(self) -> Dict[str, Any]:
        """Convert tool definition into Ollama / OpenAI function calling schema."""
        schema = self.parameters.model_json_schema()
        # Clean up Pydantic schema titles for cleaner LLM prompts
        properties = schema.get("properties", {})
        required = schema.get("required", [])

        # Remove redundant title fields inside properties
        cleaned_properties = {}
        for prop_name, prop_data in properties.items():
            prop_copy = dict(prop_data)
            prop_copy.pop("title", None)
            cleaned_properties[prop_name] = prop_copy

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": cleaned_properties,
                    "required": required,
                },
            },
        }


class ToolRegistry:
    """Central registry for discovering and executing tools."""

    def __init__(self) -> None:
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool_or_class: Any) -> Any:
        """Register a tool instance or class in the registry."""
        if isinstance(tool_or_class, type) and issubclass(tool_or_class, BaseTool):
            tool_instance = tool_or_class()
        elif isinstance(tool_or_class, BaseTool):
            tool_instance = tool_or_class
        else:
            raise ValueError(f"Object {tool_or_class} must be an instance or subclass of BaseTool.")

        self._tools[tool_instance.name] = tool_instance
        return tool_or_class

    def get(self, name: str) -> Optional[BaseTool]:
        """Retrieve a registered tool by its name."""
        return self._tools.get(name)

    def get_all(self) -> List[BaseTool]:
        """Return all registered tools."""
        return list(self._tools.values())

    def get_ollama_tools(self) -> List[Dict[str, Any]]:
        """Return all tool schemas formatted for Ollama / LLM function calling."""
        return [tool.to_ollama_schema() for tool in self._tools.values()]

    def execute(self, tool_name: str, **kwargs: Any) -> str:
        """Validate parameters and execute a registered tool by name."""
        tool = self.get(tool_name)
        if not tool:
            return f"Hata: '{tool_name}' adında bir araç bulunamadı."

        try:
            # Validate parameters through the tool's Pydantic schema
            validated_args = tool.parameters(**kwargs).model_dump()
            return tool.execute(**validated_args)
        except Exception as e:
            return f"'{tool_name}' çalıştırılırken hata oluştu: {str(e)}"


# Global registry singleton
registry = ToolRegistry()
