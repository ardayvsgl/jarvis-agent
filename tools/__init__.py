"""Tools package for Jarvis Assistant.

Importing this package automatically registers all built-in macOS tools
into the global ToolRegistry.
"""

from tools.base import BaseTool, ToolRegistry, registry
from tools.macos_system import (
    open_application,
    set_volume,
    get_system_status,
    create_desktop_folder,
)
from tools.spotlight import search_files
from tools.media import control_spotify

__all__ = [
    "BaseTool",
    "ToolRegistry",
    "registry",
    "open_application",
    "set_volume",
    "get_system_status",
    "create_desktop_folder",
    "search_files",
    "control_spotify",
]
