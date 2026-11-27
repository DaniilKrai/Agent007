import asyncio
import json
import math
import re
import sys

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import PaginatedRequestParams, Tool

if TYPE_CHECKING:
    from agent_my.tools.registry import ToolRegistry


@dataclass(frozen=True)
class MCPServer:
    name: str
    parameters: StdioServerParameters
    timeout_seconds: float
    allowed_tools: frozenset[str]


def mcp_tool_identity(name: str) -> dict[str, str]:
    if not isinstance(name, str):
        return {}
    parts = name.split("__", 2)
    if len(parts) == 3 and parts[0] == "mcp" and parts[1] and parts[2]:
        return {"server": parts[1], "tool": parts[2]}
    return {}


@asynccontextmanager
async def _connect(server: MCPServer) -> AsyncIterator[ClientSession]:
    async with asyncio.timeout(server.timeout_seconds):
        async with stdio_client(server.parameters) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                yield session


async def _discover(server: MCPServer) -> list[Tool]:
    async with _connect(server) as session:
        page = await session.list_tools()
        tools = list(page.tools)
        while page.nextCursor is not None:
            page = await session.list_tools(params=PaginatedRequestParams(cursor=page.nextCursor))
            tools.extend(page.tools)
        return tools


async def _call(server: MCPServer, tool_name: str, arguments: dict) -> dict:
    async with _connect(server) as session:
        result = await session.call_tool(tool_name, arguments=arguments)

    if result.isError:
        message = "\n".join(block.text for block in result.content if block.type == "text")
        raise ValueError(message or "MCP-сервер вернул ошибку")
    if result.structuredContent is not None:
        return result.structuredContent
    return {"content": [block.model_dump(mode="json") for block in result.content]}


def _invoke(server: MCPServer, tool_name: str, /, **arguments) -> dict:
    if tool_name not in server.allowed_tools:
        raise ValueError(f"MCP-вызов запрещён: {server.name}/{tool_name}")

    try:
        return asyncio.run(_call(server, tool_name, arguments))
    except TimeoutError as exc:
        raise ValueError(f"Таймаут MCP: {server.name}/{tool_name}") from exc
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Сбой MCP: {server.name}/{tool_name}") from exc


def _server_from_config(name: str, settings: dict, cwd: Path) -> MCPServer:
    if re.fullmatch(r"[a-zA-Z0-9-]+", name) is None:
        raise ValueError("некорректное имя сервера")
    if not isinstance(settings, dict):
        raise ValueError("настройки сервера должны быть объектом")

    command = settings.get("command")
    args = settings.get("args", [])
    allowed_tools = settings.get("allowed_tools")
    timeout = settings.get("timeout_seconds", 15)
    if not isinstance(command, str) or not command.strip():
        raise ValueError("command должен быть непустой строкой")
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise ValueError("args должен быть списком строк")
    if not isinstance(allowed_tools, list) or not all(isinstance(tool, str) and tool for tool in allowed_tools):
        raise ValueError("allowed_tools должен быть списком имён инструментов")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout_seconds должен быть положительным числом")

    return MCPServer(
        name=name,
        parameters=StdioServerParameters(
            command=sys.executable if command == "python" else command,
            args=args,
            cwd=cwd,
        ),
        timeout_seconds=timeout,
        allowed_tools=frozenset(allowed_tools),
    )


def register_mcp_tools(registry: "ToolRegistry", config_path: Path) -> list[tuple[str, str]]:
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        servers = config.get("mcpServers") if isinstance(config, dict) else None
        if not isinstance(servers, dict):
            raise ValueError("mcpServers должен быть объектом")
    except (OSError, ValueError) as exc:
        return [("mcp.json", f"ошибка конфигурации: {exc}")]

    errors = []
    for name, settings in servers.items():
        try:
            server = _server_from_config(name, settings, config_path.resolve().parent)
        except ValueError as exc:
            errors.append((name, str(exc)))
            continue
        if not server.allowed_tools:
            continue
        try:
            tools = asyncio.run(_discover(server))
        except TimeoutError:
            errors.append((name, "истекло время ожидания подключения"))
            continue
        except Exception as exc:
            errors.append((name, f"не удалось подключиться: {type(exc).__name__}"))
            continue

        for missing in sorted(server.allowed_tools - {tool.name for tool in tools}):
            errors.append((name, f"сервер не предоставил {missing}"))

        for tool in tools:
            if tool.name not in server.allowed_tools:
                continue
            if tool.annotations is None or tool.annotations.readOnlyHint is not True:
                errors.append((name, f"{tool.name}: сервер не объявил инструмент доступным только для чтения"))
                continue
            alias = f"mcp__{name}__{tool.name}"
            if re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", alias) is None:
                errors.append((name, f"неподдерживаемое имя инструмента: {tool.name}"))
                continue
            try:
                registry.register(
                    name=alias,
                    description=tool.description or tool.name,
                    parameters=tool.inputSchema,
                    handler=partial(_invoke, server, tool.name),
                    is_mcp=True,
                )
            except ValueError as exc:
                errors.append((name, f"{tool.name}: {exc}"))

    return errors
