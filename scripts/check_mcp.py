import asyncio
import json
import sys

from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


ROOT = Path(__file__).resolve().parents[1]


async def main() -> None:
    config = json.loads((ROOT / "mcp.json").read_text(encoding="utf-8"))
    server = config["mcpServers"]["test-logs"]
    tool_name = "get_test_failure"

    if tool_name not in server["allowed_tools"]:
        raise RuntimeError(f"Вызов {tool_name} запрещён конфигурацией")

    command = server["command"]
    parameters = StdioServerParameters(
        command=sys.executable if command == "python" else command,
        args=server["args"],
        cwd=ROOT,
    )

    async with asyncio.timeout(server["timeout_seconds"]):
        async with stdio_client(parameters) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()

                available = await session.list_tools()
                tool = next(
                    (item for item in available.tools if item.name == tool_name),
                    None,
                )
                if tool is None:
                    raise RuntimeError(f"Сервер не предоставил {tool_name}")

                print(f"Инструмент: {tool.name}")
                print(json.dumps(tool.inputSchema, ensure_ascii=False, indent=2))

                result = await session.call_tool(
                    tool.name,
                    arguments={"test_name": "test_discount"},
                )
                if result.isError:
                    raise RuntimeError(f"Чтение диагностики не удалось: {result.content}")

                data = result.structuredContent
                if data is None or data.get("expected") != 135 or data.get("actual") != 140:
                    raise RuntimeError(f"Неожиданный результат: {data!r}")

                print(json.dumps(data, ensure_ascii=False, indent=2))

                missing = await session.call_tool(
                    tool.name,
                    arguments={"test_name": "unknown_test"},
                )
                if not missing.isError:
                    raise RuntimeError("Сервер должен вернуть ошибку для неизвестного теста")

                print("Проверка пройдена: неизвестный тест вернул ошибку MCP")


if __name__ == "__main__":
    asyncio.run(main())
