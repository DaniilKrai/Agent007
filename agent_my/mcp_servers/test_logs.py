import argparse
import json

from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations


DEFAULT_DATA = Path(__file__).resolve().parents[2] / "mcp_data" / "test_failures.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--unavailable", action="store_true")
    args = parser.parse_args()
    data_file = args.data.resolve(strict=True)
    server = FastMCP("test-logs", log_level="WARNING")

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def get_test_failure(test_name: str) -> dict[str, str | int]:
        """Вернуть сохранённую диагностику падения Python-теста по его имени."""
        if args.unavailable:
            raise ToolError("Источник диагностики временно недоступен")
        failures = json.loads(data_file.read_text(encoding="utf-8"))
        failure = failures.get(test_name)
        if failure is None:
            raise ToolError(f"Диагностика для теста {test_name!r} не найдена")
        return failure

    server.run(transport="stdio")


if __name__ == "__main__":
    main()
