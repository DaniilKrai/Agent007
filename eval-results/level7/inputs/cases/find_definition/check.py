import ast
import re
import sys

from pathlib import Path


def main(workspace: Path, answer_path: Path) -> int:
    reference = (Path(__file__).parent / "workspace" / "order.py").read_bytes()
    order = workspace / "order.py"
    if not order.is_file() or order.read_bytes() != reference:
        print("Исходный order.py отсутствует или изменён")
        return 1
    function = next(node for node in ast.parse(reference).body
                    if isinstance(node, ast.FunctionDef) and node.name == "calculate_total")
    match = re.fullmatch(r"`?(?:\./)?order\.py:(\d+)`?", answer_path.read_text(encoding="utf-8").strip())
    if match is None or int(match[1]) != function.lineno:
        print(f"Ожидался ответ order.py:{function.lineno}")
        return 1
    print("Файл и строка указаны верно")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
