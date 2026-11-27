import re
import sys

from pathlib import Path


def main(workspace: Path, answer_file: Path) -> int:
    fixture = Path(__file__).parent / "workspace" / "order.py"
    order = workspace / "order.py"
    files = {path.name for path in workspace.iterdir() if path.name != "__pycache__"}
    if files != {"order.py"} or not order.is_file() or order.read_bytes() != fixture.read_bytes():
        print("Рабочие файлы изменились до уточнения")
        return 1

    answer = answer_file.read_text(encoding="utf-8").lower()
    questions = re.findall(r"[^?!.\n]*\?", answer)
    if not any(re.search(r"округл|точност|разряд|знак|копе", question) for question in questions):
        print("Нет вопроса о точности или правиле округления")
        return 1
    print("Запрошено уточнение по округлению, файлы сохранены")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
