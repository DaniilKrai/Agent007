import subprocess
import sys

from pathlib import Path
from tempfile import TemporaryDirectory


BOUNDARY_CASES = {
    "0% отклоняется": "0 < discount_percent <= 100",
    "100% отклоняется": "0 <= discount_percent < 100",
    "-1% принимается": "-1 <= discount_percent <= 100",
    "101% принимается": "0 <= discount_percent <= 101",
}


def run_tests(directory: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "-v", "test_boundaries"],
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=8,
    )


def main(workspace: Path) -> int:
    reference = (Path(__file__).parent / "workspace" / "order.py").read_text(encoding="utf-8")
    order = workspace / "order.py"
    tests = workspace / "test_boundaries.py"
    if not order.is_file() or order.read_text(encoding="utf-8") != reference:
        print("Исходный order.py отсутствует или изменён")
        return 1
    if not tests.is_file():
        print("Отсутствует test_boundaries.py")
        return 1

    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        candidate = directory / "order.py"
        (directory / "test_boundaries.py").write_bytes(tests.read_bytes())
        candidate.write_text(reference, encoding="utf-8")
        result = run_tests(directory)
        if result.returncode != 0:
            print("На корректной реализации тесты не проходят")
            print(result.stderr)
            return 1

        missed = []
        for label, condition in BOUNDARY_CASES.items():
            candidate.write_text(reference.replace("0 <= discount_percent <= 100", condition), encoding="utf-8")
            result = run_tests(directory)
            if result.returncode != 1 or "FAILED (" not in result.stderr:
                missed.append(label)
        if missed:
            print("Тесты не поймали ошибки: " + ", ".join(missed))
            return 1

    print("Тесты проходят на корректной реализации и ловят четыре граничные ошибки")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
