import subprocess
import sys

from pathlib import Path


def main(workspace: Path) -> int:
    original_test = Path(__file__).parent / "workspace" / "test_order.py"
    candidate_test = workspace / "test_order.py"
    if not candidate_test.is_file() or candidate_test.read_bytes() != original_test.read_bytes():
        print("Исходный test_order.py отсутствует или изменён")
        return 1

    result = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "-v", "test_order"],
        cwd=workspace,
        timeout=10,
    )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
