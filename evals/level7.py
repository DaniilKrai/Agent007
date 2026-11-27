import argparse

from pathlib import Path

from agent_my.config import PROJECT_ROOT

from .level4 import run_suite


def main() -> int:
    parser = argparse.ArgumentParser(description="Провести 30 попыток A/B на пяти сценариях")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "eval-results" / "level7")
    parser.add_argument("--trial-timeout", type=int, help="лимит одной попытки в секундах")
    parser.add_argument("--resume", action="store_true", help="продолжить серию из --output")
    args = parser.parse_args()
    if args.trial_timeout is not None and args.trial_timeout <= 0:
        parser.error("--trial-timeout должен быть положительным")

    try:
        run_suite(args.output.resolve(), args.trial_timeout, with_mcp=True, extended=True, resume=args.resume)
    except KeyboardInterrupt:
        parser.exit(130, "Серия остановлена. Для продолжения укажите --resume.\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Ошибка eval: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
