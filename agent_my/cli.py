import argparse
import json
import sys
import uuid

from collections import defaultdict
from pathlib import Path

from . import __version__
from .config import (
    LLMSettings,
    PROJECT_ROOT,
    STATE_DB,
    WORKSPACE_ROOT,
)
from .engine import AgentEngine, AgentError
from .llm import LLMError, OpenAICompatibleClient
from .models import ToolCall, ToolResult
from .runtime.doctor import analyze_run
from .runtime.executor import Executor
from .runtime.journal_stats import summarize_events
from .runtime.mcp_client import register_mcp_tools
from .runtime.policy import Policy
from .runtime.skills import LOAD_SKILL, SkillSelectionError
from .runtime.store import RunStore, StoreError
from .runtime.budgets import BudgetLimits
from .tools import build_tool_registry


class RussianArgumentParser(argparse.ArgumentParser):
    def format_usage(self):
        return super().format_usage().replace(
            "usage:", "использование:", 1
        )

    def format_help(self):
        return (
            super()
            .format_help()
            .replace("usage:", "использование:", 1)
            .replace("options:", "параметры:", 1)
            .replace("positional arguments:", "аргументы:", 1)
        )

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(
            2,
            "ошибка: некорректные аргументы командной строки\n",
        )


def build_parser() -> argparse.ArgumentParser:
    parser = RussianArgumentParser(
        prog="coding-agent",
        description="консольный агент для работы с кодом",
        add_help=False,
    )

    parser.add_argument(
        "-h",
        "--help",
        action="help",
        help="показать справку и выйти",
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"coding-agent {__version__}",
        help="показать версию программы и выйти",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        parser_class=RussianArgumentParser,
    )

    model_parser = subparsers.add_parser(
        "model-test",
        help="проверить подключение к языковой модели",
        add_help=False,
    )

    model_parser.add_argument(
        "-h",
        "--help",
        action="help",
        help="показать справку и выйти",
    )

    model_parser.add_argument(
        "--tools",
        action="store_true",
        help="передать модели описания инструментов",
    )

    model_parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="текст запроса к модели",
    )

    run_parser = subparsers.add_parser(
        "run",
        help="запустить агента",
        add_help=False,
    )

    run_parser.add_argument(
        "-h",
        "--help",
        action="help",
        help="показать справку и выйти",
    )

    run_parser.add_argument(
        "prompt",
        type=str,
        help="задача для агента",
    )

    run_parser.add_argument(
        "--max-steps",
        "--max-model-calls",
        type=int,
        default=20,
        help="максимальное количество обращений к модели",
    )

    for flag, default, help_text in (
        ("--max-tool-calls", 100, "лимит допущенных вызовов инструментов, включая повторные попытки"),
        ("--max-side-effects", 20, "лимит допущенных записей, удалений и команд Bash"),
        ("--max-result-bytes", 1048576, "общий лимит результатов инструментов в байтах utf-8"),
    ):
        run_parser.add_argument(flag, type=int, default=default, help=help_text)

    run_parser.add_argument(
        "--mode",
        choices=["safe", "auto"],
        default="safe",
        help="режим выполнения агента",
    )

    run_parser.add_argument(
        "--no-verify-tests",
        action="store_true",
        help="разрешить текстовое завершение без проверки тестов для задач анализа",
    )

    run_parser.add_argument(
        "--plan", action="store_true",
        help="изучить проект и предложить план до выполнения изменений",
    )

    chat_parser = subparsers.add_parser("chat", help="открыть интерактивный диалог")
    for agent_parser in (run_parser, chat_parser):
        agent_parser.add_argument("--no-skills", action="store_true", help="отключить каталог и загрузку скиллов")

    events_parser = subparsers.add_parser("events", help="выгрузить журнал запуска в JSONL")
    events_parser.add_argument("run_id")

    doctor_parser = subparsers.add_parser("doctor", help="разобрать журнал сохранённой сессии")
    doctor_parser.add_argument("session_id")

    resume_parser = subparsers.add_parser(
        "resume",
        help="продолжить сохранённый запуск",
        add_help=False,
    )

    resume_parser.add_argument(
        "run_id",
        type=str,
    )

    resolve_parser = subparsers.add_parser(
        "resolve",
        help="разрешить неопределённое действие",
        add_help=False,
    )

    resolve_parser.add_argument(
        "run_id",
        type=str,
    )

    resolve_parser.add_argument(
        "action",
        choices=["retry", "skip", "abort"],
    )

    status_parser = subparsers.add_parser(
        "status",
        help="посмотреть состояние запуска",
        add_help=False,
    )

    status_parser.add_argument(
        "run_id",
        type=str,
    )

    approve_parser = subparsers.add_parser(
        "approve",
        help="подтвердить ожидающее действие агента",
        add_help=False,
    )

    approve_parser.add_argument(
        "run_id",
        type=str,
    )

    reject_parser = subparsers.add_parser(
        "reject",
        help="отклонить ожидающее действие агента",
        add_help=False,
    )

    reject_parser.add_argument(
        "run_id",
        type=str,
    )

    for command, help_text in (
        ("tasks", "посмотреть задачи, зависимости и подтверждения"),
        ("plan", "посмотреть сохранённый план"),
        ("approve-plan", "утвердить план и начать исполнение"),
        ("reject-plan", "отклонить план без исполнения"),
    ):
        plan_parser = subparsers.add_parser(command, help=help_text, add_help=False)
        plan_parser.add_argument("run_id", type=str)

    return parser


def format_model_text(content: str) -> str:
    text = content.strip()

    if not text:
        return "модель вернула пустой ответ"

    text = text[0].lower() + text[1:]

    return text.rstrip(".。")


def run_model_test(args: argparse.Namespace) -> int:
    if args.prompt is not None and not args.prompt.strip():
        print(
            "ошибка: текст запроса не должен быть пустым",
            file=sys.stderr,
        )
        return 2

    if args.tools:
        prompt = (
            "вызови инструмент list_files с аргументом path='.' "
            "чтобы узнать, какие файлы находятся в рабочей директории"
        )

        tools = build_tool_registry(
            WORKSPACE_ROOT
        ).openai_tools()

    else:
        prompt = "поприветствуй пользователя одним предложением"
        tools = None

    if args.prompt is not None:
        prompt = args.prompt

    messages = [
        {
            "role": "system",
            "content": (
                "ты помощник по программированию "
                "отвечай пользователю по-русски "
                "начинай сообщения со строчной буквы "
                "не ставь точку в конце сообщения "
                "не утверждай, что выполнил инструмент, "
                "пока не получишь его результат"
            ),
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]

    settings = LLMSettings.from_env()
    client = OpenAICompatibleClient(settings)

    response = client.complete(
        messages,
        tools=tools,
    )

    if response.tool_calls:
        for call in response.tool_calls:
            print(
                f"модель запросила инструмент: {call.name}"
            )

            print(
                "аргументы: "
                + json.dumps(
                    call.arguments,
                    ensure_ascii=False,
                )
            )

        print(
            "инструменты не выполнялись, "
            "это только проверка подключения"
        )

    else:
        print(
            "ответ модели: "
            + format_model_text(response.content or "")
        )

        if args.tools:
            print("модель не запросила инструменты")

    return 0


def print_tool_result(
    call: ToolCall,
    result: ToolResult,
) -> None:
    if result.truncated:
        print(f"результат инструмента {call.name} неполный: достигнут лимит вывода")
    if not result.success:
        print(
            f"инструмент {call.name}: ошибка — {result.error or 'результат обрезан'}"
        )
        return

    print(f"инструмент {call.name}: выполнен")

    if call.name == LOAD_SKILL and not result.truncated:
        print(f"загружен скилл: {result.data['name']}")

    if call.name == "Bash":
        data = result.data or {}

        print(
            f"код завершения команды: {data.get('exit_code')}"
        )

        if data.get("timed_out"):
            print("превышено время выполнения команды")

        if data.get("truncated"):
            print("вывод команды был обрезан")


def build_engine(
    max_steps: int = 20,
    mode: str = "safe",
    verify_tests: bool = True,
    budgets: BudgetLimits | None = None,
    *,
    workspace_root: Path | None = None,
    policy_path: Path | None = None,
    state_db: Path | None = None,
    skills_root: Path | None = None,
    mcp_enabled: bool = True,
    mcp_config_path: Path | None = None,
) -> AgentEngine:
    settings = LLMSettings.from_env()
    workspace_root = workspace_root if workspace_root is not None else WORKSPACE_ROOT

    policy = Policy(
        policy_path if policy_path is not None else PROJECT_ROOT / "policy.json",
        workspace_root,
    )

    registry = build_tool_registry(
        workspace_root,
        policy=policy,
    )

    mcp_errors = []
    mcp_config = mcp_config_path if mcp_config_path is not None else PROJECT_ROOT / "mcp.json"
    if mcp_enabled and mcp_config.is_file():
        mcp_errors = register_mcp_tools(registry, mcp_config)
        for server, error in mcp_errors:
            print(f"[mcp] {server}: {error}", file=sys.stderr)

    executor = Executor(
        registry=registry,
        policy=policy,
    )

    store = RunStore(state_db if state_db is not None else STATE_DB)

    llm = OpenAICompatibleClient(settings)

    return AgentEngine(
        llm=llm,
        registry=registry,
        executor=executor,
        store=store,
        max_steps=max_steps,
        mode=mode,
        verify_tests=verify_tests,
        budgets=budgets,
        on_tool_result=print_tool_result,
        on_tasks_changed=lambda run_id: print_tasks(store, run_id),
        skills_root=skills_root if skills_root is not None else PROJECT_ROOT / "skills",
        mcp_errors=mcp_errors,
    )

def print_plan(plan: dict) -> None:
    print("цель: " + format_model_text(plan["goal"]))
    print("шаги:")
    for number, step in enumerate(plan["steps"], 1):
        print(f"{number}) " + format_model_text(step["description"]))
        print("   инструменты: " + ", ".join(step["tools"]))
    for key, label in (("risks", "риски"), ("assumptions", "допущения")):
        print(label + ": " + (
            "; ".join(format_model_text(item) for item in plan[key]) or "не указаны"
        ))
    print("критерий готовности: " + format_model_text(plan["done_when"]))


def print_tasks(store: RunStore, run_id: str, details: bool = False) -> None:
    marks = {"pending": " ", "running": ">", "completed": "x", "failed": "!"}
    for task in store.tasks.get_all(run_id):
        print(f"[{marks[task['status']]}] {task['task_id']}: " + format_model_text(task["description"]))
        if details:
            print("    зависимости: " + (", ".join(task["dependencies"]) or "нет"))
            print("    проверяемый результат: " + task["expected_result"])
            print("    подтверждения: " + (", ".join(task["evidence"]) or "нет"))
            for call in store.tasks.calls(run_id, task["task_id"]):
                if call["call_id"] in task["evidence"]:
                    result = json.loads(call["result"])
                    detail = "успешно"
                    if call["name"] == "Bash":
                        detail += ", код завершения " + str(result["data"]["exit_code"])
                    print(f"    {call['call_id']}: {call['name']}, {detail}")


def print_journal_stats(events: list[dict], model_calls: int) -> None:
    summary = summarize_events(events, model_calls)
    for field, label in (
        ("input_tokens", "входные токены"),
        ("output_tokens", "выходные токены"),
    ):
        usage = summary[field]
        if usage["total"] is None:
            value = "unknown"
        elif usage["reported"] < usage["expected"]:
            value = (
                f"{usage['total']} "
                f"(неполные данные, {usage['reported']}/{usage['expected']} запросов)"
            )
        else:
            value = str(usage["total"])
        print(f"{label}: {value}")

    tool_requests = summary["tool_requests"]
    print(f"уникальных запрошенных инструментов: {len(tool_requests)}")
    for name, count in tool_requests.items():
        print(f"  {name}: {count}")

    skill_loads = summary["skill_loads"]
    print(f"уникальных загруженных скиллов: {len(skill_loads)}")
    for name, count in skill_loads.items():
        print(f"  {name}: {count}")

    if summary["mcp_calls"]:
        print("запросы MCP по серверу и инструменту")
        for name, count in summary["mcp_calls"].items():
            print(f"  {name}: {count}")


def print_run_result(
    engine: AgentEngine,
    result,
    *,
    interactive: bool = False,
) -> int:
    print(f"идентификатор запуска: {result.run_id}")
    print(f"состояние запуска: {result.status}")
    print(f"обращений к модели: {result.model_calls}")
    print(f"вызовов инструментов: {result.tool_calls}")
    if engine is not None:
        print_budget(engine.store, result.run_id)
        print_tasks(engine.store, result.run_id)
        events = engine.store.get_events(result.run_id)
        for event in events:
            if event["type"] == "skill_error":
                data = event["data"]
                print(f"ошибка скилла {data['name']}: {data['error']}", file=sys.stderr)
        print_journal_stats(events, result.model_calls)

    if result.status == "waiting_plan":
        print_plan(engine.store.get_plan(result.run_id))
        print("агент ожидает утверждения плана")
        print(f"для утверждения: python -m agent_my approve-plan {result.run_id}")
        print(f"для отказа: python -m agent_my reject-plan {result.run_id}")
        return 3

    if result.status == "plan_rejected":
        print("план отклонён, исполнение не начато")
        return 0

    if result.status == "completed":
        print(
            "ответ агента: "
            + format_model_text(
                result.final_answer or ""
            )
        )
        return 0

    if result.status == "limit_reached":
        print(
            result.final_answer or "исчерпан бюджет запуска",
            file=sys.stderr,
        )
        return 2

    if result.status == "failed":
        print(
            result.final_answer or "запуск завершён с ошибкой",
            file=sys.stderr,
        )
        return 1

    if result.status == "waiting_approval":
        approval = engine.store.get_pending_approval(
            result.run_id
        )

        print("агент ожидает подтверждения действия")

        if approval is not None:
            print(
                f"инструмент: {approval['name']}"
            )

            arguments = json.loads(
                approval["arguments"]
            )

            if "path" in arguments:
                print(
                    f"путь: {arguments['path']}"
                )

            if "command" in arguments:
                print(
                    f"команда: {arguments['command']}"
                )

            if "cwd" in arguments:
                print(
                    f"рабочая директория: {arguments['cwd']}"
                )

            if approval["name"] == "write_file":
                content = arguments.get("content", "")
                print(
                    f"размер нового содержимого: "
                    f"{len(content.encode('utf-8'))} байт"
                )

        if interactive:
            print("введи /approve для подтверждения или /reject для отказа")
        else:
            print(f"для подтверждения: python -m agent_my approve {result.run_id}")
            print(f"для отказа: python -m agent_my reject {result.run_id}")

        return 3

    if result.status == "waiting_resolution":
        call = engine.store.get_uncertain(
            result.run_id
        )

        print(
            "обнаружено действие с неопределённым результатом"
        )

        if call is not None:
            print(f"инструмент: {call['name']}")
            print(f"идентификатор вызова: {call['call_id']}")

            if call["name"] in (
                "read_file",
                "list_files",
                "submit_plan",
                "complete_task",
                LOAD_SKILL,
            ):
                print(
                    "доступные решения: retry, skip, abort"
                )
            else:
                print(
                    "повторение этого инструмента небезопасно"
                )
                print(
                    "доступные решения: skip, abort"
                )

        print(
            f"для продолжения используй команду "
            f"python -m agent_my resolve {result.run_id} <решение>"
        )

        return 3

    return 0


def chat_agent(skills_enabled: bool = True) -> int:
    engine = build_engine(mode="safe", verify_tests=False)
    session_id = str(uuid.uuid4())
    pending_run_id = None

    print(f"id сессии: {session_id}")
    print("команды: /stats, /approve, /reject, /exit")

    try:
        while True:
            try:
                text = input("ты> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0

            if not text:
                continue
            if text == "/exit":
                return 0
            if text == "/stats":
                stats = engine.store.get_session_stats(session_id)
                print(f"запусков: {stats['runs']}")
                print(f"обращений к модели: {stats['model_calls']}")
                print(f"вызовов инструментов: {stats['tool_calls']}")
                print_journal_stats(
                    engine.store.get_events(session_id=session_id),
                    stats["model_calls"],
                )
                continue

            if text in ("/approve", "/reject"):
                if pending_run_id is None:
                    print("нет действия, ожидающего подтверждения")
                    continue
                if text == "/approve":
                    result = engine.approve(pending_run_id)
                else:
                    result = engine.reject(pending_run_id)
            elif pending_run_id is not None:
                print("сначала введи /approve или /reject")
                continue
            else:
                try:
                    result = engine.run(text, session_id=session_id, skills_enabled=skills_enabled)
                except SkillSelectionError as exc:
                    print(f"ошибка: {exc}", file=sys.stderr)
                    continue

            exit_code = print_run_result(engine, result, interactive=True)
            if result.status == "waiting_resolution":
                return exit_code
            pending_run_id = (
                result.run_id if result.status == "waiting_approval" else None
            )
    finally:
        engine.store.close()

def run_agent(args: argparse.Namespace) -> int:
    engine = build_engine(
        max_steps=args.max_steps,
        mode=args.mode,
        verify_tests=not args.no_verify_tests,
        budgets=BudgetLimits(args.max_tool_calls, args.max_side_effects, args.max_result_bytes),
    )

    run_id = str(uuid.uuid4())

    print("агент запущен")
    print(f"идентификатор запуска: {run_id}")

    result = engine.run(
        args.prompt,
        run_id=run_id,
        plan=args.plan,
        skills_enabled=not args.no_skills,
    )

    return print_run_result(
        engine,
        result,
    )


def resume_agent(run_id: str) -> int:
    engine = build_engine()

    result = engine.resume(run_id)

    return print_run_result(
        engine,
        result,
    )


def resolve_action(
    run_id: str,
    action: str,
) -> int:
    engine = build_engine()

    result = engine.resolve(
        run_id,
        action,
    )

    return print_run_result(
        engine,
        result,
    )

def approve_action(run_id: str) -> int:
    engine = build_engine()

    result = engine.approve(run_id)

    return print_run_result(
        engine,
        result,
    )


def reject_action(run_id: str) -> int:
    engine = build_engine()

    result = engine.reject(run_id)

    return print_run_result(
        engine,
        result,
    )


def show_plan(run_id: str) -> int:
    store = RunStore(STATE_DB)
    try:
        plan = store.get_plan(run_id)
        if plan is None:
            raise StoreError("для этого запуска ещё нет сохранённого плана")
        print_plan(plan)
        return 0
    finally:
        store.close()


def show_tasks(run_id: str) -> int:
    store = RunStore(STATE_DB)
    try:
        store.get_run(run_id)
        if store.tasks.get_all(run_id):
            print_tasks(store, run_id, details=True)
        else:
            print("задачи ещё не созданы")
        return 0
    finally:
        store.close()


def decide_plan(run_id: str, approve: bool) -> int:
    engine = build_engine()
    result = engine.approve_plan(run_id) if approve else engine.reject_plan(run_id)
    return print_run_result(engine, result)


def print_budget(store: RunStore, run_id: str) -> None:
    run = store.get_run(run_id)
    budget = store.get_budget(run_id)
    print(f"бюджет модели: {run['model_calls']}/{run['max_steps']}")
    for kind, label in (
        ("tool_calls", "вызовов инструментов"),
        ("side_effects", "действий с побочным эффектом"),
        ("result_bytes", "результатов в байтах"),
    ):
        used = budget[kind + "_used"]
        limit = budget[kind + "_limit"]
        reserved = budget["result_bytes_reserved"] if kind == "result_bytes" else 0
        print(f"бюджет {label}: {used}/{limit}, остаток: {limit - used - reserved}")
    print(f"зарезервировано байт для ожидающих результатов: {budget['result_bytes_reserved']}")


def show_status(run_id: str) -> int:
    store = RunStore(STATE_DB)

    try:
        run = store.get_run(run_id)

        print(f"идентификатор запуска: {run_id}")
        print(f"состояние запуска: {run['status']}")
        print(
            f"обращений к модели: {run['model_calls']}"
        )
        print(
            f"вызовов инструментов: {run['tool_calls']}"
        )

        print(f"режим выполнения: {run['mode']}")
        print_budget(store, run_id)
        print_tasks(store, run_id)
        if run["status"] == "limit_reached":
            print(run["final_answer"] or "исчерпан бюджет запуска")
        print("фаза: " + ("планирование" if run["phase"] == "planning" else "исполнение"))

        if run["status"] == "waiting_plan":
            print("агент ожидает утверждения плана")
            print(f"для просмотра: python -m agent_my plan {run_id}")

        if run["status"] == "waiting_approval":
            approval = store.get_pending_approval(run_id)

            if approval is not None:
                print(
                    f"ожидает подтверждения: {approval['name']}"
                )

        if run["status"] == "waiting_resolution":
            call = store.get_uncertain(run_id)

            if call is not None:
                print(
                    f"неопределённый инструмент: {call['name']}"
                )

        return 0

    finally:
        store.close()


def export_events(run_id: str) -> int:
    store = RunStore(STATE_DB)
    try:
        store.get_run(run_id)
        for event in store.get_events(run_id):
            print(json.dumps(event, ensure_ascii=False))
        return 0
    finally:
        store.close()


def diagnose_session(session_id: str) -> int:
    store = RunStore(STATE_DB)
    try:
        runs = store.get_session_runs(session_id)
        if not runs:
            raise StoreError(f"сессия не найдена: {session_id}")
        events = store.get_events(session_id=session_id)
    finally:
        store.close()

    print(f"сессия: {session_id}")
    print(f"запусков: {len(runs)}")
    print("расход доктора: 0 обращений к модели")
    print("статистика сессии")
    model_calls = sum(run["model_calls"] for run in runs)
    print(f"обращений агента к модели: {model_calls}")
    print_journal_stats(events, model_calls)

    by_run = defaultdict(list)
    for event in events:
        by_run[event["run_id"]].append(event)

    for run in runs:
        run_id = run["run_id"]
        run_events = by_run[run_id]
        print(f"\nзапуск {run_id} ({run['status']})")
        print(f"обращений к модели: {run['model_calls']}")
        print(f"вызовов инструментов по счётчику запуска: {run['tool_calls']}")
        print_journal_stats(run_events, run["model_calls"])

        diagnosis = analyze_run(run, run_events)
        for limitation in diagnosis["limitations"]:
            print(f"ограничение: {limitation}")
        if not diagnosis["findings"]:
            print("по доступным событиям находок нет")
        for finding in diagnosis["findings"]:
            print(f"находка {finding['rule']}, run_id={finding['run_id']}")
            print(f"  {finding['message']}")
            print(f"  события: {', '.join(finding['event_ids'])}")
            for label, count in finding["counts"].items():
                print(f"  {label}: {count}")
            print(f"  предложение: {finding['suggestion']}")

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "model-test":
            return run_model_test(args)

        if args.command == "run":
            return run_agent(args)

        if args.command == "chat":
            return chat_agent(skills_enabled=not args.no_skills)

        if args.command == "events":
            return export_events(args.run_id)

        if args.command == "doctor":
            return diagnose_session(args.session_id)

        if args.command == "plan":
            return show_plan(args.run_id)

        if args.command == "tasks":
            return show_tasks(args.run_id)

        if args.command == "approve-plan":
            return decide_plan(args.run_id, approve=True)

        if args.command == "reject-plan":
            return decide_plan(args.run_id, approve=False)

        if args.command == "resume":
            return resume_agent(args.run_id)

        if args.command == "resolve":
            return resolve_action(
                args.run_id,
                args.action,
            )

        if args.command == "status":
            return show_status(args.run_id)

        if args.command == "approve":
            return approve_action(args.run_id)

        if args.command == "reject":
            return reject_action(args.run_id)

        parser.print_help()
        return 0

    except (
        LLMError,
        AgentError,
        StoreError,
        ValueError,
        OSError,
    ) as exc:
        print(
            f"ошибка: {exc}",
            file=sys.stderr,
        )
        return 1
