import json
import re

from collections import defaultdict
from pathlib import PurePath


def _unittest_call(call: dict) -> bool:
    data = call["data"]
    arguments = data.get("arguments")
    if data["name"] != "Bash" or not isinstance(arguments, dict):
        return False
    command = arguments.get("command")
    parts = command.split() if isinstance(command, str) else []
    return (
        parts[1:3] == ["-m", "unittest"]
        and re.fullmatch(r"python(?:\d+(?:\.\d+)?)?", PurePath(parts[0]).name) is not None
    )


def analyze_run(run: dict, events: list[dict]) -> dict:
    findings = []
    limitations = []
    if not events:
        return {"findings": findings, "limitations": ["Для запуска нет событий журнала."]}

    calls = {}
    executions = []
    results = 0
    unmatched = 0
    for index, event in enumerate(events):
        data = event["data"]
        if event["type"] == "tool_call":
            calls[data["call_id"]] = event
        elif event["type"] == "tool_result":
            results += 1
            if data.get("executed"):
                call = calls.get(data["call_id"])
                if call is None or call["data"]["name"] != data["name"]:
                    unmatched += 1
                else:
                    executions.append((index, call, event))

    if results < run["tool_calls"]:
        limitations.append(f"Записано результатов: {results}. Счётчик вызовов: {run['tool_calls']}.")
    if unmatched:
        limitations.append(f"Результатов без связанного запроса инструмента: {unmatched}.")

    failures = defaultdict(list)
    writes = []
    tests = []
    for index, call, event in executions:
        result = event["data"]
        name = result["name"]
        arguments = call["data"]["arguments"]
        if not result.get("success") and result.get("error"):
            key = (name, json.dumps(arguments, ensure_ascii=False, sort_keys=True), result["error"])
            failures[key].append((call["id"], event["id"]))
        if name == "write_file" and result.get("success") and isinstance(arguments, dict):
            path = arguments.get("path")
            if isinstance(path, str) and path.endswith(".py"):
                writes.append((index, path, call["id"], event["id"]))
        if _unittest_call(call):
            tests.append((index, event))

    for (name, arguments, error), pairs in failures.items():
        if len(pairs) >= 2:
            findings.append({
                "rule": "repeated_tool_error",
                "run_id": run["run_id"],
                "event_ids": [identifier for pair in pairs for identifier in pair],
                "counts": {"одинаковых ошибок": len(pairs)},
                "message": f"{name} с аргументами {arguments} несколько раз вернул одну ошибку. {error}",
                "suggestion": "Перед повтором проверь аргументы и доступность источника по сообщению об ошибке.",
            })

    if run["status"] == "completed":
        finished = next((event for event in reversed(events) if event["type"] == "run_finished"
                         and event["data"].get("status") == "completed"), None)
        if finished is None:
            limitations.append("В журнале отсутствует событие завершения запуска.")
        if writes and finished is not None and not limitations:
            index, path, call_id, result_id = writes[-1]
            tests_after_write = [event for position, event in tests if position > index]
            passed = sum(
                bool(event["data"].get("success"))
                and not event["data"].get("truncated")
                and (event["data"].get("result") or {}).get("exit_code") == 0
                and not (event["data"].get("result") or {}).get("timed_out")
                for event in tests_after_write
            )
            if passed == 0:
                findings.append({
                    "rule": "missing_verification_after_write",
                    "run_id": run["run_id"],
                    "event_ids": [call_id, result_id, *(event["id"] for event in tests_after_write), finished["id"]],
                    "counts": {
                        "записей Python-файлов": len(writes),
                        "запусков unittest после правки": len(tests_after_write),
                        "успешных запусков unittest после правки": passed,
                    },
                    "message": f"После последней записи {path} в журнале нет успешного unittest.",
                    "suggestion": "Если задаче нужна проверка кода, запусти python3 -m unittest -v и проверь код завершения.",
                })

    return {"findings": findings, "limitations": limitations}
