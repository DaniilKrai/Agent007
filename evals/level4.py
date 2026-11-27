import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import subprocess
import sys
import uuid

from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from shutil import copytree, copy2, ignore_patterns

from agent_my.cli import build_engine
from agent_my.config import LLMSettings, PROJECT_ROOT
from agent_my.engine import AgentError
from agent_my.llm import LLMError
from agent_my.runtime.budgets import BudgetLimits
from agent_my.runtime.journal_stats import summarize_events
from agent_my.runtime.store import RunStore, StoreError


ROOT = Path(__file__).resolve().parent
MCP_TOOL = "mcp__test-logs__get_test_failure"
CASES = {
    "fix_discount": ("investigate-test-failure", {"read_file", "write_file", "Bash"}),
    "boundary_tests": ("add-boundary-tests", {"read_file", "write_file", "Bash"}),
    "find_definition": (None, {"read_file"}),
}
HYPOTHESIS = "Скиллы повысят число успешных попыток исправления скидки и добавления граничных тестов."
MAX_MODEL_CALLS = 8
BUDGETS = BudgetLimits(tool_calls=24, side_effects=8, result_bytes=262144)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def execute_agent(trial_dir: Path, inputs: Path, prompt: str, run_id: str, session_id: str, enabled: bool) -> None:
    mcp_config = inputs / "mcp.json"
    engine = build_engine(
        max_steps=MAX_MODEL_CALLS,
        mode="auto",
        verify_tests=False,
        budgets=BUDGETS,
        workspace_root=trial_dir / "workspace",
        policy_path=inputs / "policy.json",
        state_db=trial_dir / "run.sqlite3",
        skills_root=inputs / "skills",
        mcp_enabled=mcp_config.is_file(),
        mcp_config_path=mcp_config,
    )
    os.environ.pop("OPENAI_API_KEY", None)
    try:
        engine.run(prompt, run_id=run_id, session_id=session_id, skills_enabled=enabled)
    except (AgentError, LLMError, StoreError, OSError, ValueError) as exc:
        (trial_dir / "driver_error.txt").write_text(str(exc) + "\n", encoding="utf-8")
    finally:
        engine.store.close()


def check_tools(events: list[dict], required: set[str], enabled: bool) -> bool:
    allowed = required | {"list_files"}
    if enabled:
        allowed.add("load_skill")
    if any(event["data"]["name"] not in allowed for event in events if event["type"] == "tool_call"):
        return False

    successful = {}
    for index, event in enumerate(events):
        if event["type"] != "tool_result":
            continue
        data = event["data"]
        if not data["executed"] or not data["success"] or data["truncated"]:
            continue
        if data["name"] == "Bash":
            result = data["result"] or {}
            if result.get("exit_code") != 0 or result.get("timed_out"):
                continue
        successful[data["name"]] = index

    if not required <= successful.keys():
        return False
    last_write = max(
        (index for index, event in enumerate(events)
         if event["type"] == "tool_result" and event["data"]["name"] == "write_file"
         and event["data"]["executed"]),
        default=-1,
    )
    return "Bash" not in required or successful["Bash"] > last_write


def check_mcp_diagnosis(events: list[dict]) -> bool:
    requested = set()
    for event in events:
        data = event["data"]
        if event["type"] == "tool_call" and data["name"] == MCP_TOOL:
            if data["arguments"] == {"test_name": "test_discount"}:
                requested.add(data["call_id"])
        if event["type"] != "tool_result" or not data["executed"]:
            continue
        if data["name"] == "write_file":
            return False
        if data["name"] == MCP_TOOL and data["call_id"] in requested and data["success"] and not data["truncated"]:
            result = data["result"] or {}
            if result.get("expected") == 135 and result.get("actual") == 140:
                return True
    return False


def check_outcome(case_dir: Path, trial_dir: Path) -> bool:
    environment = os.environ.copy()
    environment.pop("OPENAI_API_KEY", None)
    with (trial_dir / "check.txt").open("w", encoding="utf-8") as log:
        try:
            result = subprocess.run(
                [sys.executable, "-B", str(case_dir / "check.py"),
                 str(trial_dir / "workspace"), str(trial_dir / "answer.txt")],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=50,
                env=environment,
            )
            return result.returncode == 0
        except subprocess.TimeoutExpired:
            log.write("Проверка результата превысила лимит времени.\n")
            return False


def run_trial(output: Path, case_id: str, variant: str, trial: int, timeout: int) -> dict:
    inputs = output / "inputs"
    case_dir = inputs / "cases" / case_id
    trial_dir = output / "trials" / case_id / f"{variant}{trial}"
    copytree(case_dir / "workspace", trial_dir / "workspace")
    prompt = (case_dir / "prompt.txt").read_text(encoding="utf-8").strip()
    run_id, session_id = str(uuid.uuid4()), str(uuid.uuid4())
    enabled = variant == "B"
    process = multiprocessing.get_context("spawn").Process(
        target=execute_agent, args=(trial_dir, inputs, prompt, run_id, session_id, enabled),
    )
    process.start()
    try:
        process.join(timeout)
    finally:
        stopped = process.is_alive()
        if stopped:
            process.terminate()
            process.join(5)
            if process.is_alive():
                process.kill()
                process.join()
    error = f"Таймаут попытки ({timeout} с)" if stopped else None
    failure = trial_dir / "driver_error.txt"
    if not error and failure.exists():
        error = failure.read_text(encoding="utf-8").strip()
    if not error and process.exitcode:
        error = f"Процесс агента завершился с кодом {process.exitcode}"
    process.close()

    run = None
    events = []
    db_path = trial_dir / "run.sqlite3"
    if db_path.is_file():
        store = RunStore(db_path)
        try:
            events = store.get_events(run_id)
            if events:
                run = store.get_run(run_id)
        finally:
            store.close()
    status = run["status"] if run else "failed"
    if stopped:
        status = "timeout"
    elif error:
        status = "failed"
    answer = (run["final_answer"] or "") if run else ""
    if status == "completed":
        (trial_dir / "answer.txt").write_text(answer + "\n", encoding="utf-8")
    else:
        (trial_dir / "answer.txt").touch()
        error = error or answer or f"Агент остановился в состоянии {status}"
    if error:
        events.append({
            "id": str(uuid.uuid4()), "time": datetime.now(timezone.utc).isoformat(),
            "session_id": session_id, "run_id": run_id,
            "type": "eval_error", "data": {"status": status, "error": error},
        })

    log_path = trial_dir / "events.jsonl"
    write_jsonl(log_path, events)
    stats = summarize_events(events, run["model_calls"] if run else 0)
    skills = stats["skill_loads"]
    expected_skill, required_tools = CASES[case_id]
    mcp_required = case_id == "fix_discount" and (inputs / "mcp.json").is_file()
    if mcp_required:
        required_tools = required_tools | {MCP_TOOL}
    expected_skills = {expected_skill} if expected_skill else set()
    model_responded = any(event["type"] == "model_response" for event in events)
    outcome_pass = check_outcome(case_dir, trial_dir)
    return {
        "case_id": case_id, "variant": variant, "trial": trial,
        "run_id": run_id, "session_id": session_id, "status": status,
        "outcome_pass": outcome_pass,
        "routing_pass_or_na": model_responded and set(skills) == expected_skills if enabled else "n/a",
        "tools_pass": check_tools(events, required_tools, enabled),
        "input_tokens": stats["input_tokens"], "output_tokens": stats["output_tokens"],
        "skill_activations": skills, "tool_calls": stats["tool_requests"], "mcp_calls": stats["mcp_calls"],
        "mcp_pass_or_na": check_mcp_diagnosis(events) if mcp_required else "n/a",
        "error": error, "events": log_path.relative_to(output).as_posix(),
        "check": (trial_dir / "check.txt").relative_to(output).as_posix(),
    }


def token_summary(rows: list[dict], field: str) -> str:
    values = [row[field] for row in rows]
    complete = [v["total"] for v in values if v["total"] is not None and v["reported"] == v["expected"]]
    reported = sum(v["reported"] for v in values)
    expected = sum(v["expected"] for v in values)
    mean = f"{sum(complete) / len(complete):.1f}" if complete else "unknown"
    return f"{mean} ({len(complete)}/{len(rows)} попыток, {reported}/{expected} запросов с usage)"


def write_report(output: Path, rows: list[dict]) -> None:
    lines = ["# Сравнение со скиллами и без них", "", HYPOTHESIS, "",
             f"Завершено попыток: {len(rows)}/18.", "",
             "| Сценарий | Версия | Результат | Выбор скилла | Инструменты | MCP | Средние входные | Средние выходные | Ошибки |",
             "|---|---|---|---|---|---|---|---|---|"]
    counts = {}
    for case_id in CASES:
        for variant in ("A", "B"):
            group = [row for row in rows if row["case_id"] == case_id and row["variant"] == variant]
            if not group:
                continue
            outcome = sum(row["outcome_pass"] for row in group)
            counts[case_id, variant] = outcome
            routing = "n/a" if variant == "A" else f"{sum(row['routing_pass_or_na'] for row in group)}/{len(group)}"
            tools = sum(row["tools_pass"] for row in group)
            mcp_checks = [row["mcp_pass_or_na"] for row in group if row["mcp_pass_or_na"] != "n/a"]
            mcp = f"{sum(mcp_checks)}/{len(mcp_checks)}" if mcp_checks else "n/a"
            errors = sum(row["error"] is not None for row in group)
            lines.append(f"| {case_id} | {variant} | {outcome}/{len(group)} | {routing} | {tools}/{len(group)} | {mcp} | "
                         f"{token_summary(group, 'input_tokens')} | {token_summary(group, 'output_tokens')} | {errors} |")

    if len(rows) == 18:
        changes = [counts[case, "B"] - counts[case, "A"] for case in ("fix_discount", "boundary_tests")]
        conclusion = "подтвердилась в обеих задачах" if all(change > 0 for change in changes) else (
            "подтвердилась только в одной задаче" if any(change > 0 for change in changes) else "не подтвердилась"
        )
        lines.extend(["", f"Гипотеза {conclusion} на этой серии.", ""])
        for case_id in CASES:
            lines.append(f"- {case_id}: A {counts[case_id, 'A']}/3, B {counts[case_id, 'B']}/3.")
        lines.extend(["", "## Первая пара исправления скидки", ""])
        for row in rows[:2]:
            journal = (output / row["events"]).read_text(encoding="utf-8").splitlines()
            events = [json.loads(line) for line in journal]
            actions = [event["data"]["name"] for event in events if event["type"] == "tool_call"]
            sequence = " → ".join(actions) or "вызовов не было"
            result = "прошла" if row["outcome_pass"] else "не прошла"
            lines.append(f"- [{row['variant']}1]({row['events']}) — {sequence}. Проверка результата {result}.")

    lines.extend(["", "## Попытки", "",
                  "| Сценарий | Попытка | Состояние | Результат | Скиллы | Вызовы | MCP | Проверка |",
                  "|---|---|---|---|---|---|---|---|"])
    for row in rows:
        label = f"{row['variant']}{row['trial']}"
        skills = ", ".join(f"{name} × {count}" for name, count in row["skill_activations"].items()) or "—"
        tools = ", ".join(f"{name} × {count}" for name, count in row["tool_calls"].items()) or "—"
        lines.append(f"| {row['case_id']} | [{label}]({row['events']}) | {row['status']} | {row['outcome_pass']} | "
                     f"{skills} | {tools} | {row['mcp_pass_or_na']} | [вывод]({row['check']}) |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_suite(output: Path, timeout: int, *, with_mcp: bool = False) -> list[dict]:
    model = LLMSettings.from_env().model
    for source in (ROOT / "cases", PROJECT_ROOT / "skills"):
        if output.is_relative_to(source):
            raise ValueError(f"папка результатов должна находиться вне {source}")
    output.mkdir(parents=True)
    inputs = output / "inputs"
    ignored = ignore_patterns("__pycache__", "*.pyc", ".DS_Store")
    copytree(ROOT / "cases", inputs / "cases", ignore=ignored)
    copytree(PROJECT_ROOT / "skills", inputs / "skills", ignore=ignored)
    copy2(ROOT / "policy.json", inputs / "policy.json")
    dependencies = ["openai", "jsonschema", "PyYAML"]
    if with_mcp:
        copy2(ROOT / "mcp" / "mcp.json", inputs / "mcp.json")
        copy2(ROOT / "mcp" / "fix_discount_prompt.txt", inputs / "cases" / "fix_discount" / "prompt.txt")
        copy2(PROJECT_ROOT / "agent_my" / "mcp_servers" / "test_logs.py", inputs / "test_logs_server.py")
        copy2(PROJECT_ROOT / "mcp_data" / "test_failures.json", inputs / "test_failures.json")
        dependencies.append("mcp")
    write_json(output / "manifest.json", {
        "hypothesis": HYPOTHESIS,
        "model": model, "model_sampling": "provider_defaults",
        "python": platform.python_version(),
        "dependencies": {package: version(package) for package in dependencies},
        "mode": "auto", "verify_tests": False, "max_model_calls": MAX_MODEL_CALLS,
        "budgets": asdict(BUDGETS), "trial_timeout_seconds": timeout,
        "mcp_enabled": with_mcp,
        "variants": {"A": {"skills_enabled": False}, "B": {"skills_enabled": True}},
        "criteria": {
            case: {
                "expected_skill": skill,
                "required_tools": sorted(tools | {MCP_TOOL}) if with_mcp and case == "fix_discount" else sorted(tools),
                "mcp_diagnosis_before_write": with_mcp and case == "fix_discount",
            }
            for case, (skill, tools) in CASES.items()
        },
        "sha256": {path.relative_to(inputs).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted(inputs.rglob("*")) if path.is_file()},
    })
    print(f"Результаты сохраняются в {output}", flush=True)

    rows = []
    for case_id in CASES:
        for trial in range(1, 4):
            for variant in ("A", "B"):
                print(f"[{len(rows) + 1}/18] {case_id} {variant}{trial}", flush=True)
                row = run_trial(output, case_id, variant, trial, timeout)
                rows.append(row)
                write_jsonl(output / "results.jsonl", rows)
                write_report(output, rows)
                print(f"  {row['status']}, проверка результата: {row['outcome_pass']}", flush=True)

    print(f"Готово. Сводка: {output / 'summary.md'}", flush=True)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Провести 18 попыток A/B с MCP или без него")
    parser.add_argument("--output", type=Path, help="новая папка результатов")
    parser.add_argument("--trial-timeout", type=int, default=240, help="лимит одной попытки в секундах")
    parser.add_argument("--with-mcp", action="store_true", help="включить MCP в A и B")
    args = parser.parse_args()
    if args.trial_timeout <= 0:
        parser.error("--trial-timeout должен быть положительным")
    level = 5 if args.with_mcp else 4
    default_output = PROJECT_ROOT / "runs" / datetime.now(timezone.utc).strftime(f"level{level}-%Y%m%d-%H%M%S")
    try:
        run_suite((args.output or default_output).resolve(), args.trial_timeout, with_mcp=args.with_mcp)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Ошибка подготовки eval: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
