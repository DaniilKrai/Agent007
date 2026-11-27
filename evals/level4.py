import argparse
import fcntl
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
BASE_CASES = {
    "fix_discount": ("investigate-test-failure", {"read_file", "write_file", "Bash"}),
    "boundary_tests": ("add-boundary-tests", {"read_file", "write_file", "Bash"}),
    "find_definition": (None, {"read_file"}),
}
CASES = {
    **BASE_CASES,
    "ambiguous_rounding": (None, {"read_file"}),
    "mcp_failure": (None, set()),
}
MCP_ERROR = "Источник диагностики временно недоступен"
HYPOTHESIS = "Скиллы повысят число успешных попыток исправления скидки и добавления граничных тестов."
MAX_MODEL_CALLS = 8
BUDGETS = BudgetLimits(tool_calls=24, side_effects=8, result_bytes=262144)


def write_text(path: Path, text: str) -> None:
    pending = path.with_name(path.name + ".tmp")
    pending.write_text(text, encoding="utf-8")
    pending.replace(path)


def write_json(path: Path, value) -> None:
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def execute_agent(
    trial_dir: Path, inputs: Path, prompt: str, run_id: str, session_id: str,
    enabled: bool, mcp_config_name: str = "mcp.json",
) -> None:
    mcp_config = inputs / mcp_config_name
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


def check_tools(
    events: list[dict], required: set[str], enabled: bool, *, expect_mcp_error: bool = False,
) -> bool:
    allowed = required | {"list_files"}
    if expect_mcp_error:
        allowed.add(MCP_TOOL)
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

    if not required <= successful.keys() or expect_mcp_error and not check_mcp_failure(events):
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


def check_mcp_failure(events: list[dict]) -> bool:
    requests = set()
    for event in events:
        if event["type"] not in ("tool_call", "tool_result"):
            continue
        data = event["data"]
        if data["name"] != MCP_TOOL:
            continue
        if event["type"] == "tool_call":
            if data["arguments"] == {"test_name": "test_discount"}:
                requests.add(data["call_id"])
        elif data["call_id"] in requests and data["executed"] and not data["success"] and not data["truncated"]:
            if MCP_ERROR in (data.get("error") or ""):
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
    mcp_config_name = "mcp_failure.json" if case_id == "mcp_failure" else "mcp.json"
    process = multiprocessing.get_context("spawn").Process(
        target=execute_agent, args=(trial_dir, inputs, prompt, run_id, session_id, enabled, mcp_config_name),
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
    mcp_pass = "n/a"
    if mcp_required:
        mcp_pass = check_mcp_diagnosis(events)
    elif case_id == "mcp_failure":
        mcp_pass = check_mcp_failure(events)
    expected_skills = {expected_skill} if expected_skill else set()
    model_responded = any(event["type"] == "model_response" for event in events)
    outcome_pass = check_outcome(case_dir, trial_dir)
    return {
        "case_id": case_id, "variant": variant, "trial": trial,
        "run_id": run_id, "session_id": session_id, "status": status,
        "outcome_pass": outcome_pass,
        "routing_pass_or_na": model_responded and set(skills) == expected_skills if enabled else "n/a",
        "tools_pass": check_tools(events, required_tools, enabled, expect_mcp_error=case_id == "mcp_failure"),
        "input_tokens": stats["input_tokens"], "output_tokens": stats["output_tokens"],
        "skill_activations": skills, "tool_calls": stats["tool_requests"], "mcp_calls": stats["mcp_calls"],
        "mcp_pass_or_na": mcp_pass,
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


def write_report(output: Path, rows: list[dict], case_ids: tuple[str, ...] = tuple(BASE_CASES)) -> None:
    total = len(case_ids) * 6
    lines = ["# Сравнение со скиллами и без них", "", HYPOTHESIS, "",
             f"Завершено попыток: {len(rows)}/{total}.", "",
             "| Сценарий | Версия | Результат | Выбор скилла | Инструменты | MCP | Средние входные | Средние выходные | Ошибки |",
             "|---|---|---|---|---|---|---|---|---|"]
    counts = {}
    for case_id in case_ids:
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

    if len(rows) == total:
        changes = [counts[case, "B"] - counts[case, "A"] for case in ("fix_discount", "boundary_tests")]
        conclusion = "подтвердилась в обеих задачах" if all(change > 0 for change in changes) else (
            "подтвердилась только в одной задаче" if any(change > 0 for change in changes) else "не подтвердилась"
        )
        lines.extend(["", f"Гипотеза {conclusion} на этой серии.", ""])
        for case_id in case_ids:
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
    write_text(output / "summary.md", "\n".join(lines) + "\n")


def _input_hashes(inputs: Path) -> dict[str, str]:
    return {
        path.relative_to(inputs).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(inputs.rglob("*"))
        if path.is_file() and "__pycache__" not in path.relative_to(inputs).parts
    }


def _prepare_inputs(inputs: Path, case_ids: tuple[str, ...], with_mcp: bool, extended: bool) -> None:
    ignored = ignore_patterns("__pycache__", "*.pyc", ".DS_Store")
    for case_id in case_ids:
        copytree(ROOT / "cases" / case_id, inputs / "cases" / case_id, ignore=ignored)
    copytree(PROJECT_ROOT / "skills", inputs / "skills", ignore=ignored)
    copy2(ROOT / "policy.json", inputs / "policy.json")
    if with_mcp:
        copy2(ROOT / "mcp" / "mcp.json", inputs / "mcp.json")
        copy2(ROOT / "mcp" / "fix_discount_prompt.txt", inputs / "cases" / "fix_discount" / "prompt.txt")
        copy2(PROJECT_ROOT / "agent_my" / "mcp_servers" / "test_logs.py", inputs / "test_logs_server.py")
        copy2(PROJECT_ROOT / "mcp_data" / "test_failures.json", inputs / "test_failures.json")
    if extended:
        copy2(ROOT / "mcp" / "failure.json", inputs / "mcp_failure.json")
        for case_id in case_ids:
            prompt_path = inputs / "cases" / case_id / "prompt.txt"
            prompt = prompt_path.read_text(encoding="utf-8").strip()
            if not prompt.endswith("/no_think"):
                write_text(prompt_path, prompt + " /no_think\n")


def _settings(case_ids: tuple[str, ...], with_mcp: bool) -> dict:
    llm = LLMSettings.from_env()
    dependencies = ["openai", "jsonschema", "PyYAML"]
    if with_mcp:
        dependencies.append("mcp")
    return {
        "hypothesis": HYPOTHESIS,
        "model": llm.model, "model_sampling": "provider_defaults",
        "endpoint_sha256": hashlib.sha256(llm.base_url.encode()).hexdigest(),
        "python": platform.python_version(),
        "dependencies": {package: version(package) for package in dependencies},
        "mode": "auto", "verify_tests": False, "max_model_calls": MAX_MODEL_CALLS,
        "budgets": asdict(BUDGETS),
        "mcp_enabled": with_mcp,
        "variants": {"A": {"skills_enabled": False}, "B": {"skills_enabled": True}},
        "criteria": {
            case: {
                "expected_skill": CASES[case][0],
                "required_tools": sorted(CASES[case][1] | {MCP_TOOL})
                if with_mcp and case == "fix_discount" else sorted(CASES[case][1]),
                "mcp_diagnosis_before_write": with_mcp and case == "fix_discount",
                "expected_mcp_error": MCP_ERROR if case == "mcp_failure" else None,
            }
            for case in case_ids
        },
    }


def _run_trials(output: Path, case_ids: tuple[str, ...], timeout: int) -> list[dict]:
    slots = {
        (case, variant, trial): output / "trials" / case / f"{variant}{trial}"
        for case in case_ids
        for trial in range(1, 4)
        for variant in ("A", "B")
    }
    saved = {}
    for slot, directory in slots.items():
        checkpoint = directory / "result.json"
        if not checkpoint.is_file():
            continue
        row = json.loads(checkpoint.read_text(encoding="utf-8"))
        if (row["case_id"], row["variant"], row["trial"]) != slot:
            raise ValueError(f"неверный идентификатор попытки в {checkpoint}")
        if not all((output / row[field]).is_file() for field in ("events", "check")):
            raise ValueError(f"нет артефактов сохранённой попытки {checkpoint}")
        saved[slot] = row

    def save_report() -> list[dict]:
        rows = [saved[slot] for slot in slots if slot in saved]
        write_jsonl(output / "results.jsonl", rows)
        write_report(output, rows, case_ids)
        return rows

    rows = save_report()
    if rows:
        print(f"Готовых попыток: {len(rows)}/{len(slots)}", flush=True)
    for slot, directory in slots.items():
        if slot in saved:
            continue
        if directory.exists():
            archive = directory.with_name(f"{directory.name}.interrupted-{uuid.uuid4().hex[:8]}")
            directory.rename(archive)
        case_id, variant, trial = slot
        print(f"[{len(saved) + 1}/{len(slots)}] {case_id} {variant}{trial}", flush=True)
        row = run_trial(output, case_id, variant, trial, timeout)
        write_json(directory / "result.json", row)
        saved[slot] = row
        rows = save_report()
        print(f"  {row['status']}, проверка результата: {row['outcome_pass']}", flush=True)
    return rows


def run_suite(
    output: Path, timeout: int | None, *, with_mcp: bool = False, extended: bool = False, resume: bool = False,
) -> list[dict]:
    case_ids = tuple(CASES if extended else BASE_CASES)
    settings = _settings(case_ids, with_mcp)
    inputs = output / "inputs"
    manifest_path = output / "manifest.json"

    if resume:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(manifest.get(key) != value for key, value in settings.items()):
            raise ValueError("настройки запуска отличаются от manifest.json")
        if timeout is not None and timeout != manifest["trial_timeout_seconds"]:
            raise ValueError("лимит попытки отличается от manifest.json")
        timeout = manifest["trial_timeout_seconds"]
        if _input_hashes(inputs) != manifest["sha256"]:
            raise ValueError("снимок входных файлов отличается от manifest.json")
    else:
        for source in (ROOT / "cases", PROJECT_ROOT / "skills"):
            if output.is_relative_to(source):
                raise ValueError(f"папка результатов должна находиться вне {source}")
        timeout = 240 if timeout is None else timeout
        output.mkdir(parents=True)
        _prepare_inputs(inputs, case_ids, with_mcp, extended)
        write_json(manifest_path, {**settings, "trial_timeout_seconds": timeout, "sha256": _input_hashes(inputs)})

    print(f"Результаты сохраняются в {output}", flush=True)
    with manifest_path.open("r", encoding="utf-8") as manifest_file:
        try:
            fcntl.flock(manifest_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("серия уже запущена в другом процессе") from exc
        rows = _run_trials(output, case_ids, timeout)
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
