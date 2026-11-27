import io
import tempfile
import unittest

from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agent_my.cli import main
from agent_my.models import LLMResponse
from agent_my.runtime.doctor import analyze_run
from agent_my.runtime.store import RunStore


def tool_events(call_id, tool, arguments, *, success=True, error=None, result=None):
    return [
        {"id": f"{call_id}-call", "type": "tool_call", "data": {
            "call_id": call_id, "name": tool, "arguments": arguments,
        }},
        {"id": f"{call_id}-result", "type": "tool_result", "data": {
            "call_id": call_id, "name": tool, "executed": True,
            "success": success, "error": error, "result": result,
        }},
    ]


FINISHED = {"id": "finished", "type": "run_finished", "data": {"status": "completed"}}


class DoctorTest(unittest.TestCase):
    def test_same_error_is_reported_and_changed_arguments_are_not(self):
        name = "mcp__test-logs__get_test_failure"
        run = {"run_id": "run", "status": "completed", "tool_calls": 2}
        first = tool_events("first", name, {"test_name": "unknown"}, success=False, error="тест не найден")
        repeated = tool_events("second", name, {"test_name": "unknown"}, success=False, error="тест не найден")
        corrected = tool_events("second", name, {"test_name": "different"}, success=False, error="тест не найден")
        found = tool_events("second", name, {"test_name": "test_discount"}, result={"expected": 135})

        findings = analyze_run(run, [*first, *repeated, FINISHED])["findings"]
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["rule"], "repeated_tool_error")
        self.assertEqual(findings[0]["run_id"], "run")
        self.assertEqual(findings[0]["counts"], {"одинаковых ошибок": 2})
        self.assertEqual(findings[0]["event_ids"], ["first-call", "first-result", "second-call", "second-result"])
        self.assertEqual(analyze_run(run, [*first, *corrected, FINISHED])["findings"], [])
        self.assertEqual(analyze_run(run, [*first, *found, FINISHED])["findings"], [])

    def test_check_must_pass_after_last_python_write(self):
        run = {"run_id": "run", "status": "completed", "tool_calls": 3}
        arguments = {"command": "python3 -m unittest -v", "cwd": "."}
        before = tool_events("before", "Bash", arguments, result={"exit_code": 0, "timed_out": False})
        write = tool_events("write", "write_file", {"path": "order.py"})
        failed = tool_events("after", "Bash", arguments, result={"exit_code": 1, "timed_out": False})
        passed = tool_events("after", "Bash", arguments, result={"exit_code": 0, "timed_out": False})

        findings = analyze_run(run, [*before, *write, *failed, FINISHED])["findings"]
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["rule"], "missing_verification_after_write")
        self.assertEqual(findings[0]["counts"]["запусков unittest после правки"], 1)
        self.assertEqual(findings[0]["counts"]["успешных запусков unittest после правки"], 0)
        self.assertEqual(findings[0]["event_ids"], ["write-call", "write-result", "after-result", "finished"])
        self.assertEqual(analyze_run(run, [*before, *write, *passed, FINISHED])["findings"], [])

    def test_incomplete_journal_cannot_prove_missing_verification(self):
        run = {"run_id": "run", "status": "completed", "tool_calls": 2}
        write = tool_events("write", "write_file", {"path": "order.py"})
        diagnosis = analyze_run(run, [*write, FINISHED])

        self.assertEqual(diagnosis["findings"], [])
        self.assertIn("Записано результатов: 1. Счётчик вызовов: 2.", diagnosis["limitations"])

    def test_cli_reports_partial_usage_without_a_model(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "runs.sqlite3"
            store = RunStore(db_path)
            try:
                for run_id, tokens in (("first", 7), ("second", None)):
                    store.create_run(run_id, "Задача", "Инструкция", 5, session_id="session")
                    store.begin_model_request(run_id)
                    store.record_response(run_id, LLMResponse("Готово", input_tokens=tokens))
            finally:
                store.close()

            output = io.StringIO()
            with patch("agent_my.cli.STATE_DB", db_path), patch(
                "agent_my.cli.build_engine", side_effect=AssertionError("доктор запустил агента"),
            ), redirect_stdout(output):
                self.assertEqual(main(["doctor", "session"]), 0)

        report = output.getvalue()
        self.assertIn("расход доктора: 0 обращений к модели", report)
        self.assertIn("входные токены: 7 (неполные данные, 1/2 запросов)", report)
        self.assertIn("выходные токены: unknown", report)
        self.assertIn("запуск first (completed)", report)
        self.assertIn("запуск second (completed)", report)
