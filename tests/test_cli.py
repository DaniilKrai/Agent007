
import io
import json
import tempfile
import unittest

from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent_my.cli import main, print_run_result
from agent_my.llm import FakeLLM
from agent_my.models import LLMResponse, ToolCall
from agent_my.runtime.store import RunStore

class CliTest(unittest.TestCase):
    def test_chat_journal_usage_approvals_and_export(self):
        output = io.StringIO()
        fake = FakeLLM([
            LLMResponse(
                content=None,
                tool_calls=(ToolCall("denied", "Bash", {"command": "pwd", "cwd": "."}),),
                input_tokens=10,
            ),
            LLMResponse(content="Отказ принят", input_tokens=12),
            LLMResponse(
                content=None,
                tool_calls=(ToolCall("allowed", "Bash", {"command": "pwd", "cwd": "."}),),
            ),
            LLMResponse(content="Команда выполнена"),
        ])

        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "runs.sqlite3"
            with patch("agent_my.cli.STATE_DB", db_path), patch(
                "agent_my.cli.OpenAICompatibleClient", return_value=fake,
            ), patch("builtins.input", side_effect=[
                "Запусти pwd", "/reject", "Запусти pwd ещё раз", "/approve", "/stats", "/exit",
            ]), redirect_stdout(output):
                self.assertEqual(main(["chat"]), 0)

            run_ids = [
                line.split(": ", 1)[1]
                for line in output.getvalue().splitlines()
                if line.startswith("идентификатор запуска: ")
            ]
            first_id, _, second_id, _ = run_ids
            self.assertIn("входные токены: 22 (неполные данные, 2/4 запросов)", output.getvalue())
            self.assertIn("выходные токены: unknown", output.getvalue())
            self.assertIn("  Bash: 2", output.getvalue())

            store = RunStore(db_path)
            try:
                allowed = next(event["data"] for event in store.get_events(second_id)
                               if event["type"] == "tool_result")
                self.assertTrue(allowed["executed"])
                self.assertTrue(allowed["success"])
            finally:
                store.close()

            exported = io.StringIO()
            with patch("agent_my.cli.STATE_DB", db_path), redirect_stdout(exported):
                self.assertEqual(main(["events", first_id]), 0)

        events = [json.loads(line) for line in exported.getvalue().splitlines()]
        approval = next(event["data"] for event in events if event["type"] == "approval_requested")
        decision = next(event["data"] for event in events if event["type"] == "approval_decided")
        result = next(event["data"] for event in events if event["type"] == "tool_result")
        self.assertEqual(approval["call_id"], decision["call_id"])
        self.assertEqual(decision["call_id"], result["call_id"])
        self.assertEqual(decision["action"], "reject")
        self.assertFalse(result["executed"])

    def test_failed_run_prints_reason(self):
        error_output = io.StringIO()
        result = SimpleNamespace(
            run_id="failed_run",
            status="failed",
            model_calls=3,
            tool_calls=0,
            final_answer="модель вернула вызов текстом, задача не завершена",
        )

        with redirect_stdout(io.StringIO()), redirect_stderr(error_output):
            code = print_run_result(None, result)

        self.assertEqual(code, 1)
        self.assertIn(result.final_answer, error_output.getvalue())

    def test_help(self):
        output = io.StringIO()

        with redirect_stdout(output):
            result = main([])

        self.assertEqual(result, 0)
        self.assertIn("coding-agent", output.getvalue())

    def test_version(self):
        output = io.StringIO()

        with redirect_stdout(output):
            with self.assertRaises(SystemExit) as error:
                main(["--version"])

        self.assertEqual(error.exception.code, 0)
        self.assertIn("0.1.0", output.getvalue())

    def test_model_text(self):
        output = io.StringIO()

        with patch(
            "agent_my.cli.OpenAICompatibleClient"
        ) as client_class:
            client_class.return_value.complete.return_value = (
                LLMResponse(content="Привет.")
            )

            with redirect_stdout(output):
                result = main(["model-test"])

        self.assertEqual(result, 0)
        self.assertIn("ответ модели: привет", output.getvalue())

    def test_model_tool_call(self):
        output = io.StringIO()

        response = LLMResponse(
            content=None,
            tool_calls=(
                ToolCall(
                    id="call_1",
                    name="list_files",
                    arguments={"path": "."},
                ),
            ),
        )

        with patch(
            "agent_my.cli.OpenAICompatibleClient"
        ) as client_class:
            client_class.return_value.complete.return_value = response

            with patch(
                "agent_my.tools.registry.ToolRegistry.execute"
            ) as execute:
                with redirect_stdout(output):
                    result = main(["model-test", "--tools"])

                execute.assert_not_called()

        self.assertEqual(result, 0)
        self.assertIn(
            "модель запросила инструмент: list_files",
            output.getvalue(),
        )

if __name__ == "__main__":
    unittest.main()
