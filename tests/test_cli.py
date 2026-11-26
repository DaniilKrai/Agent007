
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
    def test_run_skill_selection_is_model_driven_and_can_be_disabled(self):
        skill_name = "investigate-test-failure"
        instruction = "Сформулируй проверяемую гипотезу о причине."
        call = ToolCall("load", "load_skill", {"name": skill_name})
        fake = FakeLLM([
            LLMResponse(content=None, tool_calls=(call,)),
            LLMResponse(content="Скилл загружен"),
            LLMResponse(content=None, tool_calls=(call,)),
            LLMResponse(content="Продолжаю без скилла"),
        ])
        prompt = ["run", "Разбери падение теста", "--no-verify-tests"]

        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "runs.sqlite3"
            with patch("agent_my.cli.STATE_DB", db_path), patch(
                "agent_my.cli.OpenAICompatibleClient", return_value=fake,
            ), redirect_stdout(io.StringIO()):
                self.assertEqual(main(prompt), 0)
                self.assertEqual(main([*prompt, "--no-skills"]), 0)

            store = RunStore(db_path)
            try:
                first_id, second_id = [row[0] for row in store.db.execute(
                    "SELECT run_id FROM runs ORDER BY rowid"
                )]
                first_events = store.get_events(first_id)
                second_events = store.get_events(second_id)
            finally:
                store.close()

        first, second, disabled, denied = fake.calls
        self.assertIn(skill_name, first["messages"][0]["content"])
        self.assertNotIn(instruction, str(first["messages"]))
        self.assertIn(instruction, second["messages"][-1]["content"])
        self.assertIn("load_skill", {tool["function"]["name"] for tool in first["tools"]})
        self.assertNotIn("load_skill", {tool["function"]["name"] for tool in disabled["tools"]})
        self.assertNotIn(skill_name, str(disabled["messages"]))
        self.assertIn("неизвестный инструмент", denied["messages"][-1]["content"])
        self.assertEqual(
            [event["data"] for event in first_events if event["type"] == "skill_loaded"],
            [{"name": skill_name, "source": "model", "call_id": "load"}],
        )
        self.assertFalse(any(event["type"].startswith("skill") for event in second_events))

    def test_chat_dollar_selects_skill_and_reports_it_in_stats(self):
        fake = FakeLLM([LLMResponse(content="Скилл применён")])
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "runs.sqlite3"
            output = io.StringIO()
            errors = io.StringIO()
            with patch("agent_my.cli.STATE_DB", db_path), patch(
                "agent_my.cli.OpenAICompatibleClient", return_value=fake,
            ), patch("builtins.input", side_effect=[
                "$unknown-skill Что проверить?",
                "$investigate-test-failure Что проверить?",
                "/stats",
                "/exit",
            ]), redirect_stdout(output), redirect_stderr(errors):
                self.assertEqual(main(["chat"]), 0)

        self.assertIn("скилл не найден в каталоге: unknown-skill", errors.getvalue())
        self.assertEqual(len(fake.calls), 1)
        self.assertIn("Сформулируй проверяемую гипотезу", fake.calls[0]["messages"][-1]["content"])
        self.assertIn("уникальных загруженных скиллов: 1", output.getvalue())
        self.assertIn("  investigate-test-failure: 1", output.getvalue())

    def test_saved_run_uses_skill_snapshot_after_approval(self):
        name = "example-skill"
        fake = FakeLLM([
            LLMResponse(content=None, tool_calls=(ToolCall("pwd", "Bash", {"command": "pwd", "cwd": "."}),)),
            LLMResponse(content=None, tool_calls=(ToolCall("load", "load_skill", {"name": name}),)),
            LLMResponse(content="Команда и инструкция получены"),
        ])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            skill_dir = root / "skills" / name
            skill_dir.mkdir(parents=True)
            skill_file = skill_dir / "SKILL.md"
            header = f"---\nname: {name}\ndescription: Проверить команду.\n---\n"
            skill_file.write_text(header + "Первая инструкция.", encoding="utf-8")
            output = io.StringIO()

            with patch("agent_my.cli.STATE_DB", root / "runs.sqlite3"), patch(
                "agent_my.cli.PROJECT_ROOT", root,
            ), patch("agent_my.cli.OpenAICompatibleClient", return_value=fake), redirect_stdout(output):
                policy = Path(__file__).resolve().parent.parent / "policy.json"
                (root / "policy.json").write_bytes(policy.read_bytes())
                self.assertEqual(main(["run", "Выполни pwd", "--no-verify-tests"]), 3)
                run_id = next(
                    line.split(": ", 1)[1] for line in output.getvalue().splitlines()
                    if line.startswith("идентификатор запуска: ")
                )
                skill_file.write_text(header + "Изменённая инструкция.", encoding="utf-8")
                self.assertEqual(main(["approve", run_id]), 0)

        messages = fake.calls[-1]["messages"]
        self.assertIn("Первая инструкция", messages[-1]["content"])
        self.assertNotIn("Изменённая инструкция", messages[-1]["content"])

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
