import io
import json
import tempfile
import unittest

from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agent_my.cli import build_engine, main
from agent_my.config import PROJECT_ROOT
from agent_my.llm import FakeLLM
from agent_my.models import LLMResponse, ToolCall
from agent_my.runtime.journal_stats import summarize_events
from agent_my.runtime.store import RunStore
from evals.level4 import check_mcp_diagnosis


MCP_TOOL = "mcp__test-logs__get_test_failure"


class MCPIntegrationTest(unittest.TestCase):
    def test_eval_requires_the_matching_mcp_result_before_write(self):
        request = {
            "type": "tool_call",
            "data": {"call_id": "mcp", "name": MCP_TOOL, "arguments": {"test_name": "test_discount"}},
        }
        diagnosis = {
            "type": "tool_result",
            "data": {
                "call_id": "mcp", "name": MCP_TOOL, "executed": True,
                "success": True, "truncated": False, "result": {"expected": 135, "actual": 140},
            },
        }
        write = {"type": "tool_result", "data": {"name": "write_file", "executed": True}}
        self.assertTrue(check_mcp_diagnosis([request, diagnosis, write]))
        self.assertFalse(check_mcp_diagnosis([request, write, diagnosis]))
        self.assertFalse(check_mcp_diagnosis([diagnosis, request, write]))

    def test_chat_records_actual_mcp_results_errors_and_denial(self):
        fake = FakeLLM([
            LLMResponse(content=None, tool_calls=(
                ToolCall("known", MCP_TOOL, {"test_name": "test_discount"}),
                ToolCall("unknown", MCP_TOOL, {"test_name": "unknown_test"}),
                ToolCall("denied", "mcp__test-logs__write_file", {"path": "result.txt"}),
            )),
            LLMResponse(content="Ожидалось 135, получилось 140"),
        ])
        console = io.StringIO()

        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "runs.sqlite3"
            with patch("agent_my.cli.STATE_DB", db_path), patch(
                "agent_my.cli.OpenAICompatibleClient", return_value=fake,
            ), patch("builtins.input", side_effect=[
                "Прочитай диагностику test_discount через MCP", "/stats", "/exit",
            ]), redirect_stdout(console):
                self.assertEqual(main(["chat"]), 0)

            store = RunStore(db_path)
            try:
                run_id = store.db.execute("SELECT run_id FROM runs").fetchone()[0]
                events = store.get_events(run_id)
            finally:
                store.close()

        available = {tool["function"]["name"]: tool["function"] for tool in fake.calls[0]["tools"]}
        self.assertEqual(available[MCP_TOOL]["parameters"]["required"], ["test_name"])
        self.assertNotIn("mcp__test-logs__write_file", available)

        outcomes = {event["data"]["call_id"]: event["data"] for event in events if event["type"] == "tool_result"}
        self.assertTrue(outcomes["known"]["executed"])
        self.assertTrue(outcomes["known"]["success"])
        self.assertEqual(outcomes["known"]["result"]["expected"], 135)
        self.assertEqual(outcomes["known"]["result"]["actual"], 140)
        self.assertTrue(outcomes["unknown"]["executed"])
        self.assertFalse(outcomes["unknown"]["success"])
        self.assertIn("не найдена", outcomes["unknown"]["error"])
        self.assertFalse(outcomes["denied"]["executed"])
        self.assertFalse(outcomes["denied"]["success"])
        self.assertEqual(outcomes["known"]["server"], "test-logs")
        self.assertEqual(outcomes["known"]["tool"], "get_test_failure")
        self.assertEqual(summarize_events(events, 2)["mcp_calls"], {
            "test-logs/get_test_failure": 2,
            "test-logs/write_file": 1,
        })
        self.assertIn("test-logs/get_test_failure: 2", console.getvalue())

    def test_startup_timeout_is_logged_and_local_tools_stay_available(self):
        config = {
            "mcpServers": {
                "slow": {
                    "command": "python",
                    "args": ["-c", "import time; time.sleep(5)"],
                    "timeout_seconds": 0.1,
                    "allowed_tools": ["get_test_failure"],
                },
            },
        }
        fake = FakeLLM([LLMResponse(content="Продолжаю работу")])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "mcp.json").write_text(json.dumps(config), encoding="utf-8")
            with patch("agent_my.cli.PROJECT_ROOT", root), patch(
                "agent_my.cli.OpenAICompatibleClient", return_value=fake,
            ), redirect_stderr(io.StringIO()):
                engine = build_engine(
                    policy_path=PROJECT_ROOT / "policy.json",
                    state_db=root / "runs.sqlite3",
                    verify_tests=False,
                )
                try:
                    result = engine.run("Продолжи работу")
                    events = engine.store.get_events(result.run_id)
                finally:
                    engine.store.close()

        self.assertEqual(result.status, "completed")
        errors = [event["data"] for event in events if event["type"] == "mcp_connection_error"]
        self.assertEqual(errors, [{"server": "slow", "error": "истекло время ожидания подключения"}])
        available = {tool["function"]["name"] for tool in fake.calls[0]["tools"]}
        self.assertIn("read_file", available)
        self.assertNotIn("mcp__slow__get_test_failure", available)
