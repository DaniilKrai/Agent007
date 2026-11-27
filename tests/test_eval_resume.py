import io
import json
import tempfile
import unittest

from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from evals.level4 import MCP_ERROR, MCP_TOOL, check_mcp_failure, run_suite


class EvalResumeTest(unittest.TestCase):
    def test_resume_keeps_saved_trial_and_preserves_interrupted_directory(self):
        attempts = []

        def fake_trial(output, case, variant, trial, timeout):
            attempts.append((case, variant, trial))
            directory = output / "trials" / case / f"{variant}{trial}"
            directory.mkdir(parents=True)
            if len(attempts) == 2:
                (directory / "partial.txt").write_text("незавершённая попытка", encoding="utf-8")
                raise KeyboardInterrupt

            (directory / "events.jsonl").write_text("", encoding="utf-8")
            (directory / "check.txt").write_text("ok", encoding="utf-8")
            usage = {"total": 10, "reported": 1, "expected": 1}
            return {
                "case_id": case, "variant": variant, "trial": trial,
                "status": "completed", "outcome_pass": True, "routing_pass_or_na": True,
                "tools_pass": True, "mcp_pass_or_na": "n/a", "error": None,
                "input_tokens": usage, "output_tokens": usage, "tool_calls": {}, "skill_activations": {},
                "events": f"trials/{case}/{variant}{trial}/events.jsonl",
                "check": f"trials/{case}/{variant}{trial}/check.txt",
            }

        with tempfile.TemporaryDirectory() as temporary, patch(
            "evals.level4.run_trial", side_effect=fake_trial,
        ), redirect_stdout(io.StringIO()):
            output = Path(temporary) / "eval"
            with self.assertRaises(KeyboardInterrupt):
                run_suite(output, 20, with_mcp=True, extended=True)
            self.assertTrue((output / "trials/fix_discount/A1/result.json").is_file())
            (output / "results.jsonl").unlink()

            rows = run_suite(output, None, with_mcp=True, extended=True, resume=True)
            self.assertEqual(len(rows), 30)
            self.assertEqual(attempts.count(("fix_discount", "A", 1)), 1)
            self.assertEqual(attempts.count(("fix_discount", "B", 1)), 2)
            self.assertEqual(len({(row["case_id"], row["variant"], row["trial"]) for row in rows}), 30)
            self.assertTrue(any((output / "trials/fix_discount").glob("B1.interrupted-*/partial.txt")))
            self.assertIn("30/30", (output / "summary.md").read_text(encoding="utf-8"))
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["trial_timeout_seconds"], 20)
            self.assertIn("mcp_failure.json", manifest["sha256"])

    def test_mcp_failure_requires_expected_error_from_executed_call(self):
        request = {"type": "tool_call", "data": {
            "call_id": "m1", "name": MCP_TOOL, "arguments": {"test_name": "test_discount"},
        }}
        result = {
            "call_id": "m1", "name": MCP_TOOL, "executed": True,
            "success": False, "truncated": False, "error": MCP_ERROR,
        }
        self.assertTrue(check_mcp_failure([request, {"type": "tool_result", "data": result}]))
        self.assertFalse(check_mcp_failure([request, {"type": "tool_result", "data": {**result, "executed": False}}]))
        self.assertFalse(check_mcp_failure([request, {"type": "tool_result", "data": {**result, "error": "другая ошибка"}}]))
