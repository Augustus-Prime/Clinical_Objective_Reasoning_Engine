import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import preprocess


class PreprocessingTests(unittest.TestCase):
    def test_continues_after_reported_item_issues(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(preprocess, "REPORT_ROOT", Path(temp_dir)):
                calls = []

                def run_stage(command, cwd, env, check):
                    script_name = Path(command[-1]).name
                    calls.append(script_name)
                    self.assertTrue(check)
                    if script_name == "transcribe.py":
                        report_dir = Path(env["PREPROCESS_REPORT_DIR"])
                        (report_dir / "transcribe.json").write_text(
                            json.dumps({
                                "status": "completed_with_warnings",
                                "skipped_no_speech": 2,
                                "failed": [],
                            }),
                            encoding="utf-8",
                        )

                with patch.object(preprocess.subprocess, "run", side_effect=run_stage):
                    report_path = preprocess.run_preprocessing()

                summary = json.loads(report_path.read_text(encoding="utf-8"))
                self.assertEqual(calls, [stage[2] for stage in preprocess.PREPROCESS_STAGES])
                self.assertEqual(summary["status"], "completed_with_warnings")
                self.assertEqual(summary["stages"][0]["status"], "completed_with_warnings")

    def test_fatal_stage_stops_pipeline_and_records_failure(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(preprocess, "REPORT_ROOT", Path(temp_dir)):
                def fail_merge(command, cwd, env, check):
                    if Path(command[-1]).name == "merge_split_transcripts.py":
                        raise subprocess.CalledProcessError(3, command)

                with patch.object(preprocess.subprocess, "run", side_effect=fail_merge) as run:
                    with self.assertRaises(subprocess.CalledProcessError):
                        preprocess.run_preprocessing()

                self.assertEqual(run.call_count, 2)
                report_path = next(Path(temp_dir).glob("*/run_summary.json"))
                summary = json.loads(report_path.read_text(encoding="utf-8"))
                self.assertEqual(summary["status"], "failed")
                self.assertEqual(summary["failed_stage"], "merge")

    def test_deidentification_item_failure_stops_before_sessionization(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(preprocess, "REPORT_ROOT", Path(temp_dir)):
                calls = []

                def report_deidentification_failure(command, cwd, env, check):
                    script_name = Path(command[-1]).name
                    calls.append(script_name)
                    if script_name == "deidentify.py":
                        report_dir = Path(env["PREPROCESS_REPORT_DIR"])
                        (report_dir / "deidentify.json").write_text(
                            json.dumps({
                                "status": "completed_with_warnings",
                                "failed": [{"file": "Table 1/example.json", "error": "ValueError"}],
                            }),
                            encoding="utf-8",
                        )

                with patch.object(
                    preprocess.subprocess,
                    "run",
                    side_effect=report_deidentification_failure,
                ):
                    with self.assertRaises(preprocess.StageReportFailure):
                        preprocess.run_preprocessing()

                self.assertEqual(
                    calls,
                    [stage[2] for stage in preprocess.PREPROCESS_STAGES[:3]],
                )
                report_path = next(Path(temp_dir).glob("*/run_summary.json"))
                summary = json.loads(report_path.read_text(encoding="utf-8"))
                self.assertEqual(summary["status"], "failed")
                self.assertEqual(summary["failed_stage"], "deidentify")


if __name__ == "__main__":
    unittest.main()
