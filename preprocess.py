"""Run the transcript preprocessing stages in order."""

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
REPORT_ROOT = PROJECT_ROOT / "data" / "preprocessing_reports"

# Each script owns one transformation; this module only sequences the stages.
PREPROCESS_STAGES = (
    ("transcribe", "Transcribe and diarize audio", "transcribe.py"),
    ("merge", "Merge recording splits into table-day transcripts", "merge_split_transcripts.py"),
    ("deidentify", "De-identify full-session transcripts", "deidentify.py"),
    ("sessionize", "Assign syllabus class sessions", "map_to_class_session.py"),
)


class StageReportFailure(RuntimeError):
    def __init__(self, stage_key: str, failed_items: int) -> None:
        self.stage_key = stage_key
        self.failed_items = failed_items
        super().__init__(
            f"{stage_key} reported {failed_items} failed item(s); later stages were not run."
        )


def _write_run_report(path: Path, report: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


def run_preprocessing() -> Path:
    """Run all stages and save a summary, including recoverable item-level issues."""
    run_stamp = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    report_dir = REPORT_ROOT / run_stamp
    report_dir.mkdir(parents=True, exist_ok=False)
    run_report_path = report_dir / "run_summary.json"
    run_report = {
        "run_id": run_stamp,
        "status": "running",
        "stages": [],
    }
    stage_env = os.environ.copy()
    stage_env["PREPROCESS_REPORT_DIR"] = str(report_dir)
    _write_run_report(run_report_path, run_report)

    for stage_key, description, script_name in PREPROCESS_STAGES:
        script_path = PROJECT_ROOT / script_name
        print(f"\n=== {description} ===", flush=True)
        stage_report_path = report_dir / f"{stage_key}.json"
        try:
            subprocess.run(
                [sys.executable, str(script_path)],
                cwd=PROJECT_ROOT,
                env=stage_env,
                check=True,
            )
        except subprocess.CalledProcessError as error:
            stage_result = {
                "stage": stage_key,
                "script": script_name,
                "status": "failed",
                "return_code": error.returncode,
            }
            if stage_report_path.exists():
                stage_result["details"] = stage_report_path.name
            run_report["stages"].append(stage_result)
            run_report["status"] = "failed"
            run_report["failed_stage"] = stage_key
            _write_run_report(run_report_path, run_report)
            print(f"Run report saved to: {run_report_path}", file=sys.stderr)
            raise

        stage_details = {}
        stage_result = {
            "stage": stage_key,
            "script": script_name,
            "status": "completed",
        }
        if stage_report_path.exists():
            with open(stage_report_path, "r", encoding="utf-8") as f:
                stage_details = json.load(f)
            stage_result["status"] = stage_details["status"]
            stage_result["details"] = stage_report_path.name
        run_report["stages"].append(stage_result)

        deidentification_failures = (
            len(stage_details.get("failed", []))
            if stage_key == "deidentify"
            else 0
        )
        if deidentification_failures:
            run_report["status"] = "failed"
            run_report["failed_stage"] = stage_key
            _write_run_report(run_report_path, run_report)
            print(f"Run report saved to: {run_report_path}", file=sys.stderr)
            raise StageReportFailure(stage_key, deidentification_failures)

        _write_run_report(run_report_path, run_report)

    run_report["status"] = (
        "completed_with_warnings"
        if any(stage["status"] == "completed_with_warnings" for stage in run_report["stages"])
        else "completed"
    )
    _write_run_report(run_report_path, run_report)
    print(f"\nPreprocessing completed: {run_report['status']}.")
    print(f"Run report saved to: {run_report_path}")
    return run_report_path


def main() -> int:
    try:
        run_preprocessing()
    except subprocess.CalledProcessError as error:
        failed_script = Path(error.cmd[-1]).name
        print(
            f"\nPreprocessing stopped: {failed_script} exited with status "
            f"{error.returncode}. Later stages were not run.",
            file=sys.stderr,
        )
        return error.returncode or 1
    except StageReportFailure as error:
        print(f"\nPreprocessing stopped: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
