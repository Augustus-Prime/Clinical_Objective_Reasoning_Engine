#!/usr/bin/env python3
"""
run_session.py
===================================================================================
Master end-to-end pipeline orchestrator for medical classroom session analytics.

Runs all 5 pipeline stages in succession for one or more sessions:
  Stage 1: event_generation/event_pipeline.py  (deidentified_transcripts -> event_transcripts)
  Stage 2: objective_mapper.py                 (event_transcripts -> mapped_events)
  Stage 3: combine_mapped_events.py            (mapped_events -> combined_events)
  Stage 4: summarize_events.py                 (combined_events -> analytics JSON/TXT/PNG)
  Stage 5: generate_report.py                  (analytics JSON -> analytics HTML)

USAGE:
  # Run full pipeline (Stages 1-5) for Session 16:
  python run_session.py 16

  # Run full pipeline for all discovered sessions:
  python run_session.py --all

  # Re-run only Stages 4 and 5 for Session 16:
  python run_session.py 16 --start-stage 4

  # Force re-processing of Stages 1 and 2 even if outputs already exist:
  python run_session.py 16 --force

  # Preview commands without executing:
  python run_session.py 16 --dry-run
===================================================================================
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set


# ---------------------------------------------------------------------------
# Project Paths & Stage Script Locations
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
DEIDENTIFIED_DIR = DATA_DIR / "deidentified_transcripts"
EVENT_TRANSCRIPTS_DIR = DATA_DIR / "event_transcripts"
MAPPED_EVENTS_DIR = DATA_DIR / "mapped_events"
COMBINED_EVENTS_DIR = DATA_DIR / "combined_events"
ANALYTICS_DIR = DATA_DIR / "analytics"

STAGE_SCRIPTS: Dict[int, Path] = {
    1: PROJECT_ROOT / "event_generation" / "event_pipeline.py",
    2: PROJECT_ROOT / "objective_mapper.py",
    3: PROJECT_ROOT / "combine_mapped_events.py",
    4: PROJECT_ROOT / "summarize_events.py",
    5: PROJECT_ROOT / "generate_report.py",
}

STAGE_NAMES: Dict[int, str] = {
    1: "Event Extraction & Cognitive Analysis",
    2: "USMLE Curriculum Objective Mapping",
    3: "Combine Table-Level Mapped Events",
    4: "Holistic Scoring & Session Analytics",
    5: "HTML Faculty Report Generation",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _natural_sort_key(text: str) -> List[Any]:
    """Natural sort key so session_2 sorts before session_16."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def normalize_session_id(raw: str) -> str:
    """Normalizes inputs like 'session_16', '#16', or '16' -> '16'."""
    cleaned = raw.strip().strip("\"'# ")
    return re.sub(r"^session[_-]?", "", cleaned, flags=re.IGNORECASE)


def session_file_pattern(session_id: str) -> re.Pattern:
    """Boundary-safe regex matching session_<id> without partial-ID collisions."""
    return re.compile(rf"(?:^|_)session_{re.escape(session_id)}(?:_|\.)", re.IGNORECASE)


def find_session_files(directory: Path, session_id: str, exclude_suffix: Optional[str] = None) -> List[Path]:
    """Returns naturally sorted JSON files in `directory` matching `session_id`."""
    if not directory.exists():
        return []
    pat = session_file_pattern(session_id)
    matches = [
        p for p in directory.glob("*.json")
        if pat.search(p.name) and (not exclude_suffix or not p.name.endswith(exclude_suffix))
    ]
    return sorted(matches, key=lambda p: _natural_sort_key(p.name))


def discover_all_session_ids() -> List[str]:
    """Scans pipeline data directories to discover all available session IDs."""
    session_re = re.compile(r"(?:^|_)session_([A-Za-z0-9]+?)(?:_|\.)", re.IGNORECASE)
    found: Set[str] = set()
    for folder in (DEIDENTIFIED_DIR, EVENT_TRANSCRIPTS_DIR, MAPPED_EVENTS_DIR, COMBINED_EVENTS_DIR):
        if not folder.exists():
            continue
        for path in folder.glob("*.json"):
            m = session_re.search(path.name)
            if m:
                found.add(m.group(1))
    return sorted(found, key=_natural_sort_key)


def format_duration(seconds: float) -> str:
    """Formats elapsed seconds cleanly (e.g. '1m 23.4s' or '4.2s')."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, rem = divmod(seconds, 60)
    return f"{int(mins)}m {rem:.1f}s"


def print_banner(title: str, char: str = "=") -> None:
    line = char * 74
    print(f"\n{line}")
    print(title)
    print(line, flush=True)


def run_command(cmd: Sequence[str], dry_run: bool = False) -> None:
    """Executes a subprocess command streaming output live, or prints it in dry-run mode."""
    cmd_str = " ".join(f'"{c}"' if " " in str(c) else str(c) for c in cmd)
    print(f"  $ {cmd_str}", flush=True)
    if dry_run:
        return

    result = subprocess.run(list(cmd), cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        raise RuntimeError(f"Command exited with status {result.returncode}: {cmd_str}")


def verify_stage_scripts(start_stage: int, end_stage: int) -> None:
    """Ensures all required stage scripts exist before running the pipeline."""
    missing = [
        (stage, STAGE_SCRIPTS[stage])
        for stage in range(start_stage, end_stage + 1)
        if not STAGE_SCRIPTS[stage].is_file()
    ]
    if missing:
        lines = ["FATAL: Missing required pipeline script(s):"]
        for stage, path in missing:
            lines.append(f"  - Stage {stage}: {path}")
        raise FileNotFoundError("\n".join(lines))


# ---------------------------------------------------------------------------
# Stage Runners
# ---------------------------------------------------------------------------

def run_stage_1(session_id: str, args: argparse.Namespace) -> None:
    """Stage 1: Run event_pipeline.py on deidentified transcripts for this session."""
    inputs = find_session_files(DEIDENTIFIED_DIR, session_id)
    if not inputs:
        raise FileNotFoundError(
            f"No deidentified transcripts found for session '{session_id}' in '{DEIDENTIFIED_DIR}'."
        )

    EVENT_TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Stage 1] Found {len(inputs)} deidentified transcript(s) for session {session_id}.")

    for idx, src in enumerate(inputs, start=1):
        out_path = EVENT_TRANSCRIPTS_DIR / f"{src.stem}_events.json"
        if out_path.exists() and not args.force:
            print(f"  [{idx}/{len(inputs)}] SKIP (already exists): {out_path.name}")
            continue

        print(f"  [{idx}/{len(inputs)}] Processing: {src.name} -> {out_path.name}")
        cmd = [
            sys.executable,
            str(STAGE_SCRIPTS[1]),
            str(src),
            "-o",
            str(out_path),
        ]
        run_command(cmd, dry_run=args.dry_run)


def run_stage_2(session_id: str, args: argparse.Namespace) -> None:
    """Stage 2: Run objective_mapper.py on event transcripts for this session."""
    inputs = find_session_files(EVENT_TRANSCRIPTS_DIR, session_id)
    if not inputs:
        if args.dry_run and args.start_stage <= 1:
            # In dry-run mode, derive expected Stage 1 outputs from deidentified transcripts
            deid = find_session_files(DEIDENTIFIED_DIR, session_id)
            inputs = [EVENT_TRANSCRIPTS_DIR / f"{p.stem}_events.json" for p in deid]
        if not inputs:
            raise FileNotFoundError(
                f"No event transcript files found for session '{session_id}' in '{EVENT_TRANSCRIPTS_DIR}'."
            )

    MAPPED_EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Stage 2] Found {len(inputs)} event transcript(s) for session {session_id}.")

    for idx, src in enumerate(inputs, start=1):
        stem_clean = src.stem.removesuffix("_events")
        out_path = MAPPED_EVENTS_DIR / f"{stem_clean}_mapped.json"

        if out_path.exists() and not args.force:
            print(f"  [{idx}/{len(inputs)}] SKIP (already exists): {out_path.name}")
            continue

        print(f"  [{idx}/{len(inputs)}] Mapping: {src.name} -> {out_path.name}")
        cmd = [
            sys.executable,
            str(STAGE_SCRIPTS[2]),
            "--input",
            str(src),
            "--output",
            str(out_path),
        ]
        if args.registry:
            cmd.extend(["--registry", str(args.registry)])
        if args.aliases:
            cmd.extend(["--aliases", str(args.aliases)])
        if args.model:
            cmd.extend(["--model", str(args.model)])
        if args.cache_version:
            cmd.extend(["--cache-version", str(args.cache_version)])

        run_command(cmd, dry_run=args.dry_run)


def run_stage_3(session_id: str, args: argparse.Namespace) -> Path:
    """Stage 3: Run combine_mapped_events.py for this session."""
    COMBINED_EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(STAGE_SCRIPTS[3]),
        session_id,
        "--input-dir",
        str(MAPPED_EVENTS_DIR),
        "--output-dir",
        str(COMBINED_EVENTS_DIR),
    ]
    run_command(cmd, dry_run=args.dry_run)
    return COMBINED_EVENTS_DIR / f"session_{session_id}_combined.json"


def run_stage_4(session_id: str, args: argparse.Namespace) -> Path:
    """Stage 4: Run summarize_events.py for this session."""
    combined_file = COMBINED_EVENTS_DIR / f"session_{session_id}_combined.json"
    if not combined_file.exists() and not args.dry_run:
        raise FileNotFoundError(
            f"Combined events file not found: '{combined_file}'. Run Stage 3 first."
        )

    ANALYTICS_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(STAGE_SCRIPTS[4]),
        str(combined_file),
    ]
    if args.skip_holistic:
        cmd.append("--skip-holistic")
    if args.skip_themes:
        cmd.append("--skip-themes")

    run_command(cmd, dry_run=args.dry_run)
    return ANALYTICS_DIR / f"session_{session_id}_summary.json"


def run_stage_5(session_id: str, args: argparse.Namespace) -> Path:
    """Stage 5: Run generate_report.py on the session summary JSON."""
    summary_json = ANALYTICS_DIR / f"session_{session_id}_summary.json"
    if not summary_json.exists() and not args.dry_run:
        raise FileNotFoundError(
            f"Session summary JSON not found: '{summary_json}'. Run Stage 4 first."
        )

    if args.report_output:
        report_html = Path(args.report_output)
    else:
        report_html = ANALYTICS_DIR / f"session_{session_id}_report.html"

    report_html.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(STAGE_SCRIPTS[5]),
        str(summary_json),
        "-o",
        str(report_html),
    ]
    run_command(cmd, dry_run=args.dry_run)
    return report_html


# ---------------------------------------------------------------------------
# Session Pipeline Orchestration
# ---------------------------------------------------------------------------

def run_session_pipeline(session_id: str, args: argparse.Namespace) -> None:
    """Executes stages [start_stage..end_stage] sequentially for one session."""
    session_start = time.monotonic()
    stage_timings: Dict[int, float] = {}

    mode_tag = " [DRY RUN]" if args.dry_run else ""
    print_banner(
        f"SESSION {session_id} PIPELINE (Stages {args.start_stage} -> {args.end_stage}){mode_tag}",
        char="=",
    )

    stage_runners = {
        1: run_stage_1,
        2: run_stage_2,
        3: run_stage_3,
        4: run_stage_4,
        5: run_stage_5,
    }

    for stage in range(args.start_stage, args.end_stage + 1):
        print_banner(f"STAGE {stage}/5: {STAGE_NAMES[stage]}", char="-")
        t0 = time.monotonic()
        stage_runners[stage](session_id, args)
        elapsed = time.monotonic() - t0
        stage_timings[stage] = elapsed
        print(f"[Stage {stage} Complete] Elapsed: {format_duration(elapsed)}", flush=True)

    total_elapsed = time.monotonic() - session_start
    print_banner(f"SESSION {session_id} COMPLETE ({format_duration(total_elapsed)})", char="=")
    for stage, elapsed in stage_timings.items():
        print(f"  Stage {stage} ({STAGE_NAMES[stage]}): {format_duration(elapsed)}")

    if not args.dry_run:
        expected_outputs = [
            ("Combined Events JSON", COMBINED_EVENTS_DIR / f"session_{session_id}_combined.json"),
            ("Summary Analytics JSON", ANALYTICS_DIR / f"session_{session_id}_summary.json"),
            ("Score Distribution PNG", ANALYTICS_DIR / f"session_{session_id}_understanding_scores.png"),
            ("Plain-Text Report", ANALYTICS_DIR / f"session_{session_id}_report.txt"),
            (
                "HTML Faculty Report",
                Path(args.report_output)
                if args.report_output
                else ANALYTICS_DIR / f"session_{session_id}_report.html",
            ),
        ]
        existing = [(label, p) for label, p in expected_outputs if p.exists()]
        if existing:
            print("\nArtifacts on disk:")
            for label, path in existing:
                try:
                    rel = path.relative_to(PROJECT_ROOT)
                except ValueError:
                    rel = path
                print(f"  - {label:24s}: {rel}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="End-to-end 5-stage pipeline runner for medical classroom session analytics."
    )
    parser.add_argument(
        "session_ids",
        nargs="*",
        help="One or more session IDs to process (e.g., 16 or session_16). Omit to select interactively.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Discover and process all sessions found in data/ folders.",
    )
    parser.add_argument(
        "--start-stage",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=1,
        help="First stage to run (default: 1).",
    )
    parser.add_argument(
        "--end-stage",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=5,
        help="Last stage to run (default: 5).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run Stage 1 and Stage 2 even if output files already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands that would be executed without running them.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="When running multiple sessions, continue to the next session if one fails.",
    )

    # Stage 2 pass-through options
    s2 = parser.add_argument_group("Stage 2 (objective_mapper.py) options")
    s2.add_argument("--registry", default=None, help="Path to master USMLE taxonomy CSV.")
    s2.add_argument("--aliases", default=None, help="Path to optional topic aliases JSON.")
    s2.add_argument("--model", default=None, help="Override Azure OpenAI deployment name.")
    s2.add_argument("--cache-version", default=None, help="Cache version string to force invalidation.")

    # Stage 4 pass-through options
    s4 = parser.add_argument_group("Stage 4 (summarize_events.py) options")
    s4.add_argument("--skip-holistic", action="store_true", help="Skip Azure OpenAI holistic scoring.")
    s4.add_argument("--skip-themes", action="store_true", help="Skip Azure OpenAI misconception themes.")

    # Stage 5 pass-through options
    s5 = parser.add_argument_group("Stage 5 (generate_report.py) options")
    s5.add_argument(
        "--report-output",
        default=None,
        help="Custom output HTML path (only valid when running a single session).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.start_stage > args.end_stage:
        print(
            f"ERROR: --start-stage ({args.start_stage}) cannot be greater than --end-stage ({args.end_stage}).",
            file=sys.stderr,
        )
        return 2

    try:
        verify_stage_scripts(args.start_stage, args.end_stage)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 2

    # Resolve target session IDs
    if args.all:
        sessions = discover_all_session_ids()
        if not sessions:
            print("ERROR: No sessions discovered in data/ directories.", file=sys.stderr)
            return 1
    elif args.session_ids:
        sessions = [normalize_session_id(s) for s in args.session_ids if normalize_session_id(s)]
    else:
        available = discover_all_session_ids()
        if available:
            print(f"Available sessions discovered: {', '.join(available)}")
        try:
            raw = input("Enter session ID (e.g. 16, or 'all'): ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExecution cancelled.", file=sys.stderr)
            return 1
        if not raw:
            print("ERROR: Session ID cannot be empty.", file=sys.stderr)
            return 1
        if raw.lower() == "all":
            sessions = available
        else:
            sessions = [normalize_session_id(raw)]

    if not sessions:
        print("ERROR: No valid session IDs specified.", file=sys.stderr)
        return 1

    if args.report_output and len(sessions) > 1:
        print("ERROR: --report-output can only be used when running a single session.", file=sys.stderr)
        return 2

    failed_sessions: List[str] = []
    for session_id in sessions:
        try:
            run_session_pipeline(session_id, args)
        except Exception as exc:
            print(f"\n[ERROR] Session {session_id} failed: {exc}", file=sys.stderr)
            failed_sessions.append(session_id)
            if not args.continue_on_error:
                return 1

    if failed_sessions:
        print(f"\nCompleted with failures in session(s): {', '.join(failed_sessions)}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
