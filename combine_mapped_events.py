#!/usr/bin/env python3
"""
combine_mapped_events.py
===================================================================================
Combine mapped event JSON files (typically 4 table groups for a single class
session) into one master session JSON file for downstream analysis.

USAGE:
  # Command line with session_id:
  python combine_mapped_events.py 16

  # Interactive prompt (if no argument passed):
  python combine_mapped_events.py
===================================================================================
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Project Root Directory Resolution
PROJECT_ROOT = Path(__file__).resolve().parent


def log(msg: str) -> None:
    """Prints progress and status messages to stderr."""
    sys.stderr.write(msg + "\n")


def _natural_sort_key(text: str) -> List[Any]:
    """Natural sort key so table_2 sorts before table_10."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def parse_timestamp_start(timestamp_range: str) -> Tuple[int, int, int]:
    """
    Parses start timestamp string 'HH:MM:SS' into a tuple (H, M, S) for sorting.
    Example: '01:42:44 - 01:45:49' -> (1, 42, 44).
    """
    if not timestamp_range or not isinstance(timestamp_range, str):
        return (0, 0, 0)

    start_part = timestamp_range.split("-")[0].strip()
    match = re.match(r"^(\d{1,2}):(\d{2}):(\d{2})", start_part)
    if match:
        h, m, s = map(int, match.groups())
        return (h, m, s)
    return (0, 0, 0)


def extract_table_id(
    file_name: str,
    audio_meta: Optional[Dict[str, Any]],
    events: List[Dict[str, Any]],
) -> str:
    """Extracts table ID from audio_metadata, filename, or event IDs (in that order)."""
    if isinstance(audio_meta, dict):
        for key in ("table_id", "table_group", "table"):
            val = audio_meta.get(key)
            if val is not None and str(val).strip():
                match = re.search(r"(\d+)", str(val))
                if match:
                    return match.group(1)

    match = re.search(r"table[_-]?(\d+)", file_name, re.IGNORECASE)
    if match:
        return match.group(1)

    for event in events:
        eid = str(event.get("event_id", ""))
        if "_" in eid:
            parts = eid.split("_")
            if parts[-1].isdigit():
                return parts[-1]

    return "unknown"


def extract_six_digit_date(file_path: Path, data: Dict[str, Any]) -> Optional[str]:
    """
    Extracts the leading 6-digit date code from the filename.
    Falls back to top-level `source_file` or filename fields inside `audio_metadata`
    if the mapped filename itself starts with `session_`.
    """
    candidates: List[str] = [file_path.name]

    source_file = data.get("source_file")
    if isinstance(source_file, str) and source_file.strip():
        candidates.append(Path(source_file).name)

    audio_meta = data.get("audio_metadata") or data.get("session_metadata")
    if isinstance(audio_meta, dict):
        for key in ("original_filename", "audio_filename", "audio_file", "filename", "file_name", "source_file"):
            val = audio_meta.get(key)
            if isinstance(val, str) and val.strip():
                candidates.append(Path(val).name)

    for name in candidates:
        match = re.match(r"^(\d{6})", name)
        if match:
            return match.group(1)

    return None


def find_session_files(session_id: str, input_dir: Path) -> List[Path]:
    """Finds all mapped JSON files belonging to `session_id` without partial-ID collisions."""
    pattern = re.compile(rf"(?:^|_)session_{re.escape(session_id)}(?:_|\.)", re.IGNORECASE)
    matches = [
        f for f in input_dir.glob("*.json")
        if not f.name.endswith("_combined.json") and pattern.search(f.name)
    ]
    return sorted(matches, key=lambda p: _natural_sort_key(p.name))


def combine_session_events(session_id: str, input_dir: Path, output_dir: Path) -> Path:
    """Finds all mapped JSON files for `session_id`, validates metadata/dates, merges, and saves."""
    if not input_dir.exists():
        log(f"FATAL: Input directory '{input_dir}' does not exist.")
        sys.exit(2)

    matching_files = find_session_files(session_id, input_dir)

    if not matching_files:
        log(f"FATAL: No mapped event files for session '{session_id}' were found in '{input_dir}'.")
        sys.exit(1)

    log(f"[INFO] Found {len(matching_files)} file(s) for session '{session_id}':")
    for f in matching_files:
        log(f"  - {f.name}")

    if len(matching_files) != 4:
        log(f"WARNING: Expected 4 mapped files for session '{session_id}', but found {len(matching_files)}.")

    combined_events: List[Dict[str, Any]] = []
    table_ids: List[str] = []
    extracted_dates: Dict[str, Optional[str]] = {}
    resolved_session_id: Any = int(session_id) if session_id.isdigit() else session_id
    session_name: Optional[str] = None

    for file_path in matching_files:
        try:
            with open(file_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            log(f"FATAL: Failed to read JSON from '{file_path.name}': {exc}")
            sys.exit(1)

        file_date = extract_six_digit_date(file_path, data)
        extracted_dates[file_path.name] = file_date

        file_events = data.get("events", [])
        if not isinstance(file_events, list):
            log(f"WARNING: '{file_path.name}' does not contain a valid 'events' array.")
            continue

        audio_meta = data.get("audio_metadata") or data.get("session_metadata")
        if isinstance(audio_meta, dict):
            if audio_meta.get("session_id") is not None:
                resolved_session_id = audio_meta["session_id"]

            meta_name = audio_meta.get("session_name")
            if meta_name:
                if session_name is None:
                    session_name = str(meta_name)
                elif session_name != str(meta_name):
                    log(
                        f"WARNING: Mismatched session_name in '{file_path.name}': "
                        f"'{meta_name}' (keeping '{session_name}')."
                    )

        table_id = extract_table_id(file_path.name, audio_meta, file_events)
        if table_id not in table_ids:
            table_ids.append(table_id)

        for event in file_events:
            event_copy = dict(event)
            event_copy["source_file"] = file_path.name
            combined_events.append(event_copy)

    # Validate that every file has a 6-digit date and that all dates match
    missing_dates = [fname for fname, d in extracted_dates.items() if d is None]
    if missing_dates:
        log("FATAL: Could not extract a leading 6-digit date from the following file(s):")
        for fname in missing_dates:
            log(f"  - {fname}")
        sys.exit(1)

    unique_dates = set(extracted_dates.values())
    if len(unique_dates) != 1:
        log("FATAL: Date mismatch across matched files (all files must share the same 6-digit date):")
        for fname, d in extracted_dates.items():
            log(f"  - {fname}: {d}")
        sys.exit(1)

    session_date = next(iter(unique_dates))

    # Sort table_ids naturally and events chronologically
    table_ids.sort(key=_natural_sort_key)
    combined_events.sort(key=lambda e: (
        parse_timestamp_start(e.get("timestamp_range", "")),
        str(e.get("event_id", "")),
    ))

    # Construct unified master JSON payload with lean session metadata
    master_payload = {
        "session_id": resolved_session_id,
        "session_name": session_name,
        "date": session_date,
        "table_ids": table_ids,
        "total_events": len(combined_events),
        "events": combined_events,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"session_{session_id}_combined.json"

    with open(output_file, "w", encoding="utf-8") as fh:
        json.dump(master_payload, fh, indent=2, ensure_ascii=False)

    log(f"\n[SUCCESS] Combined {len(combined_events)} event(s) across {len(table_ids)} table(s) (date: {session_date})!")
    log(f"[OUTPUT] Master file written to: '{output_file}'")
    return output_file


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Combine mapped event JSON files across table groups for a class session."
    )
    parser.add_argument("session_id", nargs="?", help="Session ID to combine (e.g., 16).", default=None)
    parser.add_argument("--input-dir", default=None, help="Directory containing mapped_events (default: data/mapped_events).")
    parser.add_argument("--output-dir", default=None, help="Directory for combined output (default: data/combined_events).")

    args = parser.parse_args()

    session_id = args.session_id
    if not session_id:
        try:
            session_id = input("Enter session ID (e.g. 16): ").strip()
        except (KeyboardInterrupt, EOFError):
            log("\nExecution cancelled.")
            return 1

    if not session_id:
        log("FATAL: Session ID cannot be empty.")
        return 1

    session_id = re.sub(r"^session[_-]?", "", session_id.strip("'\"# "), flags=re.IGNORECASE)

    input_dir = Path(args.input_dir) if args.input_dir else PROJECT_ROOT / "data" / "mapped_events"
    output_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "data" / "combined_events"

    combine_session_events(session_id, input_dir, output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())