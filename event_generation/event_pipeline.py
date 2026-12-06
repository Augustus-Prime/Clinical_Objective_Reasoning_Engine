#!/usr/bin/env python3
"""
Master Event Pipeline
Location: event_generation/event_pipeline.py

Orchestrates the entire flow in memory:
  Raw Transcript JSON -> Boundary Detection -> Stage 1 (GLiNER) -> Stage 2 (OpenAI) -> Final Intake JSON

Batch Behavior:
  When run without explicit arguments, it loops through ALL unprocessed transcripts in
  `data/deidentified_transcripts/` sequentially.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

# Ensure project root is at the very front of sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from event_generation.boundary_detector import group_transcript_into_exchanges
from event_generation.event_analyzer import analyze_exchange_cognition
from event_generation.event_extractor import extract_stage_1_entities

# Whitelisted audio_metadata fields to preserve in output event files
PRESERVED_AUDIO_METADATA_KEYS = (
    "table_group",
    "session_id",
    "session_name",
    "total_duration_seconds",
    "file_name",
    "source_files",
    "mapping_method",
)

FILENAME_SESSION_TABLE_RE = re.compile(r"session_(\d+)_table_(\d+)", re.IGNORECASE)


def _natural_sort_key(path: Path) -> List[Any]:
    """Natural sort key so session_2 processes before session_16."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def parse_session_and_table_from_filename(path: Path) -> Tuple[Optional[int], Optional[str]]:
    """Extracts (session_id, table_num) from filenames like session_16_table_1_full_session_deidentified.json."""
    match = FILENAME_SESSION_TABLE_RE.search(path.stem)
    if match:
        return int(match.group(1)), match.group(2)

    table_only = re.search(r"table_(\d+)", path.stem, re.IGNORECASE)
    if table_only:
        return None, table_only.group(1)

    return None, None


def extract_filtered_audio_metadata(raw_audio_meta: Dict[str, Any], path: Path) -> Dict[str, Any]:
    """
    Preserves only the whitelisted audio_metadata keys (dropping detected_language
    and any extraneous fields), with filename fallbacks for session_id and table_group.
    """
    raw_meta = raw_audio_meta if isinstance(raw_audio_meta, dict) else {}
    fn_session_id, fn_table_num = parse_session_and_table_from_filename(path)

    filtered: Dict[str, Any] = {}
    for key in PRESERVED_AUDIO_METADATA_KEYS:
        if key in raw_meta:
            filtered[key] = raw_meta[key]

    # Populate missing session_id or table_group from filename if available
    if filtered.get("session_id") is None and fn_session_id is not None:
        filtered["session_id"] = fn_session_id

    if not filtered.get("table_group") and fn_table_num is not None:
        filtered["table_group"] = f"Table {fn_table_num}"

    return filtered


def format_timestamp(seconds: float) -> str:
    """Converts seconds into HH:MM:SS formatted string."""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def sanitize_analysis(analysis: dict) -> dict:
    """Converts pseudo-null strings from LLM into clean JSON types."""
    if not isinstance(analysis, dict):
        return {}
    for key, val in analysis.items():
        if isinstance(val, str) and val.strip().lower() in ["none", "n/a", "null", ""]:
            analysis[key] = None if key != "cognitive_trajectory" else "Stable Understanding"
    return analysis


def chunk_dialogue_by_lines(
    dialogue_text: str,
    max_words: int = 200,
    overlap_lines: int = 1
) -> List[str]:
    """
    Splits a multi-turn dialogue block into chunks under `max_words` on newline
    boundaries so GLiNER never exceeds its 384-token limit.
    """
    lines = [line.strip() for line in dialogue_text.splitlines() if line.strip()]
    if not lines:
        return []

    chunks: List[str] = []
    current_lines: List[str] = []
    current_words = 0

    for line in lines:
        line_words = len(line.split())

        # Fallback if a single continuous speaker turn exceeds max_words
        if line_words > max_words:
            if current_lines:
                chunks.append("\n".join(current_lines))
                current_lines = []
                current_words = 0
            words = line.split()
            for i in range(0, len(words), max_words):
                chunks.append(" ".join(words[i:i + max_words]))
            continue

        if current_words + line_words > max_words and current_lines:
            chunks.append("\n".join(current_lines))
            overlap = current_lines[-overlap_lines:] if overlap_lines > 0 else []
            while overlap and sum(len(l.split()) for l in overlap) + line_words > max_words:
                overlap.pop(0)
            current_lines = list(overlap)
            current_words = sum(len(l.split()) for l in current_lines)

        current_lines.append(line)
        current_words += line_words

    if current_lines:
        chunks.append("\n".join(current_lines))

    return chunks


def _deduplicate_preserve_case(items: List[str]) -> List[str]:
    """Deduplicates extracted entities case-insensitively while keeping first-seen casing."""
    seen = set()
    result = []
    for item in items:
        clean = str(item).strip()
        key = clean.casefold()
        if clean and key not in seen:
            seen.add(key)
            result.append(clean)
    return result


def extract_stage_1_entities_chunked(dialogue_text: str) -> Dict[str, List[str]]:
    """Runs Stage 1 GLiNER extraction across all dialogue chunks and merges results."""
    chunks = chunk_dialogue_by_lines(dialogue_text, max_words=200, overlap_lines=1)
    if not chunks:
        return {"patients": [], "clinical_terms": []}

    all_patients: List[str] = []
    all_terms: List[str] = []

    for chunk in chunks:
        res = extract_stage_1_entities(chunk)
        all_patients.extend(res.get("patients", []))
        all_terms.extend(res.get("clinical_terms", []))

    return {
        "patients": _deduplicate_preserve_case(all_patients),
        "clinical_terms": _deduplicate_preserve_case(all_terms),
    }


def get_unprocessed_deidentified_transcripts() -> List[Path]:
    """Pulls ALL JSON files from data/deidentified_transcripts that lack event outputs."""
    in_folder = PROJECT_ROOT / "data" / "deidentified_transcripts"
    out_folder = PROJECT_ROOT / "data" / "event_transcripts"

    if not in_folder.exists():
        raise FileNotFoundError(f"Folder not found: {in_folder}")

    files = sorted(in_folder.glob("*.json"), key=_natural_sort_key)
    if not files:
        raise FileNotFoundError(f"No JSON files found in {in_folder}")

    unprocessed = []
    for f in files:
        expected_out = out_folder / f"{f.stem}_events.json"
        if not expected_out.exists():
            unprocessed.append(f)

    return unprocessed


def process_single_transcript(path: Path, output_json_path: Path) -> Dict[str, Any]:
    """Processes a single raw transcript JSON into event blocks."""
    with open(path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    # Filter audio_metadata to preserved keys (with filename fallback for session_id / table_group)
    audio_meta = extract_filtered_audio_metadata(raw_data.get("audio_metadata", {}), path)

    # Extract table number from audio_metadata (e.g., "Table 1" -> "1")
    table_group_raw = str(audio_meta.get("table_group", ""))
    table_match = re.search(r"\d+", table_group_raw)
    table_num = table_match.group(0) if table_match else "0"

    session_id = audio_meta.get("session_id")
    session_name = audio_meta.get("session_name")

    raw_segments = raw_data.get("segments", [])
    session_label = f"Session {session_id}" if session_id is not None else "Session Unknown"
    if session_name:
        session_label += f" ({session_name})"
    print(f"[INFO] Loaded {len(raw_segments)} raw segments from '{path.name}' ({session_label} | Table {table_num}).")

    # STEP 1: Boundary Detection
    print("[STEP 1] Grouping segments into dialogue exchanges...")
    exchanges = group_transcript_into_exchanges(raw_segments)
    print(f"         Created {len(exchanges)} raw exchange blocks.")

    # State tracking across session
    active_patients = []
    generated_events = []
    academic_event_counter = 1

    # Process each exchange through Stage 1 & Stage 2 (filtering NOISE)
    for ex in exchanges:
        classification = ex.get("classification", "ACADEMIC").upper()

        # Skip non-academic chatter
        if classification == "NOISE":
            print(f"[INFO] Skipping NOISE exchange: {ex.get('exchange_id')} - Topic: '{ex.get('topic', 'Administrative/Off-topic')}'")
            continue

        # Format table-aware event ID (e.g., "001_1", "002_1")
        event_id = f"{academic_event_counter:03d}_{table_num}"
        academic_event_counter += 1

        dialogue_text = ex["dialogue_block"]
        participants = ex["all_participants"]
        primary_speaker = ex["primary_speaker"]
        responders = [p for p in participants if p != primary_speaker]

        start_str = format_timestamp(ex["time_window"]["start"])
        end_str = format_timestamp(ex["time_window"]["end"])
        timestamp_range = f"{start_str} - {end_str}"

        print(f"\n[STEP 2 & 3] Processing {event_id} ({timestamp_range})...")

        # STEP 2: Stage 1 GLiNER Entity Extraction (Chunked to prevent 384-token truncation)
        entities = extract_stage_1_entities_chunked(dialogue_text)
        extracted_patients = entities.get("patients", [])
        clinical_terms = entities.get("clinical_terms", [])

        # Patient Context Persistence
        if extracted_patients:
            active_patients = extracted_patients

        effective_patients = extracted_patients if extracted_patients else active_patients

        # STEP 3: Stage 2 Cognitive Assessment
        llm_result = analyze_exchange_cognition(dialogue_text, clinical_terms)

        # Sanitize LLM output strings (e.g. "None" -> null)
        clean_analysis = sanitize_analysis(llm_result.get("analysis", {}))

        # Assemble full intake-compatible event payload
        event_payload = {
            "event_id": event_id,
            "timestamp_range": timestamp_range,
            "content_class": "ACADEMIC",
            "event_type": "concept_building",
            "primary_speaker": primary_speaker,
            "responders": responders,
            "case_entities": {
                "patients": effective_patients,
                "eponyms_and_medical_terms": clinical_terms
            },
            "summary": llm_result.get("summary", ""),
            "transcript_quote": dialogue_text,
            "analysis": clean_analysis
        }

        generated_events.append(event_payload)

    final_output = {
        "source_file": path.name,
        "audio_metadata": audio_meta,
        "total_events": len(generated_events),
        "events": generated_events
    }

    # Save to disk
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)

    print(f"\n[SUCCESS] Pipeline complete! Output saved to: {output_json_path}\n")
    return final_output


def run_pipeline(input_json_path: str = None, output_json_path: str = None) -> List[Dict[str, Any]]:
    """Runs the pipeline over all unprocessed transcripts (or a specific single transcript)."""

    if input_json_path:
        targets = [Path(input_json_path)]
    else:
        targets = get_unprocessed_deidentified_transcripts()
        if not targets:
            print("[INFO] All transcripts in 'data/deidentified_transcripts' have already been processed! Nothing to run.")
            return []
        print(f"[INFO] Found {len(targets)} unprocessed transcript(s). Starting batch execution...\n")

    results = []
    out_dir = PROJECT_ROOT / "data" / "event_transcripts"

    for idx, path in enumerate(targets, start=1):
        if not path.exists():
            print(f"[ERROR] Transcript file not found: {path}", file=sys.stderr)
            continue

        if output_json_path and len(targets) == 1:
            out_path = Path(output_json_path)
        else:
            out_path = out_dir / f"{path.stem}_events.json"

        print("=" * 70)
        print(f"[{idx}/{len(targets)}] PROCESSING TRANSCRIPT: {path.name}")
        print("=" * 70)

        res = process_single_transcript(path, out_path)
        results.append(res)

    print(f"[FINISHED] Processed {len(results)} transcript session(s).")
    return results


# =====================================================================
# CLI ENTRY POINT
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Master Event Generation Pipeline")
    parser.add_argument("input_json", nargs="?", help="Path to input transcript JSON (optional)", default=None)
    parser.add_argument("-o", "--output", help="Path to save output JSON (optional)", default=None)
    args = parser.parse_args()

    try:
        run_pipeline(args.input_json, args.output)
    except Exception as e:
        print(f"[ERROR] Pipeline execution failed: {e}", file=sys.stderr)
        sys.exit(1)