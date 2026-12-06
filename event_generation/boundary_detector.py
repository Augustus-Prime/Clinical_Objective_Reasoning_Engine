#!/usr/bin/env python3
"""
Boundary Detector Module
Location: event_generation/boundary_detector.py

Groups raw transcript segments into dialogue exchange events using Azure OpenAI (gpt-6-sol).
Removes word-count caps and classifies events as 'ACADEMIC' vs 'NOISE'.
"""

import os
import re
import json
import sys
from pathlib import Path
from typing import Dict, List, Any
from dotenv import load_dotenv
from openai import AzureOpenAI

# Load environment variables from .env
load_dotenv()

# Azure OpenAI Configuration
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "https://core-testing-pilot.openai.azure.com/")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-6-sol")
AZURE_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")

BOUNDARY_PROMPT_TEMPLATE = """You are an expert discourse analyzer for medical education discussions.

Analyze the following timestamped dialogue segments (indexed from 0 to {max_index}) and divide them into logical conversation events.

CRITICAL INSTRUCTIONS:
1. BOUNDARY SEPARATION: Group segments based strictly on natural shifts in clinical topic, reasoning transition, or conversational intent. DO NOT enforce artificial word counts or length limits; allow events to span as many or as few turns as necessary to capture complete thoughts.
2. CLASSIFICATION: Classify every event as either:
   - "ACADEMIC": Discussion involving medical concepts, clinical reasoning, lab analysis, differential diagnosis, patient care, or active educational dialogue.
   - "NOISE": Administrative overhead, technical/AV setup, social small talk, waiting/silence, or off-topic non-educational banter.
3. COVERAGE: Every single input index from 0 to {max_index} MUST be assigned to an event block without gaps or overlaps.

[TRANSCRIPT SEGMENTS]
{transcript_text}

Output a SINGLE RAW JSON object in this exact schema:
{{
  "events": [
    {{
      "start_segment_index": 0,
      "end_segment_index": 14,
      "topic": "<1 sentence topic summary>",
      "classification": "<'ACADEMIC' or 'NOISE'>",
      "rationale": "<Brief reasoning for classification and boundary choice>"
    }}
  ]
}}
"""

def parse_json_safely(raw_response: str) -> Dict[str, Any]:
    """Extracts valid JSON from raw LLM output even if wrapped in markdown formatting."""
    try:
        return json.loads(raw_response)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", raw_response, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    raise json.JSONDecodeError("Could not extract valid JSON from response", raw_response, 0)


def group_transcript_into_exchanges(
    segments: List[Dict[str, Any]], 
    deployment_name: str = AZURE_DEPLOYMENT_NAME,
    *args, **kwargs
) -> List[Dict[str, Any]]:
    """
    Groups raw transcript segments into cohesive dialogue exchanges using Azure OpenAI.
    Accepts *args and **kwargs for backward-compatibility with legacy parameters.
    """
    if not segments:
        return []

    if not AZURE_OPENAI_API_KEY:
        print("[ERROR] AZURE_OPENAI_API_KEY environment variable is not set.", file=sys.stderr)
        return _fallback_grouping(segments, "Missing AZURE_OPENAI_API_KEY")

    # Format segments with index references
    formatted_lines = []
    for idx, seg in enumerate(segments):
        text = seg.get("text", "").strip()
        speaker = seg.get("speaker", "UNKNOWN")
        start = seg.get("start", 0.0)
        end = seg.get("end", 0.0)
        formatted_lines.append(f"[{idx}] ({start:.1f}s - {end:.1f}s) {speaker}: \"{text}\"")

    transcript_text = "\n".join(formatted_lines)
    max_idx = len(segments) - 1

    prompt = BOUNDARY_PROMPT_TEMPLATE.format(
        max_index=max_idx,
        transcript_text=transcript_text
    )

    client = AzureOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_API_VERSION,
    )

    try:
        response = client.chat.completions.create(
            model=deployment_name,
            messages=[
                {"role": "system", "content": "You are a precise dialogue boundary detector and content classifier for clinical education transcripts."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"}
        )

        raw_response = response.choices[0].message.content or "{}"
        parsed_data = parse_json_safely(raw_response)
        events_data = parsed_data.get("events", [])

        if not events_data:
            print("[WARNING] LLM returned empty events list. Triggering fallback.", file=sys.stderr)
            return _fallback_grouping(segments, "Empty LLM event list")

        return _build_exchanges_from_boundaries(segments, events_data)

    except Exception as e:
        print(f"[ERROR] Azure OpenAI Boundary Detection failed: {e}", file=sys.stderr)
        return _fallback_grouping(segments, str(e))


def _build_exchanges_from_boundaries(
    segments: List[Dict[str, Any]], 
    events_data: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Converts LLM boundary predictions into formatted exchange payloads."""
    exchanges = []
    total_segments = len(segments)

    for exchange_idx, ev in enumerate(events_data, start=1):
        try:
            start_idx = int(ev.get("start_segment_index", 0))
            end_idx = int(ev.get("end_segment_index", total_segments - 1))
        except (ValueError, TypeError):
            continue

        # Clamp index boundaries
        start_idx = max(0, min(start_idx, total_segments - 1))
        end_idx = max(start_idx, min(end_idx, total_segments - 1))

        sub_segments = segments[start_idx : end_idx + 1]
        if not sub_segments:
            continue

        classification = str(ev.get("classification", "ACADEMIC")).strip().upper()
        if classification not in ("ACADEMIC", "NOISE"):
            classification = "ACADEMIC"

        topic = ev.get("topic", "Dialogue Exchange")

        exchanges.append(_build_exchange_payload(
            exchange_id=exchange_idx,
            segments=sub_segments,
            classification=classification,
            topic=topic
        ))

    return exchanges if exchanges else _fallback_grouping(segments, "Boundary construction failed")


def _build_exchange_payload(
    exchange_id: int, 
    segments: List[Dict[str, Any]], 
    classification: str = "ACADEMIC",
    topic: str = ""
) -> Dict[str, Any]:
    """Formats a cluster of segments into a single exchange block."""
    raw_dialogue_lines = [f"{s.get('speaker', 'UNKNOWN')}: \"{s.get('text', '').strip()}\"" for s in segments]
    combined_dialogue = "\n".join(raw_dialogue_lines)
    
    unique_speakers = list(dict.fromkeys([s.get("speaker", "UNKNOWN") for s in segments]))
    start_time = segments[0].get("start", 0.0)
    end_time = segments[-1].get("end", 0.0)
    
    return {
        "exchange_id": f"EXCHANGE_{exchange_id:03d}",
        "time_window": {"start": start_time, "end": end_time},
        "primary_speaker": unique_speakers[0] if unique_speakers else "UNKNOWN",
        "all_participants": unique_speakers,
        "raw_turn_count": len(segments),
        "classification": classification,  # "ACADEMIC" or "NOISE"
        "topic": topic,
        "dialogue_block": combined_dialogue
    }


def _fallback_grouping(segments: List[Dict[str, Any]], reason: str) -> List[Dict[str, Any]]:
    """Fallback mechanism in case API call or parsing fails."""
    print(f"[WARN] Using fallback single-exchange boundary due to: {reason}", file=sys.stderr)
    return [_build_exchange_payload(
        exchange_id=1,
        segments=segments,
        classification="ACADEMIC",
        topic="Full Session Dialogue (Fallback)"
    )]


# =====================================================================
# CLI EXECUTION ENTRY POINT
# =====================================================================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("[ERROR] Please provide a transcript JSON file path.")
        print("Usage: python event_generation/boundary_detector.py <path_to_transcript.json>")
        sys.exit(1)
        
    file_path = Path(sys.argv[1])
    if not file_path.exists():
        print(f"[ERROR] File '{file_path}' not found.")
        sys.exit(1)
        
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    raw_segments = data.get("segments", [])
    print(f"\n[INFO] Ingesting {len(raw_segments)} raw segments from '{file_path.name}'...")
    
    exchanges = group_transcript_into_exchanges(raw_segments)
    
    print("\n" + "="*60)
    print(f"GPT-6-SOL BOUNDARY DETECTOR: {len(exchanges)} EXCHANGES CREATED")
    print("="*60 + "\n")
    
    academic_count = sum(1 for e in exchanges if e.get("classification") == "ACADEMIC")
    noise_count = sum(1 for e in exchanges if e.get("classification") == "NOISE")
    print(f"📊 Summary: {academic_count} ACADEMIC events | {noise_count} NOISE events\n")

    for ex in exchanges:
        flag_icon = "🟢 [ACADEMIC]" if ex.get("classification") == "ACADEMIC" else "🔴 [NOISE]"
        print(f"📍 {ex['exchange_id']} {flag_icon} - Topic: {ex.get('topic')}")
        print(f"   Turns: {ex['raw_turn_count']} | Participants: {ex['all_participants']}")
        print(f"   Time Window: {ex['time_window']['start']}s - {ex['time_window']['end']}s")
        print("   Dialogue Block:")
        lines = ex['dialogue_block'].split("\n")
        display_lines = lines[:3] + [f"     ... ({len(lines)-3} more turns)"] if len(lines) > 4 else lines
        for line in display_lines:
            print(f"     {line}")
        print("-" * 60)