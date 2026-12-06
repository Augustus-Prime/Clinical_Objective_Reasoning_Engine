#!/usr/bin/env python3
"""
summarize_events.py
===================================================================================
Processes combined event data containing curriculum_mapping to create holistic
table-level progression scores per topic-dimension (topic_id + dimension),
LLM-synthesized misconception themes, visual charts, and readable text reports.

Input Defaults:
- If a session ID is passed (e.g. 16 or session_16): loads data/combined_events/session_16_combined.json
- If a file path is passed: loads that combined JSON directly
- If no argument is passed: auto-selects the latest session_*_combined.json in data/combined_events/
- Saves all outputs (.png, .json, .txt) to data/analytics/
===================================================================================
"""

import os
import re
import json
import sys
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple, Union
import matplotlib.pyplot as plt

try:
    from openai import AzureOpenAI
except ImportError:
    AzureOpenAI = None

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

# Project Root Directory Resolution
PROJECT_ROOT = Path(__file__).resolve().parent

# Load .env from project root (falls back to simple parser if python-dotenv isn't installed)
env_path = PROJECT_ROOT / ".env"
if load_dotenv is not None:
    load_dotenv(dotenv_path=env_path)
elif env_path.exists():
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

# Azure OpenAI Environment Configuration Defaults
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "https://core-testing-pilot.openai.azure.com/")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-6-sol")
AZURE_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")

# Two-Tier Eligibility Gate Thresholds
MIN_EVENTS_PER_TABLE = 1
MIN_QUALIFYING_TABLES_PER_TOPIC = 2

# Canonical 1-5 Progression Rubric Labels
SCORE_LABELS: Dict[int, str] = {
    1: "No Grasp / Persistent Failure",
    2: "Fragile / Major Gaps Unresolved",
    3: "Partial / Uneven Understanding",
    4: "Mastery Achieved After Struggle",
    5: "Immediate & Complete Mastery",
}

# Preset Root Error Type Badges (6 categories)
ALLOWED_ERROR_TYPES = (
    "Mechanistic Confusion",
    "Diagnostic Anchoring",
    "Terminology / Recall Mix-up",
    "Quantitative / Threshold Error",
    "Management / Treatment Gap",
    "Clinical Reasoning / Synthesis Gap",
)

# System Prompt for Per-Topic-Dimension Holistic Scoring
HOLISTIC_SYSTEM_PROMPT = """You are a medical education assessment analyst evaluating small-group classroom discussions.

Your task is to analyze one specific curriculum topic-dimension (e.g., Huntington disease — diagnosis) across multiple student tables. For each table, you will receive a chronological sequence of discussion events containing summaries and previously extracted key misconceptions.

You must produce two outputs in the required JSON schema:
1. A holistic progression score (strict integer 1 to 5) for EACH table individually, reflecting where that table ended up by the end of its discussion.
2. A resolution audit ("resolved" or "unresolved") for EVERY non-null `key_misconception` provided in the input.

---

### PART 1: TABLE-LEVEL 1–5 PROGRESSION RUBRIC

Grade each table independently based on its chronological trajectory and final state of understanding of the **core clinical takeaway** for this topic-dimension. Do NOT average early mistakes with late mastery; reward verified self-correction. For single-event tables, evaluate the accuracy of what was actually discussed rather than penalizing the table for brevity or topics not covered.

Distinguish between **core** misconceptions (errors that undermine the central mechanism, diagnostic logic, or clinical management of the target topic-dimension) and **secondary/peripheral** misconceptions (tangential details, adjacent differentials, legal/ethical nuances, investigational mechanisms, or incomplete edge cases). Do NOT automatically cap a table at 2 solely because a secondary or peripheral misconception went uncorrected.

- **1 — No Grasp / Persistent Failure**
  The table demonstrates little to no accurate understanding of the core concept at any point. Major foundational misconceptions dominate through the end of the discussion with no evidence of self-correction.

- **2 — Fragile / Major Gaps Unresolved**
  The table shows isolated factual recall or surface-level recognition, but the **central** mechanism, diagnostic logic, or clinical application of the topic-dimension remains broken, actively misleading, or unestablished by the end of the discussion. One or more core misconceptions remain unresolved.

- **3 — Partial / Uneven Understanding**
  The table demonstrates a functional grasp of the **primary** concept or clinical takeaway, even though understanding remains incomplete or uneven. Assign 3 when:
  (a) the core takeaway is sound, even if secondary, peripheral, or nuanced misconceptions remain unresolved, OR
  (b) the table reaches a correct clinical conclusion without fully or accurately explaining the underlying mechanism, OR
  (c) students show mixed or tentative reasoning while working through the concept, without leaving a central clinical error uncorrected.

- **4 — Mastery Achieved After Struggle**
  The table initially voices confusion or substantive misconceptions about the core concept, BUT explicitly corrects them—either later within the same event or in a subsequent chronological event at the same table. By the end of the discussion, the table demonstrates accurate, consolidated understanding of the core topic-dimension with no unresolved core errors (trivial slips or minor peripheral gaps do not block a 4).

- **5 — Immediate & Complete Mastery**
  The table demonstrates accurate, thorough understanding from the beginning and sustains it throughout. No substantive misconceptions occur (trivial verbal or ASR slips that do not reflect conceptual confusion, such as mispronouncing a drug name, do not penalize a 5), and all essential aspects of the topic-dimension discussed are handled accurately.

---

### PART 2: MISCONCEPTION RESOLUTION RULES

Evaluate ONLY the `key_misconception` entries explicitly provided in the input. Do NOT invent or extract new misconceptions from event summaries.

For every non-null `key_misconception`:
- Mark `"resolved"` IF the error is explicitly corrected at the **exact same table**—either:
  (a) later within the **same event** (when the event summary clearly indicates the group or a peer corrected the error during that exchange; cite that event's own `event_id` in `resolving_event_id`), OR
  (b) in a **later chronological event** at the same table that explicitly states, explains, or applies the correct concept in a way that directly corrects that specific misconception (cite that later event's `event_id` in `resolving_event_id`).
- Mark `"unresolved"` in ALL other cases—including when the error is repeated, left unchallenged, only vaguely brushed past, or when the table simply moves on without revisiting it. Silence or topic-switching ALWAYS defaults to `"unresolved"` with `resolving_event_id: null`.
- Never use an earlier event or an event from a different table to resolve a misconception.
- Ignore trivial verbal/ASR slips when deciding whether a misconception blocks a score of 4 or 5, but still include every non-null `key_misconception` from the input in your `misconceptions` output array so nothing is dropped.

---

### PART 3: OUTPUT DISCIPLINE

- Return one entry in `table_scores` for every table present in the input.
- Return one entry in `misconceptions` for every non-null `key_misconception` present in the input (1-to-1 match by `source_event_id`).
- Keep `rationale` and `summary` concise (1–2 sentences), concrete, and written for medical school faculty.
- Do not compute a cross-table average; downstream code will compute it deterministically."""

# Azure OpenAI Structured Output Schema (strict: true)
HOLISTIC_RESPONSE_FORMAT: Dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "topic_dimension_holistic_evaluation",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["table_scores", "misconceptions"],
            "properties": {
                "table_scores": {
                    "type": "array",
                    "description": "One holistic progression score per qualifying table in the input.",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["table_id", "score", "label", "rationale"],
                        "properties": {
                            "table_id": {
                                "type": "string",
                                "description": "Exact table_id from the input payload (e.g., 'Table 1').",
                            },
                            "score": {
                                "type": "integer",
                                "enum": [1, 2, 3, 4, 5],
                                "description": "Strict integer 1-5 holistic progression score.",
                            },
                            "label": {
                                "type": "string",
                                "enum": list(SCORE_LABELS.values()),
                                "description": "Rubric label matching the assigned integer score.",
                            },
                            "rationale": {
                                "type": "string",
                                "description": "1-2 sentence faculty-facing explanation of the table's progression and final state.",
                            },
                        },
                    },
                },
                "misconceptions": {
                    "type": "array",
                    "description": "Resolution audit for every non-null key_misconception in the input.",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "table_id",
                            "source_event_id",
                            "is_trivial_slip",
                            "status",
                            "resolving_event_id",
                            "summary",
                        ],
                        "properties": {
                            "table_id": {
                                "type": "string",
                                "description": "Exact table_id where the misconception occurred.",
                            },
                            "source_event_id": {
                                "type": "string",
                                "description": "Exact event_id containing the original key_misconception.",
                            },
                            "is_trivial_slip": {
                                "type": "boolean",
                                "description": "True if this is only a minor verbal/ASR slip rather than a conceptual misconception.",
                            },
                            "status": {
                                "type": "string",
                                "enum": ["resolved", "unresolved"],
                                "description": "Whether the same event or a later event at the same table explicitly corrected the misconception.",
                            },
                            "resolving_event_id": {
                                "type": ["string", "null"],
                                "description": "Exact event_id of the same or later same-table event that proved resolution, or null if unresolved.",
                            },
                            "summary": {
                                "type": "string",
                                "description": "Concise 1-sentence faculty-facing summary of the misconception and its outcome.",
                            },
                        },
                    },
                },
            },
        },
    },
}


def _natural_sort_key(text: str) -> List[Any]:
    """Natural sort key so session_2 sorts before session_16."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def derive_session_prefix(file_path: Path) -> str:
    """
    Derives output filename prefix from combined file path.
    Example: 'session_16_combined.json' -> 'session_16'
    """
    stem = file_path.stem
    if stem.endswith("_combined"):
        return stem[: -len("_combined")]
    if stem.endswith("_session_combined"):
        return stem[: -len("_session_combined")]
    match = re.match(r"^(session_\d+)", stem, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return stem


def extract_table_from_event_id(event_id: Any) -> str:
    """
    Extracts table label from event_id suffix (e.g., '001_1' -> 'Table 1', '018_4' -> 'Table 4').
    """
    if not event_id:
        return "Unknown Table"
    eid_str = str(event_id).strip()
    if "_" in eid_str:
        suffix = eid_str.rsplit("_", 1)[-1].strip()
        if suffix:
            return f"Table {suffix}"
    return "Unknown Table"


def table_sort_key(table_label: str) -> Tuple[int, Union[int, str]]:
    """
    Sorts 'Table 1', 'Table 2', ..., 'Table 10' numerically instead of lexicographically.
    """
    parts = table_label.split()
    if len(parts) == 2 and parts[1].isdigit():
        return (0, int(parts[1]))
    return (1, table_label)


def event_sort_key(event: Dict[str, Any]) -> Tuple[int, str]:
    """
    Chronological sort key based on the numeric prefix of event_id (e.g., '003_2' -> (3, '003_2')).
    """
    eid_str = str(event.get("event_id") or "").strip()
    prefix = eid_str.split("_", 1)[0] if "_" in eid_str else eid_str
    try:
        return (int(prefix), eid_str)
    except ValueError:
        return (10**9, eid_str)


def clean_misconception_text(event: Dict[str, Any]) -> Optional[str]:
    """
    Returns stripped key_misconception string if present and non-empty, else None.
    """
    km = event.get("analysis", {}).get("key_misconception")
    if km is not None and str(km).strip() != "":
        return str(km).strip()
    return None


def build_azure_client() -> Tuple[Optional[Any], str]:
    """
    Initializes a shared AzureOpenAI client if SDK and API key are available.
    Returns (client_or_none, status_reason).
    """
    if AzureOpenAI is None:
        return None, "skipped_missing_sdk"
    if not AZURE_OPENAI_API_KEY:
        return None, "skipped_missing_api_key"

    client = AzureOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_API_VERSION,
    )
    return client, "ready"


def score_topic_dimension_holistically(
    client: Any,
    composite_numeric_id: str,
    topic_id: str,
    dimension: str,
    qualifying_tables: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """
    Executes one structured Azure OpenAI call to score each qualifying table (1-5)
    for a single topic-dimension and audit misconception resolution, then applies
    deterministic Python guardrails.
    """
    # Build compact payload (no transcript_quote, no legacy understanding_score)
    payload_tables = []
    event_order_by_table: Dict[str, Dict[str, int]] = {}
    expected_misconceptions: Dict[str, Dict[str, str]] = {}

    for table_id in sorted(qualifying_tables.keys(), key=table_sort_key):
        sorted_events = sorted(qualifying_tables[table_id], key=event_sort_key)
        event_order_by_table[table_id] = {}
        compact_events = []

        for pos, ev in enumerate(sorted_events):
            eid = str(ev.get("event_id") or f"UNK_{pos}")
            event_order_by_table[table_id][eid] = pos
            km = clean_misconception_text(ev)

            if km is not None:
                expected_misconceptions[eid] = {
                    "table_id": table_id,
                    "source_event_id": eid,
                    "raw_misconception": km,
                }

            compact_events.append({
                "event_id": eid,
                "timestamp_range": ev.get("timestamp_range", ""),
                "summary": ev.get("summary", ""),
                "key_misconception": km,
            })

        payload_tables.append({
            "table_id": table_id,
            "events": compact_events,
        })

    user_payload = {
        "composite_numeric_id": composite_numeric_id,
        "topic_id": topic_id,
        "dimension": dimension,
        "tables": payload_tables,
    }

    try:
        response = client.chat.completions.create(
            model=AZURE_DEPLOYMENT_NAME,
            response_format=HOLISTIC_RESPONSE_FORMAT,
            messages=[
                {"role": "system", "content": HOLISTIC_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
        )
        raw_content = response.choices[0].message.content or "{}"
        parsed = json.loads(raw_content)
    except Exception as exc:
        print(f"  [WARN] Holistic scoring failed for {topic_id} ({dimension}): {exc}")
        return {
            "status": f"error: {exc}",
            "holistic_understanding_score": None,
            "table_scores": {},
            "misconceptions": [],
        }

    # --- Guardrail 1: Canonical score-to-label alignment & valid table filtering ---
    validated_table_scores: Dict[str, Dict[str, Any]] = {}
    numeric_scores: List[int] = []

    for entry in parsed.get("table_scores", []):
        table_id = str(entry.get("table_id", ""))
        if table_id not in qualifying_tables:
            continue

        raw_score = entry.get("score")
        if raw_score not in SCORE_LABELS:
            continue

        score_int = int(raw_score)
        numeric_scores.append(score_int)
        validated_table_scores[table_id] = {
            "score": score_int,
            "label": SCORE_LABELS[score_int],
            "event_count": len(qualifying_tables[table_id]),
            "rationale": str(entry.get("rationale", "")).strip(),
            "status": "scored",
        }

    holistic_mean = (
        round(sum(numeric_scores) / len(numeric_scores), 2)
        if numeric_scores
        else None
    )

    # --- Guardrail 2: Chronological & same-table misconception resolution audit ---
    validated_misconceptions: List[Dict[str, Any]] = []
    seen_source_ids = set()

    for m in parsed.get("misconceptions", []):
        source_eid = str(m.get("source_event_id", ""))
        if source_eid not in expected_misconceptions or source_eid in seen_source_ids:
            continue

        seen_source_ids.add(source_eid)
        expected_info = expected_misconceptions[source_eid]
        table_id = expected_info["table_id"]
        table_event_positions = event_order_by_table[table_id]

        status = str(m.get("status", "unresolved")).lower()
        resolving_eid = m.get("resolving_event_id")
        resolving_eid_str = str(resolving_eid) if resolving_eid is not None else None

        # Verify resolving_event_id exists at the SAME table and occurs in the SAME or a LATER event
        if status == "resolved":
            if (
                resolving_eid_str
                and resolving_eid_str in table_event_positions
                and table_event_positions[resolving_eid_str] >= table_event_positions[source_eid]
            ):
                final_status = "resolved"
                final_resolving_eid = resolving_eid_str
            else:
                final_status = "unresolved"
                final_resolving_eid = None
        else:
            final_status = "unresolved"
            final_resolving_eid = None

        validated_misconceptions.append({
            "table": table_id,
            "source_event_id": source_eid,
            "is_trivial_slip": bool(m.get("is_trivial_slip", False)),
            "status": final_status,
            "resolving_event_id": final_resolving_eid,
            "summary": str(m.get("summary", "")).strip() or expected_info["raw_misconception"],
            "raw_misconception": expected_info["raw_misconception"],
        })

    # Fallback: if the LLM omitted any expected key_misconception, preserve it as unresolved
    for source_eid, expected_info in expected_misconceptions.items():
        if source_eid not in seen_source_ids:
            validated_misconceptions.append({
                "table": expected_info["table_id"],
                "source_event_id": source_eid,
                "is_trivial_slip": False,
                "status": "unresolved",
                "resolving_event_id": None,
                "summary": expected_info["raw_misconception"],
                "raw_misconception": expected_info["raw_misconception"],
            })

    return {
        "status": "scored" if holistic_mean is not None else "error: no_valid_table_scores",
        "holistic_understanding_score": holistic_mean,
        "table_scores": validated_table_scores,
        "misconceptions": validated_misconceptions,
    }


def analyze_misconception_themes(
    client: Optional[Any],
    client_status: str,
    all_key_misconceptions: List[Dict[str, Any]],
    total_tables: int,
    max_themes: int = 5,
) -> Dict[str, Any]:
    """
    Clusters raw misconception statements (including UNMAPPED and single-event tables)
    into up to 5 recurring faculty-ready themes using Azure OpenAI, then deterministically
    hydrates counts, classroom breadth (tables affected), linked curriculum topics,
    and exact verbatim quotes. One-off misconceptions (< 2 supporting events) are excluded.
    """
    if len(all_key_misconceptions) < 2:
        return {
            "status": "insufficient_data",
            "themes": [],
        }

    if client is None:
        print(f"[WARN] Skipping misconception theme analysis ({client_status}).")
        return {
            "status": client_status,
            "themes": [],
        }

    evidence_by_id: Dict[str, Dict[str, Any]] = {}
    compact_payload: List[Dict[str, Any]] = []

    for idx, item in enumerate(all_key_misconceptions):
        eid = str(item.get("event_id") or f"M_{idx + 1}")
        evidence_by_id[eid] = item
        compact_payload.append({
            "event_id": eid,
            "table": item.get("table", "Unknown Table"),
            "topic_id": item.get("topic_id", "UNMAPPED"),
            "dimension": item.get("dimension", "UNMAPPED"),
            "misconception": item.get("key_misconception", ""),
        })

    allowed_badges_str = "\n".join(f'   - "{badge}"' for badge in ALLOWED_ERROR_TYPES)

    system_prompt = f"""You are a medical education curriculum analyst preparing a high-level misconception overview for a faculty instructor.
Analyze the provided student misconception statements and cluster recurring conceptual gaps into the top {max_themes} biggest themes.

Rules:
1. Ignore isolated one-off misconceptions that do not meaningfully cluster with at least one other event (every theme MUST have at least 2 supporting_event_ids).
2. Group misconceptions only when they share a genuine underlying conceptual error.
3. Reference the exact `event_id` strings from the input in `supporting_event_ids`.
4. Choose `root_error_type` strictly from this preset list:
{allowed_badges_str}
5. Keep `theme_title` short and scannable (4-8 words).
6. Keep `summary` to 1-2 crisp sentences explaining where students went wrong.

Return ONLY valid JSON matching this exact schema:
{{
  "themes": [
    {{
      "theme_title": "Short headline (4-8 words)",
      "root_error_type": "One of the 6 preset categories",
      "summary": "1-2 sentences describing the shared conceptual gap.",
      "supporting_event_ids": ["exact_event_id_1", "exact_event_id_2"]
    }}
  ]
}}"""

    try:
        response = client.chat.completions.create(
            model=AZURE_DEPLOYMENT_NAME,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(compact_payload, ensure_ascii=False)},
            ],
        )
        raw_content = response.choices[0].message.content or "{}"
        parsed = json.loads(raw_content)
    except Exception as exc:
        print(f"[WARN] Misconception theme analysis failed ({exc}); continuing without themes.")
        return {
            "status": f"error: {exc}",
            "themes": [],
        }

    hydrated_themes: List[Dict[str, Any]] = []

    for raw_theme in parsed.get("themes", []):
        seen_ids = set()
        supporting_evidence = []
        tables_set = set()
        linked_topics_set = set()

        for eid in raw_theme.get("supporting_event_ids", []):
            eid_str = str(eid)
            if eid_str in evidence_by_id and eid_str not in seen_ids:
                seen_ids.add(eid_str)
                rec = evidence_by_id[eid_str]

                supporting_evidence.append({
                    "event_id": rec.get("event_id"),
                    "table": rec.get("table", "Unknown Table"),
                    "key_misconception": rec.get("key_misconception"),
                })

                table_label = rec.get("table", "Unknown Table")
                if table_label != "Unknown Table":
                    tables_set.add(table_label)

                top_id = rec.get("topic_id", "UNMAPPED")
                dim = rec.get("dimension", "UNMAPPED")
                if top_id != "UNMAPPED":
                    linked_topics_set.add((top_id, dim))

        if len(supporting_evidence) < 2:
            continue

        error_type = raw_theme.get("root_error_type", "Mechanistic Confusion")
        if error_type not in ALLOWED_ERROR_TYPES:
            error_type = "Mechanistic Confusion"

        tables_sorted = sorted(tables_set, key=table_sort_key)
        linked_topics_sorted = [
            {"topic_id": t_id, "dimension": d}
            for t_id, d in sorted(linked_topics_set)
        ]

        spread_label = (
            f"{len(tables_sorted)} of {total_tables} tables"
            if tables_sorted and total_tables > 0
            else f"{len(supporting_evidence)} events"
        )

        hydrated_themes.append({
            "theme_title": raw_theme.get("theme_title", "Untitled Theme"),
            "root_error_type": error_type,
            "summary": raw_theme.get("summary", ""),
            "tables_affected_count": len(tables_sorted),
            "tables_affected": tables_sorted,
            "table_spread": spread_label,
            "event_count": len(supporting_evidence),
            "linked_curriculum_topics": linked_topics_sorted,
            "supporting_evidence": supporting_evidence,
        })

    hydrated_themes.sort(
        key=lambda t: (t["tables_affected_count"], t["event_count"]),
        reverse=True,
    )

    return {
        "status": "success",
        "themes": hydrated_themes[:max_themes],
    }


def save_holistic_score_chart(
    score_counts: Dict[int, int],
    output_image_path: Union[str, Path],
    session_id: Optional[Any] = None,
    session_name: Optional[str] = None,
) -> None:
    """
    Plots the distribution of table-topic holistic understanding scores (1-5).
    """
    scores_axis = [1, 2, 3, 4, 5]
    counts = [score_counts.get(s, 0) for s in scores_axis]
    tick_labels = [f"{s}\n({SCORE_LABELS[s].split(' / ')[0]})" for s in scores_axis]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(scores_axis, counts, color="#3498db", edgecolor="#2980b9", width=0.55)

    title = "Distribution of Holistic Table-Topic Understanding Scores (1–5)"
    if session_id is not None and session_name:
        title += f"\nSession {session_id}: {session_name}"
    elif session_id is not None:
        title += f"\nSession {session_id}"

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Holistic Understanding Score", fontsize=11)
    ax.set_ylabel("Count of Table-Topic Pairs", fontsize=11)
    ax.set_xticks(scores_axis)
    ax.set_xticklabels(tick_labels, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.7)

    # Ensure y-axis headroom for bar labels even when all counts are 0
    max_count = max(counts) if counts else 0
    ax.set_ylim(0, max(max_count * 1.15, 1))

    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{int(height)}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(output_image_path, dpi=300)
    plt.close()
    print(f"Bar graph saved to: '{output_image_path}'")


def process_rollups(
    input_json_data: Union[str, Path, dict],
    output_image_path: Union[str, Path] = "understanding_scores_distribution.png",
    output_json_path: Union[str, Path] = "rollup_summary.json",
    output_report_path: Union[str, Path] = "rollup_report.txt",
    run_holistic_scoring: bool = True,
    run_theme_analysis: bool = True,
):
    """
    Processes event data containing curriculum_mapping to create holistic table-level
    progression scores per topic-dimension, visual charts, LLM misconception theme
    synthesis, and a readable plain English text report.
    """
    # 1. Load Data with Graceful Error Handling
    source_path: Optional[Path] = None
    if isinstance(input_json_data, (str, Path)):
        source_path = Path(input_json_data)
        try:
            with open(source_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            print(f" Error: File '{input_json_data}' not found.")
            return None
        except json.JSONDecodeError as e:
            print(f" Error: File '{input_json_data}' is empty or contains invalid JSON ({e}).")
            return None
    else:
        data = input_json_data

    events = data.get("events", [])

    # Extract session-level metadata carried from combine_mapped_events.py
    session_id = data.get("session_id")
    if session_id is None and source_path is not None:
        m = re.search(r"session_(\d+)", source_path.stem, re.IGNORECASE)
        if m:
            session_id = int(m.group(1))
    session_name = data.get("session_name")
    session_date = data.get("date") or data.get("session_date")
    table_ids = data.get("table_ids")

    # Determine distinct tables present across the entire session
    session_tables = {
        extract_table_from_event_id(e.get("event_id"))
        for e in events
        if extract_table_from_event_id(e.get("event_id")) != "Unknown Table"
    }
    if isinstance(table_ids, list) and table_ids:
        total_tables = max(len(session_tables), len(table_ids))
    else:
        total_tables = len(session_tables)
        table_ids = sorted(
            [t.replace("Table ", "") for t in session_tables],
            key=_natural_sort_key,
        )

    # Ensure parent directory for output files exists
    for p in [output_image_path, output_json_path, output_report_path]:
        Path(p).parent.mkdir(parents=True, exist_ok=True)

    # Initialize shared Azure OpenAI client once
    azure_client, client_status = (
        build_azure_client()
        if (run_holistic_scoring or run_theme_analysis)
        else (None, "skipped_by_flag")
    )

    # ==========================================
    # (1) Group Events by Topic-Dimension (composite_numeric_id + topic_id + dimension)
    # ==========================================
    topic_groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)

    for event in events:
        cm = event.get("curriculum_mapping") or {}
        composite_id = cm.get("composite_numeric_id") or "UNMAPPED"
        topic_id = cm.get("topic_id") or "UNMAPPED"
        dimension = cm.get("dimension") or "UNMAPPED"

        topic_key = (composite_id, topic_id, dimension)
        topic_groups[topic_key].append(event)

    # ==========================================
    # (2) Two-Tier Eligibility Gate & Sequential Holistic Scoring
    # ==========================================
    master_topic_list: List[Dict[str, Any]] = []
    holistic_score_counts: Dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}

    # Count qualifying mapped topics upfront for progress logging
    mapped_keys = [k for k in sorted(topic_groups.keys()) if k[0] != "UNMAPPED"]
    qualifying_count_estimate = 0
    for k in mapped_keys:
        by_tbl = defaultdict(list)
        for ev in topic_groups[k]:
            t_lbl = extract_table_from_event_id(ev.get("event_id"))
            if t_lbl != "Unknown Table":
                by_tbl[t_lbl].append(ev)
        if sum(1 for evs in by_tbl.values() if len(evs) >= MIN_EVENTS_PER_TABLE) >= MIN_QUALIFYING_TABLES_PER_TOPIC:
            qualifying_count_estimate += 1

    if run_holistic_scoring and azure_client is not None:
        print(
            f"Running sequential holistic scoring for {qualifying_count_estimate} "
            f"qualifying topic-dimension(s) (of {len(mapped_keys)} mapped)..."
        )
    elif run_holistic_scoring and azure_client is None:
        print(f"[WARN] Skipping holistic scoring ({client_status}).")

    scored_idx = 0

    for (comp_id, top_id, dim) in sorted(topic_groups.keys()):
        topic_events = sorted(topic_groups[(comp_id, top_id, dim)], key=event_sort_key)
        distinct_event_ids = {e.get("event_id") for e in topic_events if e.get("event_id")}

        distinct_speakers = set()
        for e in topic_events:
            primary = e.get("primary_speaker")
            if primary:
                distinct_speakers.add(primary)
            for responder in e.get("responders", []):
                if responder:
                    distinct_speakers.add(responder)

        # Bucket events by table for the two-tier gate
        events_by_table: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for e in topic_events:
            t_label = extract_table_from_event_id(e.get("event_id"))
            if t_label != "Unknown Table":
                events_by_table[t_label].append(e)

        qualifying_tables = {
            t: evs
            for t, evs in events_by_table.items()
            if len(evs) >= MIN_EVENTS_PER_TABLE
        }
        skipped_tables = {
            t: evs
            for t, evs in events_by_table.items()
            if len(evs) < MIN_EVENTS_PER_TABLE
        }

        is_mapped = comp_id != "UNMAPPED"
        meets_gate = is_mapped and len(qualifying_tables) >= MIN_QUALIFYING_TABLES_PER_TOPIC

        holistic_score: Optional[float] = None
        scoring_status = "unmapped" if not is_mapped else "insufficient_coverage"
        table_scores_combined: Dict[str, Dict[str, Any]] = {}
        topic_misconceptions: List[Dict[str, Any]] = []

        if meets_gate:
            if not run_holistic_scoring:
                scoring_status = "skipped_by_flag"
            elif azure_client is None:
                scoring_status = client_status
            else:
                scored_idx += 1
                print(
                    f"  [{scored_idx}/{qualifying_count_estimate}] Scoring "
                    f"{top_id} — {dim} ({len(qualifying_tables)} tables, {len(topic_events)} events)..."
                )
                result = score_topic_dimension_holistically(
                    client=azure_client,
                    composite_numeric_id=comp_id,
                    topic_id=top_id,
                    dimension=dim,
                    qualifying_tables=qualifying_tables,
                )
                scoring_status = result["status"]
                holistic_score = result["holistic_understanding_score"]
                topic_misconceptions = result["misconceptions"]

                for t_id, t_info in result["table_scores"].items():
                    table_scores_combined[t_id] = t_info
                    holistic_score_counts[t_info["score"]] += 1

        # Record single-event tables clearly without including them in the mean
        for t_id in sorted(skipped_tables.keys(), key=table_sort_key):
            table_scores_combined[t_id] = {
                "score": None,
                "label": f"Skipped ({len(skipped_tables[t_id])} event)",
                "event_count": len(skipped_tables[t_id]),
                "rationale": None,
                "status": "skipped_single_event",
            }

        # Sort table_scores dictionary keys numerically by table
        table_scores_sorted = {
            t_id: table_scores_combined[t_id]
            for t_id in sorted(table_scores_combined.keys(), key=table_sort_key)
        }

        substantive_unresolved_count = sum(
            1
            for m in topic_misconceptions
            if m["status"] == "unresolved" and not m["is_trivial_slip"]
        )
        resolved_count = sum(1 for m in topic_misconceptions if m["status"] == "resolved")

        master_topic_list.append({
            "composite_numeric_id": comp_id,
            "topic_id": top_id,
            "dimension": dim,
            "holistic_understanding_score": holistic_score,
            "scoring_status": scoring_status,
            "qualifying_table_count": len(qualifying_tables),
            "distinct_events_count": len(distinct_event_ids),
            "distinct_speakers_count": len(distinct_speakers),
            "speakers_involved": sorted(list(distinct_speakers)),
            "substantive_unresolved_misconceptions_count": substantive_unresolved_count,
            "resolved_misconceptions_count": resolved_count,
            "table_scores": table_scores_sorted,
            "misconceptions": topic_misconceptions,
            "events": topic_events,
        })

    # Filter mapped topics for reporting
    mapped_topics = [t for t in master_topic_list if t["composite_numeric_id"] != "UNMAPPED"]
    scored_topics = [t for t in mapped_topics if t["holistic_understanding_score"] is not None]

    session_avg_holistic = (
        round(
            sum(t["holistic_understanding_score"] for t in scored_topics) / len(scored_topics),
            2,
        )
        if scored_topics
        else None
    )

    # ==========================================
    # (3) Bar Graph: Holistic Table-Topic Score Distribution (1-5)
    # ==========================================
    save_holistic_score_chart(
        holistic_score_counts,
        output_image_path,
        session_id=session_id,
        session_name=session_name,
    )

    # ==========================================
    # (4) Lowest 5 Topic-Dimensions (Holistic Score + Tie-Breakers)
    # ==========================================
    # Tie-breaker order:
    #   1. Lowest holistic_understanding_score
    #   2. Most substantive unresolved misconceptions (trivial slips ignored)
    #   3. Most qualifying tables
    #   4. Most distinct events
    sorted_scored_topics = sorted(
        scored_topics,
        key=lambda x: (
            x["holistic_understanding_score"],
            -x["substantive_unresolved_misconceptions_count"],
            -x["qualifying_table_count"],
            -x["distinct_events_count"],
        ),
    )

    lowest_5_topics = []
    for topic in sorted_scored_topics[:5]:
        lowest_5_topics.append({
            "composite_numeric_id": topic["composite_numeric_id"],
            "topic_id": topic["topic_id"],
            "dimension": topic["dimension"],
            "holistic_understanding_score": topic["holistic_understanding_score"],
            "qualifying_table_count": topic["qualifying_table_count"],
            "distinct_events_count": topic["distinct_events_count"],
            "substantive_unresolved_misconceptions_count": topic["substantive_unresolved_misconceptions_count"],
            "resolved_misconceptions_count": topic["resolved_misconceptions_count"],
            "table_scores": topic["table_scores"],
            "misconceptions": topic["misconceptions"],
            "events": topic["events"],
        })

    # ==========================================
    # (5) Misconceptions - Mapped Topics with non-null key_misconception events
    # ==========================================
    topics_with_misconceptions = []

    for topic in mapped_topics:
        misconception_events = [
            e for e in topic["events"] if clean_misconception_text(e) is not None
        ]

        if misconception_events:
            topics_with_misconceptions.append({
                "composite_numeric_id": topic["composite_numeric_id"],
                "topic_id": topic["topic_id"],
                "dimension": topic["dimension"],
                "misconception_events_count": len(misconception_events),
                "events_with_misconceptions": misconception_events,
            })

    top_5_misconception_topics = sorted(
        topics_with_misconceptions,
        key=lambda x: x["misconception_events_count"],
        reverse=True,
    )[:5]

    # ==========================================
    # (6) All Key Misconceptions (incl. UNMAPPED & single-event tables)
    # ==========================================
    all_key_misconceptions = []

    for event in events:
        km = clean_misconception_text(event)
        if km is not None:
            cm = event.get("curriculum_mapping") or {}
            eid = event.get("event_id")
            all_key_misconceptions.append({
                "event_id": eid,
                "table": extract_table_from_event_id(eid),
                "composite_numeric_id": cm.get("composite_numeric_id") or "UNMAPPED",
                "topic_id": cm.get("topic_id") or "UNMAPPED",
                "dimension": cm.get("dimension") or "UNMAPPED",
                "key_misconception": km,
            })

    # ==========================================
    # (6B) Session-Wide Misconception Theme Analysis (Azure OpenAI)
    # ==========================================
    if run_theme_analysis:
        print("Running misconception theme analysis via Azure OpenAI...")
        misconception_analysis = analyze_misconception_themes(
            client=azure_client,
            client_status=client_status,
            all_key_misconceptions=all_key_misconceptions,
            total_tables=total_tables,
            max_themes=5,
        )
    else:
        misconception_analysis = {
            "status": "skipped_by_flag",
            "themes": [],
        }

    # Final summary container (JSON)
    final_summary = {
        "summary_metadata": {
            "session_id": session_id,
            "session_name": session_name,
            "date": session_date,
            "table_ids": table_ids,
            "total_events_processed": len(events),
            "total_tables_identified": total_tables,
            "total_topics_identified": len(master_topic_list),
            "total_mapped_topics": len(mapped_topics),
            "total_scored_topics": len(scored_topics),
            "total_unscored_mapped_topics": len(mapped_topics) - len(scored_topics),
            "total_scored_table_topic_pairs": sum(holistic_score_counts.values()),
            "total_misconceptions_found": len(all_key_misconceptions),
            "session_average_holistic_score": session_avg_holistic,
            "holistic_score_distribution": {str(k): v for k, v in holistic_score_counts.items()},
            "eligibility_gate": {
                "min_events_per_table": MIN_EVENTS_PER_TABLE,
                "min_qualifying_tables_per_topic": MIN_QUALIFYING_TABLES_PER_TOPIC,
            },
        },
        "misconception_analysis": misconception_analysis,
        "master_topic_list": mapped_topics,  # Excludes UNMAPPED
        "lowest_5_understanding_score_topics": lowest_5_topics,
        "top_5_misconception_topics": top_5_misconception_topics,
        "topics_with_misconceptions": topics_with_misconceptions,
        "all_key_misconceptions_list": all_key_misconceptions,
    }

    # Save summary JSON
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2, ensure_ascii=False)

    print(f"Summary JSON saved to: '{output_json_path}'")

    # ==========================================
    # (7) Plain English Text Report Generation
    # ==========================================
    report_lines = []
    report_lines.append("=" * 68)
    report_lines.append("        CURRICULUM ROLLUP & HOLISTIC PROGRESSION REPORT")
    report_lines.append("=" * 68)
    report_lines.append("")

    # 1. Executive Summary
    avg_holistic_str = f"{session_avg_holistic} / 5.0" if session_avg_holistic is not None else "N/A"
    session_id_str = str(session_id) if session_id is not None else "N/A"
    session_name_str = str(session_name) if session_name else "N/A"
    session_date_str = str(session_date) if session_date else "N/A"
    table_ids_str = ", ".join(str(t) for t in table_ids) if table_ids else "N/A"

    report_lines.append("1. EXECUTIVE SUMMARY")
    report_lines.append("--------------------")
    report_lines.append(f"• Session ID                  : {session_id_str}")
    report_lines.append(f"• Session Name                : {session_name_str}")
    report_lines.append(f"• Session Date                : {session_date_str}")
    report_lines.append(f"• Total Events Processed      : {len(events)}")
    report_lines.append(f"• Tables Identified           : {total_tables} (IDs: {table_ids_str})")
    report_lines.append(f"• Mapped Topic-Dimensions     : {len(mapped_topics)} ({len(scored_topics)} scored, {len(mapped_topics) - len(scored_topics)} insufficient coverage)")
    report_lines.append(f"• Scored Table-Topic Pairs    : {sum(holistic_score_counts.values())}")
    report_lines.append(f"• Session Avg Holistic Score  : {avg_holistic_str}")
    report_lines.append(f"• Total Misconceptions Found  : {len(all_key_misconceptions)}")
    report_lines.append("")

    # 2. Top Misconception Themes
    report_lines.append("2. TOP MISCONCEPTION THEMES (RANKED BY CLASSROOM BREADTH & VOLUME)")
    report_lines.append("------------------------------------------------------------------")
    themes = misconception_analysis.get("themes", [])
    if themes:
        for idx, theme in enumerate(themes, 1):
            report_lines.append(f"{idx}. {theme['theme_title']}  [{theme['root_error_type']}]")
            report_lines.append(f"   - Spread  : {theme['table_spread']} ({theme['event_count']} events)")
            report_lines.append(f"   - Summary : {theme['summary']}")
            if theme["linked_curriculum_topics"]:
                topics_fmt = ", ".join(
                    f"{t['topic_id']} ({t['dimension']})" for t in theme["linked_curriculum_topics"]
                )
                report_lines.append(f"   - Topics  : {topics_fmt}")
            else:
                report_lines.append("   - Topics  : Unmapped / General Discussion")
            report_lines.append("   - Supporting Quotes:")
            for ev in theme["supporting_evidence"]:
                report_lines.append(f"     * [{ev['event_id']}] \"{ev['key_misconception']}\"")
            report_lines.append("")
    else:
        report_lines.append(f"No recurring misconception themes generated (status: {misconception_analysis.get('status')}).\n")

    # 3. Holistic Score Distribution
    report_lines.append("3. HOLISTIC TABLE-TOPIC SCORE DISTRIBUTION (1–5)")
    report_lines.append("------------------------------------------------")
    total_pairs = sum(holistic_score_counts.values())
    if total_pairs > 0:
        for score in [1, 2, 3, 4, 5]:
            report_lines.append(
                f"• Score {score} ({SCORE_LABELS[score]}): {holistic_score_counts[score]} table-topic pair(s)"
            )
    else:
        report_lines.append("• No table-topic holistic scores recorded.")
    report_lines.append("")

    # 4. Lowest 5 Topic-Dimensions
    report_lines.append("4. TOP 5 TOPIC-DIMENSIONS WITH LOWEST HOLISTIC SCORES")
    report_lines.append("-----------------------------------------------------")
    if lowest_5_topics:
        for idx, topic in enumerate(lowest_5_topics, 1):
            report_lines.append(f"{idx}. Topic: {topic['topic_id']} — {topic['dimension']}")
            report_lines.append(f"   - Composite ID   : {topic['composite_numeric_id']}")
            report_lines.append(
                f"   - Holistic Score : {topic['holistic_understanding_score']} / 5.0 "
                f"({topic['qualifying_table_count']} qualifying tables, {topic['distinct_events_count']} events)"
            )
            report_lines.append(
                f"   - Misconceptions : {topic['substantive_unresolved_misconceptions_count']} substantive unresolved, "
                f"{topic['resolved_misconceptions_count']} resolved"
            )
            report_lines.append("   - Table Breakdown:")
            for t_id, t_info in topic["table_scores"].items():
                if t_info["score"] is not None:
                    report_lines.append(
                        f"     * {t_id}: {t_info['score']} — {t_info['label']} ({t_info['event_count']} events)"
                    )
                    if t_info.get("rationale"):
                        report_lines.append(f"       Rationale: {t_info['rationale']}")
                else:
                    report_lines.append(f"     * {t_id}: {t_info['label']}")

            if topic["misconceptions"]:
                report_lines.append("   - Misconception Resolution Audit:")
                for m in topic["misconceptions"]:
                    slip_tag = " [Trivial Slip]" if m["is_trivial_slip"] else ""
                    if m["status"] == "resolved":
                        status_tag = f"RESOLVED at {m['resolving_event_id']}"
                    else:
                        status_tag = "UNRESOLVED"
                    report_lines.append(
                        f"     * [{m['table']} | {m['source_event_id']}] ({status_tag}{slip_tag}): {m['summary']}"
                    )
            report_lines.append("")
    else:
        report_lines.append("No topic-dimensions met the eligibility gate for holistic scoring.\n")

    # 5. Topics with Misconceptions
    report_lines.append("5. TOPICS WITH MISCONCEPTIONS")
    report_lines.append("-----------------------------")
    if topics_with_misconceptions:
        for t in topics_with_misconceptions:
            report_lines.append(f"• Topic: {t['topic_id']} (ID: {t['composite_numeric_id']} | Dim: {t['dimension']})")
            report_lines.append(f"  - Misconception Events Count: {t['misconception_events_count']}")
        report_lines.append("")
    else:
        report_lines.append("No misconceptions recorded across mapped topics.\n")

    # 6. All Key Misconceptions
    report_lines.append("6. DETAILED LIST OF ALL KEY MISCONCEPTIONS")
    report_lines.append("-------------------------------------------")
    if all_key_misconceptions:
        for item in all_key_misconceptions:
            report_lines.append(f"• Event ID: {item['event_id']} ({item['table']})")
            report_lines.append(f"  Topic: {item['topic_id']} (ID: {item['composite_numeric_id']} | Dim: {item['dimension']})")
            report_lines.append(f"  Misconception: \"{item['key_misconception']}\"")
            report_lines.append("")
    else:
        report_lines.append("None identified.\n")

    # 7. Master Topic List Summary
    report_lines.append("7. MASTER TOPIC-DIMENSION SUMMARY LIST")
    report_lines.append("--------------------------------------")
    if mapped_topics:
        for topic in mapped_topics:
            if topic["holistic_understanding_score"] is not None:
                score_str = f"{topic['holistic_understanding_score']} / 5.0 ({topic['qualifying_table_count']} qualifying tables)"
            else:
                score_str = f"Not scored ({topic['scoring_status']})"
            speakers_str = ", ".join(topic["speakers_involved"]) if topic["speakers_involved"] else "None listed"
            report_lines.append(f"• Topic: {topic['topic_id']} — {topic['dimension']}")
            report_lines.append(f"  - Composite ID    : {topic['composite_numeric_id']}")
            report_lines.append(f"  - Holistic Score  : {score_str}")
            report_lines.append(f"  - Distinct Events : {topic['distinct_events_count']}")
            report_lines.append(f"  - Speakers ({topic['distinct_speakers_count']})   : {speakers_str}")
            report_lines.append("")
    else:
        report_lines.append("No mapped curriculum topics identified.\n")

    # Save Report File
    with open(output_report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"Plain English report saved to: '{output_report_path}'")

    return final_summary


# =====================================================================
# CLI ENTRY POINT (Pipeline-Integrated Input Resolution)
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Curriculum Rollup & Holistic Analytics Pipeline")
    parser.add_argument(
        "target",
        nargs="?",
        help="Session ID (e.g., 16 or session_16) or direct path to combined JSON file",
        default=None,
    )
    parser.add_argument(
        "--skip-holistic",
        action="store_true",
        help="Skip Azure OpenAI per-topic holistic progression scoring",
    )
    parser.add_argument(
        "--skip-themes",
        action="store_true",
        help="Skip Azure OpenAI misconception theme synthesis (useful for offline runs)",
    )
    args = parser.parse_args()

    combined_dir = PROJECT_ROOT / "data" / "combined_events"
    analytics_dir = PROJECT_ROOT / "data" / "analytics"

    if args.target:
        target_path = Path(args.target)
        if target_path.exists():
            input_file = target_path
            session_prefix = derive_session_prefix(input_file)
        else:
            clean_id = re.sub(r"^session[_-]?", "", args.target.strip("'\"# "), flags=re.IGNORECASE)
            session_prefix = f"session_{clean_id}"
            input_file = combined_dir / f"{session_prefix}_combined.json"
    else:
        if not combined_dir.exists():
            print(f"ERROR: Combined events directory '{combined_dir}' does not exist.")
            sys.exit(1)

        combined_files = sorted(
            combined_dir.glob("session_*_combined.json"),
            key=lambda p: _natural_sort_key(p.name),
        )
        if not combined_files:
            print(f"ERROR: No session combined JSON files found in '{combined_dir}'.")
            sys.exit(1)

        input_file = combined_files[-1]
        session_prefix = derive_session_prefix(input_file)
        print(f"[INFO] Auto-selected latest combined session file: '{input_file.name}'")

    if not input_file.exists():
        print(f"ERROR: Input combined file '{input_file}' not found.")
        sys.exit(1)

    out_img = analytics_dir / f"{session_prefix}_understanding_scores.png"
    out_json = analytics_dir / f"{session_prefix}_summary.json"
    out_report = analytics_dir / f"{session_prefix}_report.txt"

    print(f"Processing session analytics for: '{input_file.name}'...\n")
    process_rollups(
        input_json_data=input_file,
        output_image_path=out_img,
        output_json_path=out_json,
        output_report_path=out_report,
        run_holistic_scoring=not args.skip_holistic,
        run_theme_analysis=not args.skip_themes,
    )