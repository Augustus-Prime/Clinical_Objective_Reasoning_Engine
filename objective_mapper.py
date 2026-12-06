#!/usr/bin/env python3
"""
objective_mapper.py
===================================================================================
Map structured medical-classroom conversational "events" to a canonical USMLE
curriculum CSV using ONE Azure OpenAI LLM classification per event, then append a
"curriculum_mapping" block to each event while preserving everything else exactly.

Batch Behavior:
  When run without explicit arguments, it loops through ALL unmapped files in
  `data/event_transcripts/` sequentially and writes outputs to `data/mapped_events/`.
===================================================================================
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

# Load environment variables from .env file into os.environ
load_dotenv()

# Project Root Directory Resolution
PROJECT_ROOT = Path(__file__).resolve().parent

# --------------------------------------------------------------------------- #
# Guarded dependency imports
# --------------------------------------------------------------------------- #
try:
    from openai import AzureOpenAI  # REQUIRED: Azure OpenAI LLM classifier
except ImportError:  # pragma: no cover
    sys.stderr.write(
        "FATAL: the 'openai' package is required. Install it with:\n"
        "    pip install openai python-dotenv\n"
    )
    sys.exit(2)

try:
    from rapidfuzz import fuzz, process  # OPTIONAL: better prefilter + reconciliation
    _HAVE_RAPIDFUZZ = True
except ImportError:  # degrade to substring-only, do not crash
    _HAVE_RAPIDFUZZ = False
    sys.stderr.write(
        "WARNING: 'rapidfuzz' not installed -- falling back to substring-only "
        "candidate gathering and exact-only topic reconciliation.\n"
        "         For better recall install it with:  pip install rapidfuzz\n"
    )

# Azure OpenAI Environment Configuration Defaults
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "https://core-testing-pilot.openai.azure.com/")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-6-sol")
AZURE_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #

def log(msg: str) -> None:
    """All human-facing progress goes to stderr; stdout/output file stays clean."""
    sys.stderr.write(msg + "\n")


def normalize(text: Any) -> str:
    """Canonical form for matching/hashing: casefold + collapse internal whitespace."""
    return re.sub(r"\s+", " ", str(text or "").casefold()).strip()


def _natural_sort_key(path: Path) -> List[Any]:
    """Natural sort key so session_2 processes before session_16."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def _mapped_output_path(input_path: Path, out_dir: Path) -> Path:
    """
    Converts e.g. session_16_table_4_full_session_deidentified_events.json
    -> data/mapped_events/session_16_table_4_full_session_deidentified_mapped.json
    """
    stem_clean = input_path.stem.removesuffix("_events")
    return out_dir / f"{stem_clean}_mapped.json"


def atomic_write_text(path: str, text: str) -> None:
    """Write text atomically so a crash never leaves a truncated file."""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# --------------------------------------------------------------------------- #
# Registry (CSV) loading, validation, and indexing
# --------------------------------------------------------------------------- #

COLUMN_ALIASES: Dict[str, List[str]] = {
    "composite_numeric_id": ["composite_numeric_id"],
    "subject": ["subject"],
    "topic_id": ["topic_id"],
    "topic_name": ["topic_name", "topic"],
    "dimension": ["dimension"],
}

SELFTEST_TOPICS = [
    "acute_coronary_syndrome",
    "acute_myocardial_infarction",
    "congestive_heart_failure",
]

NONE_SENTINEL = "none"


class Registry:
    """In-memory index over the taxonomy CSV. Loaded ONCE."""

    def __init__(self) -> None:
        self.topic_index: Dict[str, Dict[str, Dict[str, str]]] = {}
        self.subject_of: Dict[str, str] = {}
        self.name_of: Dict[str, str] = {}
        self.name_to_id: Dict[str, str] = {}
        self.valid_topic_ids: List[str] = []
        self.valid_dimensions: set = set()

    @classmethod
    def load(cls, path: str) -> "Registry":
        try:
            fh = open(path, newline="", encoding="utf-8-sig")
        except OSError as exc:
            log(f"FATAL: cannot read registry '{path}': {exc}")
            sys.exit(2)

        with fh:
            reader = csv.reader(fh)
            try:
                header = next(reader)
            except StopIteration:
                log(f"FATAL: registry '{path}' has no header row.")
                sys.exit(2)

            header = [h.strip() for h in header]
            lower_to_actual = {h.casefold(): h for h in header}

            resolved: Dict[str, str] = {}
            missing: List[str] = []
            for logical, candidates in COLUMN_ALIASES.items():
                match = next((lower_to_actual[c.casefold()] for c in candidates
                              if c.casefold() in lower_to_actual), None)
                if match is None:
                    missing.append(f"{logical} (accepted: {', '.join(candidates)})")
                else:
                    resolved[logical] = match
            if missing:
                log("FATAL: registry is missing required column(s):\n  - "
                    + "\n  - ".join(missing)
                    + f"\n  Found columns: {header}")
                sys.exit(2)

            col_idx = {logical: header.index(actual) for logical, actual in resolved.items()}

            reg = cls()
            data_rows = 0
            for raw in reader:
                if not raw or all(str(c).strip() == "" for c in raw):
                    continue
                data_rows += 1

                def cell(logical: str) -> str:
                    i = col_idx[logical]
                    return str(raw[i]).strip() if i < len(raw) else ""

                topic_id = cell("topic_id")
                dimension = cell("dimension")
                if not topic_id or not dimension:
                    continue

                row = {
                    "composite_numeric_id": cell("composite_numeric_id"),
                    "subject": cell("subject"),
                    "topic_id": topic_id,
                    "topic_name": cell("topic_name"),
                    "dimension": dimension,
                }

                dim_map = reg.topic_index.setdefault(topic_id, {})
                if dimension in dim_map:
                    log(f"WARNING: duplicate (topic_id, dimension)=({topic_id}, {dimension}); keeping first.")
                    continue
                dim_map[dimension] = row
                reg.subject_of.setdefault(topic_id, row["subject"])
                reg.name_of.setdefault(topic_id, row["topic_name"])
                reg.valid_dimensions.add(dimension)

        if data_rows == 0:
            log(f"FATAL: registry '{path}' has zero data rows.")
            sys.exit(2)

        for tid, name in reg.name_of.items():
            reg.name_to_id.setdefault(normalize(name), tid)
        reg.valid_topic_ids = sorted(reg.topic_index.keys())

        log(f"Loaded registry: {len(reg.valid_topic_ids)} topics, {data_rows} rows.")
        return reg

    def completeness_precheck(self) -> None:
        for tid in SELFTEST_TOPICS:
            if "diagnosis" not in self.topic_index.get(tid, {}):
                log(f"WARNING: registry INCOMPLETE -- expected topic '{tid}' with 'diagnosis' dimension is missing.")


# --------------------------------------------------------------------------- #
# Candidate prefilter
# --------------------------------------------------------------------------- #

SUBSTRING_SCORE = 100.0


def _probe_score(probe: str, topic_name: str) -> float:
    p, n = probe.casefold().strip(), topic_name.casefold().strip()
    if not p or not n:
        return 0.0
    if p in n or n in p:
        return SUBSTRING_SCORE
    if _HAVE_RAPIDFUZZ:
        return float(fuzz.token_set_ratio(p, n))
    return 0.0


def build_shortlist(
    terms: List[str],
    summary: str,
    reg: Registry,
    aliases: Dict[str, List[str]],
    shortlist_size: int,
    active_topics: Optional[set] = None,
    summary_only_mode: bool = False
) -> List[Dict[str, Any]]:
    """
    Gathers candidate taxonomy topics by scoring terms, aliases, and summary text.
    If summary_only_mode is True, candidate scoring is heavily driven by summary content.
    """
    probes = [str(t).strip() for t in terms if str(t).strip()]
    best: Dict[str, float] = {}

    # 1. Term & Alias Scoring (Skipped if in summary_only_mode)
    if not summary_only_mode:
        for tid in reg.valid_topic_ids:
            name = reg.name_of.get(tid, tid)
            tid_clean = tid.replace("_", " ")
            score = 0.0

            for probe in probes:
                p_lower, n_lower, t_lower = probe.lower(), name.lower(), tid_clean.lower()
                if p_lower in n_lower or p_lower in t_lower or n_lower in p_lower:
                    s = 90.0
                elif _HAVE_RAPIDFUZZ:
                    s = max(fuzz.WRatio(p_lower, n_lower), fuzz.WRatio(p_lower, t_lower))
                else:
                    s = 50.0 if (p_lower in n_lower or p_lower in t_lower) else 0.0

                if s > score:
                    score = float(s)

            best[tid] = score

        # Alias expansion
        for tid, alias_list in aliases.items():
            if tid not in reg.topic_index:
                continue
            for alias in alias_list:
                for probe in probes:
                    s = _probe_score(alias, probe)
                    if s > best.get(tid, 0.0):
                        best[tid] = s

    # 2. ALWAYS Blend Summary Text into Candidate Scoring (with Word Boundary Checks)
    clean_summary = str(summary).strip().lower()
    if clean_summary:
        for tid in reg.valid_topic_ids:
            name = reg.name_of.get(tid, tid).lower()
            tid_clean = tid.replace("_", " ").lower()

            # Exact word-boundary match to prevent substring false positives (e.g. "er" inside "peers")
            matched = False
            if len(tid_clean) >= 3 and re.search(r'\b' + re.escape(tid_clean) + r'\b', clean_summary):
                matched = True
            elif len(name) >= 3 and re.search(r'\b' + re.escape(name) + r'\b', clean_summary):
                matched = True

            if matched:
                best[tid] = max(best.get(tid, 0.0), 85.0)
            elif _HAVE_RAPIDFUZZ and len(clean_summary) > 10:
                s = float(fuzz.partial_ratio(name, clean_summary)) * 0.7
                if s > best.get(tid, 0.0):
                    best[tid] = s

    # 3. Pin active case topics from previous turns
    if active_topics:
        for tid in active_topics:
            if tid in reg.topic_index:
                best[tid] = 100.0

    # 4. Rank candidates and construct shortlist
    ranked = sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))
    effective_size = max(shortlist_size, 40)
    top = [tid for tid, score in ranked[:effective_size] if score > 0]

    if not top:
        top = [tid for tid, _ in ranked[:effective_size]]

    shortlist = [
        {
            "topic_id": tid,
            "topic_name": reg.name_of.get(tid, tid),
            "available_dimensions": sorted(reg.topic_index[tid].keys()),
        }
        for tid in top
    ]
    shortlist.append({
        "topic_id": NONE_SENTINEL,
        "topic_name": "None of these fit / not a clinical concept",
        "available_dimensions": [],
    })
    return shortlist


# --------------------------------------------------------------------------- #
# Persistent cache
# --------------------------------------------------------------------------- #

def cache_key(terms: List[str], summary: str, model: str, cache_version: str) -> str:
    payload = json.dumps(
        {
            "terms": sorted(str(t) for t in terms),
            "summary": normalize(summary),
            "model": model,
            "version": cache_version,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_cache(path: Optional[str]) -> Dict[str, Any]:
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as exc:
        log(f"WARNING: could not read cache '{path}' ({exc}); starting empty.")
        return {}


def save_cache(path: Optional[str], cache: Dict[str, Any]) -> None:
    if not path:
        return
    try:
        atomic_write_text(path, json.dumps(cache, indent=2, ensure_ascii=False) + "\n")
    except OSError as exc:
        log(f"WARNING: could not write cache '{path}': {exc}")


# --------------------------------------------------------------------------- #
# LLM classification
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT = """\
You classify a medical-classroom discussion to the SINGLE clinical concept it is \
MOST CENTRALLY about, choosing from a provided candidate shortlist.

You are given only two things about the discussion: a list of medical terms and a \
short summary. Apply ALL of these rules:

CLINICAL FOCUS rule: ALWAYS prioritize core clinical conditions, diseases, pathology, \
or symptoms over cognitive/meta concepts unless explicitly a social sciences lecture.

PRIMARY-CONCEPT rule (CRITICAL): Map to the concept the DIALOGUE CENTERS ON and CONCLUDES ON.

LATENT-TOPIC rule: The correct topic may NOT appear literally in the terms.

RULED-OUT rule: Secondary concepts ruled out in summary are NOT the answer.

DIMENSION rule: Choose the dimension matching HOW concept is discussed (DEFAULT: "diagnosis").

Pick EXACTLY ONE topic_id and ONE dimension from available_dimensions. Return ONLY JSON:
{"topic_id": "...", "dimension": "..."}\
"""


def build_user_message(terms: List[str], summary: str, shortlist: List[Dict[str, Any]]) -> str:
    lines = [
        "SUMMARY:",
        summary.strip() or "(empty)",
        "",
        "MEDICAL TERMS:",
        json.dumps(list(terms), ensure_ascii=False),
        "",
        "CANDIDATE SHORTLIST (choose exactly one topic_id, or \"none\"):",
    ]
    for i, c in enumerate(shortlist, 1):
        dims = ", ".join(c["available_dimensions"]) if c["available_dimensions"] else "-"
        lines.append(f'{i}. topic_id="{c["topic_id"]}" | name="{c["topic_name"]}" | available_dimensions=[{dims}]')
    return "\n".join(lines)


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    match = re.search(r"\{.*\}", t, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def classify_with_llm(
    client: AzureOpenAI,
    model: str,
    terms: List[str],
    summary: str,
    shortlist: List[Dict[str, Any]],
    max_attempts: int = 3,
) -> Optional[Dict[str, str]]:
    user_msg = build_user_message(terms, summary, shortlist)
    last_error = None

    for attempt in range(1, max_attempts + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg}
                ],
                response_format={"type": "json_object"}
            )
            raw = response.choices[0].message.content or "{}"
            parsed = _extract_json_object(raw)
            if parsed is None:
                log(f"    WARNING: unparseable model output (attempt {attempt}): {raw!r}")
                last_error = "unparseable"
                continue
            return {
                "topic_id": str(parsed.get("topic_id", "")).strip(),
                "dimension": str(parsed.get("dimension", "")).strip(),
            }
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            if attempt < max_attempts:
                delay = min(8.0, 0.5 * (2 ** (attempt - 1))) + random.uniform(0, 0.25)
                log(f"    transient API error (attempt {attempt}/{max_attempts}), retrying in {delay:.2f}s: {last_error}")
                time.sleep(delay)
                continue
            log(f"    API error (attempt {attempt}): {last_error}")
            break
    log(f"    giving up on this event after {max_attempts} attempt(s): {last_error}")
    return None


# --------------------------------------------------------------------------- #
# Reconcile + resolve
# --------------------------------------------------------------------------- #

NULL_MAPPING = {
    "composite_numeric_id": None,
    "subject": None,
    "topic_id": None,
    "dimension": None,
}


def reconcile_topic_id(model_topic: str, reg: Registry, fuzzy_threshold: int, event_id: str) -> Optional[str]:
    if not model_topic:
        return None
    if model_topic in reg.topic_index:
        return model_topic

    if not _HAVE_RAPIDFUZZ:
        return None

    probe = normalize(model_topic)
    cand_ids = process.extractOne(probe, reg.valid_topic_ids, scorer=fuzz.token_sort_ratio)
    cand_names = process.extractOne(probe, list(reg.name_to_id.keys()), scorer=fuzz.token_sort_ratio)

    best_id, best_score = None, -1.0
    if cand_ids and cand_ids[1] > best_score:
        best_id, best_score = cand_ids[0], cand_ids[1]
    if cand_names and cand_names[1] > best_score:
        best_id, best_score = reg.name_to_id[cand_names[0]], cand_names[1]

    if best_id is not None and best_score >= fuzzy_threshold:
        log(f"    [{event_id}] reconciled topic '{model_topic}' -> '{best_id}' (score {best_score:.0f}).")
        return best_id

    return None


def resolve_mapping(model_result: Optional[Dict[str, str]], reg: Registry, fuzzy_threshold: int, event_id: str) -> Dict[str, Any]:
    if not model_result:
        return dict(NULL_MAPPING)

    model_topic = model_result.get("topic_id", "")
    model_dim = model_result.get("dimension", "")

    if not model_topic or model_topic.strip().casefold() == NONE_SENTINEL:
        return dict(NULL_MAPPING)

    topic_id = reconcile_topic_id(model_topic, reg, fuzzy_threshold, event_id)
    if topic_id is None:
        return dict(NULL_MAPPING)

    dim_map = reg.topic_index[topic_id]
    dimension = model_dim if model_dim in dim_map else ("diagnosis" if "diagnosis" in dim_map else sorted(dim_map.keys())[0])

    row = dim_map[dimension]
    return {
        "composite_numeric_id": row["composite_numeric_id"],
        "subject": row["subject"],
        "topic_id": topic_id,
        "dimension": dimension,
    }


# --------------------------------------------------------------------------- #
# Per-event orchestration
# --------------------------------------------------------------------------- #

def process_event(
    event: Dict[str, Any],
    reg: Registry,
    aliases: Dict[str, List[str]],
    client: Optional[AzureOpenAI],
    cache: Dict[str, Any],
    args: argparse.Namespace,
    active_topics: Optional[set] = None,
) -> Dict[str, Any]:
    """Processes event mapping with an automatic summary fallback if primary pass returns null."""
    event_id = str(event.get("event_id", "<no-id>"))
    case_entities = event.get("case_entities", {}) or {}
    terms = case_entities.get("eponyms_and_medical_terms", []) or []
    if not isinstance(terms, list):
        terms = []
    summary = event.get("summary", "") or ""

    if not terms and not str(summary).strip():
        log(f"[{event_id}] non_clinical (local skip) -> null mapping.")
        return dict(NULL_MAPPING)

    # Cache Lookup
    key = cache_key(terms, summary, args.model, args.cache_version)
    if key in cache:
        cached = cache[key]
        log(f"[{event_id}] cache HIT -> topic_id={cached.get('topic_id')!r}")
        return resolve_mapping(cached, reg, args.fuzzy_threshold, event_id)

    # Pass 1: Primary Blended Shortlist
    shortlist = build_shortlist(
        terms, summary, reg, aliases, args.shortlist_size, active_topics=active_topics
    )

    if client is None:
        return dict(NULL_MAPPING)

    log(f"[{event_id}] Pass 1 API call ({len(shortlist)-1} candidates)...")
    model_result = classify_with_llm(client, args.model, terms, summary, shortlist)
    mapping = resolve_mapping(model_result, reg, args.fuzzy_threshold, event_id)

    # Pass 2: Automatic Fallback on NULL Result
    if mapping["topic_id"] is None and str(summary).strip():
        log(f"[{event_id}] Pass 1 returned NULL. Triggering Summary Fallback Pass...")

        # Pull complete Stage 2 context
        analysis_block = event.get("analysis", {}) or {}
        faculty_summary = analysis_block.get("faculty_summary", "") or ""
        key_misconception = analysis_block.get("key_misconception", "") or ""

        combined_summary_text = f"{summary} {faculty_summary} {key_misconception}".strip()

        fallback_shortlist = build_shortlist(
            terms, combined_summary_text, reg, aliases, args.shortlist_size,
            active_topics=active_topics, summary_only_mode=True
        )

        model_result = classify_with_llm(client, args.model, terms, combined_summary_text, fallback_shortlist)
        mapping = resolve_mapping(model_result, reg, args.fuzzy_threshold, event_id)

        if mapping["topic_id"] is not None:
            log(f"[{event_id}] Fallback Pass RECOVERED mapping -> topic_id={mapping['topic_id']!r}")

    if model_result is not None:
        cache[key] = {
            "topic_id": model_result.get("topic_id", ""),
            "dimension": model_result.get("dimension", "")
        }

    log(f"[{event_id}] Resolved -> topic_id={mapping['topic_id']!r} dimension={mapping['dimension']!r}")
    return mapping


def enrich_event(event: Dict[str, Any], mapping: Dict[str, Any]) -> Dict[str, Any]:
    new_event = {k: v for k, v in event.items() if k != "curriculum_mapping"}
    new_event["curriculum_mapping"] = {
        "composite_numeric_id": mapping["composite_numeric_id"],
        "subject": mapping["subject"],
        "topic_id": mapping["topic_id"],
        "dimension": mapping["dimension"],
    }
    return new_event


# --------------------------------------------------------------------------- #
# Main Execution Entry Point
# --------------------------------------------------------------------------- #

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Map medical-classroom events to a curriculum CSV via Azure OpenAI.")
    p.add_argument("--registry", default=None, help="Path to master taxonomy CSV.")
    p.add_argument("--input", default=None, help="Path to input events JSON.")
    p.add_argument("--output", default=None, help="Path to write enriched JSON.")
    p.add_argument("--cache", default=".curriculum_cache.json", help="Path to JSON LLM cache.")
    p.add_argument("--cache-version", default="v1", help="Bump to force cache invalidation.")
    p.add_argument("--aliases", default=None, help="Optional JSON map: topic_id -> [alias strings].")
    p.add_argument("--model", default=AZURE_DEPLOYMENT_NAME, help="Azure OpenAI deployment name.")
    p.add_argument("--shortlist-size", type=int, default=25, help="Max candidates sent to LLM.")
    p.add_argument("--fuzzy-threshold", type=int, default=80, help="Fuzzy reconciliation threshold.")
    return p.parse_args(argv)


def load_aliases(path: Optional[str]) -> Dict[str, List[str]]:
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return {}
    out: Dict[str, List[str]] = {}
    if isinstance(data, dict):
        for tid, al in data.items():
            if isinstance(al, list):
                out[str(tid)] = [str(a) for a in al]
    return out


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    if not AZURE_OPENAI_API_KEY:
        log("FATAL: AZURE_OPENAI_API_KEY is not set.")
        return 2

    # 1. Resolve Registry Path
    reg_path = Path(args.registry) if args.registry else PROJECT_ROOT / "master_usmle_taxonomy.csv"
    if not reg_path.exists():
        upper_reg = PROJECT_ROOT / "MASTER_USMLE_TAXONOMY.csv"
        if upper_reg.exists():
            reg_path = upper_reg

    if not reg_path.exists():
        log(f"FATAL: Master taxonomy CSV not found at '{reg_path}'.")
        return 2

    reg = Registry.load(str(reg_path))
    reg.completeness_precheck()

    out_dir = PROJECT_ROOT / "data" / "mapped_events"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 2. Resolve Targets (Loop over all unmapped files)
    if args.input:
        targets = [Path(args.input)]
    else:
        input_dir = PROJECT_ROOT / "data" / "event_transcripts"
        if not input_dir.exists():
            log(f"FATAL: Folder '{input_dir}' not found.")
            return 2

        json_files = sorted(input_dir.glob("*.json"), key=_natural_sort_key)
        targets = [jf for jf in json_files if not _mapped_output_path(jf, out_dir).exists()]

        if not targets:
            log(f"[INFO] All transcripts in '{input_dir}' have already been mapped! Nothing to process.")
            return 0

        log(f"[INFO] Found {len(targets)} unmapped transcript(s). Starting batch execution...\n")

    aliases = load_aliases(args.aliases)
    cache = load_cache(args.cache)

    client = AzureOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_API_VERSION,
    )

    for t_idx, input_path in enumerate(targets, start=1):
        if args.output and len(targets) == 1:
            output_path = Path(args.output)
        else:
            output_path = _mapped_output_path(input_path, out_dir)

        log("=" * 70)
        log(f"[{t_idx}/{len(targets)}] MAPPING TRANSCRIPT: '{input_path.name}' -> '{output_path.name}'")
        log("=" * 70)

        try:
            with open(input_path, encoding="utf-8") as fh:
                document = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            log(f"FATAL: cannot read input '{input_path}': {exc}")
            continue

        audio_meta = document.get("audio_metadata")
        if isinstance(audio_meta, dict):
            s_id = audio_meta.get("session_id")
            s_name = audio_meta.get("session_name")
            t_group = audio_meta.get("table_group")
            log(f"[INFO] Metadata: Session {s_id} ({s_name}) | {t_group}")

        enriched_events: List[Dict[str, Any]] = []
        active_topics: set = set()

        for event in document.get("events", []):
            if not isinstance(event, dict):
                enriched_events.append(event)
                continue
            try:
                mapping = process_event(event, reg, aliases, client, cache, args, active_topics=active_topics)
                resolved_topic = mapping.get("topic_id")
                if resolved_topic and resolved_topic != NONE_SENTINEL:
                    active_topics.add(resolved_topic)
            except Exception:
                traceback.print_exc()
                mapping = dict(NULL_MAPPING)
            enriched_events.append(enrich_event(event, mapping))

        save_cache(args.cache, cache)

        out_doc: Dict[str, Any] = {}
        if "source_file" in document:
            out_doc["source_file"] = document["source_file"]
        if "audio_metadata" in document:
            out_doc["audio_metadata"] = document["audio_metadata"]
        if "session_metadata" in document:
            out_doc["session_metadata"] = document["session_metadata"]
        out_doc["total_events"] = len(enriched_events)
        out_doc["events"] = enriched_events

        text = json.dumps(out_doc, indent=2, ensure_ascii=False) + "\n"
        atomic_write_text(str(output_path), text)
        log(f"[SUCCESS] Wrote {len(enriched_events)} mapped event(s) -> {output_path}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())