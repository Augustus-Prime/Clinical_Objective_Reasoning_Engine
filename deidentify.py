import json
import os
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path

from deidentification.name_lexicon import ALLOWLIST, STOPWORDS

warnings.filterwarnings("ignore")

import torch
from gliner import GLiNER

print("🔒 Initializing Self-Contained GLiNER-Large De-Identification Pipeline...")

device = "cuda" if torch.cuda.is_available() else "cpu"
model = GLiNER.from_pretrained("urchade/gliner_large-v2.1")
model = model.to(device)
print(f"   ↳ Loaded gliner_large-v2.1 on {device.upper()}")

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-'][A-Za-z0-9]+)*")


def find_person_tokens(text: str, prev_text: str = "", next_text: str = "") -> list[str]:
    """Uses surrounding segments for context while only extracting person names
    that physically appear inside the current segment.
    """
    if not text or not text.strip():
        return []

    context_budget = 25 if len(text.split()) > 180 else 60
    prev_tail = " ".join(prev_text.split()[-context_budget:]) if prev_text else ""
    next_head = " ".join(next_text.split()[:context_budget]) if next_text else ""

    prefix = f"{prev_tail}\n" if prev_tail else ""
    suffix = f"\n{next_head}" if next_head else ""
    window = f"{prefix}{text}{suffix}"

    curr_start = len(prefix)
    curr_end = curr_start + len(text)

    entities = model.predict_entities(
        window,
        labels=["person name"],
        threshold=0.62,
    )

    found = set()
    for ent in entities:
        if ent["end"] <= curr_start or ent["start"] >= curr_end:
            continue

        local_start = max(0, ent["start"] - curr_start)
        local_end = min(len(text), ent["end"] - curr_start)
        phrase = text[local_start:local_end].strip()

        for token in TOKEN_RE.findall(phrase):
            # Must be Title Case; reject ALL-CAPS acronyms (CBC, LDL, BRCA) and digits (A1C, T2D)
            if not token[0].isupper() or token.isupper():
                continue
            if any(ch.isdigit() for ch in token):
                continue

            low = token.lower()
            base = low[:-2] if low.endswith("'s") else low

            # Reject short tokens and Whisper single-letter splits (d-i-j, a-t-a-l-u-r-e-n)
            if len(base) < 3 or any(len(part) == 1 for part in base.split("-")):
                continue
            if low in STOPWORDS or base in STOPWORDS:
                continue
            if low in ALLOWLIST or base in ALLOWLIST:
                continue

            found.add(low)

    return sorted(found, key=len, reverse=True)


def scrub_clinical_text(
    text: str, name_map: dict, prev_text: str = "", next_text: str = ""
) -> str:
    if not text or not text.strip():
        return text

    pii_tokens = find_person_tokens(text, prev_text=prev_text, next_text=next_text)
    if not pii_tokens:
        return text

    for token in pii_tokens:
        is_possessive = token.endswith("'s")
        base_key = token[:-2] if is_possessive else token

        if base_key not in name_map:
            name_map[base_key] = f"[REDACTED_{len(name_map) + 1}]"

        replacement = (
            f"{name_map[base_key]}'s" if is_possessive else name_map[base_key]
        )

        if is_possessive:
            pattern = re.compile(rf"\b{re.escape(base_key)}'s\b", re.IGNORECASE)
        else:
            pattern = re.compile(rf"\b{re.escape(token)}\b", re.IGNORECASE)

        text = pattern.sub(replacement, text)

    return text


def build_deidentified_filename(input_path: Path) -> str:
    date_match = re.search(r"(\d{6})", input_path.name)
    folder_name = input_path.parent.name
    folder_slug = folder_name.lower().replace(" ", "_")

    if date_match and folder_slug and folder_slug != ".":
        return f"{date_match.group(1)}_{folder_slug}_full_session_deidentified.json"

    clean_stem = input_path.stem.replace("_full_session", "").replace("_raw", "")
    return f"{clean_stem}_deidentified.json"


# ======================================================================
# 📂 BATCH EXECUTION
# ======================================================================
TARGET_FOLDERS = ["data/synthetic_transcripts", "data/diarized_transcripts"]
OUTPUT_CLEAN_DIR = Path("data/deidentified_transcripts")
OUTPUT_CLEAN_DIR.mkdir(parents=True, exist_ok=True)

force_rerun = "--force" in sys.argv
processed_count = 0
skipped_count = 0
discovered_count = 0
failed_files = []

for target in TARGET_FOLDERS:
    target_path = Path(target)
    if not target_path.exists():
        continue

    print(f"\n📂 Scanning directory recursively: {target_path}...")

    json_files = [
        p
        for p in target_path.rglob("*.json")
        if not p.name.endswith("_deidentified.json")
        and ("diarized_transcripts" not in str(p) or p.name.endswith("_full_session.json"))
    ]
    discovered_count += len(json_files)

    for input_json_path in json_files:
        rel_path = input_json_path.relative_to(target_path)
        clean_file_name = build_deidentified_filename(input_json_path)
        output_clean_path = OUTPUT_CLEAN_DIR / rel_path.parent / clean_file_name

        legacy_old_file = (
            OUTPUT_CLEAN_DIR / rel_path.parent / f"{input_json_path.stem}_deidentified.json"
        )
        if legacy_old_file.exists() and legacy_old_file != output_clean_path:
            legacy_old_file.unlink()
            print(f"   🧹 Removed legacy file: {legacy_old_file.name}")

        if output_clean_path.exists() and not force_rerun:
            if output_clean_path.stat().st_mtime >= input_json_path.stat().st_mtime:
                skipped_count += 1
                continue

        output_clean_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"   🔄 Scrubbing file: {input_json_path.name} -> {clean_file_name}")

        try:
            with open(input_json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            name_registry = {}
            unique_speakers = set()
            segments = data.get("segments", [])

            for idx, segment in enumerate(segments):
                prev_text = segments[idx - 1].get("text", "") if idx > 0 else ""
                next_text = (
                    segments[idx + 1].get("text", "") if idx + 1 < len(segments) else ""
                )
                segment["text"] = scrub_clinical_text(
                    segment.get("text", ""),
                    name_registry,
                    prev_text=prev_text,
                    next_text=next_text,
                )
                if segment.get("speaker"):
                    unique_speakers.add(segment["speaker"])

            data["speaker_map"] = {
                speaker: f"Participant_{i+1}"
                for i, speaker in enumerate(sorted(unique_speakers))
            }

            with open(output_clean_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            print(f"      Redacted {len(name_registry)} unique name tokens.")
            processed_count += 1

        except Exception as e:
            print(f"   ❌ Failed to process {input_json_path.name}. Error: {e}")
            failed_files.append({
                "file": str(rel_path),
                "error": f"{type(e).__name__}: {e}",
            })

print(
    f"\n🎉 Done! Processed: {processed_count} | Skipped (already up-to-date): {skipped_count}"
)

report_dir = os.getenv("PREPROCESS_REPORT_DIR")
if report_dir:
    report_path = Path(report_dir)
else:
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report_path = Path("data/preprocessing_reports") / f"standalone_{run_stamp}"
report_path.mkdir(parents=True, exist_ok=True)

deidentification_report = {
    "stage": "de-identification",
    "status": "completed_with_warnings" if failed_files else "completed",
    "transcripts_found": discovered_count,
    "processed": processed_count,
    "skipped_up_to_date": skipped_count,
    "failed": failed_files,
}
with open(report_path / "deidentify.json", "w", encoding="utf-8") as f:
    json.dump(deidentification_report, f, indent=2, ensure_ascii=False)

if failed_files:
    print(f"⚠️ {len(failed_files)} transcript(s) failed; see {report_path / 'deidentify.json'}")