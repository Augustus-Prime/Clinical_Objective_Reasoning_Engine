import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

# --- CONFIGURATION ---
INPUT_DIR = Path("data/deidentified_transcripts")
OUTPUT_DIR = Path("data/mapped_sessions")
SYLLABUS_CSV = Path("course_syllabus.csv")

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
MIN_SESSION_SHARE = 0.25       # Prevents 20-min warm-up chatter from creating stub sessions
CONSENSUS_TOLERANCE_SEC = 1200 # 20-min tolerance around cross-table median split time
SKIP_EXISTING = True           # Set False to force re-processing all files


def normalize_date_to_yymmdd(raw_date: str) -> str:
    clean = str(raw_date).strip()
    for fmt in ("%Y/%m/%d", "%Y-%m-%d", "%m/%d/%Y", "%m-%d-%Y", "%y%m%d"):
        try:
            return datetime.strptime(clean, fmt).strftime("%y%m%d")
        except ValueError:
            continue
    raise ValueError(f"Unrecognized date format in syllabus: '{raw_date}'")


def load_syllabus(csv_path: Path) -> dict[str, list[dict]]:
    df = pd.read_csv(csv_path)
    by_date = defaultdict(list)
    for _, row in df.iterrows():
        yymmdd = normalize_date_to_yymmdd(row["date"])
        by_date[yymmdd].append({
            "session_id": int(row["session_id"]),
            "session_name": str(row["session_name"]).strip(),
        })
    for yymmdd in by_date:
        by_date[yymmdd].sort(key=lambda s: s["session_id"])
    return dict(by_date)


def expected_outputs_exist(table_num: str, sessions: list[dict]) -> bool:
    table_dir = OUTPUT_DIR / f"table_{table_num}"
    return all(
        (table_dir / f"session_{s['session_id']}_table_{table_num}_full_session_deidentified.json").exists()
        for s in sessions
    )


def recompute_analytics(segments: list[dict]) -> tuple[dict, float]:
    talk_time = defaultdict(float)
    for seg in segments:
        spk = seg.get("speaker", "UNKNOWN_SPEAKER")
        dur = max(0.0, float(seg.get("end", 0.0)) - float(seg.get("start", 0.0)))
        talk_time[spk] += dur

    rounded_talk = {k: round(v, 2) for k, v in talk_time.items()}
    total_dur = round(
        (segments[-1]["end"] - segments[0]["start"]) if segments else 0.0, 2
    )
    active_speakers = [s for s in rounded_talk if s != "UNKNOWN_SPEAKER"]
    return {
        "total_speakers": len(active_speakers),
        "speaker_talk_time_seconds": rounded_talk,
    }, total_dur


def find_k_changepoints(
    segments: list[dict],
    sessions: list[dict],
    model: SentenceTransformer,
    target_split_secs: list[float] | None = None,
) -> list[int]:
    """Vectorized course-agnostic N-session partitioner using dynamic programming."""
    n = len(segments)
    k_sessions = len(sessions)
    min_len = max(5, int(n * MIN_SESSION_SHARE))

    if n < min_len * k_sessions:
        step = max(1, n // k_sessions)
        return [i * step for i in range(1, k_sessions)]

    win = 10
    window_texts = [
        " ".join(s.get("text", "") for s in segments[max(0, i - win // 2) : min(n, i + win // 2 + 1)])
        for i in range(n)
    ]
    queries = [f"Academic lecture and group case discussion on: {s['session_name']}" for s in sessions]

    embs = model.encode(window_texts, normalize_embeddings=True, show_progress_bar=False)
    q_embs = model.encode(queries, normalize_embeddings=True, show_progress_bar=False)

    sim_matrix = q_embs @ embs.T
    sim_matrix = sim_matrix - sim_matrix.mean(axis=0, keepdims=True)

    prefix = np.zeros((k_sessions, n + 1), dtype=np.float64)
    prefix[:, 1:] = np.cumsum(sim_matrix, axis=1)

    starts = np.array([float(s["start"]) for s in segments] + [float(segments[-1]["end"])], dtype=np.float64)
    gap_bonus = np.zeros(n + 1, dtype=np.float64)
    for idx in range(1, n):
        gap = starts[idx] - float(segments[idx - 1]["end"])
        if gap >= 20.0:
            gap_bonus[idx] = min(0.12, gap / 600.0)

    dp = np.full((k_sessions + 1, n + 1), -1e12)
    parent = np.zeros((k_sessions + 1, n + 1), dtype=int)
    dp[0, 0] = 0.0

    for s in range(1, k_sessions + 1):
        target_sec = target_split_secs[s - 2] if (target_split_secs and s > 1) else None
        p_row = prefix[s - 1]
        for end_idx in range(s * min_len, n - (k_sessions - s) * min_len + 1):
            cand_starts = np.arange((s - 1) * min_len, end_idx - min_len + 1)
            mean_sims = (p_row[end_idx] - p_row[cand_starts]) / (end_idx - cand_starts)
            scores = dp[s - 1, cand_starts] + mean_sims

            if s > 1:
                scores += gap_bonus[cand_starts]
                if target_sec is not None:
                    drifts = np.abs(starts[cand_starts] - target_sec)
                    over = np.maximum(0.0, drifts - CONSENSUS_TOLERANCE_SEC)
                    scores -= 0.25 * (over / 600.0)

            best_pos = int(np.argmax(scores))
            dp[s, end_idx] = scores[best_pos]
            parent[s, end_idx] = cand_starts[best_pos]

    splits = []
    curr = n
    for s in range(k_sessions, 1, -1):
        prev = parent[s, curr]
        splits.append(prev)
        curr = prev
    splits.reverse()
    return splits


def build_session_payload(
    base_data: dict,
    segments: list[dict],
    session_info: dict,
    table_num: str,
    method: str,
) -> dict:
    analytics, total_dur = recompute_analytics(segments)
    new_meta = dict(base_data.get("audio_metadata", {}))
    new_meta["table_group"] = f"Table {table_num}"
    new_meta["session_id"] = session_info["session_id"]
    new_meta["session_name"] = session_info["session_name"]
    new_meta["total_duration_seconds"] = total_dur
    new_meta["mapping_method"] = method

    payload = {k: v for k, v in base_data.items() if k != "segments"}
    payload["audio_metadata"] = new_meta
    payload["conversation_analytics"] = analytics
    payload["segments"] = segments
    return payload


def main():
    syllabus = load_syllabus(SYLLABUS_CSV)
    files = sorted(INPUT_DIR.rglob("*_deidentified.json"))
    print(f"📂 Found {len(files)} de-identified files in {INPUT_DIR}\n")

    # Deduplicate by (yymmdd, table_num) keeping the largest file if duplicates exist
    deduped_inputs: dict[tuple[str, str], Path] = {}
    for path in files:
        m = re.match(r"^(\d{6})_table_(\d+)_", path.name)
        if not m:
            print(f"   ⚠️ Skipping unrecognized filename: {path.name}")
            continue
        key = (m.group(1), m.group(2))
        if key[0] not in syllabus:
            print(f"   ⚠️ Date {key[0]} not in {SYLLABUS_CSV}: {path.name}")
            continue
        if key not in deduped_inputs or path.stat().st_size > deduped_inputs[key].stat().st_size:
            deduped_inputs[key] = path

    by_date_records = defaultdict(list)
    skipped_count = 0
    needs_model = False

    for (yymmdd, table_num), path in sorted(deduped_inputs.items()):
        sessions = syllabus[yymmdd]
        if SKIP_EXISTING and expected_outputs_exist(table_num, sessions):
            skipped_count += len(sessions)
            continue
        if len(sessions) > 1:
            needs_model = True
        with open(path, "r", encoding="utf-8") as f:
            by_date_records[yymmdd].append((table_num, path, json.load(f)))

    if skipped_count:
        print(f"⏭️  Skipped {skipped_count} already-mapped session files (SKIP_EXISTING=True).\n")

    if not by_date_records:
        print("✨ All files are already mapped and up to date!")
        return

    model = None
    if needs_model:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🧭 Initializing Course-Agnostic Session Mapper ({EMBED_MODEL} on {device.upper()})...")
        model = SentenceTransformer(EMBED_MODEL, device=device)

    saved_count = 0
    for yymmdd, records in sorted(by_date_records.items()):
        sessions = syllabus[yymmdd]

        if len(sessions) == 1:
            s1 = sessions[0]
            for table_num, path, data in records:
                table_dir = OUTPUT_DIR / f"table_{table_num}"
                table_dir.mkdir(parents=True, exist_ok=True)
                out_name = f"session_{s1['session_id']}_table_{table_num}_full_session_deidentified.json"
                payload = build_session_payload(data, data.get("segments", []), s1, table_num, "single_session_day")
                with open(table_dir / out_name, "w", encoding="utf-8") as out_f:
                    json.dump(payload, out_f, indent=2, ensure_ascii=False)
                print(f"   ✅ [1-to-1] {path.name} -> table_{table_num}/{out_name}")
                saved_count += 1
        else:
            pass1_times = []
            for table_num, path, data in records:
                segs = data.get("segments", [])
                idxs = find_k_changepoints(segs, sessions, model)
                pass1_times.append([float(segs[i]["start"]) for i in idxs])

            median_secs = (
                list(np.median(np.array(pass1_times), axis=0))
                if len(records) >= 2
                else None
            )

            for table_num, path, data in records:
                segs = data.get("segments", [])
                split_indices = find_k_changepoints(segs, sessions, model, target_split_secs=median_secs)
                boundaries = [0] + split_indices + [len(segs)]
                split_mins = [round(float(segs[idx]["start"]) / 60.0, 1) for idx in split_indices]

                table_dir = OUTPUT_DIR / f"table_{table_num}"
                table_dir.mkdir(parents=True, exist_ok=True)
                for idx, s_info in enumerate(sessions):
                    seg_slice = segs[boundaries[idx] : boundaries[idx + 1]]
                    out_name = f"session_{s_info['session_id']}_table_{table_num}_full_session_deidentified.json"
                    payload = build_session_payload(
                        data, seg_slice, s_info, table_num, f"consensus_dp_split_at_{split_mins}m"
                    )
                    with open(table_dir / out_name, "w", encoding="utf-8") as out_f:
                        json.dump(payload, out_f, indent=2, ensure_ascii=False)
                    saved_count += 1

                s_ids = " & ".join(f"session_{s['session_id']}" for s in sessions)
                med_str = f" (room median {[round(x/60, 1) for x in median_secs]}m)" if median_secs else ""
                print(f"   ✂️ [Split @ {split_mins}m{med_str}] {path.name} -> {s_ids} (table_{table_num}/)")

    print(f"\n🎉 Done! Wrote {saved_count} new mapped session files into {OUTPUT_DIR}/table_1..N")


if __name__ == "__main__":
    main()