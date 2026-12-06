import json
import os
import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path

print("🧩 Initializing Step 1 Diarization Merger & Archiver...")

BASE_DIR = Path("data/diarized_transcripts")
ARCHIVE_DIR = Path("data/raw_splits_archive")

def parse_file_datetime(filename):
    """Extracts datetime object from filename pattern YYMMDD-HHMMSS."""
    match = re.search(r'(\d{6})-(\d{6})', filename)
    if match:
        date_str, time_str = match.groups()
        try:
            return datetime.strptime(f"{date_str}-{time_str}", "%y%m%d-%H%M%S")
        except ValueError:
            return None
    return None

def find_and_merge_smart():
    if not BASE_DIR.exists():
        print(f"  ⚠️ Base directory does not exist: {BASE_DIR}")
        return

    # 1. Gather all raw JSON files from BOTH active and archive locations
    search_paths = [BASE_DIR]
    if ARCHIVE_DIR.exists():
        search_paths.append(ARCHIVE_DIR)

    json_files = []
    seen_paths = set()

    for search_base in search_paths:
        for f in search_base.rglob("*.json"):
            if f.name.endswith("_merged.json") or f.name.endswith("_full_session.json"):
                continue

            resolved = f.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)

            dt = parse_file_datetime(f.name)
            if dt:
                try:
                    with open(f, "r", encoding="utf-8") as file:
                        data = json.load(file)
                    duration = data.get("audio_metadata", {}).get("total_duration_seconds", 0)

                    subfolder = f.relative_to(search_base).parent

                    json_files.append({
                        "path": f,
                        "data": data,
                        "start_dt": dt,
                        "end_dt": dt + timedelta(seconds=duration),
                        "duration": duration,
                        "subfolder": subfolder,
                        "is_archived": (search_base == ARCHIVE_DIR)
                    })
                except Exception as e:
                    print(f"  ⚠️ Failed to read {f.name}: {e}")

    if not json_files:
        print("  ⚠️ No matching transcript files found.")
        return

    # 2. Group files by subfolder (e.g. Table 1) and calendar date
    groups = {}
    for item in json_files:
        group_key = (item["subfolder"], item["start_dt"].strftime("%Y-%m-%d"))
        groups.setdefault(group_key, []).append(item)

    processed_count = 0
    skipped_count = 0

    # 3. Process each daily group
    for (subfolder, date_str), items in groups.items():
        items.sort(key=lambda x: x["start_dt"])
        primary = items[0]

        # Standardize stem name (e.g. 261021-134353_raw -> 261021-134353)
        first_stem = primary["path"].stem.replace("_raw", "").replace("_deidentified", "").replace("_cleaned", "")
        out_name = f"{first_stem}_full_session.json"
        target_output_file = BASE_DIR / subfolder / out_name

        # Check if re-merge is necessary
        has_unarchived_raws = any(not item["is_archived"] for item in items)

        if not has_unarchived_raws and target_output_file.exists():
            skipped_count += 1
            continue  # Already up to date

        # Process session group (works identically for single or multi-part files)
        process_session_group(items, subfolder, target_output_file)
        processed_count += 1

    print(f"\n🎉 Pipeline Sync Complete!")
    print(f"   • Sessions Created/Updated: {processed_count}")
    print(f"   • Already Up-to-Date:       {skipped_count}")

def process_session_group(chain, subfolder, target_output_file):
    primary = chain[0]
    merged_data = json.loads(json.dumps(primary["data"]))

    file_names_merged = [primary["path"].name]
    total_duration = primary["duration"]
    combined_talk_times = merged_data.get("conversation_analytics", {}).get("speaker_talk_time_seconds", {})

    is_multi_part = len(chain) > 1

    if is_multi_part:
        print(f"\n🔗 Merging multi-part session for '{subfolder}' ({len(chain)} parts):")
        print(f"   Part 1: {primary['path'].name} ({primary['duration']}s)")
    else:
        print(f"\n📄 Standardizing single session for '{subfolder}': {primary['path'].name}")

    current_time_offset = primary["duration"]
    current_segment_id = len(merged_data.get("segments", []))

    for part in chain[1:]:
        file_names_merged.append(part["path"].name)
        part_data = part["data"]
        part_duration = part["duration"]

        print(f"   Part +: {part['path'].name} ({part_duration}s) [Offset: +{current_time_offset:.2f}s]")

        for seg in part_data.get("segments", []):
            new_seg = json.loads(json.dumps(seg))
            new_seg["id"] = current_segment_id
            new_seg["start"] = round(seg["start"] + current_time_offset, 2)
            new_seg["end"] = round(seg["end"] + current_time_offset, 2)
            merged_data["segments"].append(new_seg)
            current_segment_id += 1

        part_talk_times = part_data.get("conversation_analytics", {}).get("speaker_talk_time_seconds", {})
        for spk, talk_time in part_talk_times.items():
            combined_talk_times[spk] = round(combined_talk_times.get(spk, 0.0) + talk_time, 2)

        current_time_offset += part_duration
        total_duration += part_duration

    # Standardize metadata
    merged_data["audio_metadata"]["total_duration_seconds"] = round(total_duration, 2)
    merged_data["audio_metadata"]["source_files"] = file_names_merged

    if "conversation_analytics" in merged_data:
        merged_data["conversation_analytics"]["speaker_talk_time_seconds"] = combined_talk_times
        merged_data["conversation_analytics"]["total_speakers"] = len(combined_talk_times)

    # Save output to data/diarized_transcripts/<subfolder>/<stem>_full_session.json
    os.makedirs(target_output_file.parent, exist_ok=True)
    with open(target_output_file, "w", encoding="utf-8") as f:
        json.dump(merged_data, f, indent=2, ensure_ascii=False)

    print(f"  💾 Saved full session transcript ({round(total_duration / 60, 1)} mins) -> {target_output_file}")

    # Move raw source files to data/raw_splits_archive/<subfolder>/
    target_archive_dir = ARCHIVE_DIR / subfolder
    os.makedirs(target_archive_dir, exist_ok=True)

    for item in chain:
        if not item["is_archived"]:
            src_path = item["path"]
            dest_path = target_archive_dir / src_path.name
            try:
                shutil.move(str(src_path), str(dest_path))
                print(f"  📦 Archived raw source: {src_path.name} -> {target_archive_dir}")
            except Exception as e:
                print(f"  ⚠️ Could not archive {src_path.name}: {e}")

if __name__ == "__main__":
    find_and_merge_smart()
