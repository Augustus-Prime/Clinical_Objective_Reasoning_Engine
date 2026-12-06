import os
import sys
import json
import gc
import torch
import whisperx
import warnings
from datetime import datetime
from whisperx.diarize import DiarizationPipeline
from pathlib import Path

# Clean up console output - suppresses harmless PyAnnote/TF32 warnings
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
warnings.filterwarnings("ignore", category=UserWarning)

# --- CONFIGURATION ---
INPUT_DIR = "data/raw_audio"
OUTPUT_DIR = "data/diarized_transcripts"
ARCHIVE_DIR = "data/raw_splits_archive"  # Archive directory
HF_TOKEN = os.getenv("HF_TOKEN")

# Speaker bounds for 6 students + up to 2 facilitators/TAs
MIN_SPEAKERS = 1
MAX_SPEAKERS = 8

# Optimized for 8GB VRAM handling ~2-hour continuous files
BATCH_SIZE = 2
COMPUTE_TYPE = "float16"

# Hardware Check
if not torch.cuda.is_available():
    print("❌ ERROR: CUDA GPU not detected! Aborting.")
    sys.exit(1)

device = "cuda"

def clear_vram():
    """Forces aggressive garbage collection and flushes CUDA memory."""
    gc.collect()
    torch.cuda.empty_cache()

# --- 1. INITIALIZE MODELS ONCE ---
print("🎬 Initializing AI Models onto GPU VRAM...")

medical_prompt = (
    "Medical student small group classroom discussion, pathophysiology, "
    "laboratory findings, differential diagnosis, clinical presentation, "
    "pharmacology, medical terminology."
)
asr_options = {"initial_prompt": medical_prompt, "suppress_numerals": False}

print("  ↳ Loading WhisperX large-v3...")
asr_model = whisperx.load_model("large-v3", device, compute_type=COMPUTE_TYPE, asr_options=asr_options)

print("  ↳ Loading Alignment model...")
align_model, align_metadata = whisperx.load_align_model(language_code="en", device=device)

print("  ↳ Loading PyAnnote Diarization Pipeline...")
if not HF_TOKEN:
    print("⚠️ WARNING: HF_TOKEN environment variable not found. PyAnnote load may fail if unauthenticated.")
diarize_model = DiarizationPipeline(token=HF_TOKEN, device=device)

print("✅ Models loaded successfully.\n")
clear_vram()

# --- 2. DISCOVER & SORT AUDIO FILES ---
input_path = Path(INPUT_DIR)
audio_extensions = {'.m4a', '.mp3', '.wav', '.mp4', '.aac'}

all_files = [p for p in input_path.rglob('*') if p.suffix.lower() in audio_extensions]

if not all_files:
    print(f"❌ Error: No supported audio files found in '{INPUT_DIR}'.")
    sys.exit(1)

# Sort files by directory (Table folder), then chronologically by OS file creation/mod time
all_files.sort(key=lambda x: (str(x.parent), os.path.getmtime(x)))
print(f"🚀 Found {len(all_files)} audio file(s) across subdirectories.")

# --- 3. BATCH PROCESS ---
transcribed_count = 0
skipped_existing = 0
no_speech_files = []
failed_files = []

for index, file_path in enumerate(all_files, 1):
    relative_path = file_path.relative_to(input_path)
    table_folder = str(relative_path.parent)
    base_name = file_path.stem

    save_dir = Path(OUTPUT_DIR) / relative_path.parent
    save_dir.mkdir(parents=True, exist_ok=True)

    output_json_file = save_dir / f"{base_name}_raw.json"

    # --- SMART SKIP LOGIC ---
    archive_path = Path(ARCHIVE_DIR)

    # Check all possible names the merge script might have saved it as in the subfolders
    skip_checks = [
        output_json_file,                                       # Active folder: [name]_raw.json
        archive_path / table_folder / f"{base_name}_raw.json",  # Archive subfolder: [name]_raw.json
        archive_path / table_folder / f"{base_name}.json",      # Archive subfolder: [name].json
        archive_path / f"{base_name}_raw.json",                 # Archive root: [name]_raw.json
        archive_path / f"{base_name}.json"                      # Archive root: [name].json
    ]
    
    # If any of these files exist, we skip processing
    if any(p.exists() for p in skip_checks):
        print(f"⏭️ [{index}/{len(all_files)}] Skipping (already exists/archived): {relative_path}")
        skipped_existing += 1
        continue

    print(f"\n🎙️ [{index}/{len(all_files)}] Processing: {relative_path}")

    try:
        # Load Audio Tensor
        audio = whisperx.load_audio(str(file_path))

        # Step 1: Transcribe (This step can take 5-15 minutes silently depending on file length!)
        print("     -> Transcribing audio... (This may take several minutes, please wait)")
        result = asr_model.transcribe(audio, batch_size=BATCH_SIZE)
        clear_vram()

        if not result.get("segments"):
            print(f"  ⚠️ Skipping '{relative_path}': no speech segments detected.")
            no_speech_files.append(str(relative_path))
            continue

        # Step 2: Align Timestamps
        print("     -> Aligning phonemes...")
        result = whisperx.align(
            result["segments"],
            align_model,
            align_metadata,
            audio,
            device,
            return_char_alignments=False
        )
        clear_vram()

        # Step 3: Diarize Speakers
        print("     -> Diarizing speakers...")
        diarize_segments = diarize_model(audio, min_speakers=MIN_SPEAKERS, max_speakers=MAX_SPEAKERS)
        clear_vram()

        # Step 4: Fuse Speakers into Alignment
        print("     -> Assigning word speakers...")
        final_result = whisperx.assign_word_speakers(diarize_segments, result)

        # Step 5: Construct Exact JSON Schema
        stitched_segments = []
        current_segment = None
        speaker_durations = {}
        total_duration = 0.0

        for segment in final_result["segments"]:
            speaker = segment.get("speaker", "UNKNOWN_SPEAKER")
            text = segment.get("text", "").strip()
            start = round(segment.get("start", 0.0), 2)
            end = round(segment.get("end", 0.0), 2)

            if not text:
                continue

            duration = max(0.0, end - start)
            speaker_durations[speaker] = round(speaker_durations.get(speaker, 0.0) + duration, 2)
            total_duration = max(total_duration, end)

            # Merge consecutive segments from the same speaker
            if current_segment and current_segment["speaker"] == speaker:
                current_segment["text"] += f" {text}"
                current_segment["end"] = end
            else:
                if current_segment:
                    current_segment["id"] = len(stitched_segments)
                    stitched_segments.append(current_segment)
                current_segment = {
                    "id": 0,
                    "start": start,
                    "end": end,
                    "speaker": speaker,
                    "text": text
                }

        if current_segment:
            current_segment["id"] = len(stitched_segments)
            stitched_segments.append(current_segment)

        # Build exact target JSON structure
        structured_output = {
            "audio_metadata": {
                "file_name": file_path.name,
                "table_group": table_folder,
                "detected_language": result.get("language", "en"),
                "total_duration_seconds": round(total_duration, 2)
            },
            "conversation_analytics": {
                "total_speakers": len(speaker_durations),
                "speaker_talk_time_seconds": speaker_durations
            },
            "segments": stitched_segments
        }

        # Save JSON
        with open(output_json_file, "w", encoding="utf-8") as f:
            json.dump(structured_output, f, indent=2, ensure_ascii=False)

        print(f"  ✅ Saved JSON to: {save_dir}")
        transcribed_count += 1
        clear_vram()

    except Exception as e:
        print(f"  ❌ FAILED processing '{relative_path}': {str(e)}")
        failed_files.append({
            "file": str(relative_path),
            "error": f"{type(e).__name__}: {e}",
        })
        clear_vram()
        continue

# Merging, de-identification, and syllabus sessionization run in preprocess.py.
report_dir = os.getenv("PREPROCESS_REPORT_DIR")
if report_dir:
    report_path = Path(report_dir)
else:
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report_path = Path("data/preprocessing_reports") / f"standalone_{run_stamp}"
report_path.mkdir(parents=True, exist_ok=True)

transcription_report = {
    "stage": "transcription",
    "status": "completed_with_warnings" if no_speech_files or failed_files else "completed",
    "audio_files_found": len(all_files),
    "transcribed": transcribed_count,
    "skipped_existing": skipped_existing,
    "skipped_no_speech": len(no_speech_files),
    "no_speech_files": no_speech_files,
    "failed": failed_files,
}
with open(report_path / "transcribe.json", "w", encoding="utf-8") as f:
    json.dump(transcription_report, f, indent=2, ensure_ascii=False)

print(
    f"\n🎉 Transcription batch completed: {transcribed_count} transcribed, "
    f"{skipped_existing} already present, {len(no_speech_files)} with no speech, "
    f"{len(failed_files)} failed."
)
if no_speech_files or failed_files:
    print(f"⚠️ Review transcription details in: {report_path / 'transcribe.json'}")