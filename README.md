Markdown
# Clinical Transcript & Pedagogical Analytics Pipeline

An automated clinical transcription and analysis pipeline. It accepts multi-speaker medical audio, creates timestamps and diarized transcripts, and locally redacts detected person names from transcript text. Name redaction alone is not full PHI de-identification and does not de-identify the source audio.

---

## 🏗️ Core Preprocessing Flow
The preprocessing runner transitions source audio through four ordered stages:

1. **Transcription & diarization (`transcribe.py`):** Uses WhisperX to produce one timestamped, speaker-labeled JSON transcript per audio recording.
2. **Recording consolidation (`merge_split_transcripts.py`):** Combines arbitrarily split recordings for each table and date into a table-day transcript, then archives the individual transcript files.
3. **Local de-identification (`deidentify.py`):** Uses GLiNER locally to redact detected person names in full-session transcript segments.
4. **Syllabus sessionization (`map_to_class_session.py`):** Uses the course syllabus and transcript content to assign or split table-day transcripts into class-session files.

Event analysis and taxonomy reporting are separate downstream workflows; they are not run by the preprocessing command.

---

## 🗂️ Project Directory Structure

Your project directory layout must follow this exact alignment rule:

```text
├── data/
│   ├── raw_audio/                   # Drop your source files here (*.mp3, *.m4a, *.wav)
│   ├── synthetic_transcripts/       # Populated automatically by the simulation script
│   ├── deidentified_transcripts/   # Local transcript outputs with detected names redacted
│   └── event_transcripts/           # Final structured pedagogical JSON analytics
├──generate_mock_data.py          # Synthetic dataset simulation
├──transcribe.py         # WhisperX transcription and diarization
├──deidentify.py         # Local GLiNER name redaction
├──event_generation.py      # Anthropic analytical log construction
├── requirements.txt                 # Frozen dependency configuration
└── README.md                        # Documentation guide
⚙️ Prerequisites & Infrastructure Requirements
💻 Hardware Requirements
The current transcription script requires an NVIDIA GPU with CUDA and exits if CUDA is unavailable. A CPU fallback is not implemented. Do not send sensitive audio to a cloud runtime unless that service and workflow have been approved for the data.

🔑 External Access & Secret Credentials
Before initializing runtime operations, you must secure the following accounts:

Anthropic API Key: Required for structured final logs. Set this up at console.anthropic.com.

Hugging Face Hub Token: WhisperX relies on gated community models (pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0) for speaker tracking.

Access both model cards on Hugging Face while logged in and click "Agree and access repository".

Generate an access token via huggingface.co/settings/tokens.

Create a .env file in your root folder and map your secrets:

Bash
ANTHROPIC_API_KEY="your-anthropic-key-here"
HF_TOKEN="your-huggingface-read-token-here"

🚀 Setup & Operational Installation
1. Environment & Package Installation
Install the project's pinned dependencies from `requirements.txt`:

Bash
# Verify your local environment links to a valid Python installation, then install requirements:
pip install -r requirements.txt

2. Configure local transcription
WhisperX speaker diarization requires a CUDA-capable NVIDIA GPU and a Hugging Face token with access to the diarization models. Set `HF_TOKEN` in your environment before running preprocessing. GLiNER and the session-mapping embedding model run locally. Ollama is only needed for the separate downstream event-analysis workflow.
🏃 Execution Commands
Run the complete preprocessing flow from the repository root:

Bash
python preprocess.py

The runner stops if a stage exits unsuccessfully or the de-identification stage reports any failed transcript, so sessionization does not proceed on incomplete de-identification output. Recoverable transcription issues (such as no speech detected) are recorded in a run-specific report under `data/preprocessing_reports/`; those recordings are skipped while other recordings continue.
To run stages manually, use this order:

Bash
# Stage 1: Transcribe and diarize each audio recording
python transcribe.py

# Stage 2: Consolidate recording splits by table and date
python merge_split_transcripts.py

# Stage 3: De-identify consolidated transcripts
python deidentify.py

# Stage 4: Assign/split transcripts into syllabus class sessions
python map_to_class_session.py

# Optional: Generate synthetic test transcripts
python generate_mock_data.py

📊 Expected Data Outflows
After preprocessing, verify the de-identified table-day transcripts under `data/deidentified_transcripts/` and syllabus-session outputs under `data/mapped_sessions/table_1..N/`. Event JSONs are produced by a separate downstream workflow.
