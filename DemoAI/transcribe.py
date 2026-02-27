import whisper
import torch
import soundfile as sf
import torchaudio.functional as F
from pyannote.audio import Pipeline
from pydub import AudioSegment
import tempfile
import os
import json
from summarizer import summarize_text

# ================= CONFIG =================

HF_TOKEN = "hf_xxxxxxxxxxxxxxxxxxxxxxxxx"
DEVICE = "cpu"
WHISPER_MODEL = "base"

# ==========================================


def load_audio(path):
    """Load and convert audio safely"""
    ext = os.path.splitext(path)[1].lower()

    if ext != ".wav":
        audio = AudioSegment.from_file(path)
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        audio.export(tmp.name, format="wav")
        path = tmp.name

    audio, sr = sf.read(path)
    audio = torch.tensor(audio, dtype=torch.float32)

    if audio.ndim > 1:
        audio = audio.mean(dim=1)

    audio = audio.unsqueeze(0)

    if sr != 16000:
        audio = F.resample(audio, sr, 16000)
        sr = 16000

    return {"waveform": audio, "sample_rate": sr}


# ================= LOAD MODELS (once) =================

print("Loading AI models...")

whisper_model = whisper.load_model(WHISPER_MODEL, device=DEVICE)

diarization_pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    token=HF_TOKEN
)
diarization_pipeline.to(torch.device(DEVICE))


# ================= CORE PIPELINE =================

def run_pipeline(audio_path):

    audio_data = load_audio(audio_path)

    print("Running diarization...")
    diarization = diarization_pipeline(audio_data)

    print("Running transcription...")
    transcription = whisper_model.transcribe(audio_path)

    entries = []

    for seg in transcription["segments"]:
        start = seg["start"]
        end = seg["end"]
        text = seg["text"].strip()

        speaker_label = "UNKNOWN"
        best_overlap = 0

        for segment in diarization.speaker_diarization:

            if isinstance(segment, tuple):
                turn, speaker = segment
            else:
                turn = segment["segment"]
                speaker = segment["speaker"]

            overlap = min(end, turn.end) - max(start, turn.start)

            if overlap > best_overlap:
                best_overlap = overlap
                speaker_label = f"Speaker {speaker.split('_')[-1]}"

        entries.append({
            "speaker": speaker_label,
            "start": round(start, 2),
            "end": round(end, 2),
            "text": text
        })

    return entries


# ================= EXPORT FILES =================

def save_outputs(entries, base_dir):
    txt_path = os.path.join(base_dir, "transcript_output.txt")
    json_path = os.path.join(base_dir, "transcript.json")
    srt_path = os.path.join(base_dir, "subtitles.srt")

    # TXT
    with open(txt_path, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(f"{e['speaker']} ({e['start']:.2f}s): {e['text']}\n")

    # JSON
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)

    # SRT
    def srt_time(seconds):
        hrs = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        ms = int((seconds - int(seconds)) * 1000)
        return f"{hrs:02}:{mins:02}:{secs:02},{ms:03}"

    with open(srt_path, "w", encoding="utf-8") as f:
        for i, e in enumerate(entries, start=1):
            f.write(f"{i}\n")
            f.write(f"{srt_time(e['start'])} --> {srt_time(e['end'])}\n")
            f.write(f"{e['speaker']}: {e['text']}\n\n")

    return txt_path, json_path, srt_path


# ================= STREAMLIT FUNCTION =================

def process_audio(audio_path):
    """Used by Streamlit web app"""

    entries = run_pipeline(audio_path)

    full_text = " ".join([e["text"] for e in entries])
    summary, key_points, definitions, flashcards = summarize_text(full_text)

    transcript_lines = [
        f"{e['speaker']} ({e['start']:.2f}s): {e['text']}"
        for e in entries
    ]

    return {
        "entries": entries,
        "transcript": transcript_lines,
        "summary": summary,
        "key_points": key_points,
        "definitions": definitions,
        "flashcards": flashcards
    }


# ================= CLI MODE =================

if __name__ == "__main__":

    AUDIO_FILE = r"C:\Users\anant\DemoAI\harvard.wav"

    entries = run_pipeline(AUDIO_FILE)

    print("\n===== TRANSCRIPT =====\n")
    for e in entries:
        print(f"{e['speaker']} ({e['start']:.2f}s): {e['text']}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    txt, js, srt = save_outputs(entries, base_dir)

    print("\nSaved:")
    print(txt)
    print(js)
    print(srt)

    print("\nGenerating AI notes...\n")

    full_text = " ".join([e["text"] for e in entries])
    summary, key_points, definitions, flashcards = summarize_text(full_text)

    print("🧠 Summary:\n", summary)

    print("\n📌 Key Points:")
    for p in key_points:
        print("•", p)

    print("\n📖 Definitions:")
    for d in definitions:
        print("•", d)

    print("\n🎴 Flashcards:")
    for card in flashcards:
        print("Q:", card["question"])
        print("A:", card["answer"])
        print()