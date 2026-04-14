from faster_whisper import WhisperModel
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

MODEL_SIZE = "large-v3"
_model = None


def _get_model() -> WhisperModel:
    global _model
    if _model is None:
        print(f"[whisper_service] Loading model '{MODEL_SIZE}' (first run may take a moment)...")
        _model = WhisperModel(MODEL_SIZE, device="auto", compute_type="auto")
        print("[whisper_service] Model ready.")
    return _model


def transcribe_audio(file_path: str, language: str = None) -> str:
    print("[whisper_service] transcribe_audio called")
    print(f"[whisper_service] File: {file_path}")
    print(f"[whisper_service] Language: {language or 'auto-detect'}")

    model = _get_model()

    print("[whisper_service] Starting transcription...")
    segments, info = model.transcribe(
        file_path,
        language=language,
        beam_size=5,
        vad_filter=True,
        word_timestamps=True,
    )

    print(f"[whisper_service] Detected language: {info.language} (confidence: {info.language_probability:.0%})")
    print(f"[whisper_service] Audio duration: {info.duration:.2f}s")
    print("[whisper_service] Streaming segments:\n")

    def fmt(seconds: float) -> str:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = seconds % 60
        return f"{h:02d}:{m:02d}:{s:06.3f}"

    def color_word(word: str, prob: float) -> str:
        # Mirror whisperfile -pc thresholds:
        # green  >= 0.8  (high confidence)
        # yellow >= 0.6  (medium)
        # red     < 0.6  (low / uncertain)
        if prob >= 0.8:
            code = "\033[32m"   # green
        elif prob >= 0.6:
            code = "\033[33m"   # yellow
        else:
            code = "\033[31m"   # red
        return f"{code}{word}\033[0m"

    GREY  = "\033[90m"
    RESET = "\033[0m"

    lines = []
    for segment in segments:
        if segment.words:
            colored_text = "".join(color_word(w.word, w.probability) for w in segment.words)
            plain_text = segment.text.strip()
        else:
            colored_text = segment.text.strip()
            plain_text = segment.text.strip()

        timestamp = f"{GREY}[{fmt(segment.start)} -> {fmt(segment.end)}]{RESET}"
        line = f"{timestamp} {colored_text}"
        plain_line = f"[{fmt(segment.start)} -> {fmt(segment.end)}] {plain_text}"
        print(line, flush=True)
        lines.append(line)

    if not lines:
        raise RuntimeError("faster-whisper returned no transcript content. Check the audio file and language setting.")

    transcript = "\n".join(lines)
    print(f"\n[whisper_service] Done. {len(lines)} segment(s) transcribed.")
    return transcript
