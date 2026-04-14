from langchain_core.tools import tool
from services.whisper_service import transcribe_audio
from ansi2html import Ansi2HTMLConverter
from pathlib import Path
from datetime import datetime
import re
from html import unescape


@tool
def transcribe(file_path: str, language: str = None) -> str:
    """
    Transcribe an audio file and return the text. Optionally specify the language.
    """
    print(f"[transcribe] Starting transcription of: {file_path}" + (f" (language: {language})" if language else ""))
    text = transcribe_audio(file_path, language)
    print(f"[transcribe] Done. Transcript length: {len(text)} characters")
    return text


@tool
def save_transcript_html(ansi_text: str) -> str:
    """
    Convert ANSI text to HTML and save it to a file.
    """
    print(f"[save_transcript_html] Converting ANSI text to HTML ({len(ansi_text)} characters)...")

    # Always save to output folder with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f"output/transcript_{timestamp}.html"

    conv = Ansi2HTMLConverter(inline=True)
    html_body = conv.convert(ansi_text)

    html = f"""
            <html>
            <head>
            <meta charset="UTF-8">
            <title>Transcript</title>
            </head>
            <body>
            {html_body}
            </body>
            </html>
            """

    path = Path(output_file)

    # ✅ Create directory if it doesn't exist
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(html, encoding="utf-8")
    print(f"[save_transcript_html] Saved to: {path}")

    return f"Transcript saved to {path}"


@tool
def read_text_file(file_path: str) -> str:
    """
    Read a text or HTML file from data/ or output/ and return clean text content.
    """
    print(f"[read_text_file] Reading file: {file_path}")

    path = Path(file_path).resolve()
    project_root = Path(__file__).resolve().parent.parent
    data_dir = (project_root / "data").resolve()
    output_dir = (project_root / "output").resolve()

    if not (str(path).startswith(str(data_dir)) or str(path).startswith(str(output_dir))):
        raise ValueError("Only files inside data/ or output/ can be read.")

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    content = path.read_text(encoding="utf-8", errors="ignore")
    print(f"[read_text_file] Read {len(content)} characters from {path.name}")

    if path.suffix.lower() in {".html", ".htm"}:
        content = re.sub(r"<script.*?</script>", "", content, flags=re.IGNORECASE | re.DOTALL)
        content = re.sub(r"<style.*?</style>", "", content, flags=re.IGNORECASE | re.DOTALL)
        content = re.sub(r"<[^>]+>", " ", content)
        content = unescape(content)
        content = re.sub(r"\s+", " ", content).strip()
        print(f"[read_text_file] Stripped HTML tags, clean text length: {len(content)} characters")

    return content


@tool
def export_transcript_txt(html_file_path: str, sentences_per_paragraph: int = 5) -> str:
    """
    Read a transcript HTML from output/, strip timestamps and formatting,
    and save a clean plain-text file with paragraph breaks.
    """
    print(f"[export_transcript_txt] Reading: {html_file_path}")

    path = Path(html_file_path).resolve()
    project_root = Path(__file__).resolve().parent.parent
    output_dir = (project_root / "output").resolve()

    if not str(path).startswith(str(output_dir)):
        raise ValueError("Only files inside output/ can be exported.")

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    content = path.read_text(encoding="utf-8", errors="ignore")

    # Strip HTML tags and styles
    content = re.sub(r"<script.*?</script>", "", content, flags=re.IGNORECASE | re.DOTALL)
    content = re.sub(r"<style.*?</style>", "", content, flags=re.IGNORECASE | re.DOTALL)
    content = re.sub(r"<[^>]+>", " ", content)
    content = unescape(content)

    # Strip any leftover ANSI escape codes
    content = re.sub(r"\033\[[0-9;]*m", "", content)

    # Strip timestamps like [00:01:23.456 -> 00:01:26.789]
    content = re.sub(r"\[\d{2}:\d{2}:\d{2}\.\d{3}\s*->\s*\d{2}:\d{2}:\d{2}\.\d{3}\]", "", content)

    # Collapse whitespace
    content = re.sub(r"\s+", " ", content).strip()

    # Split into sentences and group into paragraphs
    sentences = re.split(r'(?<=[.!?])\s+', content)
    sentences = [s.strip() for s in sentences if s.strip()]

    paragraphs = []
    for i in range(0, len(sentences), sentences_per_paragraph):
        chunk = sentences[i:i + sentences_per_paragraph]
        paragraphs.append(" ".join(chunk))

    txt_content = "\n\n".join(paragraphs)

    txt_path = path.with_suffix(".txt")
    txt_path.write_text(txt_content, encoding="utf-8")
    print(f"[export_transcript_txt] Saved {len(paragraphs)} paragraph(s) to: {txt_path}")

    return f"Plain text saved to {txt_path}"