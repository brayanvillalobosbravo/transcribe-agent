# Transcribe Agent

An AI-powered audio transcription tool that combines OpenAI's Whisper model with LangChain agents to provide intelligent, high-quality audio-to-text conversion with word-level confidence visualization.

## Overview

Transcribe Agent is a Python application that transcribes audio files using the **faster-whisper** Python library, an optimized implementation of OpenAI's Whisper model. It features a LangChain-powered agent interface that can intelligently handle transcription requests, analyze transcripts, and export results in multiple formats.

**Note**: This project uses the `faster-whisper` Python package, not the whisperfile executables.

## Key Features

- **High-Quality Transcription**: Uses Whisper large-v3 model for accurate speech-to-text conversion
- **Word-Level Confidence Coloring**: Visual feedback on transcription confidence:
  - 🟢 Green: High confidence (≥80%)
  - 🟡 Yellow: Medium confidence (≥60%)
  - 🔴 Red: Low confidence (<60%)
- **Dual Interface**: 
  - Interactive Streamlit web UI
  - Command-line interface for scripting
- **Intelligent Agent**: LangChain + Ollama (Mistral) agent that understands natural language requests
- **Multiple Output Formats**: 
  - HTML with ANSI color-coded confidence
  - Plain text with customizable paragraph formatting
- **Language Support**: Auto-detection or manual language specification
- **VAD Filtering**: Voice Activity Detection for cleaner results
- **Beam Search**: Configurable beam size for optimal accuracy
- **Word Timestamps**: Precise timing for each segment

## Prerequisites

- Python 3.8+
- Ollama with Mistral model installed
- CUDA-compatible GPU (recommended) or CPU

### Installing Ollama

1. Download and install [Ollama](https://ollama.ai/)
2. Pull the Mistral model:
   ```bash
   ollama pull mistral
   ```

## Installation

1. **Clone or download the repository**

2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download Whisper model** (happens automatically on first run):
   - The `large-v3` model will be downloaded when you first run a transcription
   - Subsequent runs will use the cached model

4. **Set up directories**:
   ```bash
   mkdir -p data output
   ```

## Usage

### Web UI (Streamlit)

Start the Streamlit interface:

```bash
streamlit run app.py
```

Then:
1. Upload audio files via the UI or place them in the `data/` folder
2. Select a file from the dropdown
3. Choose language (auto-detect or specific language)
4. Click "Transcribe"
5. View results and download HTML transcripts
6. Export to plain text with customizable paragraph breaks

### Command-Line Interface

Run the interactive agent:

```bash
python main.py
```

Example commands:
```
>> Transcribe data/meeting.mp3
>> Transcribe data/interview.wav in es
>> Analyze the latest transcript
>> Summarize the transcript
```

Type `exit` or `quit` to close the application.

### Direct Tool Usage

You can also import and use tools directly in your Python code:

```python
from agent.agent import AudioAgent

agent = AudioAgent()
result = agent.run("Transcribe data/my_audio.mp3")
print(result)
```

## Project Structure

```
transcribe-agent/
├── app.py                      # Streamlit web UI
├── main.py                     # CLI interface
├── requirements.txt            # Python dependencies
├── agent/
│   ├── agent.py               # LangChain agent implementation
│   └── tools.py               # Tool definitions (transcribe, save, export)
├── services/
│   └── whisper_service.py     # faster-whisper Python library integration
├── data/                      # Input audio files (place your files here)
└── output/                    # Generated transcripts (HTML and TXT)
```

## Available Tools

The agent has access to the following tools:

### 1. `transcribe`
Transcribes an audio file and returns the text with timestamps and confidence colors.

**Parameters**:
- `file_path` (str): Path to audio file (.mp3, .wav, .m4a)
- `language` (str, optional): Language code (e.g., 'en', 'es', 'fr') or None for auto-detection

**Returns**: ANSI-colored transcript text with timestamps

### 2. `save_transcript_html`
Converts ANSI-colored transcript to HTML and saves to `output/` folder.

**Parameters**:
- `ansi_text` (str): The colored transcript from the transcribe tool

**Returns**: Confirmation message with file path

### 3. `read_text_file`
Reads text or HTML files from `data/` or `output/` folders (security-restricted).

**Parameters**:
- `file_path` (str): Path to file

**Returns**: Clean text content (HTML tags stripped if applicable)

### 4. `export_transcript_txt`
Exports HTML transcript to clean plain text with paragraph formatting.

**Parameters**:
- `html_file_path` (str): Path to HTML transcript in `output/`
- `sentences_per_paragraph` (int): Number of sentences per paragraph (default: 5)

**Returns**: Confirmation message with .txt file path

## Configuration

### Model Settings

Edit `services/whisper_service.py` to change the model:

```python
MODEL_SIZE = "large-v3"  # Options: tiny, base, small, medium, large-v3
```

### Agent Model

Edit `agent/agent.py` to change the LLM:

```python
self.chat_llm = ChatOllama(
    model="mistral",  # Change to any Ollama model
    temperature=0
)
```

### Environment Variables

Create a `.env` file for configuration (optional):

```env
# Add any API keys or configuration here
```

## Output Format

### HTML Output
- Timestamped segments with word-level confidence coloring
- Saved to `output/transcript_YYYYMMDD_HHMMSS.html`
- Viewable in any web browser
- Downloadable from web UI

### Plain Text Output
- Clean text without timestamps
- Organized into paragraphs
- Saved to `output/transcript_YYYYMMDD_HHMMSS.txt`
- Customizable sentence grouping

## Examples

### Example 1: Basic Transcription (CLI)
```bash
python main.py
>> Transcribe data/meeting.mp3
```

### Example 2: Spanish Transcription (CLI)
```bash
>> Transcribe data/entrevista.wav in es
```

### Example 3: Analyze Transcript (CLI)
```bash
>> Summarize the latest transcript
>> What are the key points discussed?
```

### Example 4: Web UI Workflow
1. Upload `interview.mp3` via the UI
2. Select "interview.mp3" from dropdown
3. Choose "English (en)" for language
4. Click "Transcribe"
5. View color-coded transcript
6. Download HTML file
7. Export to plain text with 7 sentences per paragraph

## Supported Audio Formats

- MP3 (`.mp3`)
- WAV (`.wav`)
- M4A (`.m4a`)
- Any format supported by FFmpeg

## Dependencies

- `faster-whisper`: Optimized Whisper implementation
- `langchain`: Agent framework
- `langchain-ollama`: Ollama integration for LangChain
- `streamlit`: Web UI framework
- `ansi2html`: ANSI color to HTML conversion
- `python-dotenv`: Environment variable management

## Version

Current version: **v2.1.0** (as indicated in `app.py`)

## Technical Details

### Why faster-whisper?

This project uses [faster-whisper](https://github.com/guillaumekln/faster-whisper), a reimplementation of OpenAI's Whisper model using CTranslate2, which provides:

- **4x faster** inference than the original Whisper
- **Lower memory usage** through 8-bit quantization
- **Same accuracy** as the original model
- **GPU and CPU support** with automatic device selection

---

**Note**: Place your audio files in the `data/` folder before transcribing. Transcripts are automatically saved to the `output/` folder with timestamps.
