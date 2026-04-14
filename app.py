import streamlit as st
from agent.tools import transcribe, save_transcript_html, export_transcript_txt
import os

st.title("Whisper Agent UI")
st.caption("v2.1.0")

st.write("Upload audio files to data/, select one, then click Transcribe.")

# File uploader for audio files
uploaded_file = st.file_uploader("Upload an audio file (optional)", type=["mp3", "wav", "m4a"])

if uploaded_file is not None:
    # Save the uploaded file to data/ directory
    file_path = os.path.join("data", uploaded_file.name)
    os.makedirs("data", exist_ok=True)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.session_state["last_uploaded_audio_path"] = file_path
    st.success(f"File saved to {file_path}")
    st.write("You can reference this file in your prompt, e.g., 'Transcribe data/" + uploaded_file.name + "'")

# Transcription controls
st.write("---")
st.subheader("Transcribe Audio from data/")

data_files = []
if os.path.exists("data"):
    data_files = [f for f in os.listdir("data") if os.path.isfile(os.path.join("data", f))]

selected_data_file = ""
if data_files:
    selected_data_file = st.selectbox("Pick a file from data/", [""] + sorted(data_files))
else:
    st.info("No files found in data/. Upload an audio file first.")

language_options = ["auto", "English (en)", "Spanish (es)"]
selected_language = st.selectbox("Transcription Language", language_options, index=0)

if st.button("Transcribe"):
    if not selected_data_file:
        st.error("Please select a file from data/.")
    else:
        audio_path = os.path.join("data", selected_data_file)
        ext = os.path.splitext(audio_path)[1].lower()
        if ext not in {".mp3", ".wav", ".m4a"}:
            st.error("Selected file is not an audio file. Please select .mp3, .wav, or .m4a.")
        else:
            language = None
            if selected_language != "auto":
                language = selected_language.split(" (")[1][:-1]

            try:
                with st.spinner("Transcribing and saving transcript..."):
                    transcript_text = transcribe.invoke({"file_path": audio_path, "language": language})
                    result = save_transcript_html.invoke({"ansi_text": transcript_text})

                st.write("**Result:**")
                st.code(result)

                if "Transcript saved to" in result:
                    saved_path = result.split("Transcript saved to ")[1].strip()
                    if os.path.exists(saved_path):
                        st.write(f"**Generated Transcript:** {os.path.basename(saved_path)}")
                        with open(saved_path, "r", encoding="utf-8", errors="ignore") as f:
                            html_content = f.read()
                        st.components.v1.html(html_content, height=400)

                        with open(saved_path, "rb") as f:
                            st.download_button("Download Transcript HTML", f, file_name=os.path.basename(saved_path))
            except Exception as e:
                st.error(f"Transcription failed: {e}")

# Button to clean data folder
st.write("---")
st.subheader("Export Transcript as Plain Text")

output_html_files = []
if os.path.exists("output"):
    output_html_files = sorted(
        [f for f in os.listdir("output") if f.endswith(".html")],
        reverse=True
    )

if output_html_files:
    selected_html = st.selectbox("Pick a transcript to export", [""] + output_html_files)
    sentences_per_paragraph = st.slider("Sentences per paragraph", min_value=2, max_value=15, value=5)

    if st.button("Export as Plain Text"):
        if not selected_html:
            st.error("Please select a transcript file.")
        else:
            html_path = os.path.join("output", selected_html)
            try:
                result = export_transcript_txt.invoke({
                    "html_file_path": html_path,
                    "sentences_per_paragraph": sentences_per_paragraph
                })
                st.success(result)
                txt_path = html_path.replace(".html", ".txt")
                if os.path.exists(txt_path):
                    with open(txt_path, "r", encoding="utf-8") as f:
                        txt_content = f.read()
                    st.text_area("Preview", txt_content, height=300)
                    st.download_button(
                        "Download .txt",
                        txt_content,
                        file_name=os.path.basename(txt_path),
                        mime="text/plain"
                    )
            except Exception as e:
                st.error(f"Export failed: {e}")
else:
    st.info("No transcript HTML files found in output/. Transcribe an audio file first.")

# Button to clean data folder
st.write("---")
if st.button("Clean Data and Output Folders"):
    import os
    folders = ["data", "output"]
    total_deleted = 0
    for folder in folders:
        if os.path.exists(folder):
            for file in os.listdir(folder):
                file_path = os.path.join(folder, file)
                if os.path.isfile(file_path):
                    os.remove(file_path)
                    total_deleted += 1
    st.success(f"Folders cleaned! Deleted {total_deleted} files from data and output folders.")