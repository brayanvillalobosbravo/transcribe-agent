from langchain_ollama import ChatOllama
from agent.tools import transcribe, save_transcript_html, read_text_file
from pathlib import Path
import re


class AudioAgent:

    def __init__(self):
        print("[AudioAgent] Initializing agent with model: mistral")

        self.tools = [transcribe, save_transcript_html, read_text_file]

        self.chat_llm = ChatOllama(
            model="mistral",
            temperature=0
        )

        self.llm = self.chat_llm.bind_tools(self.tools)

        self.tool_map = {
            "transcribe": transcribe,
            "save_transcript_html": save_transcript_html,
            "read_text_file": read_text_file
        }
        print(f"[AudioAgent] Ready. Tools: {list(self.tool_map.keys())}")

    def run(self, prompt: str, context_file_path: str = None):
        print(f"\n[AudioAgent] Received prompt: {prompt!r}")
        if context_file_path:
            print(f"[AudioAgent] Context file provided: {context_file_path}")

        lowered_prompt = prompt.lower()
        is_transcription_request = any(
            keyword in lowered_prompt
            for keyword in ["transcribe", "transcription", "audio", ".mp3", ".wav", ".m4a"]
        )

        audio_match = re.search(r"(?P<path>[^\s\"']+\.(mp3|wav|m4a))", prompt, flags=re.IGNORECASE)
        language_match = re.search(r"\bin\s+([a-z]{2})\b", lowered_prompt)

        print(f"[AudioAgent] is_transcription_request={is_transcription_request}, audio_match={bool(audio_match)}, context_file_path={bool(context_file_path)}")

        if is_transcription_request and audio_match:
            audio_path = audio_match.group("path")
            language = language_match.group(1) if language_match else None
            print(f"[AudioAgent] Fast-path: transcribing {audio_path!r}" + (f" (language: {language})" if language else ""))
            transcript_text = transcribe.invoke({"file_path": audio_path, "language": language})
            print("[AudioAgent] Fast-path: saving transcript as HTML")
            return save_transcript_html.invoke({"ansi_text": transcript_text})

        if context_file_path:
            print(f"[AudioAgent] Context-file path: reading {context_file_path!r} and sending to LLM")
            file_text = read_text_file.invoke({"file_path": context_file_path})
            analysis_prompt = [
                {
                    "role": "system",
                    "content": "Use the provided file content as the source of truth and answer the user request."
                },
                {
                    "role": "user",
                    "content": f"Request:\n{prompt}\n\nFile path:\n{context_file_path}\n\nFile content:\n{file_text}"
                }
            ]
            print("[AudioAgent] Sending context prompt to LLM...")
            final_response = self.chat_llm.invoke(analysis_prompt)
            print(f"[AudioAgent] LLM response length: {len(final_response.content)} characters")
            return final_response.content

        messages = [
            {
                "role": "system",
                "content": """
You are an AI audio assistant.

You have tools available.

When the user asks to transcribe audio, use the transcribe tool. If a language is specified, include the language parameter.
After every successful transcribe tool call, always call save_transcript_html and pass the transcribe output with ansi_text="$".

When the user asks to analyze, summarize, or answer questions about a file, use read_text_file first.

Do NOT explain how to do it.
Use the tools instead.

If the user asks something else, try to answer directly without using tools.
"""
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        print("[AudioAgent] Sending prompt to LLM (with tools bound)...")
        response = self.llm.invoke(messages)

        print("\n[AudioAgent] Model response:")
        print(response)

        if not response.tool_calls:
            print("[AudioAgent] No tool calls in response — checking for fallback transcript analysis")
            lowered = prompt.lower()
            analysis_keywords = ["summarize", "summary", "analyze", "analyse", "question", "about", "content"]
            if "transcript" in lowered and any(k in lowered for k in analysis_keywords):
                output_dir = Path(__file__).resolve().parent.parent / "output"
                transcript_files = sorted(output_dir.glob("transcript_*.html"), key=lambda p: p.stat().st_mtime, reverse=True)
                if transcript_files:
                    print(f"[AudioAgent] Fallback: using latest transcript file: {transcript_files[0].name}")
                    file_text = read_text_file.invoke({"file_path": str(transcript_files[0])})
                    analysis_prompt = [
                        {
                            "role": "system",
                            "content": "Use the provided file content as the source of truth and answer the user request."
                        },
                        {
                            "role": "user",
                            "content": f"Original request:\n{prompt}\n\nFile content:\n{file_text}"
                        }
                    ]
                    print("[AudioAgent] Sending fallback analysis prompt to LLM...")
                    final_response = self.chat_llm.invoke(analysis_prompt)
                    print(f"[AudioAgent] LLM response length: {len(final_response.content)} characters")
                    return final_response.content
            print("[AudioAgent] Returning direct LLM text response")
            return response.content

        print("\n[AudioAgent] Tool calls:", response.tool_calls)

        last_result = None
        transcribe_result = None
        executed_tools = []
        tool_results = []

        print(f"[AudioAgent] Executing {len(response.tool_calls)} tool call(s)...")

        for call in response.tool_calls:

            tool_name = call["name"]
            args = call["args"]

            ansi_value = args.get("ansi_text")

            if isinstance(ansi_value, str) and ansi_value.startswith("$"):
                args["ansi_text"] = last_result

            tool = self.tool_map.get(tool_name)

            if not tool:
                raise Exception(f"Tool not found: {tool_name}")

            print(f"\nRunning tool: {tool_name}")
            print("Args:", args)

            result = tool.invoke(args)

            print("\nTool result:\n", result)

            executed_tools.append(tool_name)
            tool_results.append({"name": tool_name, "result": result})
            if tool_name == "transcribe":
                transcribe_result = result
            last_result = result

        if "transcribe" in executed_tools and "save_transcript_html" not in executed_tools and transcribe_result:
            print("[AudioAgent] Auto-saving transcript to HTML (save_transcript_html was not called by LLM)")
            save_result = save_transcript_html.invoke({"ansi_text": transcribe_result})
            executed_tools.append("save_transcript_html")
            tool_results.append({"name": "save_transcript_html", "result": save_result})
            last_result = save_result

        if "save_transcript_html" in executed_tools and "transcribe" not in executed_tools:
            return "Transcription was not executed. Please include an audio file path like data/your_audio.mp3."

        if "read_text_file" in executed_tools:
            print("[AudioAgent] read_text_file was used — sending tool output to LLM for analysis")
            context = "\n\n".join(
                [f"Tool: {item['name']}\nResult:\n{item['result']}" for item in tool_results]
            )
            analysis_prompt = [
                {
                    "role": "system",
                    "content": "Use the provided tool output as the source of truth. Summarize or answer the user question based only on that content."
                },
                {
                    "role": "user",
                    "content": f"Original request:\n{prompt}\n\nTool output:\n{context}"
                }
            ]
            print("[AudioAgent] Sending analysis prompt to LLM...")
            final_response = self.chat_llm.invoke(analysis_prompt)
            print(f"[AudioAgent] LLM response length: {len(final_response.content)} characters")
            return final_response.content

        print("[AudioAgent] Returning last tool result")
        return last_result