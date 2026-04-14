## Transcribe the audio file data/short.mp3 and save the transcript as an HTML file


from agent.agent import AudioAgent

agent = AudioAgent()

print("Whisper Agent Ready")
print("Type 'exit' to quit\n")

while True:
    prompt = input(">> ")

    if prompt.lower() in ["exit", "quit"]:
        break

    try:
        result = agent.run(prompt)
        print("\nRESULT:\n")
        print(result)
        print("\n")
    except Exception as e:
        print("Error:", e)