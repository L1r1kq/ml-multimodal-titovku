import whisper

def main():
    model = whisper.load_model("base")
    audio_file = "audio_example.wav"  # Замените на свой файл
    result = model.transcribe(audio_file)
    print("Распознанный текст:", result['text'])

if __name__ == "__main__":
    main()