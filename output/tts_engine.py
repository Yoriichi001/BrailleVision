import pyttsx3

def speak_text(text):
    if not text or not text.strip():
        print("[tts] Nothing to speak.")
        return
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)
        engine.setProperty('volume', 1.0)
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print(f"[tts] TTS failed: {e}")
        print(f"[tts] Text was: {text}")