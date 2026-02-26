"""
🎙️ Voice Assistant powered by Ollama
=====================================
Listens to your microphone, converts speech to text using Vosk,
sends it to Ollama for AI processing, and speaks the response back.

Usage:
    python voice_assistant.py

Commands:
    - Speak naturally to interact with the AI
    - Say "exit" or "quit" to stop the assistant
"""

import json
import os
import sys
import queue
import requests
import numpy as np
import sounddevice as sd
import pyttsx3
from vosk import Model, KaldiRecognizer

# ─── Configuration ───────────────────────────────────────────────
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "tinyllama"
SAMPLE_RATE = 16000       # Vosk requires 16kHz
BLOCK_SIZE = 8000         # Audio block size
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")


class VoiceAssistant:
    """Interactive voice assistant using Vosk STT + Ollama + pyttsx3 TTS."""

    def __init__(self):
        print("=" * 55)
        print("  🎙️  Voice Assistant powered by Ollama (tinyllama)")
        print("=" * 55)
        print()

        # Initialize TTS engine
        print("🔊 Initializing text-to-speech engine...")
        self.tts_engine = pyttsx3.init()
        self.tts_engine.setProperty('rate', 170)     # Speech speed
        self.tts_engine.setProperty('volume', 0.9)   # Volume (0.0 to 1.0)

        # Pick a natural voice if available
        voices = self.tts_engine.getProperty('voices')
        for voice in voices:
            if "zira" in voice.name.lower() or "david" in voice.name.lower():
                self.tts_engine.setProperty('voice', voice.id)
                break

        # Initialize Vosk model
        print("🧠 Loading speech recognition model...")
        if not os.path.exists(MODEL_DIR):
            print(f"❌ Vosk model not found at: {MODEL_DIR}")
            print("   Please run: python download_model.py")
            sys.exit(1)

        self.model = Model(MODEL_DIR)
        self.recognizer = KaldiRecognizer(self.model, SAMPLE_RATE)
        self.recognizer.SetWords(True)

        # Audio queue for streaming
        self.audio_queue = queue.Queue()

        # Verify Ollama is running
        print("🔗 Checking Ollama connection...")
        if not self._check_ollama():
            print("❌ Could not connect to Ollama at localhost:11434")
            print("   Make sure Ollama is running!")
            sys.exit(1)

        print()
        print("✅ All systems ready!")
        print("-" * 55)

    def _check_ollama(self):
        """Verify Ollama is running and reachable."""
        try:
            resp = requests.get("http://localhost:11434/api/tags", timeout=5)
            return resp.status_code == 200
        except requests.ConnectionError:
            return False

    def _audio_callback(self, indata, frames, time, status):
        """Callback for sounddevice audio stream."""
        if status:
            print(f"⚠️  Audio status: {status}", file=sys.stderr)
        self.audio_queue.put(bytes(indata))

    def listen(self):
        """
        Listen to the microphone and return recognized text.
        Uses Vosk for offline speech-to-text.
        """
        print("\n🎤 Listening... (speak now, pause to finish)")

        self.recognizer = KaldiRecognizer(self.model, SAMPLE_RATE)
        self.recognizer.SetWords(True)

        # Clear any stale audio
        while not self.audio_queue.empty():
            self.audio_queue.get()

        silence_count = 0
        max_silence = 15  # ~3 seconds of silence triggers end
        has_speech = False

        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            dtype='int16',
            channels=1,
            callback=self._audio_callback
        ):
            while True:
                try:
                    data = self.audio_queue.get(timeout=0.2)
                except queue.Empty:
                    silence_count += 1
                    if has_speech and silence_count > max_silence:
                        break
                    continue

                # Check if there's actual audio energy (not silence)
                audio_array = np.frombuffer(data, dtype=np.int16)
                energy = np.abs(audio_array).mean()

                if energy > 300:  # Threshold for detecting speech
                    silence_count = 0
                    has_speech = True
                else:
                    silence_count += 1

                if self.recognizer.AcceptWaveform(data):
                    result = json.loads(self.recognizer.Result())
                    text = result.get("text", "").strip()
                    if text:
                        return text

                # After speech detected, end on silence
                if has_speech and silence_count > max_silence:
                    break

        # Get any remaining partial result
        final = json.loads(self.recognizer.FinalResult())
        return final.get("text", "").strip()

    def ask_ollama(self, prompt):
        """
        Send a text prompt to Ollama and return the response.
        Uses streaming to show response in real-time.
        """
        print(f"\n🤖 Thinking...")

        payload = {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": 0.7,
                "num_predict": 200  # Keep responses concise for voice
            }
        }

        try:
            response = requests.post(OLLAMA_URL, json=payload, stream=True, timeout=60)
            response.raise_for_status()

            full_response = []
            print("\n💬 Response: ", end="", flush=True)

            for line in response.iter_lines():
                if line:
                    chunk = json.loads(line)
                    token = chunk.get("response", "")
                    full_response.append(token)
                    print(token, end="", flush=True)

                    if chunk.get("done", False):
                        break

            print()  # New line after response
            return "".join(full_response).strip()

        except requests.ConnectionError:
            print("❌ Lost connection to Ollama!")
            return "Sorry, I lost connection to the AI model."
        except requests.Timeout:
            print("⏱️ Ollama took too long to respond.")
            return "Sorry, the response timed out."
        except Exception as e:
            print(f"❌ Error: {e}")
            return "Sorry, something went wrong."

    def speak(self, text):
        """Speak the given text aloud using pyttsx3."""
        if not text:
            return
        print("🔊 Speaking...")
        self.tts_engine.say(text)
        self.tts_engine.runAndWait()

    def run(self):
        """Main interaction loop."""
        print("\n🎯 Say something to chat with the AI.")
        print('   Say "exit" or "quit" to stop.\n')

        while True:
            try:
                # Step 1: Listen
                text = self.listen()

                if not text:
                    print("   (didn't catch that, try again)")
                    continue

                print(f"\n📝 You said: \"{text}\"")

                # Check for exit commands
                if text.lower() in ("exit", "quit", "stop", "bye", "goodbye"):
                    print("\n👋 Goodbye! Have a great day!")
                    self.speak("Goodbye! Have a great day!")
                    break

                # Step 2: Ask Ollama
                response = self.ask_ollama(text)

                # Step 3: Speak the response
                if response:
                    self.speak(response)

            except KeyboardInterrupt:
                print("\n\n👋 Interrupted! Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                print("   Trying again...\n")
                continue


def main():
    """Entry point."""
    # Check if model exists, offer to download
    if not os.path.exists(MODEL_DIR):
        print("⚠️  Vosk model not found!")
        print("   Running download_model.py first...\n")
        from download_model import download_model
        download_model()
        print()

    assistant = VoiceAssistant()
    assistant.run()


if __name__ == "__main__":
    main()
