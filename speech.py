import speech_recognition as sr
from pydub import AudioSegment


class SarasSpeech:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.recognizer.energy_threshold = 250
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.pause_threshold = 0.5
        self.recognizer.non_speaking_duration = 0.25
        self.is_muted = False

    def process_audio_file(self, file_path):
        try:
            audio = AudioSegment.from_file(file_path)
            audio = audio.set_frame_rate(16000).set_channels(1)

            fixed_wav = "static/fixed_audio.wav"
            audio.export(fixed_wav, format="wav")

            with sr.AudioFile(fixed_wav) as source:
                audio_data = self.recognizer.record(source)

            text = self.recognizer.recognize_google(audio_data, language="en-US")
            return text.strip()

        except Exception as e:
            print(f"[Speech Error] {e}")
            return None

    def set_mute(self, state):
        self.is_muted = state