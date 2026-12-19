import tempfile
from pathlib import Path
import speech_recognition as sr


def transcrie_wav(continut_bytes: bytes):
    """Transforma un fisier audio .wav in text (limba romana) folosind SpeechRecognition."""
    recognizer = sr.Recognizer()
    fisier_temp = None

    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(continut_bytes)
            fisier_temp = Path(f.name)

        with sr.AudioFile(str(fisier_temp)) as sursa:
            audio = recognizer.record(sursa)

        text = recognizer.recognize_google(audio, language="ro-RO")
        return True, text

    except sr.UnknownValueError:
        return False, "Semnalul audio nu a putut fi înțeles."
    except sr.RequestError as e:
        return False, f"Eroare la serviciul Google Speech: {e}"
    except Exception as e:
        return False, f"Fișierul audio nu este un WAV valid: {e}"
    finally:
        if fisier_temp and fisier_temp.exists():
            fisier_temp.unlink(missing_ok=True)