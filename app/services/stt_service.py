import io
from abc import ABC, abstractmethod

from app.config.settings import settings


class STTService(ABC):
    name: str = "base"

    @abstractmethod
    def transcribe(self, audio_bytes: bytes) -> str:
        raise NotImplementedError


class FasterWhisperSTT(STTService):
    name = "faster_whisper"

    def __init__(self, api_key: str | None = None, model: str = "whisper-1"):
        self.api_key = api_key or settings.openai_api_key
        self.model = model

    def transcribe(self, audio_bytes: bytes) -> str:
        if not self.api_key:
            return "[stub] transcribed text"
        try:
            from openai import OpenAI

            client = OpenAI(api_key=self.api_key)
            with io.BytesIO(audio_bytes) as audio_stream:
                response = client.audio.transcriptions.create(
                    model=self.model,
                    file=("audio.wav", audio_stream, "audio/wav"),
                )
            return getattr(response, "text", "")
        except Exception:
            return "[stub] transcribed text"
