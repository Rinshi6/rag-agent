from abc import ABC, abstractmethod

from app.config.settings import settings


class TTSService(ABC):
    name: str = "base"

    @abstractmethod
    def synthesize(self, text: str) -> bytes:
        raise NotImplementedError


class PiperTTS(TTSService):
    name = "piper"

    def __init__(self, api_key: str | None = None, model: str = "gpt-4o-mini-tts"):
        self.api_key = api_key or settings.openai_api_key
        self.model = model

    def synthesize(self, text: str) -> bytes:
        if not self.api_key:
            return b"stub-audio-bytes"
        try:
            from openai import OpenAI

            client = OpenAI(api_key=self.api_key)
            response = client.audio.speech.create(
                model=self.model,
                voice="alloy",
                input=text,
            )
            return response.content
        except Exception:
            return b"stub-audio-bytes"
