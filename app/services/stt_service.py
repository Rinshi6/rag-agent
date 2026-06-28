
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
import logging
from app.utils.logging import setup_logging
setup_logging()
logger = logging.getLogger(__name__)

class STTProvider(ABC):
    @abstractmethod
    async def transcribe(
        self,
        audio_data: bytes,
        sample_rate: int = 16000,
    ) -> str:
        pass


class WhisperSTT(STTProvider):
    _model_cache = {}

    def __init__(self, model_size: str = "base.en") -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise ImportError(
                "pip install faster-whisper"
            )

        if model_size not in self._model_cache:
            logger.info(
                f"Loading Whisper model {model_size}"
            )

            self._model_cache[model_size] = WhisperModel(
                model_size,
                device="cpu",
                compute_type="int8",
            )

        self._model = self._model_cache[model_size]

    async def transcribe(
        self,
        audio_data: bytes,
        sample_rate: int = 16000,
    ) -> str:
        import numpy as np

        audio_np = (
            np.frombuffer(
                audio_data,
                dtype=np.int16,
            ).astype(np.float32)
            / 32768.0
        )

        def do_transcribe():
            segments, info = self._model.transcribe(
                audio_np,
                language="en",
                beam_size=1,
            )

            return " ".join(
                segment.text.strip()
                for segment in segments
            )

        loop = asyncio.get_running_loop()

        text = await loop.run_in_executor(
            None,
            do_transcribe,
        )

        return text.strip()


class OpenAISTT(STTProvider):
    def __init__(self, api_key: str) -> None:
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(
            api_key=api_key
        )

    async def transcribe(
        self,
        audio_data: bytes,
        sample_rate: int = 16000,
    ) -> str:
        import io
        import wave

        wav_buffer = io.BytesIO()

        with wave.open(
            wav_buffer,
            "wb",
        ) as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_data)

        wav_buffer.seek(0)
        wav_buffer.name = "audio.wav"

        response = (
            await self._client.audio.transcriptions.create(
                model="whisper-1",
                file=wav_buffer,
            )
        )

        return response.text


def create_stt(
    provider: str,
    **kwargs,
):
    if provider == "whisper":
        return WhisperSTT(
            kwargs.get(
                "model_size",
                "base.en",
            )
        )

    if provider == "openai":
        return OpenAISTT(
            kwargs["api_key"]
        )

    raise ValueError(
        f"Unknown provider {provider}"
    )
