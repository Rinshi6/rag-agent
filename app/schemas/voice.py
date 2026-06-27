from typing import Optional

from pydantic import BaseModel, Field


class TranscribeRequest(BaseModel):
    audio_base64: str = Field(..., description="Base64-encoded audio data")
    format: str = Field(default="wav", description="Audio format")


class TranscribeResponse(BaseModel):
    text: str = Field(..., description="Transcribed text")
    provider: str = Field(..., description="STT provider used")


class SynthesizeRequest(BaseModel):
    text: str = Field(..., description="Text to synthesize")
    format: str = Field(default="mp3", description="Output audio format")


class SynthesizeResponse(BaseModel):
    audio_base64: str = Field(..., description="Base64-encoded synthesized audio")
    provider: str = Field(..., description="TTS provider used")
    format: str = Field(..., description="Output audio format")
